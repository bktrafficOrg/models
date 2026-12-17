"""gRPC transport for the federated learning coordinator."""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import grpc

from ..coordinator import RoundManager
from ..core.constants import (
    AGENT_ID_METADATA_KEY,
    AUTH_METADATA_KEY,
    BEARER_PREFIX,
    DEFAULT_GRPC_HOST,
    SCHEMA_VERSION,
    SCHEMA_VERSION_METADATA_KEY,
)
from ..core.exceptions import (
    AgentAccessDeniedError,
    AuthError,
    ClientLimitError,
    ControlPlaneUnavailableError,
    InvalidWeightsError,
    QualityCheckError,
    RoundClosedError,
    RoundNotFoundError,
)
from ..domain.models import LocalConfig
from .control_plane import ControlPlaneClient
from .proto import fl_service_pb2 as messages
from .proto import fl_service_pb2_grpc as bindings

_LOGGER = logging.getLogger(__name__)
_MAX_MESSAGE_LENGTH = 10 * 1024 * 1024
_INVALID_CREDENTIALS = "Invalid agent credentials"
_INSTANCE_ID_HEADER = "x-instance-id"
_AUTH_HEADERS = frozenset((AUTH_METADATA_KEY, AGENT_ID_METADATA_KEY, _INSTANCE_ID_HEADER))

_Request = (
    messages.StatusRequest | messages.DownloadRequest | messages.LocalUpdateRequest | messages.EvaluationRequest
)
_Response = TypeVar(
    "_Response", messages.StatusResponse, messages.GlobalModelResponse, messages.UploadResponse
)


def _download_round_id(value: str) -> int:
    try:
        round_id = int(value) if value else 0
    except ValueError as exc:
        raise ValueError("round_id must be a non-negative integer") from exc
    if round_id < 0:
        raise ValueError("round_id must be a non-negative integer")
    return round_id


class SchemaVersionInterceptor(grpc.ServerInterceptor):
    def intercept_service(self, continuation, handler_call_details):
        versions = [
            value for key, value in handler_call_details.invocation_metadata or ()
            if key == SCHEMA_VERSION_METADATA_KEY
        ]
        if versions == [SCHEMA_VERSION]:
            return continuation(handler_call_details)

        received = ", ".join(versions) if versions else "<missing>"

        def reject(request, context):
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"Schema version mismatch: server={SCHEMA_VERSION}, agent={received}",
            )

        return grpc.unary_unary_rpc_method_handler(reject)


class FederatedServiceServicer(bindings.FederatedServiceServicer):
    """Authenticate each agent and delegate round operations."""

    def __init__(self, manager: RoundManager, control_plane: ControlPlaneClient) -> None:
        self._manager = manager
        self._control_plane = control_plane

    def GetRoundStatus(
        self, request: messages.StatusRequest, context: grpc.ServicerContext
    ) -> messages.StatusResponse:
        return self._dispatch(
            "GetRoundStatus",
            request,
            context,
            lambda: self._manager.get_round_status(request.agent_id, request.current_model_version),
        )

    def DownloadGlobalModel(
        self, request: messages.DownloadRequest, context: grpc.ServicerContext
    ) -> messages.GlobalModelResponse:
        return self._dispatch(
            "DownloadGlobalModel",
            request,
            context,
            lambda: self._manager.get_global_model(
                request.agent_id, _download_round_id(request.round_id)
            ),
        )

    def UploadLocalUpdate(
        self, request: messages.LocalUpdateRequest, context: grpc.ServicerContext
    ) -> messages.UploadResponse:
        return self._dispatch(
            "UploadLocalUpdate",
            request,
            context,
            lambda: self._manager.submit_local_update(request),
        )

    def DownloadCandidate(
        self, request: messages.DownloadRequest, context: grpc.ServicerContext
    ) -> messages.GlobalModelResponse:
        return self._dispatch(
            "DownloadCandidate", request, context,
            lambda: self._manager.download_candidate(request.agent_id, _download_round_id(request.round_id)),
        )

    def ReportCandidateEvaluation(
        self, request: messages.EvaluationRequest, context: grpc.ServicerContext
    ) -> messages.UploadResponse:
        return self._dispatch(
            "ReportCandidateEvaluation", request, context,
            lambda: self._manager.report_candidate_evaluation(request),
        )

    def _authenticate(self, agent_id: str, context: grpc.ServicerContext) -> None:
        headers: dict[str, str | bytes] = {}
        for name, value in context.invocation_metadata() or ():
            if name in _AUTH_HEADERS:
                if name in headers:
                    raise AuthError(_INVALID_CREDENTIALS)
                headers[name] = value

        authorization = headers.get(AUTH_METADATA_KEY)
        instance_id = headers.get(_INSTANCE_ID_HEADER)
        prefix_length = len(BEARER_PREFIX)
        if (
            not agent_id
            or headers.get(AGENT_ID_METADATA_KEY) != agent_id
            or not isinstance(authorization, str)
            or not isinstance(instance_id, str)
            or not instance_id.strip()
            or len(instance_id) > 128
            or authorization[:prefix_length].casefold() != BEARER_PREFIX.casefold()
            or len(authorization) == prefix_length
        ):
            raise AuthError(_INVALID_CREDENTIALS)
        self._control_plane.verify_agent(agent_id, authorization[prefix_length:], instance_id)

    def _dispatch(
        self,
        method: str,
        request: _Request,
        context: grpc.ServicerContext,
        handle: Callable[[], _Response],
    ) -> _Response:
        log_context = {"round_id": request.round_id or None, "agent_id": request.agent_id or None}
        try:
            self._authenticate(request.agent_id, context)
            self._manager.record_agent_seen(request.agent_id)
            response = handle()
        except AuthError:
            code, details = grpc.StatusCode.UNAUTHENTICATED, _INVALID_CREDENTIALS
        except AgentAccessDeniedError as exc:
            code, details = grpc.StatusCode.PERMISSION_DENIED, str(exc)
        except ControlPlaneUnavailableError as exc:
            code, details = grpc.StatusCode.UNAVAILABLE, "Agent verification unavailable"
            _LOGGER.warning("%s: %s", method, exc, extra=log_context)
        except (InvalidWeightsError, QualityCheckError, ValueError) as exc:
            code, details = grpc.StatusCode.INVALID_ARGUMENT, str(exc)
        except (RoundClosedError, RoundNotFoundError, ClientLimitError) as exc:
            code, details = grpc.StatusCode.FAILED_PRECONDITION, str(exc)
        except Exception:
            code, details = grpc.StatusCode.INTERNAL, "Internal server error"
            _LOGGER.exception("%s failed", method, extra=log_context)
        else:
            log_context["round_id"] = response.round_id or log_context["round_id"]
            _LOGGER.info("%s completed", method, extra=log_context)
            return response

        if code is grpc.StatusCode.PERMISSION_DENIED:
            _LOGGER.info("%s rejected (%s)", method, details, extra=log_context)
        elif code is not grpc.StatusCode.INTERNAL:
            _LOGGER.warning("%s rejected (%s)", method, code.name, extra=log_context)
        context.abort(code, details)
        raise RuntimeError("gRPC context.abort returned unexpectedly")


class GrpcServer:
    """Own the gRPC listener and its worker pool."""

    def __init__(
        self, config: LocalConfig, manager: RoundManager, control_plane: ControlPlaneClient,
        *, max_workers: int = 4,
    ) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fl-grpc")
        try:
            self._server = grpc.server(
                self._executor,
                interceptors=(SchemaVersionInterceptor(),),
                options=(
                    ("grpc.max_send_message_length", _MAX_MESSAGE_LENGTH),
                    ("grpc.max_receive_message_length", _MAX_MESSAGE_LENGTH),
                ),
            )
            bindings.add_FederatedServiceServicer_to_server(
                FederatedServiceServicer(manager, control_plane), self._server
            )
            address = f"{DEFAULT_GRPC_HOST}:{config.grpc_port}"
            self.port = self._server.add_insecure_port(address)
            if self.port == 0:
                raise RuntimeError(f"Could not bind gRPC to {address}")
        except Exception:
            self._executor.shutdown()
            raise

    def start(self) -> None:
        self._server.start()

    def wait_for_termination(self, timeout: float | None = None) -> bool:
        """Return true if waiting timed out."""
        return self._server.wait_for_termination(timeout=timeout)

    def stop(self, grace_seconds: float = 30.0) -> None:
        """Stop accepting RPCs, drain existing calls, and join the workers."""
        try:
            self._server.stop(grace_seconds).wait()
        finally:
            self._executor.shutdown(wait=True)
