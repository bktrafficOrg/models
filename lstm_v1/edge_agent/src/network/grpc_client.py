"""Async FL Server transport and CPU checkpoint validation."""

from collections.abc import Awaitable, Callable
from hashlib import sha256
from hmac import compare_digest
from io import BytesIO
from math import isfinite
import ipaddress
import os
import socket
from typing import Any, TypeVar

import grpc
import torch
from torch import Tensor

from ..core.constants import (
    CHECKPOINT_SCHEMA,
    FEATURE_COLUMNS,
    MAX_GRPC_BYTES,
    SCHEMA_VERSION,
    SCHEMA_VERSION_METADATA_KEY,
)
from ..domain.models import Config, GlobalModel
from ..providers.preprocessor import SpeedScaler
from .lease import LeaseState
from .proto import fl_service_pb2 as pb
from .proto.fl_service_pb2_grpc import FederatedServiceStub

_Response = TypeVar("_Response")


class SchemaVersionInterceptor(grpc.aio.UnaryUnaryClientInterceptor):
    def __init__(self, schema_version: str = SCHEMA_VERSION) -> None:
        self._schema_version = schema_version

    async def intercept_unary_unary(self, continuation, client_call_details, request):
        metadata = grpc.aio.Metadata(*(
            (key, value) for key, value in client_call_details.metadata or ()
            if key != SCHEMA_VERSION_METADATA_KEY
        ))
        metadata.add(SCHEMA_VERSION_METADATA_KEY, self._schema_version)
        details = grpc.aio.ClientCallDetails(
            client_call_details.method,
            client_call_details.timeout,
            metadata,
            client_call_details.credentials,
            client_call_details.wait_for_ready,
        )
        return await continuation(details, request)


class GrpcClient:
    def __init__(self, config: Config, lease: LeaseState | None = None, *,
                 schema_version: str = SCHEMA_VERSION) -> None:
        self._agent_id = config.agent_id
        self._schema_version = schema_version
        self.lease = lease if lease is not None else LeaseState()
        self._metadata = (
            ("authorization", f"Bearer {config.agent_api_key.get_secret_value()}"),
            ("x-agent-id", self._agent_id),
        )
        self._timeout = config.request_timeout_seconds
        self._config = config
        self._target = config.grpc_fl_server
        self._channel: grpc.aio.Channel | None = None

    def _stub(self) -> FederatedServiceStub:
        if self._channel is None:
            self._channel = self._create_channel()
        return FederatedServiceStub(self._channel)

    def _parse_target(self) -> tuple[str, int]:
        target = self._target.strip()
        if target.startswith("["):
            closing_bracket = target.find("]")
            if closing_bracket > 1 and target[closing_bracket + 1:].startswith(":"):
                host = target[1:closing_bracket]
                port_text = target[closing_bracket + 2:]
            else:
                raise ValueError(f"Invalid gRPC target: {target!r}")
        else:
            host, separator, port_text = target.rpartition(":")
            if not separator or not host:
                raise ValueError(f"Invalid gRPC target: expected host:port, got {target!r}")
            host = host.strip()
        try:
            port = int(port_text)
        except ValueError as exc:
            raise ValueError(f"Invalid gRPC port in target: {target!r}") from exc
        if not 1 <= port <= 65535:
            raise ValueError(f"Invalid gRPC port in target: {target!r}")
        return host, port

    @staticmethod
    def _format_resolved_target(host: str, port: int) -> str:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if isinstance(address, ipaddress.IPv6Address):
            return f"[{host}]:{port}"
        return f"{host}:{port}"

    def _resolve_host(self, host: str, port: int) -> str:
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None

        if isinstance(literal, ipaddress.IPv4Address):
            return str(literal)
        if isinstance(literal, ipaddress.IPv6Address):
            return str(literal)

        prefer_ipv6 = os.getenv("GRPC_PREFER_IPV6", "").strip().lower() in {
            "1", "true", "yes", "on",
        }
        family = socket.AF_INET6 if prefer_ipv6 else socket.AF_INET
        resolved = socket.getaddrinfo(host, port, family, socket.SOCK_STREAM)
        if not resolved:
            family_name = "IPv6" if prefer_ipv6 else "IPv4"
            raise socket.gaierror(f"Could not resolve {host} to {family_name}")
        return resolved[0][4][0]

    def _create_channel(self) -> grpc.aio.Channel:
        config = self._config
        host, port = self._parse_target()
        resolved_host = self._resolve_host(host, port)
        target = self._format_resolved_target(resolved_host, port)
        options = (
            ("grpc.max_send_message_length", MAX_GRPC_BYTES),
            ("grpc.max_receive_message_length", MAX_GRPC_BYTES),
        )
        interceptors = (SchemaVersionInterceptor(self._schema_version),)
        use_tls = config.grpc_tls or port == 443
        if use_tls:
            secure_options = options + (("grpc.ssl_target_name_override", host),)
            return grpc.aio.secure_channel(
                target, grpc.ssl_channel_credentials(),
                options=secure_options, interceptors=interceptors,
            )
        return grpc.aio.insecure_channel(
            target, options=options, interceptors=interceptors
        )

    @property
    def has_target(self) -> bool:
        return bool(self._target)

    async def set_server_address(self, address: str | None, *, use_config: bool = True) -> bool:
        target = self._config.grpc_target(address) if use_config else (address or "")
        if target == self._target:
            return False
        await self.close()
        self._target = target
        return True

    async def close(self) -> None:
        if self._channel is not None:
            await self._channel.close()
            self._channel = None

    async def _call(
        self,
        rpc: Callable[..., Awaitable[_Response]],
        request: pb.StatusRequest | pb.DownloadRequest | pb.LocalUpdateRequest | pb.EvaluationRequest,
    ) -> _Response:
        token = self.lease.token
        if not token:
            raise RuntimeError("Agent lease is unavailable")
        try:
            return await rpc(request, metadata=(*self._metadata, ("x-instance-id", token)), timeout=self._timeout)
        except grpc.RpcError as exc:
            if exc.code() == grpc.StatusCode.PERMISSION_DENIED and (
                exc.details() or ""
            ).startswith("AGENT_LEASE_CONFLICT:"):
                self.lease.reject(token)
            raise

    async def get_round_status(self, current_model_version: str) -> pb.StatusResponse:
        return await self._call(
            self._stub().GetRoundStatus,
            pb.StatusRequest(agent_id=self._agent_id, current_model_version=current_model_version),
        )

    async def download(self, round_id: int = 0) -> GlobalModel:
        response = await self._call(
            self._stub().DownloadGlobalModel,
            pb.DownloadRequest(agent_id=self._agent_id, round_id=str(round_id)),
        )
        if not compare_digest(sha256(response.model_weights).hexdigest(), response.model_hash):
            raise ValueError("Global checkpoint hash mismatch")
        return GlobalModel(
            weights=response.model_weights,
            model_version=response.model_version,
            proximal_mu=response.proximal_mu,
            learning_rate=response.learning_rate,
            local_epochs=response.local_epochs,
            batch_size=response.batch_size,
        )

    async def upload(
        self, round_id: int, payload: bytes, num_samples: int, train_loss: float,
        baseline_loss: float, *, base_version: str, base_hash: str, deadline_ms: int, validation_end_ms: int,
    ) -> pb.UploadResponse:
        return await self._call(
            self._stub().UploadLocalUpdate,
            pb.LocalUpdateRequest(
                agent_id=self._agent_id, round_id=str(round_id), model_weights=payload,
                num_samples=num_samples, local_loss=train_loss, baseline_loss=baseline_loss,
                update_hash=sha256(payload).hexdigest(),
                base_model_version=base_version, base_model_hash=base_hash,
                round_deadline_unix_ms=deadline_ms,
                validation_end_unix_ms=validation_end_ms,
            ),
        )

    async def download_candidate(self, round_id: str, candidate_hash: str) -> bytes:
        response = await self._call(
            self._stub().DownloadCandidate,
            pb.DownloadRequest(agent_id=self._agent_id, round_id=round_id),
        )
        if (response.round_id != round_id or not compare_digest(response.model_hash, candidate_hash)
                or not compare_digest(sha256(response.model_weights).hexdigest(), candidate_hash)):
            raise ValueError("Candidate checkpoint does not match the evaluation request")
        return response.model_weights

    async def report_candidate_evaluation(
        self, status: pb.StatusResponse, *, val_loss: float, current_loss: float,
        persistence_loss: float, observed_count: int,
    ) -> pb.UploadResponse:
        return await self._call(
            self._stub().ReportCandidateEvaluation,
            pb.EvaluationRequest(
                agent_id=self._agent_id, round_id=status.round_id, candidate_hash=status.candidate_hash,
                round_deadline_unix_ms=status.deadline_unix_ms, val_loss=val_loss,
                validation_end_unix_ms=status.validation_end_unix_ms,
                current_loss=current_loss, persistence_loss=persistence_loss, observed_count=observed_count,
            ),
        )


def serialize_weights(weights: dict[str, Tensor], scaler: SpeedScaler, *, train_cutoff_ts: int) -> bytes:
    with BytesIO() as buffer:
        torch.save({
            "schema_version": CHECKPOINT_SCHEMA,
            "scaler": {"mean": scaler.mean, "std": scaler.std},
            "feature_columns": FEATURE_COLUMNS,
            "train_cutoff_ts": train_cutoff_ts,
            "state_dict": weights,
        }, buffer)
        return buffer.getvalue()


def deserialize_weights(payload: bytes) -> tuple[dict[str, Tensor], SpeedScaler, int]:
    with BytesIO(payload) as buffer:
        checkpoint: Any = torch.load(buffer, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a checkpoint mapping with schema metadata")
    version = checkpoint.get("schema_version", "<missing>")
    if not isinstance(version, str) or version != CHECKPOINT_SCHEMA:
        raise ValueError(
            f"Checkpoint schema version mismatch: expected={CHECKPOINT_SCHEMA}, found={version}"
        )
    columns = checkpoint.get("feature_columns")
    if not isinstance(columns, (list, tuple)) or tuple(columns) != FEATURE_COLUMNS:
        raise ValueError(
            f"Checkpoint feature columns mismatch: expected={FEATURE_COLUMNS!r}, found={columns!r}"
        )
    weights = checkpoint.get("state_dict")
    if not isinstance(weights, dict) or not weights or any(
        not isinstance(name, str) or not isinstance(tensor, Tensor)
        or tensor.device.type != "cpu" or tensor.layout != torch.strided
        or not torch.isfinite(tensor).all().item()
        for name, tensor in weights.items()
    ):
        raise ValueError("Invalid CPU tensor state dict")
    scaler = checkpoint.get("scaler")
    if not isinstance(scaler, dict) or any(
        type(scaler.get(key)) not in (float, int) or not isfinite(scaler[key]) for key in ("mean", "std")
    ) or scaler["std"] <= 0:
        raise ValueError("Invalid checkpoint speed scaler")
    train_cutoff_ts = checkpoint.get("train_cutoff_ts")
    if type(train_cutoff_ts) is not int or train_cutoff_ts < 0:
        raise ValueError("Checkpoint requires a non-negative train_cutoff_ts (Unix seconds)")
    return weights, SpeedScaler(scaler["mean"], scaler["std"]), train_cutoff_ts
