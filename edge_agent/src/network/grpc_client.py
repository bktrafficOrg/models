"""Async FL Server transport and CPU checkpoint validation."""

from hashlib import sha256
from hmac import compare_digest
from io import BytesIO
from typing import Any

import grpc
import torch
from torch import Tensor

from ..core.constants import (
    FEATURE_COLUMNS,
    MAX_GRPC_BYTES,
    SCHEMA_VERSION,
    SCHEMA_VERSION_METADATA_KEY,
)
from ..domain.models import Config, GlobalModel
from .proto import fl_service_pb2 as pb
from .proto.fl_service_pb2_grpc import FederatedServiceStub


class SchemaVersionInterceptor(grpc.aio.UnaryUnaryClientInterceptor):
    async def intercept_unary_unary(self, continuation, client_call_details, request):
        metadata = grpc.aio.Metadata(*(
            (key, value) for key, value in client_call_details.metadata or ()
            if key != SCHEMA_VERSION_METADATA_KEY
        ))
        metadata.add(SCHEMA_VERSION_METADATA_KEY, SCHEMA_VERSION)
        details = grpc.aio.ClientCallDetails(
            client_call_details.method,
            client_call_details.timeout,
            metadata,
            client_call_details.credentials,
            client_call_details.wait_for_ready,
        )
        return await continuation(details, request)


class GrpcClient:
    def __init__(self, config: Config) -> None:
        self._agent_id = config.agent_id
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

    def _create_channel(self) -> grpc.aio.Channel:
        config = self._config
        options = (
            ("grpc.max_send_message_length", MAX_GRPC_BYTES),
            ("grpc.max_receive_message_length", MAX_GRPC_BYTES),
        )
        interceptors = (SchemaVersionInterceptor(),)
        if config.grpc_tls:
            return grpc.aio.secure_channel(
                self._target, grpc.ssl_channel_credentials(),
                options=options, interceptors=interceptors,
            )
        return grpc.aio.insecure_channel(
            self._target, options=options, interceptors=interceptors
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

    async def get_round_status(self, current_model_version: str) -> pb.StatusResponse:
        return await self._stub().GetRoundStatus(
            pb.StatusRequest(agent_id=self._agent_id, current_model_version=current_model_version),
            metadata=self._metadata, timeout=self._timeout,
        )

    async def download(self, round_id: int = 0) -> GlobalModel:
        response = await self._stub().DownloadGlobalModel(
            pb.DownloadRequest(agent_id=self._agent_id, round_id=str(round_id)),
            metadata=self._metadata, timeout=self._timeout,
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
        baseline_loss: float
    ) -> pb.UploadResponse:
        return await self._stub().UploadLocalUpdate(
            pb.LocalUpdateRequest(
                agent_id=self._agent_id, round_id=str(round_id), model_weights=payload,
                num_samples=num_samples, local_loss=train_loss, baseline_loss=baseline_loss,
                update_hash=sha256(payload).hexdigest(),
            ),
            metadata=self._metadata, timeout=self._timeout,
        )


def serialize_weights(weights: dict[str, Tensor]) -> bytes:
    with BytesIO() as buffer:
        torch.save({
            "schema_version": SCHEMA_VERSION,
            "feature_columns": FEATURE_COLUMNS,
            "state_dict": weights,
        }, buffer)
        return buffer.getvalue()


def deserialize_weights(payload: bytes) -> dict[str, Tensor]:
    with BytesIO(payload) as buffer:
        checkpoint: Any = torch.load(buffer, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a checkpoint mapping with schema metadata")
    version = checkpoint.get("schema_version", "<missing>")
    if not isinstance(version, str) or version != SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema version mismatch: expected={SCHEMA_VERSION}, found={version}"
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
    return weights
