"""Settings, topology, and boundary DTOs for the Edge Agent."""

import os
import re
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from apscheduler.triggers.cron import CronTrigger
from pydantic import (
    AfterValidator,
    AliasChoices,
    AnyHttpUrl,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    PrivateAttr,
    SecretStr,
    StrictBool,
    StringConstraints,
    model_validator,
)

from ..core.constants import MAX_METADATA_SYNC_SECONDS, MAX_SPEED_RATIO, SCHEMA_VERSION

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def validate_cron(value: str) -> str:
    if not all(re.fullmatch(r"(?:\*|[0-9]+(?:-[0-9]+)?)(?:/[0-9]+)?|[a-z]+(?:-[a-z]+)?", part, re.I)
               for field in value.split() for part in field.split(",")):
        raise ValueError("local_training_cron must be a five-field crontab expression")
    CronTrigger.from_crontab(value)
    return value


LocalTrainingCron = Annotated[
    str, StringConstraints(strict=True, strip_whitespace=True, max_length=128),
    AfterValidator(validate_cron),
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TopologyNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NonBlank
    name: str = ""

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_id(cls, value: object) -> object:
        return {"id": value} if isinstance(value, str) else value


class Topology(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_records: dict[int, TopologyNode] = Field(alias="nodes")
    edge_index: tuple[list[int], list[int]]

    @cached_property
    def nodes(self) -> dict[int, str]:
        return {index: node.id for index, node in self.node_records.items()}

    @model_validator(mode="after")
    def validate_graph(self) -> "Topology":
        if not self.nodes or set(self.nodes) != set(range(len(self.nodes))):
            raise ValueError("nodes must be indexed consecutively from zero")
        if len(set(self.nodes.values())) != len(self.nodes):
            raise ValueError("node IDs must be unique")
        sources, targets = self.edge_index
        if len(sources) != len(targets) or any(
            index not in self.nodes for index in (*sources, *targets)
        ):
            raise ValueError("edge_index must contain equal-length rows of valid node indices")
        return self


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: NonBlank
    agent_api_key: SecretStr
    nestjs_base_url: AnyHttpUrl
    nestjs_auth: Literal["x-api-key", "bearer"] = "x-api-key"
    predictions_path: str = "/nodes/submissions"
    grpc_fl_server: Annotated[str, StringConstraints(strip_whitespace=True)] = ""
    _grpc_target_pinned: bool = PrivateAttr(default=False)
    grpc_tls: bool = False
    local_model_path: Path | None = None
    local_training_epochs: Annotated[int, Field(ge=0)] = 5
    local_training_cron: LocalTrainingCron = "0 3 * * *"
    local_ingest_host: NonBlank = "127.0.0.1"
    local_ingest_port: Annotated[int, Field(ge=1, le=65535)] = 8080
    db_path: Path = Path("/app/data/local_traffic_lstm_v1.db")
    timezone: str = "Asia/Ho_Chi_Minh"
    metadata_sync_seconds: PositiveInt = MAX_METADATA_SYNC_SECONDS
    training_poll_seconds: PositiveInt = 30
    topology_poll_interval_sec: PositiveInt = 300
    raw_retention_days: PositiveInt = 3
    aggregate_retention_days: PositiveInt = 14
    request_timeout_seconds: PositiveInt = 10
    http_retries: Annotated[int, Field(ge=0, le=5)] = 3
    torch_threads: PositiveInt = 1
    confidence: Annotated[float, Field(ge=0, le=1)] = 0.5
    drift_mae_kmh: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 5.0
    validation_tolerance_kmh: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.25
    drift_min_samples: Annotated[int, Field(ge=1, le=288)] = 36

    @model_validator(mode="after")
    def validate_settings(self) -> "Config":
        try:
            ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError("timezone must be a valid IANA timezone") from exc
        if not self.predictions_path.startswith("/") or self.predictions_path.startswith("//"):
            raise ValueError("predictions_path must be an absolute URL path")
        if not self.agent_api_key.get_secret_value().strip():
            raise ValueError("agent_api_key must not be empty")
        return self

    def grpc_target(self, advertised: str | None) -> str:
        if self._grpc_target_pinned:
            return self.grpc_fl_server
        return advertised or self.grpc_fl_server

    def effective_local_training_epochs(self, remote: int | None) -> int:
        if remote is None:
            return self.local_training_epochs
        return remote

    @classmethod
    def load(cls, path: Path) -> "Config":
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("settings.yaml must contain a mapping")

        raw.pop("grpc_agent_id", None)
        raw.pop("grpc_token", None)
        if "BACKEND_URL" in os.environ and "NESTJS_BASE_URL" not in os.environ:
            raw["nestjs_base_url"] = os.environ["BACKEND_URL"]
        for field in cls.model_fields:
            if field.upper() in os.environ:
                raw[field] = os.environ[field.upper()]

        required = ("agent_id", "agent_api_key", "nestjs_base_url")
        missing = [
            field.upper() for field in required
            if raw.get(field) is None or (isinstance(raw[field], str) and not raw[field].strip())
        ]
        if missing:
            raise ValueError(f"Missing required edge agent settings: {', '.join(missing)}")

        config = cls.model_validate(raw)
        config._grpc_target_pinned = bool(os.environ.get("GRPC_FL_SERVER", "").strip())
        if not config.db_path.is_absolute():
            config.db_path = path.resolve().parent.parent / config.db_path
        if config.local_model_path is not None and not config.local_model_path.is_absolute():
            config.local_model_path = path.resolve().parent.parent / config.local_model_path
        return config


class CameraPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_idx: Annotated[int, Field(ge=0, strict=True)] | None = None
    node_id: NonBlank | None = None
    timestamp: AwareDatetime
    raw_speed: Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]

    @model_validator(mode="after")
    def validate_node(self) -> "CameraPayload":
        if (self.node_idx is None) == (self.node_id is None):
            raise ValueError("provide exactly one of node_idx or node_id")
        return self


class NodeMetadata(BaseModel):
    node_id: NonBlank = Field(alias="nodeId")
    free_flow_speed: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = Field(
        alias="freeFlowSpeed"
    )
    free_flow_version: PositiveInt = Field(alias="freeFlowVersion")


class LocalTrainingSettings(BaseModel):
    enforce_min_buckets: Annotated[bool, Field(strict=True)] = Field(
        default=True, alias="enforceMinBuckets"
    )
    min_training_buckets: Annotated[int, Field(ge=1, le=10000, strict=True)] = Field(
        default=240, alias="minTrainingBuckets"
    )


class PendingCommand(BaseModel):
    command_id: NonBlank = Field(alias="commandId")
    command: str
    expires_at: AwareDatetime = Field(alias="expiresAt")


class PulledMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    fl_mode: Literal["PUBLIC", "PRIVATE"] = Field(default="PUBLIC", alias="flMode")
    share_node_data: StrictBool | None = Field(default=None, alias="shareNodeData")
    local_training_epochs: Annotated[int, Field(gt=0, strict=True)] | None = Field(
        default=None, alias="localTrainingEpochs"
    )
    local_training_cron: LocalTrainingCron | None = Field(default=None, alias="localTrainingCron")
    auto_local_train_enabled: bool = Field(default=True, alias="autoLocalTrainEnabled")
    local_training: LocalTrainingSettings | None = Field(default=None, alias="localTraining")
    pending_commands: list[PendingCommand] = Field(default_factory=list, alias="pendingCommands")
    nodes: list[NodeMetadata]


class PulledNode(TopologyNode):
    coordinates: list[tuple[float, float]]
    free_flow_speed: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = Field(
        alias="freeFlowSpeed"
    )
    free_flow_version: PositiveInt = Field(alias="freeFlowVersion")


class FlServerEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: NonBlank
    name: str
    grpc_addr: NonBlank


class PulledTopology(Topology):
    model_config = ConfigDict(extra="ignore")

    node_records: dict[int, PulledNode] = Field(alias="nodes")
    agent_id: NonBlank = Field(alias="agentId")
    schema_version: str = Field(alias="schemaVersion")
    model_id: Literal["lstm-v1"] = Field(alias="modelId")
    # Accept older topology payloads and caches without using their coordinator address.
    fl_server_addr: NonBlank | None = Field(
        default=None,
        validation_alias=AliasChoices("flServerAddr", "grpcFlServer"),
        serialization_alias="flServerAddr",
    )
    fl_mode: Literal["PUBLIC", "PRIVATE"] = Field(alias="flMode")
    share_node_data: StrictBool | None = Field(default=None, alias="shareNodeData")
    fl_servers: list[FlServerEndpoint] | None = None
    local_training_epochs: Annotated[int, Field(gt=0, strict=True)] | None = Field(
        default=None, alias="localTrainingEpochs"
    )
    local_training_cron: LocalTrainingCron | None = Field(default=None, alias="localTrainingCron")
    auto_local_train_enabled: bool = Field(default=True, alias="autoLocalTrainEnabled")

    local_training: LocalTrainingSettings = Field(default_factory=LocalTrainingSettings, alias="localTraining")

    @model_validator(mode="after")
    def validate_schema(self) -> "PulledTopology":
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Topology schema version mismatch: expected={SCHEMA_VERSION}, found={self.schema_version}"
            )
        if len(self.nodes) != 1:
            raise ValueError("The LSTM V1 agent requires exactly one node")
        return self

    def metadata(self) -> list[NodeMetadata]:
        return [
            NodeMetadata(
                nodeId=node.id, freeFlowSpeed=node.free_flow_speed,
                freeFlowVersion=node.free_flow_version,
            )
            for node in self.node_records.values()
        ]


class TopologyCache(BaseModel):
    backend_url: str
    etag: str | None
    topology: PulledTopology


class GlobalModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    weights: Annotated[bytes, Field(min_length=1, repr=False)]
    model_version: NonBlank
    proximal_mu: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    learning_rate: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    local_epochs: PositiveInt
    batch_size: PositiveInt


class ObservationRecord(BaseModel):
    node_id: NonBlank = Field(alias="nodeId")
    observed_speed: Annotated[float, Field(ge=0, allow_inf_nan=False)] = Field(alias="observedSpeed")
    bucket_start: AwareDatetime = Field(alias="bucketStart")
    valid_until: AwareDatetime = Field(alias="validUntil")


class PredictionRecord(BaseModel):
    node_id: NonBlank = Field(alias="nodeId")
    speed_ratio: Annotated[float, Field(ge=0, le=MAX_SPEED_RATIO)] = Field(alias="speedRatio")
    speed_kmh: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = Field(default=None, alias="speedKmh")
    confidence: Annotated[float, Field(ge=0, le=1)]
    timestamp: AwareDatetime
    generated_at: AwareDatetime = Field(alias="generatedAt")
    model_version: NonBlank = Field(alias="modelVersion")
    model_id: Literal["lstm-v1"] | None = Field(default=None, alias="modelId")
    origin_at: AwareDatetime | None = Field(default=None, alias="originAt")
    free_flow_version: PositiveInt = Field(alias="freeFlowVersion")
