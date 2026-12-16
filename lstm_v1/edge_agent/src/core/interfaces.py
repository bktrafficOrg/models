"""Contracts consumed by the API and model workers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

from torch import Tensor

from ..domain.models import CameraPayload, NodeMetadata, ObservationRecord


@dataclass(frozen=True)
class TrafficFrame:
    bucket_time: datetime
    features: Tensor
    observed: Tensor
    valid: Tensor
    versions: tuple[int, ...]
    free_flow_speeds: Tensor


class BaseDataProvider(ABC):
    @abstractmethod
    async def load_training_checkpoint(self) -> tuple[datetime, str, str, bytes] | None:
        """Read the last local bucket and the inference checkpoint it produced."""

    @abstractmethod
    async def save_training_checkpoint(
        self, bucket: datetime, version: str, base_version: str, weights: bytes
    ) -> None:
        """Commit the inference checkpoint and local training watermark together."""

    @abstractmethod
    async def ingest(self, payload: CameraPayload) -> float | None:
        """Record the camera observation and return its normalized speed."""
        raise NotImplementedError

    @abstractmethod
    async def sync_metadata(self, nodes: list[NodeMetadata]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def aggregate_bucket(
        self, bucket_time: datetime, *, now: datetime | None = None, queue_observation: bool = False,
    ) -> list[ObservationRecord]:
        raise NotImplementedError

    @abstractmethod
    async def list_unaggregated_buckets(self, now: datetime) -> list[datetime]:
        raise NotImplementedError

    @abstractmethod
    async def pending_observations(self, limit: int) -> list[ObservationRecord]:
        raise NotImplementedError

    @abstractmethod
    async def acknowledge_observations(
        self, observations: list[ObservationRecord],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def load_frames(
        self, start: datetime, end: datetime, *, limit: int | None = None
    ) -> list[TrafficFrame]:
        raise NotImplementedError

    @abstractmethod
    async def has_submission(
        self, round_id: int, deadline_ms: int, *, server_id: str = ""
    ) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def log_training(
        self, round_id: int, deadline_ms: int, model_version: str, num_samples: int,
        train_loss: float, baseline_loss: float, accepted: bool, *, server_id: str = ""
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def clean_old_records(self, now: datetime) -> None:
        raise NotImplementedError


class BasePredictor(ABC):
    @abstractmethod
    def predict(self, features: Tensor, edge_index: Tensor) -> Tensor:
        raise NotImplementedError
