"""Persistent version registry for the server's global model checkpoints."""

import io
import json
import threading
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict, cast

import torch
from torch import Tensor, nn

from ..core.constants import FEATURE_COLUMNS, SCHEMA_VERSION
from ..core.exceptions import InvalidWeightsError, ModelRegistryError, RoundClosedError
from ..domain.models import RoundMetrics
from ..models import LightweightTrafficLSTM
from .atomic_file import atomic_write

_DEFAULT_CHECKPOINTS_DIR = Path(__file__).resolve().parents[2] / "checkpoints"


class _RegistryMetadata(TypedDict):
    current_round: int
    model_version: str
    updated_at: str
    history_metrics: list[dict[str, object]]


def _state_dict(value: object) -> dict[str, Tensor]:
    if not isinstance(value, dict) or not value or any(
        not isinstance(name, str) or not isinstance(tensor, Tensor)
        for name, tensor in value.items()
    ):
        raise InvalidWeightsError("Expected a non-empty state_dict mapping names to tensors")
    return cast(dict[str, Tensor], value)


def _serialize_weights(weights: dict[str, Tensor]) -> bytes:
    with io.BytesIO() as buffer:
        torch.save({
            "schema_version": SCHEMA_VERSION,
            "feature_columns": FEATURE_COLUMNS,
            "state_dict": weights,
        }, buffer)
        return buffer.getvalue()


class ModelRegistry:
    """Manage checkpoints shared by threads within one server process."""

    _lock = threading.RLock()

    def __init__(
        self,
        checkpoints_dir: str | Path = _DEFAULT_CHECKPOINTS_DIR,
        *,
        model_factory: Callable[[], nn.Module] = LightweightTrafficLSTM,
        initial_weights_path: str | Path | None = None,
    ) -> None:
        self._checkpoints_dir = Path(checkpoints_dir).resolve()
        self._history_dir = self._checkpoints_dir / "history"
        self._latest_path = self._checkpoints_dir / "global_latest.pt"
        self._registry_path = self._checkpoints_dir / "registry.json"
        self._model_factory = model_factory
        self._initial_weights_path = Path(initial_weights_path) if initial_weights_path is not None else None

    @property
    def checkpoints_dir(self) -> Path:
        return self._checkpoints_dir

    def initialize_if_empty(self) -> None:
        """Create Round 0 without a registry, or restore the latest file from the committed snapshot."""
        with self._lock:
            try:
                if self._registry_path.exists():
                    metadata = self._read_registry()
                    snapshot_path = self._snapshot_path(metadata["current_round"])
                    snapshot = snapshot_path.read_bytes()
                    self._validate_model_schema(snapshot, snapshot_path)
                    if not self._latest_path.exists() or self._latest_path.read_bytes() != snapshot:
                        atomic_write(self._latest_path, snapshot)
                    return

                if self._latest_path.exists():
                    self.deserialize_weights(self._latest_path.read_bytes())
                if self._initial_weights_path is None:
                    weights = _state_dict(self._model_factory().cpu().state_dict())
                    initial_checkpoint = _serialize_weights(weights)
                else:
                    initial_checkpoint = self._initial_weights_path.read_bytes()
                    self._validate_model_schema(initial_checkpoint, self._initial_weights_path)

                self._history_dir.mkdir(parents=True, exist_ok=True)
                self._publish(initial_checkpoint, 0, [])
            except (OSError, RuntimeError, InvalidWeightsError) as exc:
                raise ModelRegistryError(
                    f"Could not initialize checkpoints in {self._checkpoints_dir}: {exc}"
                ) from exc

    def _validate_model_schema(self, payload: bytes, path: Path) -> None:
        weights = self.deserialize_weights(payload)
        expected = self._model_factory().state_dict()
        if weights.keys() != expected.keys() or any(
            weights[name].shape != tensor.shape or weights[name].dtype != tensor.dtype
            for name, tensor in expected.items()
        ):
            raise InvalidWeightsError(f"Checkpoint {path} has an incompatible model schema")

    def get_latest_weights_bytes(self) -> tuple[int, str, bytes]:
        """Return metadata and CPU weights from the same committed version."""
        round_id, version, weights, _ = self.get_latest_checkpoint()
        return round_id, version, weights

    def get_latest_checkpoint(self) -> tuple[int, str, bytes, int]:
        """Return the round, version, CPU weights, and Unix creation time."""
        with self._lock:
            metadata = self._read_registry()
            round_id = metadata["current_round"]
            snapshot = self._snapshot_path(round_id)
            try:
                weights = self.deserialize_weights(snapshot.read_bytes())
                created_at = int(datetime.fromisoformat(metadata["updated_at"]).timestamp())
                return round_id, metadata["model_version"], _serialize_weights(weights), created_at
            except (OSError, InvalidWeightsError, RuntimeError, ValueError, OverflowError) as exc:
                raise ModelRegistryError(f"Could not read checkpoint {snapshot}: {exc}") from exc

    @staticmethod
    def deserialize_weights(weights_bytes: bytes) -> dict[str, Tensor]:
        """Read a serialized tensor state dict using PyTorch's restricted loader."""
        if not isinstance(weights_bytes, bytes) or not weights_bytes:
            raise InvalidWeightsError("Checkpoint payload must contain bytes")
        with io.BytesIO(weights_bytes) as buffer:
            try:
                value = torch.load(buffer, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise InvalidWeightsError("Could not decode checkpoint weights") from exc

        if not isinstance(value, dict):
            raise InvalidWeightsError("Expected a checkpoint mapping with schema metadata")
        version = value.get("schema_version", "<missing>")
        if not isinstance(version, str) or version != SCHEMA_VERSION:
            raise InvalidWeightsError(
                f"Checkpoint schema version mismatch: expected={SCHEMA_VERSION}, found={version}"
            )
        columns = value.get("feature_columns")
        if not isinstance(columns, (list, tuple)) or tuple(columns) != FEATURE_COLUMNS:
            raise InvalidWeightsError(
                f"Checkpoint feature columns mismatch: expected={FEATURE_COLUMNS!r}, found={columns!r}"
            )
        weights = _state_dict(value.get("state_dict"))
        if any(tensor.device.type != "cpu" for tensor in weights.values()):
            raise InvalidWeightsError("Checkpoint contains tensors without CPU storage")
        return weights

    def commit_new_global_model(
        self,
        new_state_dict: dict[str, Tensor],
        round_id: int,
        metrics: RoundMetrics,
    ) -> str:
        """Commit a newer round and append its metrics to the registry."""
        if type(round_id) is not int or round_id < 1:
            raise ValueError("round_id must be a positive integer")

        with self._lock:
            metadata = self._read_registry()
            if round_id <= metadata["current_round"]:
                raise RoundClosedError(f"Round {round_id} is already committed or superseded")

            weights = _state_dict(new_state_dict)
            try:
                cpu_weights = {
                    name: tensor.detach().to(device="cpu", copy=True)
                    for name, tensor in weights.items()
                }
                payload = _serialize_weights(cpu_weights)
            except (OSError, RuntimeError, TypeError) as exc:
                raise InvalidWeightsError("Could not serialize global model weights") from exc

            return self._publish(payload, round_id, [*metadata["history_metrics"], asdict(metrics)])

    def _snapshot_path(self, round_id: int) -> Path:
        return self._history_dir / f"global_r{round_id:04d}.pt"

    def _read_registry(self) -> _RegistryMetadata:
        try:
            with self._registry_path.open(encoding="utf-8") as stream:
                data = json.load(stream)
        except FileNotFoundError as exc:
            raise ModelRegistryError(
                "Model registry is missing. Call initialize_if_empty()"
            ) from exc
        except (OSError, ValueError) as exc:
            raise ModelRegistryError(f"Could not read registry {self._registry_path}") from exc

        if isinstance(data, dict):
            round_id = data.get("current_round")
            updated_at = data.get("updated_at")
            metrics = data.get("history_metrics")
            if (
                type(round_id) is int
                and round_id >= 0
                and data.get("model_version") == f"fl-r{round_id:04d}"
                and isinstance(updated_at, str)
                and isinstance(metrics, list)
                and all(isinstance(item, dict) for item in metrics)
            ):
                return cast(_RegistryMetadata, data)
        raise ModelRegistryError(f"Invalid registry metadata in {self._registry_path}")

    def _publish(self, weights: bytes, round_id: int, metrics: list[dict[str, object]]) -> str:
        version = f"fl-r{round_id:04d}"
        metadata: _RegistryMetadata = {
            "current_round": round_id,
            "model_version": version,
            "updated_at": datetime.now(UTC).isoformat(),
            "history_metrics": metrics,
        }
        registry_bytes = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode("utf-8")

        # Replace the registry last so readers can find the committed snapshot
        # even if the process stops after replacing global_latest.pt.
        replaced: list[tuple[Path, bytes | None]] = []
        try:
            for path in (self._snapshot_path(round_id), self._latest_path):
                try:
                    old_contents = path.read_bytes()
                except FileNotFoundError:
                    old_contents = None
                atomic_write(path, weights)
                replaced.append((path, old_contents))
            atomic_write(self._registry_path, registry_bytes)
        except OSError as exc:
            try:
                for path, contents in reversed(replaced):
                    if contents is None:
                        path.unlink(missing_ok=True)
                    else:
                        atomic_write(path, contents)
            except OSError as rollback_exc:
                raise ModelRegistryError(
                    f"Commit for round {round_id} failed and checkpoint rollback failed"
                ) from rollback_exc
            raise ModelRegistryError(f"Could not commit checkpoint for round {round_id}") from exc
        return version
