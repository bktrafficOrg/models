"""Train on local observations and participate in federated rounds."""

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from math import isfinite
from threading import Event
from uuid import uuid4

import grpc
import httpx
import torch
from torch import Tensor

from ..core.constants import MAX_SPEED_RATIO
from ..core.model_profiles import ModelProfile, V1
from ..core.interfaces import BaseDataProvider
from ..core.runtime_state import RuntimeState, run_cpu
from ..domain.models import Config, GlobalModel, LocalTrainingSettings, Topology, utc_now
from ..models.architecture import ResidualTrafficLSTM, TrafficPredictor
from ..models.fedprox_loss import FedProxLoss, MaskedHuberLoss, persistence_loss
from ..network.grpc_client import GrpcClient, deserialize_weights, serialize_weights
from ..network.http_client import HttpClient
from ..network.proto.fl_service_pb2 import StatusResponse
from ..providers.preprocessor import TrainingWindows, floor_bucket, training_windows

_LOGGER = logging.getLogger(__name__)
_GLOBAL_VERSION = re.compile(r"fl-r([0-9]+)")


@dataclass(frozen=True)
class Evaluation:
    train_loss: float
    baseline_loss: float
    mae: float
    rmse: float


def _deadline(status: StatusResponse) -> int:
    return status.deadline_unix_ms or status.deadline_unix * 1_000


def _expired(deadline_ms: int) -> bool:
    return bool(deadline_ms and utc_now().timestamp() * 1_000 >= deadline_ms)


def _newer_global_version(candidate: str, base: str) -> bool:
    current = _GLOBAL_VERSION.fullmatch(candidate)
    previous = _GLOBAL_VERSION.fullmatch(base)
    return current is not None and (previous is None or int(current[1]) > int(previous[1]))


def _checkpoint(model: GlobalModel, profile: ModelProfile = V1) -> TrafficPredictor:
    return ResidualTrafficLSTM.from_weights(
        deserialize_weights(model.weights, profile.checkpoint_schema)
    ).eval()


def _validation_mae(model: TrafficPredictor | None, windows: TrainingWindows,
                    edge_index: Tensor) -> float:
    with torch.inference_mode():
        ratios = (windows.inputs[..., -1, 0].unsqueeze(-1) if model is None
                  else model(windows.inputs, edge_index))
        errors = (ratios.clamp(0, MAX_SPEED_RATIO) - windows.targets).abs()
        return (errors * windows.free_flow_speeds[None, :, None]).masked_select(
            windows.observed
        ).mean().item()


def _train(
    checkpoint: GlobalModel, windows: TrainingWindows, edge_index: Tensor,
    deadline_ms: int, cancelled: Event, *, speed_errors: bool = False, profile: ModelProfile = V1
) -> tuple[TrafficPredictor, bytes, Evaluation] | None:
    model = _checkpoint(checkpoint, profile).train()
    global_parameters = {name: weight.detach().clone() for name, weight in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=checkpoint.learning_rate)
    objective = FedProxLoss(checkpoint.proximal_mu)
    for _ in range(checkpoint.local_epochs):
        for indices in torch.randperm(windows.num_samples).split(checkpoint.batch_size):
            if cancelled.is_set() or _expired(deadline_ms):
                return None
            inputs, targets, observed = (
                windows.inputs[indices], windows.targets[indices], windows.observed[indices]
            )
            optimizer.zero_grad()
            loss = objective(model(inputs, edge_index), targets, observed, model, global_parameters)
            if not torch.isfinite(loss).item():
                raise ValueError("Training produced a non-finite loss")
            loss.backward()
            optimizer.step()

    model.eval()
    model_error = baseline_error = absolute_error = squared_error = 0.0
    observation_count = 0
    huber = MaskedHuberLoss()
    with torch.inference_mode():
        for start in range(0, windows.num_samples, checkpoint.batch_size):
            if cancelled.is_set() or _expired(deadline_ms):
                return None
            stop = start + checkpoint.batch_size
            inputs = windows.inputs[start:stop]
            targets = windows.targets[start:stop]
            observed = windows.observed[start:stop]
            count = int(observed.sum().item())
            predicted = model(inputs, edge_index)
            model_error += count * huber(predicted, targets, observed).item()
            errors = predicted - targets
            if speed_errors:
                errors = errors * windows.free_flow_speeds[None, :, None]
            errors = errors.masked_select(observed)
            absolute_error += errors.abs().sum().item()
            squared_error += errors.square().sum().item()
            baseline_error += count * persistence_loss(inputs, targets, observed).item()
            observation_count += count

    train_loss = model_error / observation_count
    baseline_loss = baseline_error / observation_count
    mae = absolute_error / observation_count
    rmse = (squared_error / observation_count) ** 0.5
    if not all(map(isfinite, (train_loss, baseline_loss, mae, rmse))):
        raise ValueError("Local evaluation produced a non-finite metric")
    return model, serialize_weights(model.state_dict(), profile.checkpoint_schema), Evaluation(train_loss, baseline_loss, mae, rmse)


class TrainingJob:
    def __init__(
        self, provider: BaseDataProvider, state: RuntimeState,
        topology: Topology, grpc_client: GrpcClient, config: Config, *, http: HttpClient,
        profile: ModelProfile = V1
    ) -> None:
        self._provider = provider
        self._profile = profile
        self._state = state
        self._edge_index = torch.tensor(topology.edge_index, dtype=torch.long)
        self._grpc = grpc_client
        self._http = http
        self._retention = timedelta(days=config.aggregate_retention_days)
        self._local_epochs = config.local_training_epochs
        self._local_settings = LocalTrainingSettings()
        self._local_training_lock = asyncio.Lock()
        self._local_model_path = config.local_model_path
        self._last_local_bucket = None
        self._standby_notice: str | None = None
        self._global_sync_invalidated = False

    @property
    def local_training_in_progress(self) -> bool:
        return self._local_training_lock.locked() or self._state.model_lock.locked()

    def set_topology(self, topology: Topology) -> None:
        self._edge_index = torch.tensor(topology.edge_index, dtype=torch.long)

    def set_local_training_epochs(self, epochs: int) -> None:
        self._local_epochs = epochs

    def set_local_training_settings(self, settings: LocalTrainingSettings) -> None:
        self._local_settings = settings

    def invalidate_global_sync(self) -> None:
        """Refresh from the next primary without losing the current model's lineage."""
        self._global_sync_invalidated = True

    def _standby(self, notice: str) -> None:
        if notice != self._standby_notice:
            _LOGGER.info("%s", notice)
            self._standby_notice = notice

    async def load_local_checkpoint(self) -> None:
        saved = await self._provider.load_training_checkpoint()
        if saved is not None:
            bucket, version, base_version, weights = saved
            self._last_local_bucket = bucket
        elif self._local_model_path is not None:
            weights = await run_cpu(self._local_model_path.read_bytes)
            version, base_version = "local-checkpoint", ""
        else:
            return
        self._state.model = await run_cpu(
            lambda: ResidualTrafficLSTM.from_weights(
                deserialize_weights(weights, self._profile.checkpoint_schema)
            ).eval()
        )
        self._state.model_version = version
        self._state.global_model_version = base_version

    def _base_model_version(self) -> str:
        return self._state.global_model_version or self._state.model_version or "scratch"

    async def _report_local(self, report: dict[str, object]) -> None:
        report["trainedAt"] = utc_now().isoformat(timespec="milliseconds").replace("+00:00", "Z")
        try:
            await self._http.report_local_training_metrics(report)
            _LOGGER.info("Reported local training metrics (status=%s)", report["status"])
        except httpx.HTTPError as exc:
            _LOGGER.warning("Could not report local training metrics: %s", exc)

    async def _run_local(self) -> None:
        if self._local_training_lock.locked():
            _LOGGER.info("Scheduled local training skipped: a run is already in progress")
            return
        await self.run_local_training()

    async def run_local_training(
        self, *, ignore_checkpoint: bool = False, manual_trigger: bool = False,
        bypass_min_buckets: bool = False, drift: bool = False,
    ) -> bool:
        async with self._local_training_lock:
            return await self._train_local(ignore_checkpoint, manual_trigger, bypass_min_buckets, drift)

    async def _train_local(
        self, ignore_checkpoint: bool, manual_trigger: bool, bypass_min_buckets: bool, drift: bool,
    ) -> bool:
        epochs = self._local_epochs
        if not epochs:
            _LOGGER.info("Local training skipped: epochs is 0")
            return False
        _LOGGER.info("Local training started (epochs=%d)", epochs)

        now = utc_now()
        edge_index = self._edge_index
        settings = self._local_settings
        checkpoint = self._last_local_bucket
        start, end = now - self._retention, now
        if ignore_checkpoint:
            start = datetime.min.replace(tzinfo=now.tzinfo)
            if not self._profile.single_node:
                end = datetime.max.replace(tzinfo=now.tzinfo)
        elif manual_trigger and checkpoint is not None:
            start = max(start, checkpoint + self._profile.bucket)
        frames = await self._provider.load_frames(start, end)
        new_buckets = {
            frame.bucket_time for frame in frames
            if (ignore_checkpoint or checkpoint is None or frame.bucket_time > checkpoint)
            and frame.observed.any().item()
        }
        windows = None
        bypass_minimum = bypass_min_buckets or (manual_trigger and ignore_checkpoint)
        enforce_minimum = settings.enforce_min_buckets and not bypass_minimum
        validation = None
        if drift:
            split = int(len(frames) * 0.8)
            windows, validation = await run_cpu(lambda: (
                training_windows(frames[:split], self._profile),
                training_windows(frames[split:], self._profile),
            ))
            if windows is None or validation is None or validation.num_samples < 12:
                return False
        elif new_buckets and (not enforce_minimum or len(new_buckets) >= settings.min_training_buckets):
            windows = await run_cpu(lambda: training_windows(frames, self._profile))
        if windows is None:
            _LOGGER.info(
                "Local training skipped: %d new buckets (minimum %d, enforced=%s) or no valid windows",
                len(new_buckets), settings.min_training_buckets, enforce_minimum,
            )
            await self._report_local({
                "status": "skipped",
                "epochs": 0,
                "samplesCount": 0,
                "baseModelVersion": self._base_model_version(),
            })
            return False

        def train_local():
            current = self._state.model
            model = current if isinstance(current, ResidualTrafficLSTM) else ResidualTrafficLSTM()
            checkpoint = GlobalModel(
                weights=serialize_weights(model.state_dict(), self._profile.checkpoint_schema), model_version="local", proximal_mu=0.0,
                learning_rate=0.001, local_epochs=epochs, batch_size=16,
            )
            return _train(checkpoint, windows, edge_index, 0, cancelled,
                          speed_errors=True, profile=self._profile)

        cancelled = Event()
        async with self._state.model_lock:
            base_version = self._base_model_version()
            result = await run_cpu(train_local, on_cancel=cancelled.set)
            if result is None or edge_index is not self._edge_index:
                return False
            model, weights, evaluation = result
            if validation is not None:
                candidate_mae, current_mae, baseline_mae = await run_cpu(lambda: (
                    _validation_mae(model, validation, edge_index),
                    _validation_mae(self._state.model, validation, edge_index),
                    _validation_mae(None, validation, edge_index),
                ))
                if not candidate_mae < min(current_mae, baseline_mae) or edge_index is not self._edge_index:
                    _LOGGER.info("Drift retraining rejected by temporal validation")
                    return False
            version = f"local-{uuid4().hex}" if self._profile.single_node else "local"
            # An open bucket can be used for a manual retrain, but still has to be finalized.
            bucket = max(
                (bucket for bucket in new_buckets if bucket <= now),
                default=floor_bucket(now, self._profile.bucket),
            )
            if checkpoint is not None:
                bucket = max(bucket, checkpoint)
            await self._provider.save_training_checkpoint(
                bucket, version, self._state.global_model_version, weights
            )
            self._state.model = model
            self._state.model_version = version
            self._last_local_bucket = bucket

        _LOGGER.info(
            "Local training completed (loss=%.4f, baseline=%.4f)",
            evaluation.train_loss, evaluation.baseline_loss,
        )
        await self._report_local({
            "status": "completed",
            "epochs": epochs,
            "trainLoss": evaluation.train_loss,
            "mae": evaluation.mae,
            "rmse": evaluation.rmse,
            "samplesCount": windows.buckets_count,
            "baseModelVersion": base_version,
        })
        return True

    async def run_once(self) -> None:
        if self._state.fl_mode == "PRIVATE":
            self._standby("Running in PRIVATE mode — skipping FL server sync")
            return
        if self._state.fl_mode != "PUBLIC":
            return
        try:
            await self.run_federated()
        except grpc.RpcError as exc:
            reason = " ".join((exc.details() or exc.code().name).split())
            self._standby(f"FL standby: {reason}")
        else:
            self._standby_notice = None

    def _can_install_global(self, version: str) -> bool:
        base = self._state.global_model_version
        if self._state.model_version == "local" or self._state.model_version.startswith("local-"):
            return _newer_global_version(version, base)
        return self._global_sync_invalidated or version != base or self._state.model is None

    async def run_federated(self, *, server_id: str = "", publish_model: bool = True) -> bool:
        """Return whether this poll completed a federated training pass."""
        if self._state.fl_mode != "PUBLIC":
            return False
        version = (
            self._state.global_model_version
            if publish_model and not self._global_sync_invalidated else ""
        )
        status = await self._grpc.get_round_status(version)
        if self._state.fl_mode != "PUBLIC":
            return False
        if not status.training_active:
            if publish_model and status.state == "IDLE" and self._can_install_global(
                status.target_model_version
            ):
                await self._install(await self._grpc.download())
            return False

        round_id = int(status.round_id)
        deadline_ms = _deadline(status)
        if _expired(deadline_ms) or await self._provider.has_submission(
            round_id, deadline_ms, server_id=server_id
        ):
            return False
        now = utc_now()
        frames = await self._provider.load_frames(now - self._retention, now)
        windows = await run_cpu(lambda: training_windows(frames, self._profile))
        if self._state.fl_mode != "PUBLIC":
            return False
        if windows is None:
            if publish_model and self._state.model is None:
                await self._install(await self._grpc.download(round_id))
            return False

        checkpoint = await self._grpc.download(round_id)
        if self._state.fl_mode != "PUBLIC":
            return False
        keep_local_prediction = publish_model and (
            self._state.model_version == "local" or self._state.model_version.startswith("local-")
        )
        if keep_local_prediction:
            await self._install(checkpoint)
        cancelled = Event()
        async with self._state.model_lock:
            trained = await run_cpu(
                lambda: _train(checkpoint, windows, self._edge_index, deadline_ms, cancelled, profile=self._profile),
                on_cancel=cancelled.set,
            )
            if trained is None or self._state.fl_mode != "PUBLIC":
                return False
            model, payload, evaluation = trained
            trained_at = utc_now()
            version = (f"{status.target_model_version}-local-{uuid4().hex}"
                       if self._profile.single_node else f"{status.target_model_version}-local")
            if publish_model and not keep_local_prediction and not self._state.model_version.startswith("local"):
                self._state.model = model
                self._state.model_version = version
                self._state.global_model_version = checkpoint.model_version
                self._global_sync_invalidated = False

        if self._state.fl_mode != "PUBLIC":
            return True
        latest = await self._grpc.get_round_status(checkpoint.model_version)
        if self._state.fl_mode != "PUBLIC":
            return True
        if not latest.training_active or latest.round_id != status.round_id or _deadline(latest) != deadline_ms:
            return True
        response = await self._grpc.upload(
            round_id, payload, windows.num_samples, evaluation.train_loss, evaluation.baseline_loss
        )
        await self._provider.log_training(
            round_id, deadline_ms, version, windows.num_samples,
            evaluation.train_loss, evaluation.baseline_loss, response.accepted,
            server_id=server_id,
        )
        if self._state.fl_mode == "PUBLIC":
            try:
                await self._http.report_training_metrics({
                    "roundId": round_id,
                    "schemaVersion": self._profile.checkpoint_schema,
                    "timestamp": trained_at.isoformat().replace("+00:00", "Z"),
                    "trainLoss": evaluation.train_loss,
                    "baselineLoss": evaluation.baseline_loss,
                    "mae": evaluation.mae,
                    "rmse": evaluation.rmse,
                })
            except httpx.HTTPError as exc:
                _LOGGER.warning("Could not report training metrics for round %d: %s", round_id, exc)
        await self._provider.clean_old_records(utc_now())
        _LOGGER.info("Round %d upload accepted=%s (%s)", round_id, response.accepted, response.message)
        return True

    async def _install(self, checkpoint: GlobalModel) -> None:
        async with self._state.model_lock:
            if not self._can_install_global(checkpoint.model_version):
                return
            model = await run_cpu(lambda: _checkpoint(checkpoint, self._profile))
            if self._state.fl_mode != "PUBLIC":
                return
            inference_version = checkpoint.model_version
            if self._profile.single_node:
                inference_version += f"-{sha256(checkpoint.weights).hexdigest()[:12]}"
            if self._last_local_bucket is not None:
                await self._provider.save_training_checkpoint(
                    self._last_local_bucket, inference_version,
                    checkpoint.model_version, checkpoint.weights,
                )
            self._state.model = model
            self._state.model_version = inference_version
            self._state.global_model_version = checkpoint.model_version
            self._global_sync_invalidated = False
