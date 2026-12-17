"""Train on local observations and participate in federated rounds."""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from math import isfinite
from threading import Event
from typing import TypedDict
from uuid import uuid4

import grpc
import httpx
import torch
from torch import Tensor

from ..core.constants import BUCKET_MS, VALIDATION_HORIZONS
from ..core.model_profiles import ModelProfile, V1
from ..core.interfaces import BaseDataProvider, TrafficFrame
from ..core.runtime_state import RuntimeState, run_cpu
from ..domain.models import Config, GlobalModel, LocalTrainingSettings, Topology, utc_now
from ..models.architecture import ResidualTrafficLSTM
from ..models.fedprox_loss import FedProxLoss, MaskedHuberLoss
from ..network.grpc_client import GrpcClient, deserialize_weights, serialize_weights
from ..network.http_client import HttpClient
from ..network.proto.fl_service_pb2 import StatusResponse
from ..providers.preprocessor import SpeedScaler, TrainingWindows, temporal_split, training_windows

_LOGGER = logging.getLogger(__name__)
_NO_LOCAL_TRAIN = datetime(1970, 1, 1, tzinfo=timezone.utc)
_HOLDOUT_BUCKETS = 24


@dataclass(frozen=True)
class Evaluation:
    train_loss: float
    baseline_loss: float
    val_loss: float
    mae: float
    rmse: float


@dataclass(frozen=True)
class _RoundHoldout:
    round_id: str
    deadline_ms: int
    validation_end_ms: int
    train_cutoff_ts: int
    base_weights: bytes
    windows: TrainingWindows


class _CandidateScores(TypedDict):
    val_loss: float
    current_loss: float
    persistence_loss: float
    observed_count: int


def _deadline(status: StatusResponse) -> int:
    return status.deadline_unix_ms or status.deadline_unix * 1_000


def _expired(deadline_ms: int) -> bool:
    return bool(deadline_ms and utc_now().timestamp() * 1_000 >= deadline_ms)


def _checkpoint(payload: bytes) -> ResidualTrafficLSTM:
    weights, scaler, cutoff = deserialize_weights(payload)
    model = ResidualTrafficLSTM.from_weights(weights)
    model.scaler = scaler
    model.train_cutoff_ts = cutoff
    return model.eval()


@torch.inference_mode()
def _evaluate(model: ResidualTrafficLSTM | None, windows: TrainingWindows) -> Tensor:
    if model is None:
        return windows.inputs[..., -1, 0].unsqueeze(-1).expand_as(windows.targets)
    return model.predict_kmh(windows.inputs)


@torch.inference_mode()
def _evaluate_aggregate(payload: bytes, holdout: _RoundHoldout) -> _CandidateScores:
    candidate = _checkpoint(payload)
    current = _checkpoint(holdout.base_weights)
    if candidate.scaler != current.scaler:
        raise ValueError("Candidate scaler does not match the round base")
    if candidate.train_cutoff_ts != holdout.train_cutoff_ts:
        raise ValueError("Candidate training cutoff does not match the round")
    validation = holdout.windows
    scaler = current.scaler
    targets = scaler.scale(validation.targets)
    huber = MaskedHuberLoss()
    scores = [
        huber(scaler.scale(_evaluate(model, validation)), targets, validation.observed).item()
        for model in (candidate, current, None)
    ]
    if not all(map(isfinite, scores)):
        raise ValueError("Candidate evaluation produced a non-finite loss")
    val_loss, current_loss, persistence_loss = scores
    return {
        "val_loss": val_loss,
        "current_loss": current_loss,
        "persistence_loss": persistence_loss,
        "observed_count": int(validation.observed.sum().item()),
    }


def _passes_gate(
    candidate: ResidualTrafficLSTM, current: ResidualTrafficLSTM | None,
    validation: TrainingWindows, tolerance: float, source: str,
) -> bool:
    errors = []
    for model in (candidate, current, None):
        absolute = (_evaluate(model, validation) - validation.targets).abs()
        errors.append([
            absolute[..., index][validation.observed[..., index]].mean().item()
            for index in range(V1.output_steps)
        ])
    candidate_mae, current_mae, persistence_mae = errors
    accepted = all(
        isfinite(candidate_error)
        and candidate_error <= current_error + tolerance
        and candidate_error <= persistence_error
        for candidate_error, current_error, persistence_error
        in zip(candidate_mae, current_mae, persistence_mae)
    )
    detailed_mae = [
        {minutes: values[minutes // V1.minutes - 1] for minutes in VALIDATION_HORIZONS}
        for values in errors
    ]
    _LOGGER.info(
        "%s validation MAE (km/h) candidate=%s current=%s persistence=%s accepted=%s",
        source, *detailed_mae, accepted,
    )
    return accepted


def _train(
    checkpoint: GlobalModel, windows: TrainingWindows, validation: TrainingWindows,
    deadline_ms: int, cancelled: Event, train_cutoff_ts: int,
) -> tuple[ResidualTrafficLSTM, bytes, Evaluation] | None:
    model = _checkpoint(checkpoint.weights).train()
    if train_cutoff_ts < model.train_cutoff_ts:
        raise ValueError("Training cutoff precedes the base checkpoint's cutoff")
    model.train_cutoff_ts = train_cutoff_ts
    scaler = model.scaler
    global_parameters = {name: weight.detach().clone() for name, weight in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=checkpoint.learning_rate)
    objective = FedProxLoss(checkpoint.proximal_mu)
    inputs, targets = scaler.scale(windows.inputs), scaler.scale(windows.targets)
    for _ in range(checkpoint.local_epochs):
        for indices in torch.randperm(windows.num_samples).split(checkpoint.batch_size):
            if cancelled.is_set() or _expired(deadline_ms):
                return None
            optimizer.zero_grad()
            loss = objective(model(inputs[indices]), targets[indices], windows.observed[indices],
                             model, global_parameters)
            if not torch.isfinite(loss).item():
                raise ValueError("Training produced a non-finite loss")
            loss.backward()
            optimizer.step()

    if cancelled.is_set() or _expired(deadline_ms):
        return None
    model.eval()
    huber = MaskedHuberLoss()
    prediction = _evaluate(model, validation)
    baseline = _evaluate(None, validation)
    normalized_targets = scaler.scale(validation.targets)
    loss = huber(scaler.scale(prediction), normalized_targets, validation.observed).item()
    baseline_loss = huber(scaler.scale(baseline), normalized_targets, validation.observed).item()
    errors = (prediction - validation.targets).masked_select(validation.observed)
    with torch.inference_mode():
        train_loss = huber(model(inputs), targets, windows.observed).item()
    metrics = Evaluation(train_loss, baseline_loss, loss, errors.abs().mean().item(),
                         errors.square().mean().sqrt().item())
    if not all(map(isfinite, (metrics.train_loss, metrics.baseline_loss, metrics.val_loss, metrics.mae, metrics.rmse))):
        raise ValueError("Validation produced a non-finite metric")
    return model, serialize_weights(model.state_dict(), scaler, train_cutoff_ts=train_cutoff_ts), metrics


def _holdout_windows(
    frames: list[TrafficFrame], profile: ModelProfile, train_cutoff_ts: int,
) -> TrainingWindows | None:
    for index, frame in enumerate(frames):
        # Begin with a measurement inside the holdout so forward-fill cannot reach into train data.
        if frame.bucket_time.timestamp() > train_cutoff_ts and frame.observed.all().item():
            return training_windows(frames[index:], profile)
    return None


class TrainingJob:
    def __init__(
        self, provider: BaseDataProvider, state: RuntimeState,
        topology: Topology, grpc_client: GrpcClient, config: Config, *, http: HttpClient,
        profile: ModelProfile = V1
    ) -> None:
        self._provider = provider
        self._profile = profile
        self._state = state
        self._topology = topology
        self._grpc = grpc_client
        self._http = http
        self._retention = timedelta(days=config.aggregate_retention_days)
        self._local_epochs = config.local_training_epochs
        self._local_settings = LocalTrainingSettings()
        self._local_training_lock = asyncio.Lock()
        self._local_model_path = config.local_model_path
        self._last_local_bucket = None
        self._standby_notice: str | None = None
        self._validated_global: tuple[str, str, datetime] | None = None
        self._round_holdouts: dict[str, _RoundHoldout] = {}
        self._tolerance = config.validation_tolerance_kmh

    @property
    def local_training_in_progress(self) -> bool:
        return self._local_training_lock.locked()

    def set_topology(self, topology: Topology) -> None:
        if self._topology.nodes != topology.nodes:
            self._state.model = ResidualTrafficLSTM().eval()
            self._state.model_version = "persistence"
            self._state.global_model_version = ""
            self._last_local_bucket = None
            self._round_holdouts.clear()
            self.invalidate_global_sync()
        self._topology = topology

    def set_local_training_epochs(self, epochs: int) -> None:
        self._local_epochs = epochs

    def set_local_training_settings(self, settings: LocalTrainingSettings) -> None:
        self._local_settings = settings

    def invalidate_global_sync(self) -> None:
        """Refresh from the next primary without losing the current model's lineage."""
        self._validated_global = None

    def _standby(self, notice: str) -> None:
        if notice != self._standby_notice:
            _LOGGER.info("%s", notice)
            self._standby_notice = notice

    async def load_local_checkpoint(self) -> None:
        saved = await self._provider.load_training_checkpoint()
        if saved is not None:
            bucket, version, base_version, weights = saved
        elif self._local_model_path is not None:
            weights = await run_cpu(self._local_model_path.read_bytes)
            version, base_version = "local-checkpoint", ""
            model = await run_cpu(lambda: _checkpoint(weights))
            now = utc_now()
            frames = await self._provider.load_frames(now - self._retention, now)
            await self._publish(model, weights, version, base_version, frames,
                                self._topology, "initial checkpoint")
            return
        else:
            return
        self._state.model = await run_cpu(lambda: _checkpoint(weights))
        self._last_local_bucket = bucket if bucket != _NO_LOCAL_TRAIN else None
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
        topology = self._topology
        settings = self._local_settings
        checkpoint = self._last_local_bucket
        start = datetime.min.replace(tzinfo=now.tzinfo) if ignore_checkpoint else now - self._retention
        frames = await self._provider.load_frames(start, now)
        train_frames, val_frames = temporal_split(frames)
        current = self._state.model
        current_version = self._state.model_version
        base_version = self._state.global_model_version
        reported_base = self._base_model_version()
        base_cutoff_ts = current.train_cutoff_ts if current is not None else 0
        train_cutoff_ts = base_cutoff_ts
        if train_frames:
            train_cutoff_ts = max(base_cutoff_ts, int(train_frames[-1].bucket_time.timestamp()))
        windows, validation = await run_cpu(lambda: (
            training_windows(train_frames, self._profile),
            _holdout_windows(val_frames, self._profile, train_cutoff_ts),
        ))
        new_count = sum(
            frame.observed.any().item() and (ignore_checkpoint or checkpoint is None or frame.bucket_time > checkpoint)
            for frame in train_frames
        )
        minimum = 1 if bypass_min_buckets or not settings.enforce_min_buckets else settings.min_training_buckets
        if windows is None or validation is None or (not drift and new_count < minimum):
            await self._report_local({"status": "skipped", "epochs": 0, "samplesCount": 0,
                                      "baseModelVersion": self._base_model_version()})
            return False

        source = "drift" if drift else "manual" if manual_trigger else "cron"
        cancelled = Event()

        def train_local():
            if isinstance(current, ResidualTrafficLSTM) and current_version != "persistence":
                model, scaler = current, current.scaler
            else:
                model, scaler = ResidualTrafficLSTM(), SpeedScaler.fit(train_frames)
            base = GlobalModel(
                weights=serialize_weights(model.state_dict(), scaler, train_cutoff_ts=base_cutoff_ts),
                model_version="local",
                proximal_mu=0.0, learning_rate=0.001, local_epochs=epochs, batch_size=16,
            )
            return _train(base, windows, validation, 0, cancelled, train_cutoff_ts)

        result = await run_cpu(train_local, on_cancel=cancelled.set)
        if result is None:
            return False
        model, weights, evaluation = result
        watermark = max(train_frames[-1].bucket_time, checkpoint or _NO_LOCAL_TRAIN)
        installed = await self._publish(
            model, weights, f"local-{uuid4().hex}", base_version, val_frames, topology, source,
            watermark=watermark,
        )
        await self._report_local({
            "status": "completed" if installed else "skipped",
            "epochs": epochs if installed else 0,
            "samplesCount": windows.num_samples if installed else 0,
            "baseModelVersion": reported_base,
            **({"trainLoss": evaluation.train_loss, "valLoss": evaluation.val_loss,
                "mae": evaluation.mae, "rmse": evaluation.rmse}
               if installed else {}),
        })
        return installed

    async def _publish(
        self, candidate: ResidualTrafficLSTM, weights: bytes, version: str, base_version: str,
        validation_frames: list[TrafficFrame], topology: Topology, source: str, *,
        watermark: datetime | None = None, public_only: bool = False,
    ) -> bool:
        async with self._state.model_lock:
            current = self._state.model
        cutoff = max(candidate.train_cutoff_ts, current.train_cutoff_ts if current is not None else 0)

        def passes_gate() -> bool:
            validation = _holdout_windows(validation_frames, self._profile, cutoff)
            return validation is not None and _passes_gate(candidate, current, validation, self._tolerance, source)

        passed = await run_cpu(passes_gate)
        if not passed:
            return False
        async with self._state.topology_lock, self._state.model_lock:
            if (topology is not self._topology or current is not self._state.model
                    or (public_only and self._state.fl_mode != "PUBLIC")):
                return False
            local_bucket = watermark or self._last_local_bucket
            await self._provider.save_training_checkpoint(
                local_bucket or _NO_LOCAL_TRAIN, version, base_version, weights,
            )
            self._state.model = candidate
            self._state.model_version = version
            self._state.global_model_version = base_version
            self._last_local_bucket = local_bucket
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

    async def run_federated(self, *, server_id: str = "", publish_model: bool = True) -> bool:
        if self._state.fl_mode != "PUBLIC":
            self._round_holdouts.clear()
            return False
        topology = self._topology
        status = await self._grpc.get_round_status(self._state.global_model_version)
        if self._state.fl_mode != "PUBLIC":
            return False
        validation_end_ms = status.validation_end_unix_ms
        holdout = self._round_holdouts.get(server_id)
        if holdout is not None and (
            (status.round_id, _deadline(status), validation_end_ms)
            != (holdout.round_id, holdout.deadline_ms, holdout.validation_end_ms)
        ):
            self._round_holdouts.pop(server_id)
            holdout = None
        if status.state == "EVALUATING":
            if status.candidate_hash and holdout is not None:
                await self._report_candidate(server_id, status, holdout, topology)
            return False
        active = status.training_active
        if not active and (not publish_model or status.state != "IDLE"):
            return False
        round_id = int(status.round_id) if active else 0
        deadline_ms = _deadline(status) if active else 0
        if active and (status.update_accepted or _expired(deadline_ms) or await self._provider.has_submission(
            round_id, deadline_ms, server_id=server_id
        )):
            return False
        end = utc_now()
        train_cutoff_ts = 0
        if active:
            if validation_end_ms <= 0 or validation_end_ms % BUCKET_MS:
                _LOGGER.warning("Round %d has no valid shared validation window", round_id)
                return False
            end = datetime.fromtimestamp(validation_end_ms // 1_000, timezone.utc)
            train_cutoff_ts = int((end - _HOLDOUT_BUCKETS * self._profile.bucket).timestamp())
        frames = await self._provider.load_frames(end - self._retention, end)
        if not frames:
            return False
        if self._state.fl_mode != "PUBLIC" or topology is not self._topology:
            return False
        if not active and self._validated_global == (server_id, status.target_model_version, frames[-1].bucket_time):
            return False

        try:
            checkpoint = await self._grpc.download(round_id)
        except grpc.RpcError as exc:
            if not active or exc.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
            _LOGGER.debug("Round %d is no longer available: %s", round_id, exc.details())
            return False
        base_hash = sha256(checkpoint.weights).hexdigest()
        if self._state.fl_mode != "PUBLIC" or topology is not self._topology:
            return False
        if not active:
            version = f"{checkpoint.model_version}-{base_hash[:12]}"
            if version != self._state.model_version:
                candidate = await run_cpu(lambda: _checkpoint(checkpoint.weights))
                await self._publish(candidate, checkpoint.weights, version, checkpoint.model_version,
                                    frames, topology, "FL global", public_only=True)
            self._validated_global = (server_id, checkpoint.model_version, frames[-1].bucket_time)
            return False

        train_frames = [frame for frame in frames if frame.bucket_time.timestamp() <= train_cutoff_ts]
        windows, validation = await run_cpu(lambda: (
            training_windows(train_frames, self._profile),
            _holdout_windows(frames, self._profile, train_cutoff_ts),
        ))
        if validation is None or windows is None:
            return False
        cancelled = Event()
        result = await run_cpu(
            lambda: _train(checkpoint, windows, validation, deadline_ms, cancelled, train_cutoff_ts),
            on_cancel=cancelled.set,
        )
        if result is None or self._state.fl_mode != "PUBLIC" or topology is not self._topology:
            return False
        model, payload, evaluation = result
        version = f"{status.target_model_version}-local-{uuid4().hex}"
        latest = await self._grpc.get_round_status(checkpoint.model_version)
        if (self._state.fl_mode != "PUBLIC" or topology is not self._topology
                or not latest.training_active or latest.round_id != status.round_id
                or _deadline(latest) != deadline_ms or latest.validation_end_unix_ms != validation_end_ms):
            return False
        # Keep the holdout even if the upload response is lost after the server accepts it.
        self._round_holdouts[server_id] = _RoundHoldout(
            status.round_id, deadline_ms, validation_end_ms, train_cutoff_ts, checkpoint.weights, validation,
        )
        response = await self._grpc.upload(
            round_id, payload, windows.num_samples, evaluation.val_loss, evaluation.baseline_loss,
            base_version=checkpoint.model_version, base_hash=base_hash, deadline_ms=deadline_ms,
            validation_end_ms=validation_end_ms,
        )
        await self._provider.log_training(
            round_id, deadline_ms, version, windows.num_samples,
            evaluation.train_loss, evaluation.baseline_loss, response.accepted, server_id=server_id,
        )
        _LOGGER.info("Round %d upload accepted=%s (%s)", round_id, response.accepted, response.message)
        if publish_model:
            await self._publish(model, payload, version, checkpoint.model_version,
                                frames, topology, "FL fine-tune", public_only=True)
        if self._state.fl_mode == "PUBLIC" and topology is self._topology:
            try:
                await self._http.report_training_metrics({
                    "roundId": round_id,
                    "schemaVersion": self._profile.checkpoint_schema,
                    "timestamp": utc_now().isoformat().replace("+00:00", "Z"),
                    "trainLoss": evaluation.train_loss,
                    "baselineLoss": evaluation.baseline_loss,
                    "valLoss": evaluation.val_loss,
                    "mae": evaluation.mae,
                    "rmse": evaluation.rmse,
                })
            except httpx.HTTPError as exc:
                _LOGGER.warning("Could not report training metrics for round %d: %s", round_id, exc)
        return True

    async def _report_candidate(
        self, server_id: str, status: StatusResponse, holdout: _RoundHoldout, topology: Topology,
    ) -> None:
        if _expired(status.evaluation_deadline_unix_ms):
            return
        payload = await self._grpc.download_candidate(status.round_id, status.candidate_hash)
        scores = await run_cpu(lambda: _evaluate_aggregate(payload, holdout))
        if (self._state.fl_mode != "PUBLIC" or topology is not self._topology
                or self._round_holdouts.get(server_id) is not holdout or _expired(status.evaluation_deadline_unix_ms)):
            return
        response = await self._grpc.report_candidate_evaluation(status, **scores)
        if response.accepted:
            self._round_holdouts.pop(server_id, None)
        _LOGGER.info("Round %s candidate evaluation accepted=%s (%s)",
                     status.round_id, response.accepted, response.message)
