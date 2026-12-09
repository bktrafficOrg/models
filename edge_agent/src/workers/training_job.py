"""Poll FL rounds and train the downloaded checkpoint on local observations."""

import logging
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite
from threading import Event

import grpc
import httpx
import torch
from torch import Tensor

from ..core.constants import SCHEMA_VERSION
from ..core.interfaces import BaseDataProvider
from ..core.runtime_state import RuntimeState, run_cpu
from ..domain.models import Config, GlobalModel, Topology, utc_now
from ..models.architecture import LightweightTrafficLSTM
from ..models.fedprox_loss import FedProxLoss, MaskedHuberLoss, persistence_loss
from ..network.grpc_client import GrpcClient, deserialize_weights, serialize_weights
from ..network.http_client import HttpClient
from ..network.proto.fl_service_pb2 import StatusResponse
from ..providers.preprocessor import TrainingWindows, training_windows

_LOGGER = logging.getLogger(__name__)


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


def _checkpoint(model: GlobalModel) -> LightweightTrafficLSTM:
    return LightweightTrafficLSTM.from_weights(deserialize_weights(model.weights)).eval()


def _train(
    checkpoint: GlobalModel, windows: TrainingWindows, edge_index: Tensor,
    deadline_ms: int, cancelled: Event
) -> tuple[LightweightTrafficLSTM, bytes, Evaluation] | None:
    model = _checkpoint(checkpoint).train()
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
            errors = (predicted - targets).masked_select(observed)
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
    return model, serialize_weights(model.state_dict()), Evaluation(train_loss, baseline_loss, mae, rmse)


class TrainingJob:
    def __init__(
        self, provider: BaseDataProvider, state: RuntimeState,
        topology: Topology, grpc_client: GrpcClient, config: Config, *, http: HttpClient
    ) -> None:
        self._provider = provider
        self._state = state
        self._edge_index = torch.tensor(topology.edge_index, dtype=torch.long)
        self._grpc = grpc_client
        self._http = http
        self._retention = timedelta(days=config.aggregate_retention_days)
        self._local_epochs = config.local_training_epochs
        self._local_model_path = config.local_model_path
        self._last_local_bucket = None
        self._standby_notice: str | None = None

    def set_topology(self, topology: Topology) -> None:
        self._edge_index = torch.tensor(topology.edge_index, dtype=torch.long)
        self._last_local_bucket = None

    def _standby(self, notice: str) -> None:
        if notice != self._standby_notice:
            _LOGGER.info("%s", notice)
            self._standby_notice = notice

    async def _run_local(self) -> None:
        if self._state.model is None and self._local_model_path is not None:
            weights = await run_cpu(self._local_model_path.read_bytes)
            await self._install(GlobalModel(
                weights=weights, model_version="local-checkpoint", proximal_mu=0.0,
                learning_rate=0.001, local_epochs=1, batch_size=16,
            ), local=True)
        if not self._local_epochs:
            return

        now = utc_now()
        frames = await self._provider.load_frames(now - self._retention, now)
        if not frames or frames[-1].bucket_time == self._last_local_bucket:
            return
        windows = await run_cpu(lambda: training_windows(frames))
        if windows is None:
            return

        def train_local():
            current = self._state.model
            model = current if isinstance(current, LightweightTrafficLSTM) else LightweightTrafficLSTM()
            checkpoint = GlobalModel(
                weights=serialize_weights(model.state_dict()), model_version="local", proximal_mu=0.0,
                learning_rate=0.001, local_epochs=self._local_epochs, batch_size=16,
            )
            return _train(checkpoint, windows, self._edge_index, 0, cancelled)

        cancelled = Event()
        async with self._state.model_lock:
            result = await run_cpu(train_local, on_cancel=cancelled.set)
            if result is not None:
                self._state.model, _, evaluation = result
                self._state.model_version = "local"
                self._state.global_model_version = ""
                self._last_local_bucket = frames[-1].bucket_time
                _LOGGER.info(
                    "Local training completed (loss=%.4f, baseline=%.4f)",
                    evaluation.train_loss, evaluation.baseline_loss,
                )

    async def run_once(self) -> None:
        if self._state.fl_mode == "PRIVATE":
            self._standby("Running in PRIVATE mode — skipping FL server sync")
            await self._run_local()
            return
        if self._state.fl_mode != "PUBLIC":
            return
        try:
            await self.run_federated()
        except grpc.RpcError as exc:
            if exc.code() == grpc.StatusCode.FAILED_PRECONDITION:
                _LOGGER.error("Skipping FL participation: %s", exc.details())
                return
            if exc.code() not in (grpc.StatusCode.PERMISSION_DENIED, grpc.StatusCode.UNAVAILABLE):
                raise
            reason = " ".join((exc.details() or exc.code().name).split())
            self._standby(f"FL standby: {reason}")
            await self._run_local()
        else:
            self._standby_notice = None

    async def run_federated(self, *, server_id: str = "", publish_model: bool = True) -> None:
        if self._state.fl_mode != "PUBLIC":
            return
        version = self._state.global_model_version if publish_model else ""
        status = await self._grpc.get_round_status(version)
        if self._state.fl_mode != "PUBLIC":
            return
        if not status.training_active:
            if publish_model and (status.target_model_version != version or self._state.model is None):
                await self._install(await self._grpc.download())
            return

        round_id = int(status.round_id)
        deadline_ms = _deadline(status)
        if _expired(deadline_ms) or await self._provider.has_submission(
            round_id, deadline_ms, server_id=server_id
        ):
            return
        now = utc_now()
        frames = await self._provider.load_frames(now - self._retention, now)
        windows = await run_cpu(lambda: training_windows(frames))
        if self._state.fl_mode != "PUBLIC":
            return
        if windows is None:
            if publish_model and self._state.model is None:
                await self._install(await self._grpc.download(round_id))
            return

        checkpoint = await self._grpc.download(round_id)
        if self._state.fl_mode != "PUBLIC":
            return
        cancelled = Event()
        async with self._state.model_lock:
            trained = await run_cpu(
                lambda: _train(checkpoint, windows, self._edge_index, deadline_ms, cancelled),
                on_cancel=cancelled.set,
            )
            if trained is None or self._state.fl_mode != "PUBLIC":
                return
            model, payload, evaluation = trained
            trained_at = utc_now()
            version = f"{status.target_model_version}-local"
            if publish_model:
                self._state.model = model
                self._state.model_version = version
                self._state.global_model_version = checkpoint.model_version

        if self._state.fl_mode != "PUBLIC":
            return
        latest = await self._grpc.get_round_status(checkpoint.model_version)
        if self._state.fl_mode != "PUBLIC":
            return
        if not latest.training_active or latest.round_id != status.round_id or _deadline(latest) != deadline_ms:
            return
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
                    "schemaVersion": SCHEMA_VERSION,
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

    async def _install(self, checkpoint: GlobalModel, *, local: bool = False) -> None:
        async with self._state.model_lock:
            model = await run_cpu(lambda: _checkpoint(checkpoint))
            if not local and self._state.fl_mode != "PUBLIC":
                return
            self._state.model = model
            self._state.model_version = checkpoint.model_version
            self._state.global_model_version = "" if local else checkpoint.model_version
