"""Thread-safe lifecycle for the server's federated learning rounds."""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from math import fsum, isfinite
from typing import Literal, TypedDict

from apscheduler.schedulers.background import BackgroundScheduler
from torch import Tensor

from ..aggregation import FedProxEngine
from ..core.constants import BUCKET_GRACE_MS, BUCKET_MS, SCHEMA_VERSION
from ..core.enums import RoundState
from ..core.exceptions import InvalidWeightsError, RoundClosedError, RoundNotFoundError
from ..domain.models import ClientUpdate, RemoteConfig, RoundConfig, RoundMetrics
from ..network.proto.fl_service_pb2 import (
    EvaluationRequest,
    GlobalModelResponse,
    LocalUpdateRequest,
    StatusResponse,
    UploadResponse,
)
from ..storage import ModelRegistry
from ..storage.model_registry import serialize_checkpoint
from .cohort import CohortConfig, CohortSelection

_LOGGER = logging.getLogger(__name__)
_ROUND_JOB_ID = "open-round"
_MIN_EVALUATION_SECONDS = 120
_HOLDOUT_BUCKETS = 24
_COHORT_SKIP_MESSAGE = "Agent is not selected for this round"


class Heartbeat(TypedDict):
    schemaVersion: str
    appliedConfigVersion: int
    roundStatus: Literal["IDLE", "TRAINING"]
    roundId: str | None
    validClientsCount: int
    modelVersion: str


@dataclass(slots=True)
class _Candidate:
    payload: bytes
    digest: str
    deadline_monotonic: float
    deadline_unix_ms: int
    evaluations: dict[str, EvaluationRequest] = field(default_factory=dict)


@dataclass(slots=True)
class _ActiveRound:
    round_id: int
    cohort_round: int
    opened_monotonic: float
    deadline_unix_ms: int
    deadline_monotonic: float
    validation_end_unix_ms: int
    train_cutoff_ts: int
    base_weights: dict[str, Tensor]
    base_scaler: tuple[float, float]
    base_version: str
    base_hash: str
    config: RemoteConfig
    engine: FedProxEngine
    eligible_agents: frozenset[str]
    selected_cohort: frozenset[str] | None
    update_durations: dict[str, float] = field(default_factory=dict)
    submitted_agents: set[str] = field(default_factory=set)
    valid_updates: list[tuple[ClientUpdate, dict[str, Tensor]]] = field(default_factory=list)
    timer: threading.Timer | None = None
    candidate: _Candidate | None = None

    def admits(self, agent_id: str) -> bool:
        return self.selected_cohort is None or agent_id in self.selected_cohort


class RoundManager:
    """Coordinate one active round against the latest committed checkpoint."""

    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self._lock = threading.RLock()
        self._current_config: RemoteConfig | None = None
        self._pending_config: RemoteConfig | None = None
        self._registry = registry if registry is not None else ModelRegistry()
        self._state = RoundState.IDLE
        self.last_round_id: int | None = None
        self.last_valid_count = 0
        self.last_round_state: RoundState | None = None
        self._on_round_closed: Callable[[Heartbeat], None] | None = None
        self._active_round: _ActiveRound | None = None
        self._scheduler: BackgroundScheduler | None = None
        self._schedule_token: object | None = None
        self._closed = False
        self._aggregation_done = threading.Event()
        self._aggregation_done.set()

        self._registry.initialize_if_empty()
        self._current_round, self._model_version, _ = self._registry.get_latest_weights_bytes()
        self._cohort = CohortSelection(
            CohortConfig.from_env(), self._registry.checkpoints_dir / "cohort_history.json",
        )

    def record_agent_seen(self, agent_id: str) -> None:
        """Record contact after gRPC has confirmed that the agent may join this server."""
        with self._lock:
            self._cohort.record_seen(agent_id, time.time())

    def offer_config(self, config: RemoteConfig) -> None:
        """Apply a configuration while idle or hold it until the active round ends."""
        with self._lock:
            if self._closed:
                return
            if self._state is RoundState.IDLE:
                self._apply_config(config)
            else:
                self._pending_config = config
                _LOGGER.info(
                    "Queued config version %d until the active round ends",
                    config.version,
                )

    def set_round_closed_listener(self, listener: Callable[[Heartbeat], None]) -> None:
        """Register a listener that queues a heartbeat without blocking round processing."""
        with self._lock:
            self._on_round_closed = listener

    def heartbeat(self) -> Heartbeat:
        """Read all heartbeat fields from the same point in the round lifecycle."""
        with self._lock:
            config = self._current_config
            active = self._active_round
            round_id = active.round_id if active is not None else self.last_round_id
            return Heartbeat(
                appliedConfigVersion=config.version if config is not None else 0,
                roundStatus="TRAINING" if active is not None else "IDLE",
                roundId=str(round_id) if round_id is not None else None,
                validClientsCount=(
                    len(active.valid_updates) if active is not None else self.last_valid_count
                ),
                modelVersion=self._model_version,
                schemaVersion=SCHEMA_VERSION,
            )

    def start_scheduler(self) -> None:
        """Start the scheduler. Rounds require an applied, enabled configuration."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Round manager has been shut down")
            if self._scheduler is not None:
                return

            scheduler = BackgroundScheduler(timezone="UTC")
            scheduler.start()
            self._scheduler = scheduler
            self._schedule_rounds(self._current_config)

    @staticmethod
    def _enabled_schedule(config: RemoteConfig | None) -> RoundConfig | None:
        if config is not None and config.training_enabled:
            return config.round
        return None

    def _apply_config(self, config: RemoteConfig) -> None:
        if config == self._current_config:
            return
        old = self._enabled_schedule(self._current_config)
        new = self._enabled_schedule(config)
        if self._schedule_key(old) != self._schedule_key(new):
            self._schedule_rounds(config)
        self._current_config = config
        _LOGGER.info(
            "Applied config version %d (training_enabled=%s)", config.version, config.training_enabled
        )

    @staticmethod
    def _schedule_key(config: RoundConfig | None) -> tuple[str, str] | None:
        return (config.schedule_cron, config.schedule_timezone) if config is not None else None

    def _schedule_rounds(self, config: RemoteConfig | None) -> None:
        scheduler = self._scheduler
        if scheduler is None:
            return
        schedule = self._enabled_schedule(config)
        if schedule is None:
            if self._schedule_token is not None:
                scheduler.remove_job(_ROUND_JOB_ID)
                self._schedule_token = None
            return
        token = object()
        scheduler.add_job(
            self._open_scheduled_round,
            schedule.trigger,
            args=(token,),
            id=_ROUND_JOB_ID,
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        self._schedule_token = token

    def _open_scheduled_round(self, token: object) -> None:
        with self._lock:
            if token is self._schedule_token:
                self.start_new_round()

    def stop_scheduler(self) -> None:
        """Stop scheduled rounds while leaving the open round available."""
        with self._lock:
            scheduler = self._scheduler
            self._scheduler = None
            self._schedule_token = None

        if scheduler is not None:
            scheduler.shutdown()

    def shutdown(self) -> None:
        """Close collection and wait for any aggregation already in progress."""
        with self._lock:
            self._closed = True
            if self._state in (RoundState.COLLECTING, RoundState.EVALUATING):
                self._reset_round()

        try:
            self.stop_scheduler()
        finally:
            self._aggregation_done.wait()

    def start_new_round(self) -> int | None:
        """Open a round immediately when idle and return its identifier."""
        with self._lock:
            config = self._current_config
            if (
                self._closed or self._state is not RoundState.IDLE
                or config is None or not config.training_enabled
            ):
                return None

            round_id, version, payload = self._registry.get_latest_weights_bytes()
            base_weights, base_scaler, base_cutoff_ts = self._registry.deserialize_checkpoint(payload)
            self._current_round, self._model_version = round_id, version
            opened_at_ms = time.time_ns() // 1_000_000
            validation_end_ms = (opened_at_ms - BUCKET_GRACE_MS) // BUCKET_MS * BUCKET_MS
            train_cutoff_ts = (validation_end_ms - _HOLDOUT_BUCKETS * BUCKET_MS) // 1_000
            if base_cutoff_ts > train_cutoff_ts:
                _LOGGER.warning("Skipping round until the holdout follows the base checkpoint's training cutoff")
                return None
            opened_monotonic = time.monotonic()
            cohort_round = self._cohort.next_round(round_id)
            eligible, quarantined_count = self._cohort.eligible_agents(opened_at_ms / 1_000, cohort_round)
            selected = self._cohort.select(eligible, config.round.max_clients)
            timeout_ms = round(self._cohort.deadline_seconds(selected, config.round.round_timeout_sec) * 1_000)
            active = _ActiveRound(
                round_id=round_id + 1,
                cohort_round=cohort_round,
                opened_monotonic=opened_monotonic,
                deadline_unix_ms=opened_at_ms + timeout_ms,
                deadline_monotonic=opened_monotonic + timeout_ms / 1_000,
                validation_end_unix_ms=validation_end_ms,
                train_cutoff_ts=train_cutoff_ts,
                base_weights=base_weights,
                base_scaler=base_scaler,
                base_version=version,
                base_hash=sha256(payload).hexdigest(),
                config=config,
                engine=FedProxEngine(config.quality_gate),
                eligible_agents=eligible,
                selected_cohort=selected,
            )
            active.timer = threading.Timer(
                max(0.0, active.deadline_monotonic - time.monotonic()),
                self._on_deadline,
                args=(active,),
            )
            active.timer.daemon = True
            self._active_round = active
            self._state = RoundState.COLLECTING
            try:
                active.timer.start()
            except RuntimeError:
                self._reset_round(record_cohort=False)
                raise

            invited = eligible if selected is None else selected
            _LOGGER.info(
                "Opened round from model %s with config version %d, current_round=%d, effective_deadline_sec=%g, "
                "eligible_count=%d, quarantined_count=%d, cohort_size=%d, selected_cohort=%s%s",
                version, config.version, cohort_round, timeout_ms / 1_000, len(eligible), quarantined_count,
                len(invited), sorted(invited),
                " (open admission)" if selected is None else "",
                extra={"round_id": active.round_id},
            )
            return active.round_id

    def get_round_status(self, agent_id: str, current_model_version: str) -> StatusResponse:
        """Return the round state and the model version being targeted."""
        with self._lock:
            active = self._active_round
            config = active.config if active is not None else self._current_config
            deadline_ms = active.deadline_unix_ms if active is not None else 0
            admitted = active is None or active.admits(agent_id)
            collecting = active is not None and admitted and self._accepting_updates(active)
            round_id = active.round_id if active is not None else self._current_round
            target_version = self._model_version if active is None else f"fl-r{round_id:04d}"
            message = ""
            update_accepted = active is not None and any(
                update.agent_id == agent_id for update, _ in active.valid_updates
            )
            candidate = self._evaluation_candidate(active) if active is not None and update_accepted else None
            if not admitted:
                message = _COHORT_SKIP_MESSAGE
            elif collecting and active is not None and agent_id in active.submitted_agents:
                message = "An update from this agent has already been received"
            elif current_model_version and current_model_version != self._model_version:
                message = "Download the current global model"

            return StatusResponse(
                round_id=str(round_id),
                state=self._state.value,
                min_clients=config.round.min_clients if config is not None else 0,
                collected_clients=len(active.valid_updates) if active is not None else 0,
                deadline_unix=deadline_ms // 1_000,
                deadline_unix_ms=deadline_ms,
                training_active=collecting,
                target_model_version=target_version,
                message=message,
                candidate_hash=candidate.digest if candidate is not None else "",
                evaluation_deadline_unix_ms=candidate.deadline_unix_ms if candidate is not None else 0,
                update_accepted=update_accepted,
                validation_end_unix_ms=active.validation_end_unix_ms if active is not None else 0,
            )

    def get_global_model(self, agent_id: str, requested_round_id: int) -> GlobalModelResponse:
        """Download the committed model, including the base model for an open round."""
        with self._lock:
            active = self._active_round
            config = active.config if active is not None else self._current_config
            if config is None:
                raise RoundClosedError("The server is waiting for its first configuration")
            round_id, version, payload, created_at = self._registry.get_latest_checkpoint()
            active_id = active.round_id if active is not None else None
            if requested_round_id not in (0, round_id, active_id):
                raise RoundNotFoundError(f"No downloadable model for round {requested_round_id}")
            if active is not None and requested_round_id == active_id and not active.admits(agent_id):
                raise RoundClosedError(_COHORT_SKIP_MESSAGE)

        _LOGGER.debug(
            "Serving model %s", version, extra={"round_id": round_id, "agent_id": agent_id}
        )
        fedprox = config.fedprox
        return GlobalModelResponse(
            round_id=str(round_id),
            model_version=version,
            model_weights=payload,
            model_hash=sha256(payload).hexdigest(),
            created_at_unix=created_at,
            proximal_mu=fedprox.proximal_mu,
            learning_rate=fedprox.learning_rate,
            local_epochs=fedprox.local_epochs,
            batch_size=fedprox.batch_size,
        )

    def _evaluation_candidate(self, active: _ActiveRound, agent_id: str | None = None) -> _Candidate | None:
        candidate = active.candidate
        if (self._state is RoundState.EVALUATING and candidate is not None
                and time.monotonic() < candidate.deadline_monotonic
                and (agent_id is None or any(update.agent_id == agent_id for update, _ in active.valid_updates))):
            return candidate
        return None

    def download_candidate(self, agent_id: str, round_id: int) -> GlobalModelResponse:
        with self._lock:
            active = self._active_round
            candidate = self._evaluation_candidate(active, agent_id) if active is not None else None
            if active is None or active.round_id != round_id or candidate is None:
                raise RoundClosedError("No candidate is available to this participant")
            return GlobalModelResponse(
                round_id=str(round_id), model_weights=candidate.payload, model_hash=candidate.digest,
            )

    def report_candidate_evaluation(self, request: EvaluationRequest) -> UploadResponse:
        with self._lock:
            active = self._active_round
            candidate = self._evaluation_candidate(active, request.agent_id) if active is not None else None
            if (
                active is None or candidate is None or request.round_id != str(active.round_id)
                or request.round_deadline_unix_ms != active.deadline_unix_ms
                or request.validation_end_unix_ms != active.validation_end_unix_ms
                or request.candidate_hash != candidate.digest
            ):
                return UploadResponse(round_id=request.round_id, message="Candidate evaluation is closed or does not match this round")
            fields = ("val_loss", "current_loss", "persistence_loss")
            if not request.observed_count or any(
                not request.HasField(name) or not isfinite(value := getattr(request, name)) or value < 0
                for name in fields
            ):
                return UploadResponse(round_id=request.round_id, message="Invalid evaluation losses or observation count")

            if request.agent_id in candidate.evaluations:
                same = candidate.evaluations[request.agent_id] == request
                return UploadResponse(round_id=request.round_id, accepted=same, message="Evaluation already received")
            result = EvaluationRequest()
            result.CopyFrom(request)
            candidate.evaluations[request.agent_id] = result
            if len(candidate.evaluations) == len(active.valid_updates):
                self._finish_evaluation(active, candidate)
            return UploadResponse(accepted=True, round_id=request.round_id, message="Evaluation received")

    def submit_local_update(self, request: LocalUpdateRequest) -> UploadResponse:
        """Accept one submission per agent and apply the quality gate."""
        with self._lock:
            active = self._active_round
            if active is None or not self._accepting_updates(active):
                return UploadResponse(round_id=request.round_id, message="Round is closed")
            try:
                requested_id = int(request.round_id)
            except ValueError:
                return UploadResponse(round_id=request.round_id, message="Invalid round ID")

            round_id = str(active.round_id)
            if requested_id != active.round_id:
                return UploadResponse(
                    round_id=round_id, message="Update does not match active round"
                )
            if not active.admits(request.agent_id):
                return UploadResponse(round_id=round_id, message=_COHORT_SKIP_MESSAGE)
            if request.round_deadline_unix_ms != active.deadline_unix_ms:
                return UploadResponse(round_id=round_id, message="Update does not match round deadline")
            if request.validation_end_unix_ms != active.validation_end_unix_ms:
                return UploadResponse(round_id=round_id, message="Update does not match round validation window")
            if request.base_model_version != active.base_version or request.base_model_hash != active.base_hash:
                return UploadResponse(
                    round_id=round_id, message="Update does not match round base checkpoint"
                )
            agent_id = request.agent_id
            if not agent_id.strip():
                return UploadResponse(round_id=round_id, message="Agent ID is required")
            if agent_id in active.submitted_agents:
                return UploadResponse(round_id=round_id, message="Duplicate submission")
            active.submitted_agents.add(agent_id)

        try:
            update = ClientUpdate(
                round_id=round_id,
                agent_id=agent_id,
                model_weights=request.model_weights,
                num_samples=request.num_samples,
                local_loss=request.local_loss,
                update_hash=request.update_hash,
                baseline_loss=request.baseline_loss if request.HasField("baseline_loss") else None,
            )
            valid, reason = active.engine.validate_update(update, active.base_weights, active.base_scaler)
            if valid:
                weights, _, train_cutoff_ts = self._registry.deserialize_checkpoint(update.model_weights)
                if train_cutoff_ts != active.train_cutoff_ts:
                    valid, reason = False, "Update training cutoff does not match the round"
        except (InvalidWeightsError, ValueError) as exc:
            valid, reason = False, str(exc)
        except Exception:
            with self._lock:
                active.submitted_agents.discard(agent_id)
            raise

        with self._lock:
            if not valid:
                _LOGGER.warning(
                    "Excluded update by quality gate (%s)",
                    reason,
                    extra={"round_id": active.round_id, "agent_id": agent_id},
                )
                active.submitted_agents.discard(agent_id)
                return UploadResponse(accepted=False, round_id=round_id, message=reason)
            if not self._accepting_updates(active):
                return UploadResponse(round_id=round_id, message="Round is closed")

            active.valid_updates.append((update, weights))
            active.update_durations[agent_id] = time.monotonic() - active.opened_monotonic
            should_aggregate = len(active.valid_updates) >= active.config.round.max_clients
            if should_aggregate:
                self._begin_aggregation(active)

        if should_aggregate:
            self._aggregate_round(active)
        return UploadResponse(accepted=True, round_id=round_id, message="Update received")

    def _accepting_updates(self, active: _ActiveRound) -> bool:
        return (
            self._active_round is active
            and self._state is RoundState.COLLECTING
            and time.monotonic() < active.deadline_monotonic
        )

    def _on_deadline(self, active: _ActiveRound) -> None:
        with self._lock:
            if self._active_round is not active or self._state is not RoundState.COLLECTING:
                return
            min_clients = active.config.round.min_clients
            if len(active.valid_updates) < min_clients:
                _LOGGER.warning(
                    "Cancelled round at deadline with %d valid updates (minimum %d)",
                    len(active.valid_updates),
                    min_clients,
                    extra={"round_id": active.round_id},
                )
                self._reset_round()
                return
            self._begin_aggregation(active)

        self._aggregate_round(active)

    def _begin_aggregation(self, active: _ActiveRound) -> None:
        self._aggregation_done.clear()
        self._state = RoundState.AGGREGATING
        if active.timer is not None:
            active.timer.cancel()
            active.timer = None
        _LOGGER.info(
            "Aggregating %d valid updates", len(active.valid_updates),
            extra={"round_id": active.round_id},
        )

    def _aggregate_round(self, active: _ActiveRound) -> None:
        log_context = {"round_id": active.round_id}
        try:
            weights = active.engine.aggregate(active.valid_updates)
            payload = serialize_checkpoint(weights, active.base_scaler, train_cutoff_ts=active.train_cutoff_ts)
            digest = sha256(payload).hexdigest()
        except Exception:
            _LOGGER.exception("Failed to aggregate candidate", extra=log_context)
            with self._lock:
                try:
                    self._reset_round()
                finally:
                    self._aggregation_done.set()
            return
        with self._lock:
            try:
                if self._closed:
                    self._reset_round()
                    return
                timeout = max(_MIN_EVALUATION_SECONDS, active.config.round.round_timeout_sec)
                active.candidate = _Candidate(
                    payload, digest, time.monotonic() + timeout,
                    time.time_ns() // 1_000_000 + timeout * 1_000,
                )
                active.timer = threading.Timer(timeout, self._on_evaluation_deadline, args=(active,))
                active.timer.daemon = True
                self._state = RoundState.EVALUATING
                active.timer.start()
            except Exception:
                _LOGGER.exception("Failed to open candidate evaluation", extra=log_context)
                self._reset_round()
            finally:
                self._aggregation_done.set()

    def _on_evaluation_deadline(self, active: _ActiveRound) -> None:
        with self._lock:
            if self._active_round is active and self._state is RoundState.EVALUATING and active.candidate is not None:
                self._finish_evaluation(active, active.candidate)

    def _finish_evaluation(self, active: _ActiveRound, candidate: _Candidate) -> None:
        """Commit the exact evaluated checkpoint only if both baselines pass."""
        log_context = {"round_id": active.round_id}
        try:
            results = candidate.evaluations.values()
            if len(results) < active.config.round.min_clients:
                _LOGGER.warning("Cancelled round without an evaluation quorum", extra=log_context)
                return
            total = sum(result.observed_count for result in results)
            val_loss, current_loss, persistence_loss = (
                fsum((result.observed_count / total) * getattr(result, field) for result in results)
                for field in ("val_loss", "current_loss", "persistence_loss")
            )
            _LOGGER.info(
                "Candidate Huber loss %.6g, current %.6g, persistence %.6g (%d evaluators)",
                val_loss, current_loss, persistence_loss, len(results), extra=log_context,
            )
            if val_loss > min(current_loss, persistence_loss):
                return
            metrics = RoundMetrics(
                round_id=str(active.round_id), state=RoundState.COMMITTED,
                collected_clients=len(active.valid_updates), aggregated_loss=val_loss,
                timestamp_unix=int(time.time()),
            )
            self._model_version = self._registry.commit_new_global_model(
                candidate.payload, active.round_id, metrics, base_hash=active.base_hash,
            )
            self._current_round = active.round_id
            self._state = RoundState.COMMITTED
        except Exception:
            _LOGGER.exception("Failed to evaluate or commit candidate", extra=log_context)
        finally:
            self._reset_round()

    def _reset_round(self, *, record_cohort: bool = True) -> None:
        active = self._active_round
        if active is not None:
            if record_cohort:
                self._cohort.finish_round(
                    active.cohort_round, active.eligible_agents, active.selected_cohort, active.update_durations,
                )
            self.last_round_id = active.round_id
            self.last_valid_count = len(active.valid_updates)
            self.last_round_state = (
                RoundState.COMMITTED if self._state is RoundState.COMMITTED else RoundState.CANCELLED
            )
            if active.timer is not None:
                active.timer.cancel()
                active.timer = None
            active.submitted_agents.clear()
            active.valid_updates.clear()
        self._active_round = None
        self._state = RoundState.IDLE
        if not self._closed and self._pending_config is not None:
            self._apply_config(self._pending_config)
            self._pending_config = None
        if active is not None and self._on_round_closed is not None:
            self._on_round_closed(self.heartbeat())
