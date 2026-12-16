"""Trigger local retraining using errors on completed forecast windows."""

import logging

from ..core.runtime_state import RuntimeState
from ..domain.models import Config, utc_now
from ..providers.sqlite_provider import SQLiteProvider
from .training_job import TrainingJob

_LOGGER = logging.getLogger(__name__)


class DriftMonitor:
    def __init__(self, provider: SQLiteProvider, state: RuntimeState,
                 training: TrainingJob, config: Config) -> None:
        self._provider = provider
        self._state = state
        self._training = training
        self._threshold = config.drift_mae_kmh
        self._min_samples = config.drift_min_samples

    async def run_once(self, node_id: str) -> None:
        version = self._state.model_version
        if not version or self._training.local_training_in_progress:
            return
        should_train = await self._provider.evaluate_drift(
            node_id, version, utc_now(), threshold=self._threshold, min_samples=self._min_samples,
        )
        if should_train and self._state.model_version == version:
            _LOGGER.info("Drift detected for %s on node %s", version, node_id)
            await self._training.run_local_training(drift=True)
