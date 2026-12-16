"""Close due buckets, notify inference and deliver measured observations."""

import asyncio
import logging
from datetime import datetime

import httpx

from ..core.constants import MAX_PREDICTION_BATCH
from ..core.interfaces import BaseDataProvider
from ..core.runtime_state import RuntimeState
from ..domain.models import utc_now
from ..network.http_client import HttpClient
from ..providers.preprocessor import latest_closed_bucket

_LOGGER = logging.getLogger(__name__)


class AggregatorJob:
    def __init__(self, provider: BaseDataProvider, state: RuntimeState, http: HttpClient | None = None) -> None:
        self._provider = provider
        self._state = state
        self._http = http
        self._aggregation_lock = asyncio.Lock()
        self._upload_lock = asyncio.Lock()
        self._last_notified: datetime | None = None

    async def force_aggregate(self, now: datetime | None = None) -> None:
        await self.run_once(now)

    async def run_once(self, now: datetime | None = None) -> datetime:
        async with self._aggregation_lock:
            now = now if now is not None else utc_now()
            bucket = latest_closed_bucket(now)
            missing = await self._provider.list_unaggregated_buckets(now)
            for due in sorted(set(missing) | {bucket}):
                await self._provider.aggregate_bucket(
                    due, now=now, queue_observation=self._http is not None and self._state.node_data_sharing_enabled,
                )
            if self._last_notified is None or self._last_notified < bucket:
                self._state.publish_bucket(bucket)
                self._last_notified = bucket
            await self._provider.clean_old_records(now)
        await self._upload_observations()
        return bucket

    async def _upload_observations(self) -> None:
        if self._http is None:
            return
        async with self._upload_lock:
            while observations := await self._provider.pending_observations(MAX_PREDICTION_BATCH):
                if self._state.node_data_sharing_enabled:
                    try:
                        await self._http.send_observations(observations)
                    except httpx.HTTPError as exc:
                        _LOGGER.warning("Observation delivery deferred: %s", exc)
                        return
                # Drop observations still pending when the agent disables sharing.
                await self._provider.acknowledge_observations(observations)
