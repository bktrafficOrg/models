"""Close the last due bucket and notify the inference consumer."""

import asyncio
from datetime import datetime, timedelta

from ..core.constants import BUCKET
from ..core.interfaces import BaseDataProvider
from ..core.runtime_state import RuntimeState
from ..domain.models import utc_now
from ..network.http_client import HttpClient
from ..providers.preprocessor import floor_bucket


class AggregatorJob:
    def __init__(self, provider: BaseDataProvider, state: RuntimeState, http: HttpClient | None = None) -> None:
        self._provider = provider
        self._state = state
        self._http = http
        self._aggregation_lock = asyncio.Lock()

    async def force_aggregate(self, now: datetime | None = None) -> None:
        async with self._aggregation_lock:
            now = now if now is not None else utc_now()
            for bucket in await self._provider.list_unaggregated_buckets(now):
                await self._provider.aggregate_15m_bucket(bucket, now=now)
            # The scheduled aggregation finalizes and publishes the current bucket after it closes.
            await self._provider.aggregate_15m_bucket(floor_bucket(now) + BUCKET, allow_partial=True, now=now)

    async def run_once(self, now: datetime | None = None) -> datetime:
        async with self._aggregation_lock:
            now = now if now is not None else utc_now()
            bucket = floor_bucket(now - timedelta(minutes=1))
            observations = await self._provider.aggregate_bucket(bucket)
            self._state.publish_bucket(bucket)
            await self._provider.clean_old_records(now)
        if observations and self._http is not None and self._state.node_data_sharing_enabled:
            await self._http.send_observations(observations)
        return bucket
