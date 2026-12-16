"""Close the last due bucket and notify the inference consumer."""

import asyncio
from datetime import datetime, timedelta

from ..core.model_profiles import ModelProfile, V1
from ..core.interfaces import BaseDataProvider
from ..core.runtime_state import RuntimeState
from ..domain.models import utc_now
from ..network.http_client import HttpClient
from ..providers.preprocessor import floor_bucket


class AggregatorJob:
    def __init__(self, provider: BaseDataProvider, state: RuntimeState, http: HttpClient | None = None, *,
                 profile: ModelProfile = V1) -> None:
        self._provider = provider
        self._state = state
        self._http = http
        self._profile = profile
        self._aggregation_lock = asyncio.Lock()

    async def force_aggregate(self, now: datetime | None = None) -> None:
        async with self._aggregation_lock:
            now = now if now is not None else utc_now()
            for bucket in await self._provider.list_unaggregated_buckets(now):
                await self._provider.aggregate_window(bucket, now=now)
            if not self._profile.single_node:
                # The scheduled aggregation finalizes the partial bucket after it closes.
                end = floor_bucket(now, self._profile.bucket) + self._profile.bucket
                await self._provider.aggregate_window(end, allow_partial=True, now=now)

    async def run_once(self, now: datetime | None = None) -> datetime:
        async with self._aggregation_lock:
            now = now if now is not None else utc_now()
            bucket = floor_bucket(now - timedelta(minutes=1), self._profile.bucket)
            if self._profile.single_node:
                for missing in await self._provider.list_unaggregated_buckets(bucket):
                    if missing < bucket:
                        await self._provider.aggregate_bucket(missing)
            observations = await self._provider.aggregate_bucket(bucket)
            self._state.publish_bucket(bucket)
            await self._provider.clean_old_records(now)
        if observations and self._http is not None and self._state.node_data_sharing_enabled:
            await self._http.send_observations(observations)
        return bucket
