"""Close the last due bucket and notify the inference consumer."""

from datetime import datetime, timedelta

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

    async def run_once(self, now: datetime | None = None) -> datetime:
        now = now if now is not None else utc_now()
        bucket = floor_bucket(now - timedelta(minutes=1))
        observations = await self._provider.aggregate_bucket(bucket)
        self._state.publish_bucket(bucket)
        await self._provider.clean_old_records(now)
        if observations and self._http is not None and self._state.fl_mode == "PUBLIC":
            await self._http.send_observations(observations)
        return bucket
