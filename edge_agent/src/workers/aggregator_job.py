"""Close the last due bucket and notify the inference consumer."""

from datetime import datetime, timedelta

from ..core.interfaces import BaseDataProvider
from ..core.runtime_state import RuntimeState
from ..domain.models import utc_now
from ..providers.preprocessor import floor_bucket


class AggregatorJob:
    def __init__(self, provider: BaseDataProvider, state: RuntimeState) -> None:
        self._provider = provider
        self._state = state

    async def run_once(self, now: datetime | None = None) -> datetime:
        now = now if now is not None else utc_now()
        bucket = floor_bucket(now - timedelta(minutes=1))
        await self._provider.aggregate_bucket(bucket)
        self._state.publish_bucket(bucket)
        await self._provider.clean_old_records(now)
        return bucket
