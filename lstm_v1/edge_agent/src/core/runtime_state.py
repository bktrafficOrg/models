"""Model ownership and latest-only inference notifications."""

import asyncio
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING, Literal, TypeVar

from ..domain.models import PredictionRecord

if TYPE_CHECKING:
    from ..models.architecture import ResidualTrafficLSTM

T = TypeVar("T")


class RuntimeState:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[datetime] = asyncio.Queue(maxsize=1)
        self.model_lock = asyncio.Lock()
        self.topology_lock = asyncio.Lock()
        self.model: ResidualTrafficLSTM | None = None
        self.fl_mode: Literal["PUBLIC", "PRIVATE"] | None = None
        self.share_node_data: bool | None = None
        self.latest_predictions: list[PredictionRecord] = []
        self.model_version = ""
        self.global_model_version = ""

    @property
    def node_data_sharing_enabled(self) -> bool:
        if self.share_node_data is not None:
            return self.share_node_data
        return self.fl_mode == "PUBLIC"

    def publish_bucket(self, bucket_time: datetime) -> None:
        if self.queue.full():
            previous = self.queue.get_nowait()
            self.queue.task_done()
            bucket_time = max(previous, bucket_time)
        self.queue.put_nowait(bucket_time)


async def run_cpu(
    work: Callable[[], T], *, on_cancel: Callable[[], None] | None = None
) -> T:
    """Wait for CPU work to finish even when its awaiting worker is cancelled."""
    task = asyncio.create_task(asyncio.to_thread(work))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if on_cancel is not None:
            on_cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise
