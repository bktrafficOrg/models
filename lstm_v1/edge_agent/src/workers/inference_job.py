"""Generate and submit fresh predictions using the published model."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from math import isfinite

import httpx

from ..core.constants import MAX_SPEED_RATIO
from ..core.model_profiles import ModelProfile, V1
from ..core.interfaces import BaseDataProvider
from ..core.runtime_state import RuntimeState, run_cpu
from ..domain.models import PredictionRecord, Topology, utc_now
from ..network.http_client import HttpClient
from ..providers.preprocessor import inference_features

_LOGGER = logging.getLogger(__name__)


class InferenceJob:
    def __init__(
        self, provider: BaseDataProvider, state: RuntimeState, topology: Topology,
        http: HttpClient, confidence: float, refresh_metadata: Callable[[], Awaitable[None]],
        *, clock: Callable[[], datetime] = utc_now, profile: ModelProfile = V1,
        record_predictions: Callable[[list[PredictionRecord], datetime], Awaitable[None]] | None = None
    ) -> None:
        self._provider = provider
        self._state = state
        self._topology = topology
        self._http = http
        self._confidence = confidence
        self._refresh_metadata = refresh_metadata
        self._clock = clock
        self._profile = profile
        self._record_predictions = record_predictions
        self._uploads: asyncio.Queue[tuple[Topology, list[PredictionRecord]]] = asyncio.Queue(maxsize=1)

    def set_topology(self, topology: Topology) -> None:
        self._topology = topology

    async def run(self) -> None:
        while True:
            bucket = await self._state.queue.get()
            try:
                await self.run_once(bucket)
            except Exception:
                _LOGGER.exception("Could not generate or submit predictions")
            finally:
                self._state.queue.task_done()

    async def run_once(self, bucket: datetime) -> list[PredictionRecord]:
        async with self._state.topology_lock:
            topology = self._topology
            model, version = self._state.model, self._state.model_version
        if model is None:
            return []
        frames = await self._provider.load_frames(
            bucket - (self._profile.input_steps - 1) * self._profile.bucket, bucket,
            limit=self._profile.input_steps,
        )
        if not frames or frames[-1].bucket_time != bucket:
            return []
        inputs = inference_features(frames, self._profile)
        if inputs is None:
            return []

        forecast = (await run_cpu(lambda: model.predict_kmh(inputs)))[0]
        if topology is not self._topology:
            return []

        now = self._clock()
        current = frames[-1]
        records = []
        for index, node_id in topology.nodes.items():
            if not current.valid[index].item():
                continue
            for horizon in range(self._profile.output_steps):
                timestamp = bucket + (horizon + 1) * self._profile.bucket
                speed = forecast[index, horizon].item()
                free_flow = current.free_flow_speeds[index].item()
                if timestamp > now and isfinite(speed):
                    speed = max(0.0, speed)
                    ratio = speed / free_flow if free_flow > 0 else 0.0
                    records.append(PredictionRecord(
                        nodeId=node_id, speedKmh=speed, speedRatio=max(0.0, min(MAX_SPEED_RATIO, ratio)), confidence=self._confidence,
                        timestamp=timestamp, generatedAt=now, modelVersion=version,
                        freeFlowVersion=current.versions[index],
                        **({"modelId": self._profile.model_id, "originAt": bucket}
                           if self._profile.single_node else {}),
                    ))
        self._state.latest_predictions = records
        if records and self._record_predictions is not None:
            await self._record_predictions(records, bucket)
        if (records and self._state.node_data_sharing_enabled
                and all(frame_speed > 0 for frame_speed in current.free_flow_speeds.tolist())):
            if self._uploads.full():
                self._uploads.get_nowait()
                self._uploads.task_done()
            self._uploads.put_nowait((topology, records))
        return records

    async def upload_predictions(self) -> None:
        while True:
            topology, records = await self._uploads.get()
            try:
                if topology is not self._topology or not self._state.node_data_sharing_enabled:
                    continue
                now = self._clock()
                await self._http.send_predictions([record for record in records if record.timestamp > now])
            except httpx.HTTPStatusError as exc:
                _LOGGER.warning("Could not submit predictions: %s", exc)
                if exc.response.status_code in (400, 409, 422):
                    try:
                        await self._refresh_metadata()
                    except (httpx.HTTPError, ValueError):
                        _LOGGER.warning("Could not refresh metadata after forecast upload")
            except httpx.HTTPError as exc:
                _LOGGER.warning("Could not submit predictions: %s", exc)
            finally:
                self._uploads.task_done()
