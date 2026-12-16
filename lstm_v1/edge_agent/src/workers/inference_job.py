"""Generate and submit fresh predictions using the published model."""

import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from math import isfinite

import httpx
import torch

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
        self._edge_index = torch.tensor(topology.edge_index, dtype=torch.long)
        self._http = http
        self._confidence = confidence
        self._refresh_metadata = refresh_metadata
        self._clock = clock
        self._profile = profile
        self._record_predictions = record_predictions

    def set_topology(self, topology: Topology) -> None:
        self._topology = topology
        self._edge_index = torch.tensor(topology.edge_index, dtype=torch.long)

    async def run(self) -> None:
        while True:
            bucket = await self._state.queue.get()
            try:
                async with self._state.topology_lock:
                    await self.run_once(bucket)
            except Exception:
                _LOGGER.exception("Could not generate or submit predictions")
            finally:
                self._state.queue.task_done()

    async def run_once(self, bucket: datetime) -> list[PredictionRecord]:
        if self._state.model_lock.locked() or self._state.model is None:
            return []
        frames = await self._provider.load_frames(
            bucket - (self._profile.input_steps - 1) * self._profile.bucket, bucket,
            limit=self._profile.input_steps
        )
        if not frames or frames[-1].bucket_time != bucket:
            return []
        inputs = inference_features(frames, self._profile)
        if inputs is None or self._state.model_lock.locked():
            return []
        async with self._state.model_lock:
            model = self._state.model
            version = self._state.model_version
            if model is None:
                return []
            forecast = (await run_cpu(lambda: model.predict(inputs, self._edge_index)))[0]

        now = self._clock()
        current = frames[-1]
        records = []
        for index, node_id in self._topology.nodes.items():
            if not current.valid[index].item():
                continue
            for horizon in range(self._profile.output_steps):
                timestamp = bucket + (horizon + 1) * self._profile.bucket
                ratio = forecast[index, horizon].item()
                if timestamp > now and isfinite(ratio):
                    records.append(PredictionRecord(
                        nodeId=node_id, speedRatio=max(0.0, min(MAX_SPEED_RATIO, ratio)), confidence=self._confidence,
                        timestamp=timestamp, generatedAt=now, modelVersion=version,
                        freeFlowVersion=current.versions[index],
                        **({"modelId": self._profile.model_id, "originAt": bucket}
                           if self._profile.single_node else {}),
                    ))
        self._state.latest_predictions = records
        if records and self._record_predictions is not None:
            await self._record_predictions(records, bucket)
        if records and self._state.node_data_sharing_enabled:
            try:
                await self._http.send_predictions(records)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (400, 409, 422):
                    await self._refresh_metadata()
                raise
        return records
