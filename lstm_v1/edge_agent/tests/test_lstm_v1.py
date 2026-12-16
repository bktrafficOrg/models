from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
import torch

from edge_agent.src.core.model_profiles import V1
from edge_agent.src.core.runtime_state import RuntimeState
from edge_agent.src.domain.models import CameraPayload, NodeMetadata, PredictionRecord, Topology
from edge_agent.src.models.architecture import ResidualTrafficLSTM
from edge_agent.src.providers.preprocessor import inference_features, training_windows
from edge_agent.src.providers.sqlite_provider import SQLiteProvider
from edge_agent.src.workers.inference_job import InferenceJob


def test_lstm_v1_starts_at_persistence_and_has_no_graph_weights() -> None:
    model = ResidualTrafficLSTM()
    assert model.lstm.num_layers == 2
    assert model.lstm.hidden_size == 32
    assert all(key.startswith(("lstm.", "head.")) for key in model.state_dict())
    inputs = torch.rand(2, 12, 3)
    assert torch.equal(model(inputs), inputs[:, -1, :1].expand(-1, 12))


@pytest.mark.asyncio
async def test_v1_uses_closed_five_minute_frames_and_measured_drift(tmp_path) -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    async with SQLiteProvider(tmp_path / "traffic.db", topology, zone=ZoneInfo("UTC")) as provider:
        await provider.sync_metadata([NodeMetadata(nodeId="road", freeFlowSpeed=40, freeFlowVersion=1)])
        for index in range(24):
            bucket_start = start + index * V1.bucket
            await provider.ingest(CameraPayload(
                node_idx=0, timestamp=bucket_start + timedelta(minutes=1), raw_speed=32,
            ))
            assert bucket_start + V1.bucket in await provider.list_unaggregated_buckets(bucket_start + V1.bucket)
            observation, = await provider.aggregate_bucket(bucket_start + V1.bucket)
            assert observation.bucket_start == bucket_start
            assert observation.valid_until - observation.bucket_start == V1.bucket

        origin = start + 12 * V1.bucket
        end = start + 24 * V1.bucket
        frames = await provider.load_frames(start, end)
        inputs = inference_features(frames[:12], V1)
        assert inputs is not None and inputs.shape == (1, 1, 12, 3)
        windows = training_windows(frames, V1)
        assert windows is not None and windows.targets.shape == (1, 1, 12)
        state = RuntimeState()
        state.fl_mode = "PRIVATE"
        state.model = ResidualTrafficLSTM().eval()
        state.model_version = "persistence"
        http = AsyncMock()
        inference = InferenceJob(
            provider, state, topology, http, 0.5, AsyncMock(), profile=V1,
            clock=lambda: origin + timedelta(minutes=1),
        )
        predictions = await inference.run_once(origin)
        assert [row.timestamp for row in predictions] == [origin + step * V1.bucket for step in range(1, 13)]
        assert all(row.origin_at == origin and row.model_id == "lstm-v1" for row in predictions)
        http.send_predictions.assert_not_awaited()
        await provider.record_drift_predictions([
            PredictionRecord(nodeId="road", speedRatio=0.1, confidence=0.5, timestamp=origin + V1.bucket,
                             generatedAt=origin, modelVersion="candidate", freeFlowVersion=1),
        ], origin)
        assert not await provider.evaluate_drift("road", "candidate", end, threshold=12, min_samples=1)
        assert await provider.evaluate_drift(
            "road", "candidate", end + timedelta(hours=1), threshold=12, min_samples=1,
        )
        assert not await provider.evaluate_drift(
            "road", "candidate", end + timedelta(hours=2), threshold=12, min_samples=1,
        )
