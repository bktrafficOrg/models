from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import torch

from edge_agent.src.core.constants import BUCKET
from edge_agent.src.core.interfaces import BasePredictor, TrafficFrame
from edge_agent.src.core.runtime_state import RuntimeState
from edge_agent.src.domain.models import Config, PredictionRecord, Topology
from edge_agent.src.network import grpc_client
from edge_agent.src.network.http_client import HttpClient
from edge_agent.src.workers.aggregator_job import AggregatorJob
from edge_agent.src.workers.inference_job import InferenceJob

BUCKET_TIME = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_grpc_uses_nestjs_credentials_with_legacy_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "settings.yaml"
    path.write_text(
        "agent_id: yaml-agent\n"
        "agent_api_key: yaml-key\n"
        "grpc_agent_id: static-agent\n"
        "grpc_token: static-token\n"
        "nestjs_base_url: http://127.0.0.1:3000\n"
        "grpc_fl_server: '127.0.0.1:50051'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_ID", "nestjs-agent")
    monkeypatch.setenv("AGENT_API_KEY", "nestjs-key")
    monkeypatch.setenv("GRPC_AGENT_ID", "old-env-agent")
    monkeypatch.setenv("GRPC_TOKEN", "old-env-token")
    stub = AsyncMock()
    monkeypatch.setattr(grpc_client, "FederatedServiceStub", lambda _channel: stub)
    client = grpc_client.GrpcClient(Config.load(path))
    try:
        await client.get_round_status("fl-r0001")
    finally:
        await client.close()

    request = stub.GetRoundStatus.call_args.args[0]
    assert request.agent_id == "nestjs-agent"
    assert stub.GetRoundStatus.call_args.kwargs["metadata"] == (
        ("authorization", "Bearer nestjs-key"),
        ("x-agent-id", "nestjs-agent"),
    )


@pytest.mark.asyncio
async def test_aggregator_closes_due_bucket_and_queue_retains_latest() -> None:
    state = RuntimeState()
    provider = AsyncMock()
    job = AggregatorJob(provider, state)
    assert await job.run_once(BUCKET_TIME + timedelta(minutes=1)) == BUCKET_TIME
    assert await job.run_once(BUCKET_TIME + BUCKET + timedelta(minutes=1)) == BUCKET_TIME + BUCKET
    state.publish_bucket(BUCKET_TIME)
    assert state.queue.get_nowait() == BUCKET_TIME + BUCKET
    state.queue.task_done()
    await state.queue.join()
    assert provider.aggregate_bucket.await_count == 2


@pytest.mark.asyncio
async def test_inference_excludes_past_forecasts_and_skips_locked_model() -> None:
    state = RuntimeState()
    state.fl_mode = "PUBLIC"
    state.model_version = "fl-r0001"
    topology = Topology(nodes={0: "one", 1: "two"}, edge_index=([0], [1]))
    provider = AsyncMock()
    provider.load_frames.return_value = [TrafficFrame(
        BUCKET_TIME, torch.ones((2, 3)), torch.tensor([True, False]),
        torch.tensor([True, False]), (3, 1),
    )]
    class Predictor(BasePredictor):
        def predict(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            assert features.shape == (1, 2, 4, 3)
            return torch.full((1, 2, 6), 0.5)

    state.model = Predictor()
    http = AsyncMock()
    now = BUCKET_TIME + timedelta(minutes=16)
    job = InferenceJob(provider, state, topology, http, 0.5, AsyncMock(), clock=lambda: now)
    async with state.model_lock:
        assert await job.run_once(BUCKET_TIME) == []
    records = await job.run_once(BUCKET_TIME)
    assert len(records) == 5
    assert {record.node_id for record in records} == {"one"}
    assert all(record.timestamp > now and record.generated_at == now for record in records)
    assert all(record.free_flow_version == 3 for record in records)
    http.send_predictions.assert_awaited_once_with(records)
    state.fl_mode = "PRIVATE"
    http.send_predictions.reset_mock()
    assert await job.run_once(BUCKET_TIME) == records
    assert state.latest_predictions == records
    http.send_predictions.assert_not_awaited()


@pytest.mark.asyncio
async def test_http_batches_and_retries_identical_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config.load(Path(__file__).resolve().parents[1] / "config/settings.yaml")
    requests: list[httpx.Request] = []
    monkeypatch.setattr("edge_agent.src.network.http_client.asyncio.sleep", AsyncMock())

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(503 if len(requests) == 1 else 201)

    record = PredictionRecord(
        nodeId="one", speedRatio=0.5, confidence=0.5, timestamp=BUCKET_TIME + BUCKET,
        generatedAt=BUCKET_TIME, modelVersion="fl-r0001", freeFlowVersion=1,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as session:
        await HttpClient(config, session).send_predictions([record] * 101)
    assert len(requests) == 3
    assert requests[0].content == requests[1].content
    assert requests[2].content.count(b'"nodeId"') == 1
    assert requests[0].url.path == config.predictions_path
    assert requests[0].headers.get("x-api-key")
    assert all(request.headers["x-schema-version"] == "v1" for request in requests)


@pytest.mark.asyncio
async def test_training_policy_skips_grpc_and_deduplicates_standby(caplog) -> None:
    import grpc
    from edge_agent.src.workers.training_job import TrainingJob

    config = Config.load(Path(__file__).resolve().parents[1] / "config/settings.yaml")
    provider, transport = AsyncMock(), AsyncMock()
    state = RuntimeState()
    job = TrainingJob(
        provider, state, Topology(nodes={0: "one"}, edge_index=([], [])), transport, config,
        http=AsyncMock(),
    )
    with caplog.at_level("INFO"):
        await job.run_once()
        state.fl_mode = "PRIVATE"
        await job.run_once()
        await job.run_once()
        assert transport.mock_calls == []
        assert caplog.text.count("Running in PRIVATE mode") == 1

        state.fl_mode = "PUBLIC"
        transport.get_round_status.side_effect = grpc.aio.AioRpcError(
            grpc.StatusCode.PERMISSION_DENIED, grpc.aio.Metadata(), grpc.aio.Metadata(),
            details="FL_GRANT_PENDING: Awaiting admission",
        )
        await job.run_once()
        await job.run_once()
        assert transport.get_round_status.await_count == 2
        transport.download.assert_not_awaited()
        assert caplog.text.count("FL_GRANT_PENDING") == 1


@pytest.mark.asyncio
async def test_private_training_builds_a_local_model_without_grpc() -> None:
    from edge_agent.src.workers.training_job import TrainingJob

    config = Config.load(Path(__file__).resolve().parents[1] / "config/settings.yaml")
    config.local_training_epochs = 1
    provider, transport = AsyncMock(), AsyncMock()
    provider.load_frames.return_value = [
        TrafficFrame(
            BUCKET_TIME + index * BUCKET, torch.full((1, 3), 0.5),
            torch.tensor([True]), torch.tensor([True]), (1,),
        )
        for index in range(10)
    ]
    state = RuntimeState()
    state.fl_mode = "PRIVATE"
    job = TrainingJob(
        provider, state, Topology(nodes={0: "one"}, edge_index=([], [])), transport, config,
        http=AsyncMock(),
    )
    await job.run_once()
    assert state.model is not None
    assert state.model_version == "local"
    assert state.global_model_version == ""
    assert transport.mock_calls == []
