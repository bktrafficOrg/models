from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import socket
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
    client.lease.update("first-token", 90)
    try:
        await client.get_round_status("fl-r0001")
        client.lease.update("latest-token", 90)
        await client.get_round_status("fl-r0001")
    finally:
        await client.close()

    request = stub.GetRoundStatus.call_args.args[0]
    assert request.agent_id == "nestjs-agent"
    assert stub.GetRoundStatus.call_args.kwargs["metadata"] == (
        ("authorization", "Bearer nestjs-key"),
        ("x-agent-id", "nestjs-agent"),
        ("x-instance-id", "latest-token"),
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
@pytest.mark.parametrize(("mode", "share_node_data"), [("PUBLIC", None), ("PRIVATE", True)])
async def test_inference_excludes_past_forecasts_and_skips_locked_model(
    mode: str, share_node_data: bool | None,
) -> None:
    state = RuntimeState()
    state.fl_mode = mode
    state.share_node_data = share_node_data
    state.model_version = "fl-r0001"
    topology = Topology(nodes={0: "one", 1: "two"}, edge_index=([0], [1]))
    provider = AsyncMock()
    provider.load_frames.return_value = [TrafficFrame(
        BUCKET_TIME, torch.ones((2, 3)), torch.tensor([True, False]),
        torch.tensor([True, False]), (3, 1), torch.tensor([40.0, 0.0]),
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
    state.fl_mode = "PUBLIC"
    state.share_node_data = False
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
        client = HttpClient(config, session)
        client.lease.update("token", 90)
        await client.send_predictions([record] * 101)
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
    provider, transport, http = AsyncMock(), AsyncMock(), AsyncMock()
    provider.load_frames.return_value = [
        TrafficFrame(
            BUCKET_TIME + index * BUCKET, torch.full((1, 3), 0.5),
            torch.tensor([True]), torch.tensor([True]), (1,), torch.tensor([40.0]),
        )
        for index in range(80)
    ]
    state = RuntimeState()
    state.fl_mode = "PRIVATE"
    job = TrainingJob(
        provider, state, Topology(nodes={0: "one"}, edge_index=([], [])), transport, config,
        http=http,
    )
    frames = provider.load_frames.return_value
    provider.load_frames.return_value = frames[:-1]
    await job._run_local()
    assert state.model is None
    skipped = http.report_local_training_metrics.await_args.args[0]
    assert skipped["status"] == "skipped"
    assert skipped["samplesCount"] == skipped["epochs"] == 0
    assert skipped["trainedAt"].endswith("Z")

    provider.load_frames.return_value = frames
    await job._run_local()
    assert state.model is not None
    completed = http.report_local_training_metrics.await_args.args[0]
    assert completed["status"] == "completed"
    assert completed["samplesCount"] == 80
    assert completed["epochs"] == 1
    assert completed["baseModelVersion"] == "scratch"
    assert 0 <= completed["mae"] <= completed["rmse"]
    assert completed["trainLoss"] >= 0
    assert "valLoss" not in completed
    trained_model = state.model
    await job._run_local()
    assert state.model is trained_model
    assert state.model_version == "local"
    assert state.global_model_version == ""
    assert transport.mock_calls == []

    provider.load_training_checkpoint.return_value = (
        provider.save_training_checkpoint.await_args.args
    )
    restarted = RuntimeState()
    restarted_job = TrainingJob(
        provider, restarted, Topology(nodes={0: "one"}, edge_index=([], [])), transport, config,
        http=AsyncMock(),
    )
    await restarted_job.load_local_checkpoint()
    assert restarted.model_version == "local"
    assert restarted.model is not None
    await restarted_job._run_local()
    provider.save_training_checkpoint.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["not invited", "closed on download", "rejected update"])
async def test_cohort_skip_and_rejected_upload_wait_for_next_poll(scenario, monkeypatch) -> None:
    import grpc

    from edge_agent.src.domain.models import GlobalModel
    from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse, UploadResponse
    from edge_agent.src.workers import training_job

    provider, transport, http = AsyncMock(), AsyncMock(), AsyncMock()
    provider.has_submission.return_value = False
    provider.load_frames.return_value = [
        TrafficFrame(
            BUCKET_TIME + index * BUCKET, torch.full((1, 3), 0.5),
            torch.tensor([True]), torch.tensor([True]), (1,), torch.tensor([40.0]),
        )
        for index in range(10)
    ]
    transport.get_round_status.return_value = StatusResponse(
        round_id="1", state="COLLECTING", training_active=scenario != "not invited",
        target_model_version="fl-r0001", deadline_unix_ms=int((BUCKET_TIME + BUCKET).timestamp() * 1_000),
    )
    transport.download.return_value = GlobalModel(
        weights=b"base", model_version="fl-r0000", proximal_mu=0, learning_rate=0.01,
        local_epochs=1, batch_size=16,
    )
    if scenario == "closed on download":
        transport.download.side_effect = grpc.aio.AioRpcError(
            grpc.StatusCode.FAILED_PRECONDITION, (), (), "Agent is not selected for this round",
        )
    transport.upload.return_value = UploadResponse(accepted=False, message="Loss exceeds threshold")
    monkeypatch.setattr(training_job, "utc_now", lambda: BUCKET_TIME)
    monkeypatch.setattr(training_job, "_train", lambda *_: (Mock(), b"update", training_job.Evaluation(2, 1, 1, 1)))
    state = RuntimeState()
    state.fl_mode = "PUBLIC"
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="http://localhost")
    job = training_job.TrainingJob(
        provider, state, Topology(nodes={0: "one"}, edge_index=([], [])), transport, config, http=http,
    )

    await job.run_federated()
    assert transport.download.await_count == int(scenario != "not invited")
    assert transport.upload.await_count == int(scenario == "rejected update")
    if scenario == "rejected update":
        assert provider.log_training.await_args.args[-1] is False
    else:
        provider.log_training.assert_not_awaited()


@pytest.mark.asyncio
async def test_idle_public_poll_preserves_local_model_until_new_global_checkpoint() -> None:
    from edge_agent.src.domain.models import GlobalModel
    from edge_agent.src.models.architecture import LightweightTrafficLSTM
    from edge_agent.src.network.grpc_client import serialize_weights
    from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse
    from edge_agent.src.workers.training_job import TrainingJob

    config = Config.load(Path(__file__).resolve().parents[1] / "config/settings.yaml")
    provider, transport = AsyncMock(), AsyncMock()
    provider.load_frames.return_value = [
        TrafficFrame(
            BUCKET_TIME + index * BUCKET, torch.full((1, 3), 0.5),
            torch.tensor([True]), torch.tensor([True]), (1,), torch.tensor([40.0]),
        )
        for index in range(96)
    ]
    state = RuntimeState()
    state.fl_mode = "PUBLIC"
    state.model = LightweightTrafficLSTM()
    state.model_version = state.global_model_version = "fl-r9999"
    job = TrainingJob(
        provider, state, Topology(nodes={0: "one"}, edge_index=([], [])), transport, config,
        http=AsyncMock(),
    )

    transport.get_round_status.return_value = StatusResponse(
        state="IDLE", target_model_version="fl-r9999",
    )
    await job._run_local()
    await job.run_once()
    local_model = state.model
    assert state.model_version == "local"
    assert state.global_model_version == "fl-r9999"

    for version in ("fl-r9999", "fl-r9998"):
        transport.get_round_status.return_value.target_model_version = version
        await job.run_once()
        assert state.model is local_model
    transport.download.assert_not_awaited()

    transport.get_round_status.return_value.target_model_version = "fl-r10000"
    transport.download.return_value = GlobalModel(
        weights=serialize_weights(local_model.state_dict()), model_version="fl-r10000",
        proximal_mu=0.01, learning_rate=0.01, local_epochs=1, batch_size=16,
    )
    await job.run_once()
    transport.download.assert_awaited_once()
    assert state.model is not local_model
    assert state.model_version == state.global_model_version == "fl-r10000"


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", [
    "http://127.0.0.1",
    "https://example.com:443",
    "http://localhost:3000",
    "http://[::1]:443",
])
async def test_http_metadata_uses_configured_endpoint(base_url: str) -> None:
    config = Config(agent_id="edge/one", agent_api_key="test-key", nestjs_base_url=base_url)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url == httpx.URL(base_url + "/api/agents/me/metadata")
        assert request.url.raw_path == b"/api/agents/me/metadata"
        assert request.headers["x-api-key"] == "test-key"
        return httpx.Response(200, headers={"x-lease-token": "token"}, json={"flMode": "PRIVATE", "localTrainingEpochs": 7, "localTrainingCron": "15 4 * * *",
            "shareNodeData": True, "futureField": True, "nodes": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as session:
        metadata = await HttpClient(config, session).get_metadata()

    assert metadata.fl_mode == "PRIVATE"
    assert metadata.share_node_data is True
    assert metadata.local_training_epochs == 7
    assert metadata.local_training_cron == "15 4 * * *"
    assert metadata.nodes == []


@pytest.mark.asyncio
async def test_http_reports_local_training_to_authenticated_agent() -> None:
    config = Config(
        agent_id="edge/one", agent_api_key="test-key",
        nestjs_base_url="https://control.example", nestjs_auth="bearer",
    )
    report = {
        "status": "skipped", "samplesCount": 0, "epochs": 0,
        "baseModelVersion": "scratch", "trainedAt": "2026-01-01T00:00:00.000Z",
    }

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.raw_path == b"/api/agents/me/local-training-metrics"
        assert request.headers["x-api-key"] == "test-key"
        assert json.loads(request.content) == report
        return httpx.Response(204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as session:
        client = HttpClient(config, session)
        client.lease.update("token", 90)
        await client.report_local_training_metrics(report)


def test_grpc_443_resolves_ipv4_and_uses_tls_sni(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config(
        agent_id="agent", agent_api_key="key",
        nestjs_base_url="https://control.example",
        grpc_fl_server="fl.bktraffic.online:443", grpc_tls=False,
    )
    client = grpc_client.GrpcClient(config)
    requested_family: list[int] = []

    def resolve(_host: str, _port: int, family: int, _socktype: int):
        requested_family.append(family)
        return [(family, socket.SOCK_STREAM, 6, "", ("203.0.113.10", 443))]

    credentials = object()
    secure_channel = Mock(return_value=object())
    monkeypatch.delenv("GRPC_PREFER_IPV6", raising=False)
    monkeypatch.setattr(grpc_client.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(grpc_client.grpc, "ssl_channel_credentials", lambda: credentials)
    monkeypatch.setattr(grpc_client.grpc.aio, "secure_channel", secure_channel)

    channel = client._create_channel()

    assert channel is not None
    assert requested_family == [socket.AF_INET]
    args = secure_channel.call_args.args
    kwargs = secure_channel.call_args.kwargs
    assert args[0] == "203.0.113.10:443"
    assert ("grpc.ssl_target_name_override", "fl.bktraffic.online") in kwargs["options"]


def test_grpc_local_target_uses_ipv4_and_insecure_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config(
        agent_id="agent", agent_api_key="key",
        nestjs_base_url="https://control.example",
        grpc_fl_server="fl-server.internal:50051", grpc_tls=False,
    )
    client = grpc_client.GrpcClient(config)

    monkeypatch.delenv("GRPC_PREFER_IPV6", raising=False)
    monkeypatch.setattr(
        grpc_client.socket,
        "getaddrinfo",
        lambda _host, _port, family, _socktype: [
            (family, socket.SOCK_STREAM, 6, "", ("192.0.2.20", 50051))
        ],
    )
    insecure_channel = Mock(return_value=object())
    monkeypatch.setattr(grpc_client.grpc.aio, "insecure_channel", insecure_channel)

    assert client._create_channel() is not None
    assert insecure_channel.call_args.args[0] == "192.0.2.20:50051"


def test_grpc_ipv6_literal_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config(
        agent_id="agent", agent_api_key="key",
        nestjs_base_url="https://control.example",
        grpc_fl_server="[2001:db8::10]:50051", grpc_tls=False,
    )
    client = grpc_client.GrpcClient(config)
    resolve = Mock(side_effect=AssertionError("IPv6 literal must not be resolved"))
    monkeypatch.setattr(grpc_client.socket, "getaddrinfo", resolve)

    assert client._resolve_host("2001:db8::10", 50051) == "2001:db8::10"
    resolve.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "share_node_data", "uploads"), [
    ("PUBLIC", None, True),
    ("PRIVATE", None, False),
    ("PUBLIC", False, False),
    ("PRIVATE", True, True),
])
async def test_observation_upload_follows_node_sharing(
    mode: str, share_node_data: bool | None, uploads: bool,
) -> None:
    import json
    from edge_agent.src.domain.models import ObservationRecord

    provider = AsyncMock()
    provider.aggregate_bucket.return_value = [
        ObservationRecord(nodeId="segment", observedSpeed=22.5,
                          bucketStart=BUCKET_TIME - BUCKET, validUntil=BUCKET_TIME),
    ]
    state = RuntimeState()
    state.fl_mode = mode
    state.share_node_data = share_node_data
    config = Config(agent_id="agent", agent_api_key="secret", nestjs_base_url="https://example.test")
    requests = []

    def receive(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as session:
        client = HttpClient(config, session)
        client.lease.update("token", 90)
        job = AggregatorJob(provider, state, client)
        assert await job.run_once(BUCKET_TIME + timedelta(minutes=1)) == BUCKET_TIME
    if not uploads:
        assert not requests
    else:
        request, = requests
        assert request.url.path == "/nodes/observations"
        assert json.loads(request.content) == {"observations": [{
            "nodeId": "segment", "observedSpeed": 22.5,
            "bucketStart": "2026-01-01T09:45:00Z", "validUntil": "2026-01-01T10:00:00Z",
        }]}
