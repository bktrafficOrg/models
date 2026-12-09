from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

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


@pytest.mark.asyncio
async def test_ipv4_resolution() -> None:
    from edge_agent.src.network.http_client import HttpClient

    async def mock_getaddrinfo(*args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('127.0.0.1', 443))]

    with patch('socket.getaddrinfo', new=mock_getaddrinfo):
        client = HttpClient(Mock(), Mock())
        await client.get('http://example.com')

    assert client.session.get.assert_called_once_with('http://example.com')


@pytest.mark.asyncio
async def test_port_443_tls_sni() -> None:
    from edge_agent.src.network.http_client import HttpClient

    async def mock_connect(*args, **kwargs):
        return Mock()

    with patch('ssl.SSLError', new=mock_connect):
        client = HttpClient(Mock(), Mock())
        await client.get('https://example.com')

    assert client.session.get.assert_called_once_with('https://example.com')


@pytest.mark.asyncio
async def test_insecure_local_channels() -> None:
    from edge_agent.src.network.http_client import HttpClient

    client = HttpClient(Mock(), Mock())
    response = await client.get('http://localhost:3000')

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_ipv6_literal_handling() -> None:
    from edge_agent.src.network.http_client import HttpClient

    async def mock_getaddrinfo(*args, **kwargs):
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, '', ('::1', 443))]

    with patch('socket.getaddrinfo', new=mock_getaddrinfo):
        client = HttpClient(Mock(), Mock())
        await client.get('http://[::1]:443')

    assert client.session.get.assert_called_once_with('http://[::1]:443')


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
