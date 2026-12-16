from unittest.mock import AsyncMock

import grpc
import httpx
import pytest

from edge_agent.src.domain.models import Config, ObservationRecord, PredictionRecord, utc_now
from edge_agent.src.network.grpc_client import GrpcClient
from edge_agent.src.network.http_client import HttpClient
from edge_agent.src.network.lease import LeaseState


@pytest.mark.asyncio
async def test_rotated_token_is_used_across_control_plane_requests() -> None:
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="https://control.example")
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/topology"):
            return httpx.Response(304)
        if request.url.path.endswith("/metadata"):
            token = "first" if not request.headers["x-instance-id"] else "second"
            return httpx.Response(200, headers={"x-lease-token": token}, json={"flMode": "PUBLIC", "nodes": []})
        return httpx.Response(204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as session:
        client = HttpClient(config, session)
        await client.get_metadata()
        await client.pull_topology('"cached"')
        await client.get_metadata()
        await client.acknowledge_command("command", "COMPLETED")
        await client.report_training_metrics({})
        await client.report_local_training_metrics({})
        await client.release()
    assert requests[-1].method == "POST"
    assert requests[-1].url.path == "/api/agents/me/release"
    assert [request.headers["x-instance-id"] for request in requests] == [
        "", "first", "first", "second", "second", "second", "second",
    ]
    assert {request.headers["x-api-key"] for request in requests} == {"key"}


@pytest.mark.asyncio
async def test_conflict_backs_off_metadata_and_pauses_uploads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="https://control.example")
    requests: list[str] = []
    clock = 100.0
    blocked = True
    monkeypatch.setattr("edge_agent.src.network.lease.monotonic", lambda: clock)
    monkeypatch.setattr("edge_agent.src.network.lease.uniform", lambda *_: 1.0)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if blocked:
            return httpx.Response(409, headers={"Retry-After": "7"}, json={"code": "AGENT_LEASE_CONFLICT"})
        return httpx.Response(200, headers={"x-lease-token": "recovered"}, json={"flMode": "PUBLIC", "nodes": []})

    when = utc_now()
    observation = ObservationRecord(nodeId="road", observedSpeed=24, bucketStart=when, validUntil=when)
    forecast = PredictionRecord(
        nodeId="road", speedRatio=0.5, confidence=0.9, timestamp=when,
        generatedAt=when, modelVersion="model", freeFlowVersion=1,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as session:
        client = HttpClient(config, session)
        with pytest.raises(httpx.HTTPStatusError):
            await client.get_metadata()
        assert client.metadata_retry_delay == 7
        assert client.lease.token == ""
        with pytest.raises(httpx.RequestError):
            await client.get_metadata()
        await client.send_observations([observation])
        await client.send_predictions([forecast])
        assert requests == ["/api/agents/me/metadata"]
        assert "Pausing uploads and FL" in caplog.text

        clock += 7
        blocked = False
        await client.get_metadata()
        await client.send_observations([observation])
        await client.send_predictions([forecast])
        assert requests[-3:] == ["/api/agents/me/metadata", "/nodes/observations", "/nodes/submissions"]

        blocked = True
        with pytest.raises(httpx.HTTPStatusError):
            await client.acknowledge_command("command", "COMPLETED")
        assert client.metadata_retry_delay == 7
        assert client.lease.token == ""
        await client.send_observations([observation])
        assert requests[-1] == "/agents/agent/commands/command/ack"


def test_lease_fallback_is_exponential_and_ignores_stale_rejections(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("edge_agent.src.network.lease.monotonic", lambda: 100.0)
    monkeypatch.setattr("edge_agent.src.network.lease.uniform", lambda *_: 1.0)
    lease = LeaseState()
    lease.update("current", 90)
    lease.reject("previous")
    assert lease.token == "current"
    for token, delay in [("current", 2), ("", 4), ("", 8), ("", 15), ("", 15)]:
        lease.reject(token)
        assert lease.token == ""
        assert lease.retry_delay == delay
    lease.update("new", 90)
    assert lease.retry_delay == 0
    lease.reject("new")
    assert lease.retry_delay == 2


@pytest.mark.asyncio
async def test_grpc_lease_conflict_pauses_calls_until_new_token(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="https://control.example")
    lease = LeaseState()
    lease.update("first", 90)
    client = GrpcClient(config, lease)
    denied = grpc.aio.AioRpcError(
        grpc.StatusCode.PERMISSION_DENIED, (), (), "AGENT_LEASE_CONFLICT: lease expired",
    )
    get_status = AsyncMock(side_effect=[denied, object()])
    monkeypatch.setattr(client, "_stub", lambda: SimpleNamespace(GetRoundStatus=get_status))
    with pytest.raises(grpc.RpcError):
        await client.get_round_status("")
    assert lease.token == ""
    assert lease.retry_requested.is_set()
    with pytest.raises(RuntimeError, match="lease is unavailable"):
        await client.get_round_status("")
    assert get_status.await_count == 1

    lease.update("second", 90)
    await client.get_round_status("")
    assert [dict(call.kwargs["metadata"])["x-instance-id"] for call in get_status.await_args_list] == [
        "first", "second",
    ]
