from uuid import UUID

import httpx
import pytest

from edge_agent.src.domain.models import Config, ObservationRecord, PredictionRecord, utc_now
from edge_agent.src.network.http_client import HttpClient


@pytest.mark.asyncio
async def test_instance_header_is_shared_across_control_plane_requests() -> None:
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="https://control.example")
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/topology"):
            return httpx.Response(304)
        if request.url.path.endswith("/metadata"):
            return httpx.Response(200, json={"flMode": "PUBLIC", "nodes": []})
        return httpx.Response(204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as session:
        client = HttpClient(config, session)
        await client.get_metadata()
        await client.pull_topology('"cached"')
        await client.acknowledge_command("command", "COMPLETED")
        await client.report_training_metrics({})
        await client.report_local_training_metrics({})
        await HttpClient(config, session).release()
    assert requests[-1].method == "POST"
    assert requests[-1].url.path == "/api/agents/me/release"
    assert len({request.headers["x-instance-id"] for request in requests}) == 1
    assert UUID(requests[0].headers["x-instance-id"]).version == 4
    assert {request.headers["x-api-key"] for request in requests} == {"key"}


@pytest.mark.asyncio
async def test_conflict_backs_off_metadata_and_pauses_uploads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="https://control.example")
    requests: list[str] = []
    clock = 100.0
    blocked = True
    monkeypatch.setattr("edge_agent.src.network.http_client.monotonic", lambda: clock)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if blocked:
            return httpx.Response(409, json={"code": "AGENT_LEASE_CONFLICT"})
        return httpx.Response(200, json={"flMode": "PUBLIC", "nodes": []})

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
        assert client.metadata_retry_delay == 60
        with pytest.raises(httpx.HTTPStatusError):
            await client.get_metadata()
        await client.send_observations([observation])
        await client.send_predictions([forecast])
        assert requests == ["/api/agents/me/metadata"]
        assert "held by another active instance" in caplog.text

        clock += 60
        blocked = False
        await client.get_metadata()
        await client.send_observations([observation])
        await client.send_predictions([forecast])
        assert requests[-3:] == ["/api/agents/me/metadata", "/nodes/observations", "/nodes/submissions"]

        blocked = True
        with pytest.raises(httpx.HTTPStatusError):
            await client.acknowledge_command("command", "COMPLETED")
        assert client.metadata_retry_delay == 60
        await client.send_observations([observation])
        assert requests[-1] == "/agents/agent/commands/command/ack"
