import asyncio
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import httpx
import pytest

from edge_agent.src.domain.models import Config, utc_now
from edge_agent.src.main import application


@pytest.mark.asyncio
async def test_topology_pull_revalidates_updates_and_restarts_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Config(
        agent_id="test-agent", agent_api_key="test-key",
        nestjs_base_url="https://control.example", grpc_fl_server="localhost:50051",
        db_path=tmp_path / "local_traffic.db", topology_poll_interval_sec=1,
        http_retries=0,
    )
    real_client = httpx.AsyncClient
    version = 1
    offline = False
    validators: list[str | None] = []

    def node(node_id: str, speed: int) -> dict[str, object]:
        return {
            "id": node_id, "name": node_id, "coordinates": [[10.7, 106.6]],
            "freeFlowSpeed": speed, "freeFlowVersion": 1,
        }

    one, two = node("one", 50), node("two", 100)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-schema-version"] == "v1"
        if offline:
            raise httpx.ConnectError("offline", request=request)
        if request.url.path != "/api/agents/me/topology":
            return httpx.Response(200, json={"flMode": "PRIVATE", "nodes": []})
        assert request.headers["x-api-key"] == "test-key"
        validator = request.headers.get("if-none-match")
        validators.append(validator)
        etag = f'"v{version}"'
        if validator == etag:
            return httpx.Response(304, headers={"ETag": etag})
        nodes = [one, two] if version == 1 else [two, one]
        return httpx.Response(200, headers={"ETag": etag}, json={
            "agentId": "test-agent", "schemaVersion": "v1", "flMode": "PRIVATE",
            "flServerAddr": None, "nodes": dict(enumerate(nodes)), "edge_index": [[0], [1]],
        })

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda: real_client(transport=httpx.MockTransport(respond))
    )

    async def ingest(client: httpx.AsyncClient) -> float:
        response = await client.post("/internal/traffic-data", json={
            "node_idx": 0, "timestamp": utc_now().isoformat(), "raw_speed": 25,
        })
        assert response.status_code == 201
        return response.json()["speed_ratio"]

    async def wait_for(predicate: Callable[[], bool]) -> None:
        for _ in range(100):
            if predicate():
                return
            await asyncio.sleep(0.05)
        pytest.fail("Topology poll did not reach the expected state")

    cache = tmp_path / "topology_cache.json"
    app = application(config)
    async with app.router.lifespan_context(app):
        async with real_client(transport=httpx.ASGITransport(app), base_url="http://edge") as client:
            assert await ingest(client) == 0.5
            cached_at = cache.stat().st_mtime_ns
            await wait_for(lambda: len(validators) >= 2)
            assert validators[:2] == [None, '"v1"']
            assert cache.stat().st_mtime_ns == cached_at

            version = 2
            await wait_for(lambda: json.loads(cache.read_bytes())["etag"] == '"v2"')
            assert await ingest(client) == 0.25

    with closing(sqlite3.connect(config.db_path)) as db:
        observations = db.execute(
            "SELECT node_id, raw_speed FROM traffic_raw_1m JOIN node_meta USING (node_idx) ORDER BY id"
        ).fetchall()
        assert observations == [("one", 25), ("two", 25)]

    offline = True
    app = application(config)
    async with app.router.lifespan_context(app):
        async with real_client(transport=httpx.ASGITransport(app), base_url="http://edge") as client:
            assert await ingest(client) == 0.25
