import asyncio
import json
import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import httpx
import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from edge_agent.src.domain.models import Config, utc_now
from edge_agent.src.main import application
from edge_agent.src.network.grpc_client import GrpcClient
from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse
from edge_agent.src.workers.training_job import TrainingJob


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
    releases: list[str] = []
    instance_ids: set[str] = set()

    def node(node_id: str, speed: int) -> dict[str, object]:
        return {
            "id": node_id, "name": node_id, "coordinates": [[10.7, 106.6]],
            "freeFlowSpeed": speed, "freeFlowVersion": 1,
        }

    one, two = node("one", 50), node("two", 100)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-schema-version"] == "v1"
        instance_ids.add(request.headers["x-instance-id"])
        if offline:
            raise httpx.ConnectError("offline", request=request)
        if request.url.path == "/api/agents/me/release":
            assert request.method == "POST"
            assert request.headers["x-api-key"] == "test-key"
            releases.append(request.headers["x-instance-id"])
            return httpx.Response(204)
        if request.url.path != "/api/agents/me/topology":
            return httpx.Response(200, headers={"x-lease-token": "token"}, json={"flMode": "PRIVATE", "nodes": []})
        assert request.headers["x-api-key"] == "test-key"
        validator = request.headers.get("if-none-match")
        validators.append(validator)
        etag = f'"v{version}"'
        if validator == etag:
            return httpx.Response(304, headers={"ETag": etag})
        nodes = [one, two] if version == 1 else [two, one]
        return httpx.Response(200, headers={"ETag": etag}, json={
            "agentId": "test-agent", "schemaVersion": "v1", "flMode": "PRIVATE",
            "fl_servers": [], "nodes": dict(enumerate(nodes)), "edge_index": [[0], [1]],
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

    assert instance_ids == {"", "token"}
    assert releases == ["token"]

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


@pytest.mark.asyncio
async def test_fl_server_polling_continues_after_failure_and_applies_removals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    config = Config(
        agent_id="agent", agent_api_key="key", nestjs_base_url="https://control.example",
        grpc_fl_server="legacy:50051", db_path=tmp_path / "traffic.db",
        topology_poll_interval_sec=1, training_poll_seconds=1, http_retries=0,
    )
    first = {"id": "first", "name": "First", "grpc_addr": "first:443"}
    second = {"id": "second", "name": "Second", "grpc_addr": "second:443"}
    advertised = [first, second]
    version = 1
    attempts: list[str] = []
    fallback_seen = asyncio.Event()
    metadata_status = 200
    remote_epochs = 7
    remote_cron = "15 3 * * *"
    auto_local_train_enabled = None
    scheduler = AsyncIOScheduler()
    monkeypatch.setattr("edge_agent.src.main.AsyncIOScheduler", lambda **_: scheduler)
    fallback_polls: list[tuple[int, int, list[str]]] = []
    real_client = httpx.AsyncClient

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/agents/me/topology":
            return httpx.Response(metadata_status, headers={"x-lease-token": "token"}, json={
                "flMode": "PUBLIC", "localTrainingEpochs": remote_epochs,
                "localTrainingCron": remote_cron, "nodes": [],
                **({} if auto_local_train_enabled is None else {
                    "autoLocalTrainEnabled": auto_local_train_enabled,
                }),
            })
        etag = f'"v{version}"'
        if request.headers.get("if-none-match") == etag:
            return httpx.Response(304, headers={"ETag": etag})
        return httpx.Response(200, headers={"ETag": etag}, json={
            "agentId": "agent", "schemaVersion": "v1", "flMode": "PUBLIC",
            "flServerAddr": "legacy:50051", "fl_servers": advertised,
            "futureField": True,
            "nodes": {"0": {
                "id": "node", "coordinates": [], "freeFlowSpeed": 50, "freeFlowVersion": 1,
            }},
            "edge_index": [[], []],
        })

    async def get_status(client: GrpcClient, _version: str) -> StatusResponse:
        attempts.append(client._target)
        if client._target == first["grpc_addr"]:
            raise RuntimeError("simulated gRPC failure")
        assert client._target == second["grpc_addr"]
        return StatusResponse(state="IDLE", training_active=False)

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda: real_client(transport=httpx.MockTransport(respond))
    )
    monkeypatch.setattr(GrpcClient, "get_round_status", get_status)

    async def run_local(_job: TrainingJob) -> None:
        fallback_polls.append((metadata_status, _job._local_epochs, attempts.copy()))
        fallback_seen.set()

    monkeypatch.setattr(TrainingJob, "_run_local", run_local)
    logger = logging.getLogger("edge_agent.src.main")
    cache = tmp_path / "topology_cache.json"
    app = application(config)
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        async with app.router.lifespan_context(app):
            for _ in range(100):
                if len(attempts) >= 2:
                    break
                await asyncio.sleep(0.01)
            assert not fallback_seen.is_set()
            assert str(scheduler.get_job("local_training_cron").trigger.fields[-2]) == "15"
            scheduler.modify_job("local_training_cron", next_run_time=utc_now())
            await asyncio.wait_for(fallback_seen.wait(), timeout=5)
            assert fallback_polls[0] == (200, 7, ["first:443", "second:443"])
            assert "FL sync failed for server first at first:443" in caplog.text
            assert "Contacting FL server second at second:443" in caplog.text
            assert json.loads(cache.read_bytes())["topology"]["fl_servers"] == advertised

            metadata_status = 503
            await asyncio.sleep(1.1)
            fallback_seen.clear()
            scheduler.modify_job("local_training_cron", next_run_time=utc_now())
            await asyncio.wait_for(fallback_seen.wait(), timeout=5)
            assert fallback_polls[-1] == (503, 7, ["first:443", "second:443"])

            advertised = []
            version = 2
            for _ in range(100):
                if json.loads(cache.read_bytes())["topology"]["fl_servers"] == []:
                    break
                await asyncio.sleep(0.05)
            assert json.loads(cache.read_bytes())["topology"]["fl_servers"] == []
            metadata_status = 200
            remote_epochs = 9
            auto_local_train_enabled = False
            remote_cron = "30 4 * * *"
            for _ in range(100):
                if str(scheduler.get_job("local_training_cron").trigger.fields[-2]) == "30":
                    break
                await asyncio.sleep(0.02)
            job = scheduler.get_job("local_training_cron")
            assert str(job.trigger.fields[-2]) == "30"
            assert job.next_run_time is None
            assert "Automatic local training cron paused" in caplog.text

            auto_local_train_enabled = True
            for _ in range(100):
                if scheduler.get_job("local_training_cron").next_run_time is not None:
                    break
                await asyncio.sleep(0.02)
            assert scheduler.get_job("local_training_cron").next_run_time is not None
            assert "Automatic local training cron resumed" in caplog.text
            fallback_seen.clear()
            scheduler.modify_job("local_training_cron", next_run_time=utc_now())
            await asyncio.wait_for(fallback_seen.wait(), timeout=5)
            assert fallback_polls[-1] == (200, 9, ["first:443", "second:443"])
