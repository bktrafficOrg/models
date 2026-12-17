from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import aiosqlite
import httpx
import pytest
import torch

from edge_agent.src.api.local_server import create_app
from edge_agent.src.core.constants import BUCKET
from edge_agent.src.domain.models import CameraPayload, Config, NodeMetadata, Topology
from edge_agent.src.providers.preprocessor import inference_features
from edge_agent.src.providers.sqlite_provider import SQLiteProvider

START = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
GRAPH = Topology(nodes={0: "one", 1: "two"}, edge_index=([0, 1], [1, 0]))


@pytest.mark.asyncio
async def test_named_topology_reopens_legacy_sqlite(tmp_path: Path) -> None:
    path = tmp_path / "traffic.db"
    async with SQLiteProvider(path, GRAPH, zone=ZoneInfo("UTC")):
        pass

    topology = Topology.model_validate_json(
        '{"nodes":{"0":{"id":"one","name":"North Road"},"1":"two"},'
        '"edge_index":[[0,1],[1,0]]}'
    )
    assert topology.nodes == GRAPH.nodes
    assert topology.edge_index == GRAPH.edge_index
    assert topology.node_records[0].name == "North Road"
    async with SQLiteProvider(path, topology, zone=ZoneInfo("UTC")):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", ["traffic_agg_5m", "lstm-v1", "other-model"])
async def test_v2_rejects_v1_database_before_changing_schema(tmp_path: Path, marker: str) -> None:
    from lstm_v1.edge_agent.src.providers.sqlite_provider import SQLiteProvider as V1SQLiteProvider

    path = tmp_path / "v1.db"
    async with V1SQLiteProvider(path, zone=ZoneInfo("UTC")):
        pass
    async with aiosqlite.connect(path) as db:
        if marker == "traffic_agg_5m":
            await db.execute("DROP TABLE traffic_database_metadata")
        else:
            await db.execute("DROP TABLE traffic_agg_5m")
            await db.execute("UPDATE traffic_database_metadata SET model_id = ? WHERE id = 1", (marker,))
        await db.commit()
        before = [row async for row in db.iterdump()]

    with pytest.raises(ValueError, match=f"{marker}.*gcn-lstm-v2"):
        async with SQLiteProvider(path, zone=ZoneInfo("UTC")):
            pytest.fail("V2 opened an incompatible SQLite volume")

    async with aiosqlite.connect(path) as db:
        assert [row async for row in db.iterdump()] == before


@pytest.mark.asyncio
async def test_training_log_migrates_and_deduplicates_rounds_per_server(tmp_path: Path) -> None:
    path = tmp_path / "traffic.db"
    async with aiosqlite.connect(path) as connection:
        await connection.executescript("""
            CREATE TABLE training_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                round_id INTEGER NOT NULL,
                deadline_unix_ms INTEGER NOT NULL,
                model_version TEXT NOT NULL,
                num_samples INTEGER NOT NULL,
                train_loss REAL NOT NULL,
                baseline_loss REAL NOT NULL,
                accepted INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (round_id, deadline_unix_ms)
            );
            INSERT INTO training_log VALUES (1, 7, 123, 'legacy', 10, 0.5, 1.0, 1, '2026-01-01');
        """)

    async with SQLiteProvider(path, zone=ZoneInfo("UTC")) as provider:
        assert await provider.has_submission(7, 123)
        for server_id in ("first", "second"):
            assert not await provider.has_submission(7, 123, server_id=server_id)
            await provider.log_training(7, 123, "rejected", 10, 1.5, 1.0, False, server_id=server_id)
            assert not await provider.has_submission(7, 123, server_id=server_id)
            await provider.log_training(7, 123, "model", 10, 0.5, 1.0, True, server_id=server_id)
            await provider.log_training(7, 123, "duplicate", 10, 0.5, 1.0, True, server_id=server_id)
            assert await provider.has_submission(7, 123, server_id=server_id)

    async with SQLiteProvider(path, zone=ZoneInfo("UTC")), aiosqlite.connect(path) as connection:
        async with connection.execute("SELECT server_id, model_version FROM training_log ORDER BY id") as cursor:
            assert list(await cursor.fetchall()) == [("", "legacy"), ("first", "model"), ("second", "model")]


def node(name: str, version: int = 1, speed: float = 50.0) -> NodeMetadata:
    return NodeMetadata(nodeId=name, freeFlowSpeed=speed, freeFlowVersion=version)


def camera(index: int, speed: float, ts: datetime) -> CameraPayload:
    return CameraPayload(node_idx=index, timestamp=ts, raw_speed=speed)


@pytest.mark.asyncio
async def test_resample_and_all_imputation_tiers(tmp_path: Path) -> None:
    path = tmp_path / "traffic.db"
    async with SQLiteProvider(path, GRAPH, zone=ZoneInfo("UTC")) as provider:
        await provider.sync_metadata([node("one"), node("two")])
        await provider.ingest(camera(0, 10.0, START - timedelta(minutes=10)))
        await provider.ingest(camera(0, 30.0, START - timedelta(minutes=2)))
        await provider.ingest(camera(1, 50.0, START))
        observed, = await provider.aggregate_bucket(START)
        assert observed.node_id == "one"
        assert observed.observed_speed == 20
        assert observed.bucket_start == START - BUCKET
        assert observed.valid_until == START
        for offset in (1, 2, 5):
            bucket = START + offset * BUCKET
            await provider.ingest(camera(1, 40.0, bucket - timedelta(minutes=5)))
            await provider.aggregate_bucket(bucket)
        assert await provider.aggregate_bucket(START + 6 * BUCKET) == []

        frames = await provider.load_frames(START, START + 6 * BUCKET)
        assert [frame.features[0, 0].item() for frame in frames] == pytest.approx(
            [0.4, 0.4, 0.8, 1.0, 1.0]
        )
        assert [frame.observed[0].item() for frame in frames] == [True, False, False, False, False]
        assert frames[0].observed.tolist() == [True, False]
        assert frames[-1].observed.tolist() == [False, False]

    async with aiosqlite.connect(path) as connection:
        async with connection.execute("PRAGMA journal_mode") as cursor:
            assert await cursor.fetchone() == ("wal",)


@pytest.mark.asyncio
async def test_version_change_invalidates_only_affected_node(tmp_path: Path) -> None:
    async with SQLiteProvider(tmp_path / "v.db", GRAPH, zone=ZoneInfo("UTC")) as provider:
        await provider.sync_metadata([node("one"), node("two")])
        for index in GRAPH.nodes:
            await provider.ingest(camera(index, 20.0, START - timedelta(minutes=1)))
        await provider.aggregate_bucket(START)
        await provider.ingest(camera(0, 10.0, START + timedelta(minutes=1)))
        await provider.sync_metadata([node("one", 2, speed=100.0)])
        await provider.sync_metadata([node("one", 1, speed=50.0)])
        await provider.ingest(camera(0, 40.0, START + timedelta(minutes=2)))
        await provider.aggregate_bucket(START + BUCKET)
        old, new = await provider.load_frames(START, START + BUCKET)
        assert old.valid.tolist() == [False, True]
        assert old.observed.tolist() == [False, True]
        assert new.features[0, 0].item() == pytest.approx(0.4)
        assert new.versions == (2, 1)
        assert inference_features([]) is None
        padded = inference_features([new])
        assert padded is not None and padded.shape == (1, 2, 4, 3)
        torch.testing.assert_close(padded[0, :, 0], padded[0, :, -1])


@pytest.mark.asyncio
async def test_camera_api_requires_metadata_and_clamps_ratio(tmp_path: Path) -> None:
    async with SQLiteProvider(tmp_path / "api.db", GRAPH, zone=ZoneInfo("UTC")) as provider:
        transport = httpx.ASGITransport(app=create_app(provider))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {"node_id": "one", "timestamp": START.isoformat(), "raw_speed": 90.0}
            assert (await client.get("/health")).status_code == 200
            assert (await client.post("/internal/traffic-data", json=payload)).status_code == 422
            await provider.sync_metadata([node("one")])
            response = await client.post("/internal/traffic-data", json=payload)
            assert response.status_code == 201
            assert response.json() == {"speed_ratio": 1.5}
            response = await client.post("/internal/traffic-data", json={**payload, "node_idx": 0})
            assert response.status_code == 422


def test_configuration_environment_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    current = Path(__file__).resolve().parents[1] / "config/settings.yaml"
    monkeypatch.setenv("LOCAL_INGEST_PORT", "8092")
    monkeypatch.setenv("LOCAL_TRAINING_EPOCHS", "8")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "edge.db"))
    monkeypatch.setenv("AGENT_API_KEY", "test-only")
    config = Config.load(current)
    assert config.local_ingest_port == 8092
    assert config.local_training_epochs == config.effective_local_training_epochs(None) == 8
    assert config.effective_local_training_epochs(7) == 7
    assert config.db_path == tmp_path / "edge.db"
    assert config.agent_api_key.get_secret_value() == "test-only"


def test_configuration_boots_without_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Config.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    monkeypatch.delenv("BACKEND_URL", raising=False)
    missing = tmp_path / "settings.yaml"
    with pytest.raises(ValueError, match="AGENT_ID, AGENT_API_KEY, NESTJS_BASE_URL"):
        Config.load(missing)
    monkeypatch.setenv("AGENT_ID", "agent")
    monkeypatch.setenv("AGENT_API_KEY", "test-only")
    monkeypatch.setenv("BACKEND_URL", "https://control.example")
    config = Config.load(missing)
    assert str(config.nestjs_base_url) == "https://control.example/"
    assert config.db_path == Path("/app/data/local_traffic.db")
    assert config.training_poll_seconds == config.metadata_sync_seconds == 30
    assert config.topology_poll_interval_sec == 300
    assert config.local_training_cron == "0 3 * * *"
    assert config.effective_local_training_epochs(None) == 5
    assert config.effective_local_training_epochs(7) == 7
    assert config.grpc_target(None) == ""
    assert config.grpc_target("dynamic:50051") == "dynamic:50051"

    monkeypatch.setenv("NESTJS_BASE_URL", "https://primary.example")
    monkeypatch.setenv("GRPC_FL_SERVER", "pinned:50051")
    monkeypatch.setenv("LOCAL_TRAINING_CRON", "15 4 * * mon-fri")
    config = Config.load(missing)
    assert str(config.nestjs_base_url) == "https://primary.example/"
    assert config.grpc_target("dynamic:50051") == "pinned:50051"
    assert config.local_training_cron == "15 4 * * mon-fri"


@pytest.mark.asyncio
async def test_training_checkpoint_and_watermark_survive_reopen(tmp_path: Path) -> None:
    path = tmp_path / "traffic.db"
    zone = ZoneInfo("UTC")
    checkpoint = (datetime(2026, 1, 1, tzinfo=zone), "local", "fl-r1", b"weights")
    async with SQLiteProvider(path, zone=zone) as provider:
        assert await provider.load_training_checkpoint() is None
        await provider.save_training_checkpoint(*checkpoint)
    async with SQLiteProvider(path, zone=zone) as provider:
        assert await provider.load_training_checkpoint() == checkpoint
        replacement = (checkpoint[0], "fl-r2", "fl-r2", b"global weights")
        await provider.save_training_checkpoint(*replacement)
        assert await provider.load_training_checkpoint() == replacement


@pytest.mark.asyncio
async def test_force_aggregate_materializes_open_bucket_and_rebuilds_it_after_close(tmp_path: Path) -> None:
    from edge_agent.src.core.runtime_state import RuntimeState
    from edge_agent.src.workers.aggregator_job import AggregatorJob

    async with SQLiteProvider(tmp_path / "traffic.db", GRAPH, zone=ZoneInfo("UTC")) as provider:
        await provider.sync_metadata([node("one"), node("two")])
        await provider.ingest(camera(0, 25, START - BUCKET))
        await provider.ingest(camera(0, 20, START))
        await provider.ingest(camera(0, 40, START + timedelta(minutes=9)))
        job = AggregatorJob(provider, RuntimeState())

        await job.force_aggregate(START + timedelta(minutes=5))
        closed, partial = await provider.load_frames(START, START + BUCKET)
        assert closed.observed.tolist() == [True, False]
        assert partial.observed.tolist() == [True, False]
        assert partial.features[0, 0].item() == pytest.approx(0.4)

        await job.force_aggregate(START + BUCKET + timedelta(minutes=1))
        _, finalized = await provider.load_frames(START, START + BUCKET)
        assert finalized.features[0, 0].item() == pytest.approx(0.6)
        assert await provider.list_unaggregated_buckets(START + BUCKET + timedelta(minutes=1)) == []
