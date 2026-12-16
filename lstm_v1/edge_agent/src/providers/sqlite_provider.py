"""Transactional local traffic storage and bucket materialization."""

import asyncio
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiosqlite
import torch

from ..core.constants import FORWARD_FILL_STEPS, MAX_SPEED_RATIO
from ..core.model_profiles import V1
from ..core.interfaces import BaseDataProvider, TrafficFrame
from ..core.runtime_state import run_cpu
from ..domain.models import CameraPayload, NodeMetadata, ObservationRecord, PredictionRecord, Topology, utc_now
from .preprocessor import clock_features, fill_speed, floor_bucket, latest_closed_bucket

_SCHEMA = """
CREATE TABLE IF NOT EXISTS local_training_checkpoint_v1 (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    bucket_time TEXT NOT NULL,
    model_version TEXT NOT NULL,
    base_version TEXT NOT NULL,
    weights BLOB NOT NULL,
    node_id TEXT
);
CREATE TABLE IF NOT EXISTS node_meta (
    node_idx INTEGER PRIMARY KEY,
    node_id TEXT UNIQUE NOT NULL,
    free_flow_speed REAL,
    free_flow_version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traffic_raw_1m (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    node_idx INTEGER NOT NULL REFERENCES node_meta(node_idx),
    raw_speed REAL NOT NULL,
    speed_ratio REAL NOT NULL,
    free_flow_version INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS traffic_raw_time_node ON traffic_raw_1m(recorded_at, node_idx);
CREATE TABLE IF NOT EXISTS partial_aggregation_buckets_v1 (
    bucket_time TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS traffic_agg_5m (
    bucket_time TEXT NOT NULL,
    node_idx INTEGER NOT NULL REFERENCES node_meta(node_idx),
    speed_ratio REAL NOT NULL,
    hour_sin REAL NOT NULL,
    hour_cos REAL NOT NULL,
    free_flow_version INTEGER NOT NULL,
    is_imputed INTEGER NOT NULL DEFAULT 0,
    is_valid INTEGER NOT NULL DEFAULT 1,
    observed_speed REAL,
    observation_pending INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (bucket_time, node_idx)
);
"""

_TRAINING_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS training_log_v1 (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    server_id TEXT NOT NULL DEFAULT '',
    round_id INTEGER NOT NULL,
    deadline_unix_ms INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    num_samples INTEGER NOT NULL,
    train_loss REAL NOT NULL,
    baseline_loss REAL NOT NULL,
    accepted INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (server_id, round_id, deadline_unix_ms)
);
"""


_DRIFT_SCHEMA = """
CREATE TABLE IF NOT EXISTS drift_predictions (
    node_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    origin_at TEXT NOT NULL,
    target_end TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    speed_ratio REAL NOT NULL,
    free_flow_version INTEGER NOT NULL,
    speed_kmh REAL,
    PRIMARY KEY (node_id, model_version, origin_at, target_end)
);
CREATE INDEX IF NOT EXISTS drift_predictions_target ON drift_predictions(target_end);
CREATE TABLE IF NOT EXISTS drift_horizon_state (
    node_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    evaluated_at TEXT NOT NULL,
    consecutive INTEGER NOT NULL,
    last_attempt_at TEXT,
    PRIMARY KEY (node_id, model_version, horizon)
);
"""

_LEGACY_V1_TABLES = {"node_meta", "traffic_raw_1m", "traffic_agg_5m", "local_training_checkpoint_v1"}
_V2_TABLES = {"traffic_agg_15m", "local_training_checkpoint", "partial_aggregation_buckets", "training_log"}

def _utc_text(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("a timezone-aware timestamp is required")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


class SQLiteProvider(BaseDataProvider):
    def __init__(
        self, path: Path, topology: Topology | None = None, *, zone: ZoneInfo,
        raw_retention_days: int = 3, aggregate_retention_days: int = 14
    ) -> None:
        self.profile = V1
        self._path = path
        self._topology = topology
        self._zone = zone
        self._raw_retention = timedelta(days=raw_retention_days)
        self._agg_retention = timedelta(days=aggregate_retention_days)
        self._connection: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()
        self._indices: dict[str, int] = {}
        self._active_indices: set[int] = set()

    async def __aenter__(self) -> "SQLiteProvider":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = await aiosqlite.connect(self._path, timeout=5)
        self._connection.row_factory = aiosqlite.Row
        try:
            await self._verify_database_model()
            await self._connection.executescript(
                "PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON;"
                + _SCHEMA + _TRAINING_LOG_SCHEMA
                + _DRIFT_SCHEMA
            )
            async with self._transaction() as db:
                for table, column, sql_type in (
                    ("drift_predictions", "speed_kmh", "REAL"),
                    ("local_training_checkpoint_v1", "node_id", "TEXT"),
                    ("traffic_agg_5m", "observation_pending", "INTEGER NOT NULL DEFAULT 0"),
                ):
                    columns = await self._rows(db, f"PRAGMA table_info({table})")
                    if column not in {record[1] for record in columns}:
                        await db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
            if self._topology is not None:
                await self.apply_topology(self._topology)
        except BaseException:
            await self._connection.close()
            self._connection = None
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        async with self._lock:
            if self._connection is not None:
                await self._connection.close()
                self._connection = None

    @property
    def _db(self) -> aiosqlite.Connection:
        if self._connection is None:
            raise RuntimeError("SQLiteProvider is closed")
        return self._connection

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        async with self._lock:
            db = self._db
            try:
                await db.execute("BEGIN IMMEDIATE")
                yield db
                await db.commit()
            except BaseException:
                await db.rollback()
                raise

    @staticmethod
    async def _rows(
        db: aiosqlite.Connection, query: str, parameters: Iterable[Any] = ()
    ) -> list[aiosqlite.Row]:
        async with db.execute(query, tuple(parameters)) as cursor:
            return list(await cursor.fetchall())

    async def _verify_database_model(self) -> None:
        async with self._transaction() as db:
            tables = {row[0] for row in await self._rows(
                db, "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT GLOB 'sqlite_*'",
            )}
            if tables & _V2_TABLES:
                raise ValueError(f"{self._path}: contains gcn-lstm-v2 tables; expected {V1.model_id}")
            if "traffic_database_metadata" in tables:
                rows = await self._rows(db, "SELECT model_id FROM traffic_database_metadata WHERE id = 1")
                model_id = rows[0][0] if rows else None
                if model_id != V1.model_id:
                    raise ValueError(f"{self._path}: database model is {model_id!r}; expected {V1.model_id}")
                return
            if tables and not _LEGACY_V1_TABLES <= tables:
                raise ValueError(f"{self._path}: cannot identify database as {V1.model_id}")
            await db.execute("""
                CREATE TABLE traffic_database_metadata (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    model_id TEXT NOT NULL
                )
            """)
            await db.execute(
                "INSERT INTO traffic_database_metadata (id, model_id) VALUES (1, ?)", (V1.model_id,),
            )

    async def apply_topology(
        self, topology: Topology, metadata: Iterable[NodeMetadata] = (),
    ) -> None:
        indices = {node: index for index, node in topology.nodes.items()}
        async with self._transaction() as db:
            stored = await self._rows(db, "SELECT node_idx, node_id FROM node_meta")
            temporary = min((row[0] for row in stored), default=0)
            temporary = min(temporary, 0) - 1
            moved: dict[str, int] = {}
            await db.execute("PRAGMA defer_foreign_keys=ON")
            for old_index, node_id in stored:
                new_index = indices.get(node_id)
                if old_index == new_index or (old_index < 0 and new_index is None):
                    continue
                await self._move_node(db, old_index, temporary)
                moved[node_id] = temporary
                temporary -= 1

            for node_id, index in indices.items():
                if node_id in moved:
                    await self._move_node(db, moved[node_id], index)
            await db.executemany(
                "INSERT OR IGNORE INTO node_meta(node_idx,node_id,updated_at) VALUES (?,?,?)",
                [(index, node_id, _utc_text(utc_now())) for node_id, index in indices.items()],
            )
            await self._sync_metadata(db, indices, metadata)

        self._topology = topology
        self._indices = indices
        self._active_indices = set(indices.values())

    @staticmethod
    async def _move_node(db: aiosqlite.Connection, source: int, target: int) -> None:
        for table in ("traffic_raw_1m", "traffic_agg_5m", "node_meta"):
            await db.execute(
                f"UPDATE {table} SET node_idx = ? WHERE node_idx = ?", (target, source)
            )

    async def sync_metadata(self, nodes: list[NodeMetadata]) -> None:
        async with self._transaction() as db:
            await self._sync_metadata(db, self._indices, nodes)

    @staticmethod
    async def _sync_metadata(
        db: aiosqlite.Connection, indices: dict[str, int], nodes: Iterable[NodeMetadata]
    ) -> None:
        sync_time = _utc_text(utc_now())
        for node in nodes:
            index = indices.get(node.node_id)
            if index is None:
                continue
            await db.execute(
                """UPDATE node_meta SET free_flow_speed = ?, free_flow_version = ?, updated_at = ?
                   WHERE node_idx = ? AND free_flow_version <= ?
                   AND (free_flow_version <> ? OR free_flow_speed IS NOT ?)""",
                (node.free_flow_speed, node.free_flow_version, sync_time, index,
                 node.free_flow_version, node.free_flow_version, node.free_flow_speed),
            )

    async def ingest(self, payload: CameraPayload) -> float | None:
        async with self._transaction() as db:
            index = payload.node_idx if payload.node_idx is not None else self._indices.get(
                payload.node_id or ""
            )
            if index not in self._active_indices:
                raise ValueError("Node is not present in the active topology")
            row = (await self._rows(
                db, "SELECT free_flow_speed, free_flow_version FROM node_meta WHERE node_idx = ?",
                (index,),
            ))[0]
            speed, version = row
            ratio = min(payload.raw_speed / speed, MAX_SPEED_RATIO) if speed and speed > 0 else None
            await db.execute(
                """INSERT INTO traffic_raw_1m
                   (recorded_at,node_idx,raw_speed,speed_ratio,free_flow_version) VALUES (?,?,?,?,?)""",
                (_utc_text(payload.timestamp), index, payload.raw_speed, ratio or 0.0, version),
            )
        return ratio

    async def list_unaggregated_buckets(self, now: datetime) -> list[datetime]:
        cutoff = latest_closed_bucket(now)
        async with self._lock:
            rows = await self._rows(self._db, """
                WITH raw_buckets AS (
                    SELECT DISTINCT r.node_idx,
                        strftime('%Y-%m-%dT%H:%M:%S',
                            (unixepoch(substr(r.recorded_at, 1, 19)) / ? + 1) * ?,
                            'unixepoch') || '.000000+00:00' AS bucket_time
                    FROM traffic_raw_1m r
                    WHERE r.node_idx >= 0 AND r.recorded_at >= ? AND r.recorded_at < ?
                )
                SELECT DISTINCT r.bucket_time FROM raw_buckets r
                LEFT JOIN traffic_agg_5m a
                    ON a.bucket_time = r.bucket_time AND a.node_idx = r.node_idx
                WHERE a.bucket_time IS NULL
                UNION
                SELECT bucket_time FROM partial_aggregation_buckets_v1 WHERE bucket_time > ? AND bucket_time <= ?
                ORDER BY bucket_time
            """, (
                self.profile.minutes * 60, self.profile.minutes * 60,
                _utc_text(now - self._raw_retention), _utc_text(cutoff),
                _utc_text(now - self._raw_retention + self.profile.bucket), _utc_text(cutoff),
            ))
        return [datetime.fromisoformat(row[0]) for row in rows]

    async def aggregate_bucket(
        self, bucket_time: datetime, *, now: datetime | None = None, queue_observation: bool = False,
    ) -> list[ObservationRecord]:
        now = now if now is not None else utc_now()
        if bucket_time > latest_closed_bucket(now):
            raise ValueError("bucket_time must refer to a bucket past its grace period")
        if bucket_time != floor_bucket(bucket_time, self.profile.bucket):
            raise ValueError("bucket_time must align to the configured time grid")
        iso = _utc_text(bucket_time)
        hour_sin, hour_cos = clock_features(bucket_time, self._zone)
        async with self._transaction() as db:
            if await self._rows(db, """
                SELECT 1 FROM traffic_agg_5m a
                LEFT JOIN partial_aggregation_buckets_v1 p ON p.bucket_time = a.bucket_time
                WHERE a.node_idx >= 0 AND a.bucket_time = ? AND p.bucket_time IS NULL
            """, (iso,)):
                return []
            raw = await self._rows(db, """
                SELECT r.node_idx,
                       AVG(r.raw_speed), n.node_id
                FROM traffic_raw_1m r JOIN node_meta n ON n.node_idx = r.node_idx
                WHERE r.node_idx >= 0 AND r.recorded_at >= ? AND r.recorded_at < ?
                GROUP BY r.node_idx
            """, (_utc_text(bucket_time - self.profile.bucket), iso))
            previous = await self._rows(db, """
                SELECT a.node_idx, a.bucket_time, a.observed_speed FROM traffic_agg_5m a
                LEFT JOIN partial_aggregation_buckets_v1 p ON p.bucket_time = a.bucket_time
                WHERE a.node_idx >= 0 AND a.bucket_time >= ? AND a.bucket_time < ?
                  AND a.is_imputed = 0 AND a.observed_speed IS NOT NULL AND p.bucket_time IS NULL
                ORDER BY a.bucket_time
            """, (_utc_text(bucket_time - FORWARD_FILL_STEPS * self.profile.bucket), iso))
            measured = {row[0]: row[1] for row in raw}
            last_measured = {row[0]: (datetime.fromisoformat(row[1]), row[2]) for row in previous}
            nodes = await self._rows(
                db, "SELECT node_idx, free_flow_version, free_flow_speed FROM node_meta WHERE node_idx >= 0"
            )
            records = []
            for index, version, free_flow in nodes:
                observed = measured.get(index)
                speed = fill_speed(bucket_time, observed, last_measured.get(index))
                # Keep legacy columns writable for existing SQLite files.
                ratio = speed / free_flow if speed is not None and free_flow else 0.0
                records.append((iso, index, ratio, hour_sin, hour_cos, version,
                                int(observed is None), int(speed is not None), observed,
                                int(queue_observation and observed is not None)))
            await db.executemany("""
                INSERT INTO traffic_agg_5m (bucket_time, node_idx, speed_ratio, hour_sin, hour_cos,
                    free_flow_version, is_imputed, is_valid, observed_speed, observation_pending)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bucket_time,node_idx) DO UPDATE SET
                    speed_ratio=excluded.speed_ratio, hour_sin=excluded.hour_sin,
                    hour_cos=excluded.hour_cos, free_flow_version=excluded.free_flow_version,
                    is_imputed=excluded.is_imputed, is_valid=excluded.is_valid,
                    observed_speed=excluded.observed_speed, observation_pending=excluded.observation_pending
            """, records)
            await db.execute("DELETE FROM partial_aggregation_buckets_v1 WHERE bucket_time = ?", (iso,))

        return [
            ObservationRecord(nodeId=row[2], observedSpeed=row[1],
                              bucketStart=bucket_time - self.profile.bucket, validUntil=bucket_time)
            for row in raw
        ]

    async def pending_observations(self, limit: int) -> list[ObservationRecord]:
        async with self._lock:
            rows = await self._rows(self._db, """
                SELECT n.node_id, a.observed_speed, a.bucket_time
                FROM traffic_agg_5m a JOIN node_meta n ON a.node_idx = n.node_idx
                WHERE a.node_idx >= 0 AND a.observation_pending = 1
                ORDER BY a.bucket_time LIMIT ?
            """, (limit,))
        observations = []
        for node, speed, bucket_time in rows:
            end = datetime.fromisoformat(bucket_time)
            observations.append(ObservationRecord(
                nodeId=node, observedSpeed=speed, bucketStart=end - self.profile.bucket, validUntil=end,
            ))
        return observations

    async def acknowledge_observations(self, observations: list[ObservationRecord]) -> None:
        async with self._transaction() as db:
            await db.executemany("""
                UPDATE traffic_agg_5m SET observation_pending = 0
                WHERE bucket_time = ? AND node_idx = (SELECT node_idx FROM node_meta WHERE node_id = ?)
            """, [(_utc_text(row.valid_until), row.node_id) for row in observations])

    async def load_frames(
        self, start: datetime, end: datetime, *, limit: int | None = None
    ) -> list[TrafficFrame]:
        interval = self.profile.bucket
        start = max(start, end - (limit - 1) * interval) if limit else start
        # Extend the read for causal fill at the first requested bucket.
        lookback = start - min(FORWARD_FILL_STEPS * interval, start - datetime.min.replace(tzinfo=start.tzinfo))
        async with self._lock:
            rows = await self._rows(self._db, """
                SELECT a.bucket_time, a.observed_speed, a.is_imputed,
                    n.free_flow_version, n.free_flow_speed
                FROM traffic_agg_5m a JOIN node_meta n ON a.node_idx = n.node_idx
                LEFT JOIN partial_aggregation_buckets_v1 p ON p.bucket_time = a.bucket_time
                WHERE a.node_idx >= 0 AND a.bucket_time >= ? AND a.bucket_time <= ?
                  AND p.bucket_time IS NULL
                ORDER BY a.bucket_time
            """, (_utc_text(lookback), _utc_text(end)))
        if not rows:
            return []
        return await run_cpu(lambda: self._build_frames(rows, start, interval))

    @staticmethod
    def _build_frames(rows: list[aiosqlite.Row], start: datetime, interval: timedelta) -> list[TrafficFrame]:
        measured = {
            datetime.fromisoformat(row[0]): row[1] for row in rows
            if not row[2] and row[1] is not None
        }
        timestamp = datetime.fromisoformat(rows[0][0])
        last = datetime.fromisoformat(rows[-1][0])
        version, free_flow = rows[-1][3], rows[-1][4]
        frames = []
        previous = None
        while timestamp <= last:
            observed = measured.get(timestamp)
            speed = fill_speed(timestamp, observed, previous)
            if observed is not None:
                previous = (timestamp, observed)
            if timestamp >= start:
                frames.append(TrafficFrame(
                    timestamp,
                    torch.tensor([[speed if speed is not None else 0.0]], dtype=torch.float32),
                    torch.tensor([observed is not None]),
                    torch.tensor([speed is not None]),
                    (version,),
                    torch.tensor([free_flow or 0.0], dtype=torch.float32),
                ))
            timestamp += interval
        return frames

    async def load_training_checkpoint(self) -> tuple[datetime, str, str, bytes] | None:
        async with self._lock:
            rows = await self._rows(
                self._db,
                """SELECT bucket_time, model_version, base_version, weights
                   FROM local_training_checkpoint_v1
                   WHERE node_id IN (SELECT node_id FROM node_meta WHERE node_idx >= 0)""",
            )
        if not rows:
            return None
        bucket, version, base_version, weights = rows[0]
        return datetime.fromisoformat(bucket), version, base_version, weights

    async def save_training_checkpoint(
        self, bucket: datetime, version: str, base_version: str, weights: bytes
    ) -> None:
        async with self._transaction() as db:
            await db.execute("""
                INSERT INTO local_training_checkpoint_v1
                    (id, bucket_time, model_version, base_version, weights, node_id)
                VALUES (1, ?, ?, ?, ?, (SELECT node_id FROM node_meta WHERE node_idx >= 0))
                ON CONFLICT(id) DO UPDATE SET bucket_time=excluded.bucket_time,
                    model_version=excluded.model_version, base_version=excluded.base_version,
                    weights=excluded.weights, node_id=excluded.node_id
            """, (_utc_text(bucket), version, base_version, weights))

    async def has_submission(
        self, round_id: int, deadline_ms: int, *, server_id: str = ""
    ) -> bool:
        async with self._lock:
            return bool(await self._rows(
                self._db, "SELECT 1 FROM training_log_v1 "
                "WHERE server_id = ? AND round_id = ? AND deadline_unix_ms = ?",
                (server_id, round_id, deadline_ms),
            ))

    async def log_training(
        self, round_id: int, deadline_ms: int, model_version: str, num_samples: int,
        train_loss: float, baseline_loss: float, accepted: bool, *, server_id: str = ""
    ) -> None:
        async with self._transaction() as db:
            await db.execute("""
                INSERT INTO training_log_v1 (
                    server_id, round_id, deadline_unix_ms, model_version, num_samples, train_loss,
                    baseline_loss, accepted, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(server_id,round_id,deadline_unix_ms) DO NOTHING
            """, (server_id, round_id, deadline_ms, model_version, num_samples, train_loss,
                  baseline_loss, int(accepted), _utc_text(utc_now())))

    async def record_drift_predictions(self, records: list[PredictionRecord], origin: datetime) -> None:
        async with self._transaction() as db:
            await db.executemany("""
                INSERT OR IGNORE INTO drift_predictions
                    (node_id, model_version, origin_at, target_end, horizon, speed_ratio, free_flow_version, speed_kmh)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (record.node_id, record.model_version, _utc_text(origin), _utc_text(record.timestamp),
                 (record.timestamp - origin) // V1.bucket, record.speed_ratio, record.free_flow_version, record.speed_kmh)
                for record in records
            ])

    async def evaluate_drift(
        self, node_id: str, version: str, now: datetime, *, threshold: float, min_samples: int,
    ) -> bool:
        """Record hourly decisions and reserve at most one retrain per cooldown."""
        async with self._transaction() as db:
            prior = await self._rows(db, """
                SELECT horizon, evaluated_at, consecutive, last_attempt_at FROM drift_horizon_state
                WHERE node_id = ? AND model_version = ?
            """, (node_id, version))
            previous = {row["horizon"]: row for row in prior}
            if prior and now - datetime.fromisoformat(prior[0]["evaluated_at"]) < timedelta(hours=1):
                return False
            rows = await self._rows(db, """
                SELECT p.horizon, count(*) AS samples,
                    avg(abs(coalesce(p.speed_kmh, p.speed_ratio * n.free_flow_speed) - a.observed_speed)) AS mae
                FROM drift_predictions p
                JOIN node_meta n ON n.node_id = p.node_id AND n.node_idx >= 0
                JOIN traffic_agg_5m a ON a.node_idx = n.node_idx AND a.bucket_time = p.target_end
                WHERE p.node_id = ? AND p.model_version = ?
                  AND p.target_end > ? AND p.target_end <= ?
                  AND a.is_imputed = 0 AND a.observed_speed IS NOT NULL
                  AND (p.speed_kmh IS NOT NULL OR p.free_flow_version = n.free_flow_version)
                  AND NOT EXISTS (
                    SELECT 1 FROM partial_aggregation_buckets_v1 b WHERE b.bucket_time = a.bucket_time
                  )
                GROUP BY p.horizon
            """, (node_id, version, _utc_text(now - timedelta(hours=24)), _utc_text(now)))
            scores = {row["horizon"]: row for row in rows}
            attempts = [datetime.fromisoformat(row["last_attempt_at"]) for row in prior if row["last_attempt_at"]]
            cooled_down = not attempts or now - max(attempts) >= timedelta(hours=6)
            changes = []
            trigger = False
            evaluated_at = _utc_text(now)
            for horizon in range(1, V1.output_steps + 1):
                row, old = scores.get(horizon), previous.get(horizon)
                exceeds = row is not None and row["samples"] >= min_samples and row["mae"] > threshold
                consecutive = (old["consecutive"] if old else 0) + 1 if exceeds else 0
                attempt = consecutive >= 2 and cooled_down
                trigger |= attempt
                changes.append((node_id, version, horizon, evaluated_at, 0 if attempt else consecutive,
                                evaluated_at if attempt else old["last_attempt_at"] if old else None))
            await db.executemany("""
                INSERT INTO drift_horizon_state VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id, model_version, horizon) DO UPDATE SET
                    evaluated_at = excluded.evaluated_at, consecutive = excluded.consecutive,
                    last_attempt_at = excluded.last_attempt_at
            """, changes)
            return trigger

    async def clean_old_records(self, now: datetime) -> None:
        async with self._transaction() as db:
            await db.execute("DELETE FROM drift_predictions WHERE target_end < ?",
                             (_utc_text(now - timedelta(hours=26)),))
            await db.execute("DELETE FROM drift_horizon_state WHERE evaluated_at < ?",
                             (_utc_text(now - timedelta(days=2)),))
            await db.execute(
                "DELETE FROM traffic_raw_1m WHERE recorded_at < ?",
                (_utc_text(now - self._raw_retention),),
            )
            await db.execute(
                "DELETE FROM partial_aggregation_buckets_v1 WHERE bucket_time <= ?",
                (_utc_text(now - self._raw_retention + self.profile.bucket),),
            )
            await db.execute(
                "DELETE FROM traffic_agg_5m WHERE bucket_time < ?",
                (_utc_text(now - self._agg_retention),),
            )
