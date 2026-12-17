"""Transactional local traffic storage and bucket materialization."""

import asyncio
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiosqlite
import torch

from ..core.constants import BUCKET, FEATURE_COLUMNS, MAX_SPEED_RATIO, SPATIAL_MAX_BUCKETS
from ..core.interfaces import BaseDataProvider, TrafficFrame
from ..domain.models import CameraPayload, NodeMetadata, ObservationRecord, Topology, utc_now
from .preprocessor import clock_features, floor_bucket, impute_ratio

_SCHEMA = """
CREATE TABLE IF NOT EXISTS local_training_checkpoint (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    bucket_time TEXT NOT NULL,
    model_version TEXT NOT NULL,
    base_version TEXT NOT NULL,
    weights BLOB NOT NULL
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
CREATE TABLE IF NOT EXISTS partial_aggregation_buckets (
    bucket_time TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS traffic_agg_15m (
    bucket_time TEXT NOT NULL,
    node_idx INTEGER NOT NULL REFERENCES node_meta(node_idx),
    speed_ratio REAL NOT NULL,
    hour_sin REAL NOT NULL,
    hour_cos REAL NOT NULL,
    free_flow_version INTEGER NOT NULL,
    is_imputed INTEGER NOT NULL DEFAULT 0,
    is_valid INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (bucket_time, node_idx)
);
"""

_TRAINING_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS training_log (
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


def _utc_text(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("a timezone-aware timestamp is required")
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


class SQLiteProvider(BaseDataProvider):
    def __init__(
        self, path: Path, topology: Topology | None = None, *, zone: ZoneInfo,
        raw_retention_days: int = 3, aggregate_retention_days: int = 14
    ) -> None:
        self._path = path
        self._topology = topology
        self._zone = zone
        self._raw_retention = timedelta(days=raw_retention_days)
        self._agg_retention = timedelta(days=aggregate_retention_days)
        self._connection: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()
        self._indices: dict[str, int] = {}
        self._neighbors: dict[int, set[int]] = {}

    async def __aenter__(self) -> "SQLiteProvider":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = await aiosqlite.connect(self._path, timeout=5)
        self._connection.row_factory = aiosqlite.Row
        try:
            await self._verify_database_model()
            await self._connection.executescript(
                "PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON;"
                + _SCHEMA + _TRAINING_LOG_SCHEMA
            )
            await self._migrate_training_log()
            if self._topology is not None:
                await self.apply_topology(self._topology)
        except BaseException:
            await self._connection.close()
            self._connection = None
            raise
        return self

    async def _verify_database_model(self) -> None:
        db = self._db
        tables = {row[0] for row in await self._rows(db, """
            SELECT name FROM sqlite_schema WHERE type = 'table'
              AND name IN ('traffic_agg_5m', 'traffic_database_metadata')
        """)}
        if "traffic_agg_5m" in tables:
            raise ValueError(f"{self._path}: contains lstm-v1 data (traffic_agg_5m); expected gcn-lstm-v2")
        if "traffic_database_metadata" in tables:
            try:
                rows = await self._rows(db, "SELECT model_id FROM traffic_database_metadata WHERE id = 1")
            except aiosqlite.OperationalError as exc:
                raise ValueError(f"{self._path}: invalid SQLite model metadata; expected gcn-lstm-v2") from exc
            model_id = rows[0][0] if rows else None
            if model_id != "gcn-lstm-v2":
                raise ValueError(f"{self._path}: database model is {model_id!r}; expected gcn-lstm-v2")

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

    async def _migrate_training_log(self) -> None:
        async with self._transaction() as db:
            columns = await self._rows(db, "PRAGMA table_info(training_log)")
            if any(column["name"] == "server_id" for column in columns):
                return
            await db.execute("ALTER TABLE training_log RENAME TO legacy_training_log")
            await db.execute(_TRAINING_LOG_SCHEMA)
            fields = (
                "id, round_id, deadline_unix_ms, model_version, num_samples, "
                "train_loss, baseline_loss, accepted, created_at"
            )
            await db.execute(
                f"INSERT INTO training_log ({fields}) SELECT {fields} FROM legacy_training_log"
            )
            await db.execute("DROP TABLE legacy_training_log")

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

    async def apply_topology(
        self, topology: Topology, metadata: Iterable[NodeMetadata] = (),
    ) -> None:
        indices = {node: index for index, node in topology.nodes.items()}
        neighbors: dict[int, set[int]] = {index: set() for index in topology.nodes}
        for source, target in zip(*topology.edge_index):
            if source != target:
                neighbors[source].add(target)
                neighbors[target].add(source)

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
        self._neighbors = neighbors

    @staticmethod
    async def _move_node(db: aiosqlite.Connection, source: int, target: int) -> None:
        for table in ("traffic_raw_1m", "traffic_agg_15m", "node_meta"):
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
            async with db.execute(
                """UPDATE node_meta SET free_flow_speed = ?, free_flow_version = ?, updated_at = ?
                   WHERE node_idx = ? AND free_flow_version <= ?
                   AND (free_flow_version <> ? OR free_flow_speed IS NOT ?)""",
                (node.free_flow_speed, node.free_flow_version, sync_time, index,
                 node.free_flow_version, node.free_flow_version, node.free_flow_speed),
            ) as updated:
                if not updated.rowcount:
                    continue
            await db.execute(
                """UPDATE traffic_agg_15m SET is_valid = 0
                   WHERE node_idx = ? AND free_flow_version <> ?""",
                (index, node.free_flow_version),
            )

    async def ingest(self, payload: CameraPayload) -> float:
        async with self._transaction() as db:
            index = payload.node_idx if payload.node_idx is not None else self._indices.get(
                payload.node_id or ""
            )
            if index not in self._neighbors:
                raise ValueError("Node is not present in the active topology")
            row = (await self._rows(
                db, "SELECT free_flow_speed, free_flow_version FROM node_meta WHERE node_idx = ?",
                (index,),
            ))[0]
            speed, version = row
            if speed is None or speed <= 0:
                raise ValueError("Node has no valid free-flow speed")
            ratio = min(max(payload.raw_speed / speed, 0.0), MAX_SPEED_RATIO)
            await db.execute(
                """INSERT INTO traffic_raw_1m
                   (recorded_at,node_idx,raw_speed,speed_ratio,free_flow_version) VALUES (?,?,?,?,?)""",
                (_utc_text(payload.timestamp), index, payload.raw_speed, ratio, version),
            )
        return ratio

    async def list_unaggregated_buckets(self, now: datetime) -> list[datetime]:
        # Bucket times label the end of each window, including the current partial window.
        async with self._lock:
            rows = await self._rows(self._db, """
                WITH raw_buckets AS (
                    SELECT DISTINCT r.node_idx, r.free_flow_version,
                        strftime('%Y-%m-%dT%H:%M:%S',
                            (unixepoch(substr(r.recorded_at, 1, 19)) / 900 + 1) * 900,
                            'unixepoch') || '.000000+00:00' AS bucket_time
                    FROM traffic_raw_1m r JOIN node_meta n ON n.node_idx = r.node_idx
                    WHERE r.node_idx >= 0 AND n.free_flow_version = r.free_flow_version
                      AND n.free_flow_speed > 0 AND r.recorded_at >= ? AND r.recorded_at < ?
                )
                SELECT DISTINCT r.bucket_time FROM raw_buckets r
                LEFT JOIN traffic_agg_15m a
                    ON a.bucket_time = r.bucket_time AND a.node_idx = r.node_idx
                    AND a.free_flow_version = r.free_flow_version
                    AND a.is_valid = 1 AND a.is_imputed = 0
                WHERE a.bucket_time IS NULL
                UNION
                SELECT bucket_time FROM partial_aggregation_buckets WHERE bucket_time > ? AND bucket_time <= ?
                ORDER BY bucket_time
            """, (
                _utc_text(now - self._raw_retention), _utc_text(floor_bucket(now)),
                _utc_text(now - self._raw_retention + BUCKET), _utc_text(floor_bucket(now)),
            ))
        return [datetime.fromisoformat(row[0]) for row in rows]

    async def aggregate_bucket(self, bucket_time: datetime) -> list[ObservationRecord]:
        return await self.aggregate_15m_bucket(bucket_time)

    async def aggregate_15m_bucket(
        self, target_bucket_time: datetime | None = None, allow_partial: bool = False,
        *, now: datetime | None = None,
    ) -> list[ObservationRecord]:
        now = now if now is not None else utc_now()
        bucket_time = target_bucket_time
        if bucket_time is None:
            bucket_time = floor_bucket(now)
            if allow_partial:
                bucket_time += BUCKET
        partial = bucket_time > now
        if partial and (not allow_partial or bucket_time > floor_bucket(now) + BUCKET):
            raise ValueError("bucket_time must refer to a closed bucket or the current partial bucket")
        if bucket_time != floor_bucket(bucket_time):
            raise ValueError("bucket_time must align to the 15-minute grid")
        iso = _utc_text(bucket_time)
        hour_sin, hour_cos = clock_features(bucket_time, self._zone)
        async with self._transaction() as db:
            raw = await self._rows(db, """
                SELECT r.node_idx,
                       AVG(CASE WHEN n.free_flow_version = r.free_flow_version
                                 AND n.free_flow_speed > 0 THEN r.speed_ratio END),
                       AVG(r.raw_speed), n.node_id
                FROM traffic_raw_1m r JOIN node_meta n ON n.node_idx = r.node_idx
                WHERE r.node_idx >= 0 AND r.recorded_at >= ? AND r.recorded_at < ?
                GROUP BY r.node_idx
            """, (_utc_text(bucket_time - BUCKET), _utc_text(min(bucket_time, now))))
            if partial and not any(row[1] is not None for row in raw):
                return []
            previous = await self._rows(db, """
                SELECT a.node_idx, a.bucket_time, a.speed_ratio FROM traffic_agg_15m a
                JOIN node_meta n ON n.node_idx = a.node_idx AND n.free_flow_version = a.free_flow_version
                WHERE a.node_idx >= 0 AND a.bucket_time >= ? AND a.bucket_time < ? AND a.is_valid = 1 AND a.is_imputed = 0
                ORDER BY a.bucket_time
            """, (_utc_text(bucket_time - SPATIAL_MAX_BUCKETS * BUCKET), iso))
            observations = {row[0]: row[1] for row in raw if row[1] is not None}
            last_observed = {
                row[0]: (datetime.fromisoformat(row[1]), row[2]) for row in previous
            }
            nodes = await self._rows(
                db, "SELECT node_idx, free_flow_version, free_flow_speed FROM node_meta WHERE node_idx >= 0"
            )
            records = []
            for index, version, speed in nodes:
                ratio, imputed = impute_ratio(
                    index, bucket_time, observations, last_observed, self._neighbors[index]
                )
                records.append(
                    (iso, index, ratio, hour_sin, hour_cos, version, int(imputed), int(bool(speed)))
                )
            await db.executemany("""
                INSERT INTO traffic_agg_15m VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(bucket_time,node_idx) DO UPDATE SET
                    speed_ratio=excluded.speed_ratio, hour_sin=excluded.hour_sin,
                    hour_cos=excluded.hour_cos, free_flow_version=excluded.free_flow_version,
                    is_imputed=excluded.is_imputed, is_valid=excluded.is_valid
            """, records)
            if partial:
                await db.execute(
                    "INSERT OR IGNORE INTO partial_aggregation_buckets VALUES (?)", (iso,)
                )
            else:
                await db.execute("DELETE FROM partial_aggregation_buckets WHERE bucket_time = ?", (iso,))

        return [
            ObservationRecord(nodeId=row[3], observedSpeed=row[2],
                              bucketStart=bucket_time - BUCKET, validUntil=bucket_time)
            for row in raw
        ]

    async def load_frames(
        self, start: datetime, end: datetime, *, limit: int | None = None
    ) -> list[TrafficFrame]:
        query = """
            SELECT a.*, n.free_flow_version AS current_version, n.free_flow_speed
            FROM traffic_agg_15m a JOIN node_meta n ON a.node_idx = n.node_idx
            WHERE a.node_idx >= 0 AND a.bucket_time IN (
                SELECT DISTINCT bucket_time FROM traffic_agg_15m
                WHERE node_idx >= 0 AND bucket_time >= ? AND bucket_time <= ?
                ORDER BY bucket_time DESC LIMIT ?
            )
            ORDER BY a.bucket_time, a.node_idx
        """
        async with self._lock:
            rows = await self._rows(
                self._db, query, (_utc_text(start), _utc_text(end), -1 if limit is None else limit)
            )

            count = len(self._indices)

        frames: list[TrafficFrame] = []
        for _, bucket in groupby(rows, key=lambda row: row["bucket_time"]):
            group = list(bucket)
            if len(group) != count or any(row["node_idx"] != index for index, row in enumerate(group)):
                frames.clear()
                continue
            valid = [
                bool(row["is_valid"] and row["free_flow_speed"]
                     and row["free_flow_version"] == row["current_version"])
                for row in group
            ]
            observed = [usable and not row["is_imputed"] for row, usable in zip(group, valid)]
            features = [
                [1.0 if column == "speed_ratio" and not usable else row[column]
                 for column in FEATURE_COLUMNS]
                for row, usable in zip(group, valid)
            ]
            frames.append(TrafficFrame(
                datetime.fromisoformat(group[0]["bucket_time"]),
                torch.tensor(features, dtype=torch.float32),
                torch.tensor(observed, dtype=torch.bool),
                torch.tensor(valid, dtype=torch.bool),
                tuple(row["current_version"] for row in group),
                torch.tensor([row["free_flow_speed"] or 0.0 for row in group], dtype=torch.float32),
            ))
        return frames

    async def load_training_checkpoint(self) -> tuple[datetime, str, str, bytes] | None:
        async with self._lock:
            rows = await self._rows(
                self._db,
                "SELECT bucket_time, model_version, base_version, weights FROM local_training_checkpoint",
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
                INSERT INTO local_training_checkpoint VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET bucket_time=excluded.bucket_time,
                    model_version=excluded.model_version, base_version=excluded.base_version,
                    weights=excluded.weights
            """, (_utc_text(bucket), version, base_version, weights))

    async def has_submission(
        self, round_id: int, deadline_ms: int, *, server_id: str = ""
    ) -> bool:
        async with self._lock:
            return bool(await self._rows(
                self._db, "SELECT 1 FROM training_log "
                "WHERE server_id = ? AND round_id = ? AND deadline_unix_ms = ? AND accepted = 1",
                (server_id, round_id, deadline_ms),
            ))

    async def log_training(
        self, round_id: int, deadline_ms: int, model_version: str, num_samples: int,
        train_loss: float, baseline_loss: float, accepted: bool, *, server_id: str = ""
    ) -> None:
        async with self._transaction() as db:
            await db.execute("""
                INSERT INTO training_log (
                    server_id, round_id, deadline_unix_ms, model_version, num_samples, train_loss,
                    baseline_loss, accepted, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(server_id,round_id,deadline_unix_ms) DO UPDATE SET
                    model_version=excluded.model_version, num_samples=excluded.num_samples,
                    train_loss=excluded.train_loss, baseline_loss=excluded.baseline_loss,
                    accepted=excluded.accepted, created_at=excluded.created_at
                WHERE training_log.accepted = 0
            """, (server_id, round_id, deadline_ms, model_version, num_samples, train_loss,
                  baseline_loss, int(accepted), _utc_text(utc_now())))

    async def clean_old_records(self, now: datetime) -> None:
        async with self._transaction() as db:
            await db.execute(
                "DELETE FROM traffic_raw_1m WHERE recorded_at < ?",
                (_utc_text(now - self._raw_retention),),
            )
            await db.execute(
                "DELETE FROM partial_aggregation_buckets WHERE bucket_time <= ?",
                (_utc_text(now - self._raw_retention + BUCKET),),
            )
            await db.execute(
                "DELETE FROM traffic_agg_15m WHERE bucket_time < ?",
                (_utc_text(now - self._agg_retention),),
            )
