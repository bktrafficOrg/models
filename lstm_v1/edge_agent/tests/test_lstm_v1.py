import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx
import pytest
import torch

from edge_agent.src.core.model_profiles import V1
from edge_agent.src.core.runtime_state import RuntimeState
from edge_agent.src.domain.models import CameraPayload, NodeMetadata, PredictionRecord, Topology
from edge_agent.src.models.architecture import ResidualTrafficLSTM
from edge_agent.src.providers.preprocessor import inference_features, training_windows
from edge_agent.src.providers.sqlite_provider import SQLiteProvider
from edge_agent.src.workers.aggregator_job import AggregatorJob
from edge_agent.src.workers.inference_job import InferenceJob


def test_lstm_v1_starts_at_persistence_and_has_no_graph_weights() -> None:
    model = ResidualTrafficLSTM()
    assert model.lstm.num_layers == 2
    assert model.lstm.hidden_size == 32
    assert all(key.startswith(("lstm.", "head.")) for key in model.state_dict())
    inputs = torch.rand(2, 12, 1)
    assert torch.equal(model(inputs), inputs[:, -1, :1].expand(-1, 12))


@pytest.mark.asyncio
async def test_v1_rejects_an_existing_v2_volume_before_changing_its_schema(tmp_path):
    path = tmp_path / "local_traffic.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE traffic_raw_1m (
                id INTEGER PRIMARY KEY, recorded_at TEXT NOT NULL, node_idx INTEGER NOT NULL,
                raw_speed REAL NOT NULL, speed_ratio REAL NOT NULL, free_flow_version INTEGER NOT NULL
            );
            CREATE TABLE traffic_agg_15m (bucket_time TEXT NOT NULL, node_idx INTEGER NOT NULL);
            INSERT INTO traffic_raw_1m VALUES (1, '2026-01-01T00:01:00+00:00', 0, 87, 1.45, 1);
        """)
        original = list(db.iterdump())

    with pytest.raises(ValueError, match="gcn-lstm-v2.*lstm-v1"):
        async with SQLiteProvider(path, zone=ZoneInfo("UTC")):
            pytest.fail("V1 opened a V2 volume")

    with closing(sqlite3.connect(path)) as db:
        assert list(db.iterdump()) == original


@pytest.mark.asyncio
async def test_v1_stamps_legacy_databases_and_checks_the_model_on_every_open(tmp_path):
    from edge_agent.src.domain.models import Config

    path = tmp_path / Config.model_fields["db_path"].default.name
    assert path.name == "local_traffic_lstm_v1.db"
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    async with SQLiteProvider(path, topology, zone=ZoneInfo("UTC")) as provider:
        await provider.ingest(CameraPayload(node_idx=0, timestamp=start, raw_speed=32))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT model_id FROM traffic_database_metadata").fetchone() == ("lstm-v1",)
        db.execute("DROP TABLE traffic_database_metadata")
        db.commit()

    async with SQLiteProvider(path, topology, zone=ZoneInfo("UTC")) as provider:
        [observation] = await provider.aggregate_bucket(
            start + V1.bucket, now=start + V1.bucket + timedelta(minutes=1),
        )
        assert observation.observed_speed == 32
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT model_id FROM traffic_database_metadata").fetchone() == ("lstm-v1",)
        db.execute("UPDATE traffic_database_metadata SET model_id = 'gcn-lstm-v2'")
        db.commit()
    with pytest.raises(ValueError, match="gcn-lstm-v2.*lstm-v1"):
        async with SQLiteProvider(path, zone=ZoneInfo("UTC")):
            pytest.fail("V1 accepted incompatible database metadata")


@pytest.mark.asyncio
async def test_v1_uses_closed_five_minute_frames_and_measured_drift(tmp_path) -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    async with SQLiteProvider(tmp_path / "traffic.db", topology, zone=ZoneInfo("UTC")) as provider:
        await provider.sync_metadata([NodeMetadata(nodeId="road", freeFlowSpeed=40, freeFlowVersion=1)])
        for index in range(24):
            bucket_start = start + index * V1.bucket
            await provider.ingest(CameraPayload(
                node_idx=0, timestamp=bucket_start + timedelta(minutes=1), raw_speed=32,
            ))
            assert bucket_start + V1.bucket in await provider.list_unaggregated_buckets(
                bucket_start + V1.bucket + timedelta(minutes=1),
            )
            observation, = await provider.aggregate_bucket(bucket_start + V1.bucket)
            assert observation.bucket_start == bucket_start
            assert observation.valid_until - observation.bucket_start == V1.bucket

        origin = start + 12 * V1.bucket
        end = start + 24 * V1.bucket
        frames = await provider.load_frames(start, end)
        inputs = inference_features(frames[:12], V1)
        assert inputs is not None and inputs.shape == (1, 1, 12, 1)
        windows = training_windows(frames, V1)
        assert windows is not None and windows.targets.shape == (1, 1, 12)
        state = RuntimeState()
        state.fl_mode = "PRIVATE"
        state.model = ResidualTrafficLSTM().eval()
        state.model_version = "persistence"
        http = AsyncMock()
        inference = InferenceJob(
            provider, state, topology, http, 0.5, AsyncMock(), profile=V1,
            clock=lambda: origin + timedelta(minutes=1),
        )
        predictions = await inference.run_once(origin)
        assert [row.timestamp for row in predictions] == [origin + step * V1.bucket for step in range(1, 13)]
        assert all(row.origin_at == origin and row.model_id == "lstm-v1" for row in predictions)
        http.send_predictions.assert_not_awaited()
        await provider.record_drift_predictions([
            PredictionRecord(nodeId="road", speedRatio=0.1, confidence=0.5, timestamp=origin + V1.bucket,
                             generatedAt=origin, modelVersion="candidate", freeFlowVersion=1),
        ], origin)
        assert not await provider.evaluate_drift("road", "candidate", end, threshold=12, min_samples=1)
        assert await provider.evaluate_drift(
            "road", "candidate", end + timedelta(hours=1), threshold=12, min_samples=1,
        )
        assert not await provider.evaluate_drift(
            "road", "candidate", end + timedelta(hours=2), threshold=12, min_samples=1,
        )


def _frames(start, values):
    from edge_agent.src.core.interfaces import TrafficFrame

    return [
        TrafficFrame(start + i * V1.bucket, torch.tensor([[float(speed)]]),
                     torch.tensor([True]), torch.tensor([True]), (1,), torch.tensor([50.0]))
        for i, speed in enumerate(values)
    ]


def test_speed_only_scaler_uses_only_past_train_partition():
    from edge_agent.src.providers.preprocessor import SpeedScaler, temporal_split
    from edge_agent.src.network.grpc_client import deserialize_weights, serialize_weights

    frames = _frames(datetime(2026, 1, 1, tzinfo=timezone.utc), [20, 40] * 12 + [100] * 24)
    train, validation = temporal_split(frames)
    scaler = SpeedScaler.fit(train)
    assert scaler == SpeedScaler(30, 10)
    assert scaler.scale(validation[0].features).item() == 7
    weights, restored, cutoff = deserialize_weights(
        serialize_weights(ResidualTrafficLSTM().state_dict(), scaler, train_cutoff_ts=100)
    )
    assert len(weights) > 0 and restored == scaler
    assert cutoff == 100
    assert restored.unscale(restored.scale(validation[0].features)).item() == 100


@pytest.mark.asyncio
async def test_force_scheduled_and_catchup_observations_wait_for_grace_and_retry_after_restart(tmp_path):
    boundary = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    state = RuntimeState()
    state.share_node_data = True
    http = AsyncMock()
    path = tmp_path / "traffic.db"
    async with SQLiteProvider(path, topology, zone=ZoneInfo("UTC")) as provider:
        for offset, speed in [(-14, 22), (-9, 42), (-2, 30)]:
            await provider.ingest(CameraPayload(
                node_idx=0, timestamp=boundary + timedelta(minutes=offset), raw_speed=speed,
            ))
        job = AggregatorJob(provider, state, http)
        await job.force_aggregate(boundary + timedelta(seconds=10))
        sent, = http.send_observations.call_args.args
        assert [(row.valid_until, row.observed_speed) for row in sent] == [
            (boundary - 2 * V1.bucket, 22), (boundary - V1.bucket, 42),
        ]
        assert not await provider.load_frames(boundary, boundary)
        await provider.ingest(CameraPayload(
            node_idx=0, timestamp=boundary - timedelta(minutes=1), raw_speed=50,
        ))
        http.send_observations.side_effect = httpx.ConnectError("offline")
        await job.run_once(boundary + timedelta(minutes=1))
        observed, = await provider.load_frames(boundary, boundary)
        assert observed.observed.item() and observed.features.item() == 40
        await provider.ingest(CameraPayload(
            node_idx=0, timestamp=boundary - timedelta(seconds=1), raw_speed=100,
        ))

    http.reset_mock(side_effect=True)
    async with SQLiteProvider(path, topology, zone=ZoneInfo("UTC")) as provider:
        job = AggregatorJob(provider, state, http)
        await job.run_once(boundary + timedelta(minutes=6))
        sent, = http.send_observations.call_args.args
        assert [(row.bucket_start, row.valid_until, row.observed_speed) for row in sent] == [
            (boundary - V1.bucket, boundary, 40),
        ]
        await job.force_aggregate(boundary + timedelta(minutes=6, seconds=5))
        http.send_observations.assert_awaited_once()
        assert not await provider.pending_observations(100)


@pytest.mark.asyncio
async def test_fill_stops_after_three_and_invalid_input_gap_is_excluded(tmp_path):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    async with SQLiteProvider(tmp_path / "local.db", topology, zone=ZoneInfo("UTC")) as provider:
        for i in range(24):
            edge = start + i * V1.bucket
            if i not in (4, 5, 6, 7, 15):
                await provider.ingest(CameraPayload(node_idx=0, timestamp=edge - timedelta(minutes=1), raw_speed=32))
            await provider.aggregate_bucket(edge)
        frames = await provider.load_frames(start, start + 23 * V1.bucket)
        for frame in frames[4:7]:
            assert frame.valid.item() and not frame.observed.item()
            assert frame.features.item() == 32
        assert not frames[7].valid.item()
        assert inference_features(frames[:12]) is None
        assert training_windows(frames) is None

        complete = _frames(start, [32] * 24)
        complete[15] = frames[15]
        windows = training_windows(complete)
        assert windows is not None
        assert not windows.observed[0, 0, 3].item()
        assert windows.observed.sum().item() == 11


def test_training_window_rejects_four_missing_buckets_at_start_of_targets():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    frames = _frames(start, [32] * (V1.input_steps + V1.output_steps))
    for offset in range(4):
        index = V1.input_steps + offset
        frames[index] = replace(
            frames[index],
            features=torch.tensor([[32.0 if offset < 3 else 0.0]]),
            observed=torch.tensor([False]),
            valid=torch.tensor([offset < 3]),
        )

    assert training_windows(frames) is None


@pytest.mark.asyncio
async def test_drift_requires_two_failures_in_same_horizon(tmp_path):
    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    async with SQLiteProvider(tmp_path / "local.db", topology, zone=ZoneInfo("UTC")) as provider:
        async def forecast(target, horizon, speed):
            origin = target - horizon * V1.bucket
            await provider.ingest(CameraPayload(
                node_idx=0, timestamp=target - timedelta(minutes=1), raw_speed=30,
            ))
            await provider.aggregate_bucket(target)
            await provider.record_drift_predictions([
                PredictionRecord(nodeId="road", speedRatio=0, speedKmh=speed, confidence=1,
                                 timestamp=target, generatedAt=origin, modelVersion="a", freeFlowVersion=1)
            ], origin)

        await forecast(start - timedelta(hours=23, minutes=30), 1, 38)
        await forecast(start + timedelta(hours=1), 3, 38)
        for hour, expected in [(0, False), (1, False), (2, True), (3, False)]:
            result = await provider.evaluate_drift(
                "road", "a", start + timedelta(hours=hour), threshold=5, min_samples=1,
            )
            assert result is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["cron", "manual", "drift", "FL global", "FL fine-tune"])
async def test_poor_candidates_never_replace_serving_checkpoint(source, monkeypatch):
    from edge_agent.src.domain.models import Config, GlobalModel
    from edge_agent.src.network.grpc_client import serialize_weights
    from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse, UploadResponse
    from edge_agent.src.workers import training_job

    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    frames = _frames(now - 64 * V1.bucket, [32] * 64)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    state = RuntimeState()
    state.model = ResidualTrafficLSTM().eval()
    state.model_version = "persistence"
    state.fl_mode = "PUBLIC"
    candidate = ResidualTrafficLSTM().eval()
    candidate.head.bias.data.fill_(10)
    payload = serialize_weights(candidate.state_dict(), candidate.scaler, train_cutoff_ts=0)
    provider, grpc, http = AsyncMock(), AsyncMock(), AsyncMock()
    provider.load_frames.return_value = frames
    provider.has_submission.return_value = False
    grpc.download.return_value = GlobalModel(weights=payload, model_version="fl-r0000", proximal_mu=0,
                                             learning_rate=0.01, local_epochs=1, batch_size=8)
    grpc.get_round_status.return_value = StatusResponse(
        round_id="1", state="IDLE", target_model_version="fl-r0001", training_active=source == "FL fine-tune",
        deadline_unix_ms=int((now + timedelta(hours=1)).timestamp() * 1000),
        validation_end_unix_ms=int((now - V1.bucket).timestamp() * 1000),
    )
    grpc.upload.return_value = UploadResponse(accepted=True)
    monkeypatch.setattr(training_job, "utc_now", lambda: now)
    monkeypatch.setattr(training_job, "_train", lambda *_args: (
        candidate, payload, training_job.Evaluation(1, 1, 1, 10, 10),
    ))
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="http://localhost")
    job = training_job.TrainingJob(provider, state, topology, grpc, config, http=http)

    if source.startswith("FL"):
        await job.run_federated(server_id="coordinator")
        if source == "FL fine-tune":
            grpc.upload.assert_awaited_once()
    else:
        assert not await job.run_local_training(
            drift=source == "drift", manual_trigger=source == "manual", bypass_min_buckets=True,
        )
    assert state.model_version == "persistence"
    provider.save_training_checkpoint.assert_not_awaited()


@pytest.mark.asyncio
async def test_checkpoint_matching_four_reported_horizons_is_rejected_if_other_eight_regress():
    from edge_agent.src.domain.models import Config
    from edge_agent.src.network.grpc_client import serialize_weights
    from edge_agent.src.workers.training_job import TrainingJob

    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    frames = _frames(now, [32] * 24)
    validation = training_windows(frames)
    assert validation is not None
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    state = RuntimeState()
    state.model = current = ResidualTrafficLSTM().eval()
    candidate = ResidualTrafficLSTM().eval()
    reported = [0, 2, 5, 11]
    with torch.no_grad():
        candidate.head.bias.fill_(100)
        candidate.head.bias[reported] = 0
    errors = (candidate.predict_kmh(validation.inputs) - validation.targets).abs()[0, 0]
    assert torch.equal(errors[reported], torch.zeros(4))
    assert (errors == 100).sum().item() == 8
    provider = AsyncMock()
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="http://localhost")
    job = TrainingJob(provider, state, topology, AsyncMock(), config, http=AsyncMock())
    payload = serialize_weights(candidate.state_dict(), candidate.scaler, train_cutoff_ts=0)

    assert not await job._publish(candidate, payload, "candidate", "", frames, topology, "cron")
    assert state.model is current
    provider.save_training_checkpoint.assert_not_awaited()


@pytest.mark.asyncio
async def test_federated_round_holds_out_the_same_buckets_across_unequal_agent_histories(monkeypatch):
    from edge_agent.src.domain.models import Config, GlobalModel
    from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse, UploadResponse
    from edge_agent.src.workers import training_job

    start = datetime(2026, 1, 2, tzinfo=timezone.utc)
    validation_end = start + 71 * V1.bucket
    end_ms = int(validation_end.timestamp() * 1000)
    status = StatusResponse(
        state="COLLECTING", round_id="1", training_active=True, validation_end_unix_ms=end_ms,
        deadline_unix_ms=int((validation_end + 10 * V1.bucket).timestamp() * 1000),
    )
    topology = Topology(nodes={0: "shared-road"}, edge_index=([], []))
    partitions = []

    def used_buckets(windows):
        return set(windows.inputs.flatten().tolist()) | set(windows.targets.flatten().tolist())

    def capture_training(_checkpoint, train, validation, *_args):
        partitions.append((used_buckets(train), used_buckets(validation)))
        return ResidualTrafficLSTM().eval(), b"update", training_job.Evaluation(0, 0, 0, 0, 0)

    monkeypatch.setattr(training_job, "_train", capture_training)
    grpc = AsyncMock()
    grpc.get_round_status.return_value = status
    grpc.download.return_value = GlobalModel(
        weights=b"base", model_version="fl-r0000", proximal_mu=0, learning_rate=0.01,
        local_epochs=1, batch_size=8,
    )
    grpc.upload.return_value = UploadResponse(accepted=True)
    for first, latest in [(24, 72), (0, 78)]:
        monkeypatch.setattr(training_job, "utc_now", lambda: start + latest * V1.bucket)
        provider = AsyncMock()
        all_frames = _frames(start + first * V1.bucket, range(first, latest))

        async def load_frames(begin, end):
            return [frame for frame in all_frames if begin <= frame.bucket_time <= end]

        provider.load_frames.side_effect = load_frames
        provider.has_submission.return_value = False
        state = RuntimeState()
        state.fl_mode = "PUBLIC"
        config = Config(agent_id=f"agent-{first}", agent_api_key="key", nestjs_base_url="http://localhost")
        job = training_job.TrainingJob(provider, state, topology, grpc, config, http=AsyncMock())
        assert await job.run_federated(publish_model=False)
        assert provider.load_frames.call_args.args[1] == validation_end

    (short_train, short_holdout), (long_train, long_holdout) = partitions
    assert short_train == set(range(24, 48))
    assert long_train == set(range(48))
    assert short_holdout == long_holdout == set(range(48, 72))
    assert (short_holdout | long_holdout).isdisjoint(short_train | long_train)
    assert [call.kwargs["validation_end_ms"] for call in grpc.upload.await_args_list] == [end_ms, end_ms]


@pytest.mark.asyncio
@pytest.mark.parametrize("was_selected", [False, True])
async def test_federated_worker_waits_for_next_round_when_cohort_excludes_agent(was_selected):
    import grpc

    from edge_agent.src.domain.models import Config
    from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse
    from edge_agent.src.workers.training_job import TrainingJob

    now = datetime.now(timezone.utc)
    provider, transport = AsyncMock(), AsyncMock()
    provider.has_submission.return_value = False
    provider.load_frames.return_value = _frames(now - 24 * V1.bucket, [32] * 24)
    transport.get_round_status.return_value = StatusResponse(
        round_id="1", state="COLLECTING", training_active=was_selected,
        deadline_unix_ms=int((now + V1.bucket).timestamp() * 1_000),
        validation_end_unix_ms=int(now.timestamp() // 300 * 300_000),
    )
    transport.download.side_effect = grpc.aio.AioRpcError(
        grpc.StatusCode.FAILED_PRECONDITION, (), (), "Agent is not selected for this round",
    )
    state = RuntimeState()
    state.fl_mode = "PUBLIC"
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="http://localhost")
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    job = TrainingJob(provider, state, topology, transport, config, http=AsyncMock())
    assert not await job.run_federated()
    assert transport.download.await_count == int(was_selected)
    transport.upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_federated_evaluation_uses_frozen_holdout_and_reports_only_scalar_losses(monkeypatch):
    from edge_agent.src.domain.models import Config, GlobalModel
    from edge_agent.src.network.grpc_client import serialize_weights
    from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse, UploadResponse
    from edge_agent.src.providers.preprocessor import SpeedScaler
    from edge_agent.src.workers import training_job

    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    state = RuntimeState()
    state.fl_mode = "PUBLIC"
    provider, grpc, http = AsyncMock(), AsyncMock(), AsyncMock()
    provider.load_frames.return_value = _frames(now - 48 * V1.bucket, [32] * 48)
    provider.has_submission.return_value = False
    base = ResidualTrafficLSTM().eval()
    candidate = ResidualTrafficLSTM().eval()
    base.head.bias.data.fill_(2)
    candidate.head.bias.data.fill_(5)
    scaler = SpeedScaler(30, 2)
    base_payload = serialize_weights(base.state_dict(), scaler, train_cutoff_ts=0)
    candidate_payload = serialize_weights(
        candidate.state_dict(), scaler, train_cutoff_ts=int((now - 25 * V1.bucket).timestamp()),
    )
    grpc.download.return_value = GlobalModel(
        weights=base_payload, model_version="fl-r0000", proximal_mu=0.0, learning_rate=0.01,
        local_epochs=1, batch_size=8,
    )
    deadline = int((now + timedelta(minutes=5)).timestamp() * 1000)
    validation_end = int((now - V1.bucket).timestamp() * 1000)
    grpc.get_round_status.return_value = StatusResponse(
        state="COLLECTING", training_active=True, round_id="1", deadline_unix_ms=deadline,
        validation_end_unix_ms=validation_end,
    )
    grpc.upload.return_value = UploadResponse(accepted=True)
    monkeypatch.setattr(training_job, "utc_now", lambda: now)
    monkeypatch.setattr(training_job, "_train", lambda *_args: (
        base, base_payload, training_job.Evaluation(0, 0, 0, 0, 0),
    ))
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="http://localhost")
    job = training_job.TrainingJob(provider, state, topology, grpc, config, http=http)
    assert await job.run_federated(server_id="secondary", publish_model=False)
    status = StatusResponse(
        state="EVALUATING", round_id="1", deadline_unix_ms=deadline,
        candidate_hash="candidate-hash", evaluation_deadline_unix_ms=deadline + 60_000,
        validation_end_unix_ms=validation_end,
    )
    grpc.get_round_status.return_value = status
    grpc.download_candidate.return_value = candidate_payload
    grpc.report_candidate_evaluation.return_value = UploadResponse(accepted=True)
    await job.run_federated(server_id="secondary", publish_model=False)

    provider.load_frames.assert_awaited_once()
    grpc.download_candidate.assert_awaited_once_with("1", "candidate-hash")
    grpc.report_candidate_evaluation.assert_awaited_once_with(
        status, val_loss=4.5, current_loss=1.5, persistence_loss=0, observed_count=12,
    )
    provider.save_training_checkpoint.assert_not_awaited()


@pytest.mark.asyncio
async def test_committed_fl_checkpoint_uses_only_post_training_frames_at_edge(tmp_path, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path

    from edge_agent.src.domain.models import Config, GlobalModel
    from edge_agent.src.network.grpc_client import deserialize_weights
    from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse
    from edge_agent.src.workers import training_job

    # Run the real coordinator in a separate process, as the two generated protobuf modules
    # register the same service names under different descriptor paths.
    subprocess.run(
        [sys.executable, "-c", """
import runpy
import sys
from pathlib import Path
round_tests = runpy.run_path("fl_server/tests/test_v1_round_integrity.py")
with round_tests["running_round"](Path(sys.argv[1])) as (manager, registry):
    for agent in ("a", "b"):
        assert manager.submit_local_update(round_tests["request_for"](manager, agent)).accepted
    for agent in ("a", "b"):
        result = round_tests["evaluation_for"](manager, agent, val_loss=0, current_loss=0, persistence_loss=0)
        assert manager.report_candidate_evaluation(result).accepted
    assert registry.get_latest_checkpoint()[0] == 1
""", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2], check=True, timeout=30,
    )
    checkpoint_path = tmp_path / "global_latest.pt"
    payload = checkpoint_path.read_bytes()
    _, _, cutoff_ts = deserialize_weights(payload)
    assert cutoff_ts > 0
    cutoff = datetime.fromtimestamp(cutoff_ts, timezone.utc)
    history = _frames(cutoff - 119 * V1.bucket, range(1, 145))
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    state = RuntimeState()
    state.fl_mode = "PUBLIC"
    provider, grpc = AsyncMock(), AsyncMock()
    grpc.get_round_status.return_value = StatusResponse(state="IDLE", target_model_version="fl-r0001")
    grpc.download.return_value = GlobalModel(
        weights=payload, model_version="fl-r0001", proximal_mu=0.0, learning_rate=0.01,
        local_epochs=1, batch_size=8,
    )
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="http://localhost")
    job = training_job.TrainingJob(provider, state, topology, grpc, config, http=AsyncMock())
    checked = []
    real_gate = training_job._passes_gate

    def check_gate(candidate, current, windows, tolerance, source):
        checked.append(source)
        assert candidate.train_cutoff_ts == cutoff_ts
        assert windows.inputs.flatten().tolist() == list(range(121, 133))
        assert windows.targets.flatten().tolist() == list(range(133, 145))
        return real_gate(candidate, current, windows, tolerance, source)

    monkeypatch.setattr(training_job, "_passes_gate", check_gate)
    monkeypatch.setattr(training_job, "utc_now", lambda: history[-1].bucket_time)
    provider.load_frames.return_value = history[:-1]
    await job.run_federated()
    assert not checked
    provider.save_training_checkpoint.assert_not_awaited()

    provider.load_frames.return_value = history
    await job.run_federated()
    assert state.model_version.startswith("fl-r0001-")
    provider.save_training_checkpoint.assert_awaited_once()

    provider.reset_mock()
    provider.load_training_checkpoint.return_value = None
    warm_state = RuntimeState()
    warm_config = config.model_copy(update={"local_model_path": checkpoint_path})
    warm_job = training_job.TrainingJob(provider, warm_state, topology, grpc, warm_config, http=AsyncMock())
    await warm_job.load_local_checkpoint()
    assert warm_state.model_version == "local-checkpoint"
    provider.save_training_checkpoint.assert_awaited_once()
    assert checked == ["FL global", "initial checkpoint"]


@pytest.mark.asyncio
async def test_inference_continues_during_global_download_and_restart_loads_checkpoint(tmp_path, monkeypatch):
    import asyncio
    from edge_agent.src.domain.models import Config, GlobalModel
    from edge_agent.src.network.grpc_client import serialize_weights
    from edge_agent.src.network.proto.fl_service_pb2 import StatusResponse
    from edge_agent.src.workers import training_job

    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    path = tmp_path / "local.db"
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="http://localhost")
    state = RuntimeState()
    state.fl_mode = "PUBLIC"
    state.share_node_data = False
    state.model = ResidualTrafficLSTM().eval()
    state.model_version = "persistence"
    candidate = ResidualTrafficLSTM().eval()
    candidate.head.bias.data.fill_(0.25)
    checkpoint = GlobalModel(
        weights=serialize_weights(candidate.state_dict(), candidate.scaler, train_cutoff_ts=0),
        model_version="fl-r0001",
        proximal_mu=0, learning_rate=0.01, local_epochs=1, batch_size=8,
    )
    grpc, http = AsyncMock(), AsyncMock()
    grpc.get_round_status.return_value = StatusResponse(state="IDLE", target_model_version="fl-r0001")
    entered, resume = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(training_job, "utc_now", lambda: now)

    async def download(*_args):
        entered.set()
        await resume.wait()
        return checkpoint

    grpc.download.side_effect = download
    async with SQLiteProvider(path, topology, zone=ZoneInfo("UTC")) as provider:
        for i in range(64):
            end = now - (63 - i) * V1.bucket
            await provider.ingest(CameraPayload(
                node_idx=0, timestamp=end - timedelta(minutes=1), raw_speed=10 + i * 0.5,
            ))
            await provider.aggregate_bucket(end)
        job = training_job.TrainingJob(provider, state, topology, grpc, config, http=http)
        remote = asyncio.create_task(job.run_federated(server_id="coordinator"))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            inference = InferenceJob(provider, state, topology, http, 0.5, AsyncMock(),
                                     clock=lambda: now + timedelta(minutes=1))
            async with state.model_lock:
                forecasts = await asyncio.wait_for(inference.run_once(now), 2)
            assert len(forecasts) == 12 and forecasts[0].model_version == "persistence"
        finally:
            resume.set()
            await remote
        assert state.model_version.startswith("fl-r0001-")
        assert job._last_local_bucket is None

    async with SQLiteProvider(path, topology, zone=ZoneInfo("UTC")) as provider:
        restored = RuntimeState()
        job = training_job.TrainingJob(provider, restored, topology, AsyncMock(), config, http=AsyncMock())
        await job.load_local_checkpoint()
        assert restored.model_version == state.model_version
        torch.testing.assert_close(restored.model.head.bias, candidate.head.bias)


@pytest.mark.asyncio
async def test_edge_serves_while_cpu_trains_a_candidate(monkeypatch):
    import asyncio
    from threading import Event
    from edge_agent.src.domain.models import Config
    from edge_agent.src.workers import training_job

    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    topology = Topology(nodes={0: "road"}, edge_index=([], []))
    state = RuntimeState()
    state.model = ResidualTrafficLSTM().eval()
    state.model_version = "persistence"
    provider, http = AsyncMock(), AsyncMock()
    provider.load_frames.return_value = _frames(now - 63 * V1.bucket, range(64))
    monkeypatch.setattr(training_job, "utc_now", lambda: now)
    started, resume = Event(), Event()
    original_train = training_job._train

    def train(*args):
        started.set()
        assert resume.wait(10)
        return original_train(*args)

    monkeypatch.setattr(training_job, "_train", train)
    config = Config(agent_id="agent", agent_api_key="key", nestjs_base_url="http://localhost",
                    local_training_epochs=1)
    job = training_job.TrainingJob(provider, state, topology, AsyncMock(), config, http=http)
    work = asyncio.create_task(job.run_local_training(bypass_min_buckets=True))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        assert not state.model_lock.locked() and not state.topology_lock.locked()
        inference = InferenceJob(provider, state, topology, http, 0.5, AsyncMock(),
                                 clock=lambda: now + timedelta(minutes=1))
        predictions = await asyncio.wait_for(inference.run_once(now), 2)
        assert len(predictions) == 12 and predictions[0].speed_kmh == 63
    finally:
        resume.set()
        await work
