import hashlib
import io
import json
from contextlib import contextmanager
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn.functional import huber_loss

from fl_server.src.coordinator import RoundManager
from fl_server.src.coordinator import cohort, round_manager
from fl_server.src.core.constants import BUCKET_GRACE_MS, BUCKET_MS
from fl_server.src.core.enums import RoundState
from fl_server.src.core.exceptions import RoundClosedError
from fl_server.src.domain.models import RemoteConfig
from fl_server.src.models.traffic_lstm import ResidualTrafficLSTM
from fl_server.src.network.grpc_server import FederatedServiceServicer
from fl_server.src.network.proto.fl_service_pb2 import EvaluationRequest, LocalUpdateRequest, StatusRequest
from fl_server.src.storage import ModelRegistry
from fl_server.src.storage.model_registry import serialize_checkpoint


@contextmanager
def running_round(tmp_path, *, min_clients=2, max_clients=2, open_immediately=True):
    registry = ModelRegistry(tmp_path, initial_scaler=(32, 7))
    manager = RoundManager(registry)
    manager.start_scheduler()
    manager.offer_config(RemoteConfig.from_mapping({
        "configVersion": 1, "training_enabled": True,
        "round": {"min_clients": min_clients, "max_clients": max_clients, "round_timeout_sec": 60,
                  "schedule_cron": "0 2 * * *", "schedule_timezone": "UTC"},
        "fedprox": {"proximal_mu": 0.01, "learning_rate": 0.01, "local_epochs": 1, "batch_size": 8},
        "quality_gate": {"mode": "BOTH", "max_abs_loss": 1, "max_loss_ratio_vs_baseline": 1},
    }))
    try:
        if open_immediately:
            for agent in ("a", "b"):
                manager.record_agent_seen(agent)
            assert manager.start_new_round() == 1
        yield manager, registry
    finally:
        manager.shutdown()


@pytest.fixture
def open_round(tmp_path):
    with running_round(tmp_path) as round_state:
        yield round_state


def request_for(manager, agent="a"):
    checkpoint = manager.get_global_model(agent, 0)
    status = manager.get_round_status(agent, checkpoint.model_version)
    weights, scaler, _ = ModelRegistry.deserialize_checkpoint(checkpoint.model_weights)
    cutoff = (status.validation_end_unix_ms - 24 * BUCKET_MS) // 1_000
    update = serialize_checkpoint(weights, scaler, train_cutoff_ts=cutoff)
    return LocalUpdateRequest(
        round_id=status.round_id, agent_id=agent, num_samples=1, local_loss=0.5, baseline_loss=0.5,
        model_weights=update, update_hash=hashlib.sha256(update).hexdigest(),
        base_model_version=checkpoint.model_version, base_model_hash=checkpoint.model_hash,
        round_deadline_unix_ms=status.deadline_unix_ms, validation_end_unix_ms=status.validation_end_unix_ms,
    )


def evaluation_for(manager, agent, *, val_loss, current_loss, persistence_loss, observed_count=12):
    status = manager.get_round_status(agent, "")
    return EvaluationRequest(
        round_id=status.round_id, agent_id=agent, candidate_hash=status.candidate_hash,
        round_deadline_unix_ms=status.deadline_unix_ms, val_loss=val_loss, current_loss=current_loss,
        validation_end_unix_ms=status.validation_end_unix_ms,
        persistence_loss=persistence_loss, observed_count=observed_count,
    )


def set_update_weights(request, weights):
    checkpoint = torch.load(io.BytesIO(request.model_weights), weights_only=True)
    checkpoint["state_dict"] = weights
    stream = io.BytesIO()
    torch.save(checkpoint, stream)
    request.model_weights = stream.getvalue()
    request.update_hash = hashlib.sha256(request.model_weights).hexdigest()


@pytest.fixture
def round_clock(monkeypatch):
    clock = SimpleNamespace(now=1_800_000_000.0)
    monkeypatch.setattr(round_manager, "time", SimpleNamespace(
        monotonic=lambda: clock.now,
        time=lambda: clock.now,
        time_ns=lambda: round(clock.now * 1_000_000_000),
    ))
    monkeypatch.setattr(cohort, "sample", Random(4).sample)
    for name in (
        "ENABLE_COHORT_SELECTION", "COHORT_OVERSUBSCRIPTION_FACTOR", "COHORT_PRIORITY_RATIO",
        "SLOW_AGENT_DEADLINE_MULTIPLIER", "MAX_ROUND_DEADLINE_SEC",
        "AGENT_ACTIVE_TTL_SEC", "MAX_CONSECUTIVE_FAILURES", "BASE_COOLDOWN_ROUNDS", "MAX_COOLDOWN_ROUNDS",
    ):
        monkeypatch.delenv(name, raising=False)
    return clock


def cohort_history(tmp_path):
    return json.loads((tmp_path / "cohort_history.json").read_text())


def expire_round(manager, round_clock):
    active = manager._active_round
    round_clock.now = active.deadline_monotonic
    manager._on_deadline(active)


def test_cohort_rotates_to_slow_agents(tmp_path, round_clock):
    fast = [f"fast-{i}" for i in range(5)]
    slow = [f"slow-{i}" for i in range(5)]
    slow_contributors = set()
    uninvited_slow = set()
    with running_round(tmp_path, max_clients=4, open_immediately=False) as (manager, registry):
        for number in range(1, 9):
            for agent in fast + slow:
                manager.record_agent_seen(agent)
            assert manager.start_new_round() == number
            durations = {
                agent: base + (i - number) % len(group)
                for group, base in ((fast, 3), (slow, 47))
                for i, agent in enumerate(group)
            }
            selected = sorted(
                (agent for agent in durations if manager.get_round_status(agent, "").training_active),
                key=durations.__getitem__,
            )
            assert len(selected) == 5
            if number == 2:
                assert len(uninvited_slow.intersection(selected)) >= len(uninvited_slow) - 1
            started_at = round_clock.now
            for agent in selected[:4]:
                round_clock.now = started_at + durations[agent]
                assert manager.submit_local_update(request_for(manager, agent)).accepted
                if agent in slow:
                    slow_contributors.add(agent)
            for agent in selected[:4]:
                evaluation = evaluation_for(manager, agent, val_loss=0, current_loss=1, persistence_loss=1)
                assert manager.report_candidate_evaluation(evaluation).accepted
            assert manager.last_round_state is RoundState.COMMITTED
            assert registry.get_latest_weights_bytes()[0] == number
            if number == 1:
                uninvited_slow = set(slow).difference(selected)
                saved = cohort_history(tmp_path)["agents"]
                assert all(saved[agent]["missed_rounds"] == 1 for agent in uninvited_slow)
                assert saved[selected[-1]]["missed_rounds"] == 0
                assert saved[selected[-1]]["consecutive_failures"] == 1
    assert slow_contributors == set(slow)


def test_outsider_cannot_download_or_contribute_to_selected_round(tmp_path, round_clock):
    def context_for(agent):
        return Mock(invocation_metadata=lambda: (
            ("x-agent-id", agent), ("authorization", "Bearer key"), ("x-instance-id", "lease"),
        ))

    with running_round(tmp_path, max_clients=4, open_immediately=False) as (manager, _):
        control_plane = Mock()
        service = FederatedServiceServicer(manager, control_plane)
        for i in range(10):
            agent = f"agent-{i}"
            service.GetRoundStatus(StatusRequest(agent_id=agent), context_for(agent))
            control_plane.verify_agent.assert_called_with(agent, "key", "lease")
        manager.start_new_round()
        context = context_for("outsider")
        status = service.GetRoundStatus(StatusRequest(agent_id="outsider"), context)
        assert not status.training_active and "not selected" in status.message
        with pytest.raises(RoundClosedError, match="not selected"):
            manager.get_global_model("outsider", int(status.round_id))
        assert manager.get_global_model("outsider", 0).model_version == "fl-r0000"
        response = service.UploadLocalUpdate(request_for(manager, "outsider"), context)
        assert not response.accepted and "not selected" in response.message
        context.abort.assert_not_called()
        assert manager.heartbeat()["validClientsCount"] == 0


def test_cohort_adaptive_deadline_is_capped_and_history_survives_restart(tmp_path, round_clock, monkeypatch):
    monkeypatch.setenv("COHORT_OVERSUBSCRIPTION_FACTOR", "1")
    monkeypatch.setenv("COHORT_PRIORITY_RATIO", "1")
    monkeypatch.setenv("MAX_ROUND_DEADLINE_SEC", "70")
    slow = ["slow-a", "slow-b", "slow-c"]
    with running_round(tmp_path, min_clients=4, max_clients=4, open_immediately=False) as (manager, _):
        for agent in slow + ["missed"]:
            manager.record_agent_seen(agent)
        manager.start_new_round()
        round_clock.now += 50
        for agent in slow:
            assert manager.submit_local_update(request_for(manager, agent)).accepted
        round_clock.now += 10
        manager._on_deadline(manager._active_round)
        assert manager.last_round_state is RoundState.CANCELLED

    saved = cohort_history(tmp_path)["agents"]
    assert saved["missed"]["consecutive_failures"] == 1
    assert saved["missed"]["missed_rounds"] == 0
    assert all(saved[agent]["avg_duration"] == 50 for agent in slow)
    monkeypatch.setenv("COHORT_OVERSUBSCRIPTION_FACTOR", "1.2")
    with running_round(tmp_path, max_clients=4, open_immediately=False) as (manager, _):
        manager.record_agent_seen("new")
        manager.start_new_round()
        status = manager.get_round_status("missed", "")
        assert status.training_active
        assert status.deadline_unix_ms == (round_clock.now + 70) * 1_000
        assert not manager.get_round_status("outsider", "").training_active
        round_clock.now += 65
        for agent in slow[:2]:
            assert manager.submit_local_update(request_for(manager, agent)).accepted
        round_clock.now += 5
        manager._on_deadline(manager._active_round)
        for agent in slow[:2]:
            evaluation = evaluation_for(manager, agent, val_loss=0, current_loss=1, persistence_loss=1)
            assert manager.report_candidate_evaluation(evaluation).accepted
        assert manager.last_round_state is RoundState.COMMITTED
    saved = cohort_history(tmp_path)["agents"]
    assert saved[slow[0]]["avg_duration"] == 54.5
    assert saved[slow[2]]["consecutive_failures"] == 1


@pytest.mark.parametrize(("enabled", "known_agents"), [("false", 10), ("true", 4)])
def test_cohort_fallback_preserves_admission_for_eligible_agents(tmp_path, round_clock, monkeypatch, enabled, known_agents):
    monkeypatch.setenv("ENABLE_COHORT_SELECTION", enabled)
    with running_round(tmp_path, max_clients=4, open_immediately=False) as (manager, _):
        for i in range(known_agents):
            manager.record_agent_seen(f"agent-{i}")
        manager.start_new_round()
        if enabled == "true":
            assert all(manager.get_round_status(f"agent-{i}", "").training_active for i in range(known_agents))
            manager.record_agent_seen("new")
            assert not manager.get_round_status("new", "").training_active
        agent = "new" if enabled == "false" else "agent-0"
        status = manager.get_round_status(agent, "")
        assert status.training_active
        assert status.deadline_unix_ms == (round_clock.now + 60) * 1_000
        assert manager.get_global_model(agent, int(status.round_id)).model_version == "fl-r0000"
        assert manager.submit_local_update(request_for(manager, agent)).accepted


def test_inactive_agents_are_not_counted_in_eligibility(tmp_path, round_clock, monkeypatch):
    monkeypatch.setenv("AGENT_ACTIVE_TTL_SEC", "10")
    with running_round(tmp_path, max_clients=4, open_immediately=False) as (manager, _):
        for i in range(10):
            manager.record_agent_seen(f"inactive-{i}")
        round_clock.now += 11
        manager.record_agent_seen("active")
        manager.start_new_round()
        assert manager.get_round_status("active", "").training_active
        manager.record_agent_seen("inactive-0")
        assert not manager.get_round_status("inactive-0", "").training_active
        expire_round(manager, round_clock)
        assert cohort_history(tmp_path)["agents"]["inactive-0"]["missed_rounds"] == 0


@pytest.mark.parametrize(("recovers", "max_cooldown", "eligible_from"), [(True, 20, 0), (False, 20, 22), (False, 7, 19)])
def test_cooldown_counts_cancelled_rounds_and_recovers_or_escalates(
    tmp_path, round_clock, monkeypatch, recovers, max_cooldown, eligible_from,
):
    monkeypatch.setenv("MAX_COOLDOWN_ROUNDS", str(max_cooldown))
    with running_round(tmp_path, min_clients=1, max_clients=1, open_immediately=False) as (manager, _):
        for number in range(1, 4):
            manager.record_agent_seen("flaky")
            assert manager.start_new_round() == 1  # No model was committed by the previous attempt.
            assert manager.get_round_status("flaky", "").training_active
            expire_round(manager, round_clock)
            assert manager.last_round_state is RoundState.CANCELLED
            assert cohort_history(tmp_path)["last_round"] == number
    saved = cohort_history(tmp_path)["agents"]["flaky"]
    assert saved["cooldown_until_round"] == 9
    assert saved["cooldown_level"] == 1
    assert saved["missed_rounds"] == saved["consecutive_failures"] == 0

    with running_round(tmp_path, min_clients=1, max_clients=1, open_immediately=False) as (manager, _):
        for number in range(4, 9):
            manager.record_agent_seen("flaky")
            manager.start_new_round()
            assert not manager.get_round_status("flaky", "").training_active
            assert not manager.submit_local_update(request_for(manager, "flaky")).accepted
            expire_round(manager, round_clock)
            assert cohort_history(tmp_path)["last_round"] == number
        assert cohort_history(tmp_path)["agents"]["flaky"]["missed_rounds"] == 0

        for _ in range(1 if recovers else 3):
            manager.record_agent_seen("flaky")
            manager.start_new_round()
            assert manager.get_round_status("flaky", "").training_active
            if recovers:
                assert manager.submit_local_update(request_for(manager, "flaky")).accepted
                evaluation = evaluation_for(manager, "flaky", val_loss=0, current_loss=1, persistence_loss=1)
                assert manager.report_candidate_evaluation(evaluation).accepted
            else:
                expire_round(manager, round_clock)
    saved = cohort_history(tmp_path)["agents"]["flaky"]
    assert saved["cooldown_level"] == (0 if recovers else 2)
    assert saved["cooldown_until_round"] == eligible_from


def test_legacy_cohort_history_retains_activity_and_duration(tmp_path, round_clock):
    (tmp_path / "cohort_history.json").write_text(json.dumps({
        "active": {"last_seen_at": round_clock.now, "missed_rounds": 7,
                   "avg_duration": 50, "last_contributed_at": round_clock.now - 60},
    }))
    with running_round(tmp_path, min_clients=1, max_clients=1, open_immediately=False) as (manager, _):
        manager.start_new_round()
        status = manager.get_round_status("active", "")
        assert status.training_active
        assert status.deadline_unix_ms == (round_clock.now + 84) * 1_000
        expire_round(manager, round_clock)
    saved = cohort_history(tmp_path)["agents"]["active"]
    assert saved["missed_rounds"] == 0
    assert saved["consecutive_failures"] == 1


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("update_hash", "0" * 64, "Update hash"),
    ("base_model_version", "fl-r9999", "base checkpoint"),
    ("base_model_hash", "0" * 64, "base checkpoint"),
    ("round_id", "2", "active round"),
    ("round_deadline_unix_ms", 1, "round deadline"),
    ("validation_end_unix_ms", 0, "validation window"),
    ("local_loss", 0.6, "baseline-relative"),
])
def test_update_rejects_invalid_hash_base_round_or_quality(open_round, field, value, reason):
    manager, _ = open_round
    request = request_for(manager)
    setattr(request, field, value)
    response = manager.submit_local_update(request)
    assert not response.accepted
    assert reason in response.message
    assert manager.heartbeat()["validClientsCount"] == 0
    assert manager.submit_local_update(request_for(manager)).accepted


def test_committed_round_uses_weighted_samples_and_keeps_base_scaler(open_round):
    manager, registry = open_round
    status = manager.get_round_status("a", "")
    opened_at_ms = status.deadline_unix_ms - 60_000
    validation_end = (opened_at_ms - BUCKET_GRACE_MS) // BUCKET_MS * BUCKET_MS
    assert status.validation_end_unix_ms == validation_end
    assert manager.get_round_status("b", "").validation_end_unix_ms == validation_end
    for agent, weight, count in [("a", 1.0, 1), ("b", 3.0, 3)]:
        request = request_for(manager, agent)
        weights = registry.deserialize_weights(request.model_weights)
        weights["head.bias"].fill_(weight)
        set_update_weights(request, weights)
        request.num_samples = count
        assert manager.submit_local_update(request).accepted

    assert registry.get_latest_weights_bytes()[:2] == (0, "fl-r0000")
    assert manager.get_round_status("a", "").validation_end_unix_ms == validation_end
    candidate = manager.download_candidate("a", 1)
    assert manager.get_global_model("a", 1).model_hash != candidate.model_hash
    with pytest.raises(RoundClosedError):
        manager.download_candidate("outsider", 1)
    assert not manager.get_round_status("outsider", "").candidate_hash
    first = evaluation_for(manager, "a", val_loss=0.1, current_loss=0.5, persistence_loss=0.3, observed_count=1)
    wrong = EvaluationRequest()
    wrong.CopyFrom(first)
    wrong.candidate_hash = "bad"
    assert not manager.report_candidate_evaluation(wrong).accepted
    wrong.CopyFrom(first)
    wrong.validation_end_unix_ms -= BUCKET_MS
    assert not manager.report_candidate_evaluation(wrong).accepted
    wrong.CopyFrom(first)
    wrong.ClearField("val_loss")
    assert not manager.report_candidate_evaluation(wrong).accepted
    assert manager.report_candidate_evaluation(first).accepted
    assert manager.report_candidate_evaluation(first).accepted
    assert registry.get_latest_weights_bytes()[:2] == (0, "fl-r0000")
    assert manager.report_candidate_evaluation(evaluation_for(
        manager, "b", val_loss=0.2, current_loss=0.5, persistence_loss=0.3, observed_count=3,
    )).accepted
    round_id, version, payload = registry.get_latest_weights_bytes()
    assert (round_id, version) == (1, "fl-r0001")
    assert payload == candidate.model_weights
    assert manager.last_round_state is RoundState.COMMITTED
    metrics = json.loads(registry._registry_path.read_text())["history_metrics"][-1]
    assert metrics["aggregated_loss"] == pytest.approx(0.175)
    weights, scaler, train_cutoff_ts = registry.deserialize_checkpoint(payload)
    torch.testing.assert_close(weights["head.bias"], torch.full_like(weights["head.bias"], 2.5))
    assert scaler == (32, 7)
    assert train_cutoff_ts == (validation_end - 24 * BUCKET_MS) // 1_000


def test_aggregate_worse_than_persistence_is_cancelled_even_with_good_local_losses(open_round):
    manager, registry = open_round
    _, version, base = registry.get_latest_weights_bytes()
    inputs = torch.zeros(1, 12, 1)
    targets = torch.full((1, 12), .5)
    current = ResidualTrafficLSTM().eval()
    current.load_state_dict(registry.deserialize_weights(base))
    persistence_loss = huber_loss(torch.zeros_like(targets), targets).item()
    with torch.inference_mode():
        current_loss = huber_loss(current(inputs), targets).item()
        for agent, sign in [("a", 1), ("b", -1)]:
            model = ResidualTrafficLSTM().eval()
            for parameter in model.parameters():
                parameter.zero_()
            model.lstm.bias_ih_l1[64:96].fill_(sign)
            model.head.weight[:, 0].fill_(2.4 * sign)
            model.head.bias.fill_(-.3)
            request = request_for(manager, agent)
            set_update_weights(request, model.state_dict())
            request.local_loss = huber_loss(model(inputs), targets).item()
            request.baseline_loss = persistence_loss
            assert request.local_loss < persistence_loss
            assert manager.submit_local_update(request).accepted

        candidate = manager.download_candidate("a", 1)
        model.load_state_dict(registry.deserialize_weights(candidate.model_weights))
        aggregate_loss = huber_loss(model(inputs), targets).item()
    assert aggregate_loss == pytest.approx(.32)
    assert aggregate_loss > persistence_loss
    for agent in ("a", "b"):
        report = evaluation_for(manager, agent, val_loss=aggregate_loss, current_loss=current_loss,
                                persistence_loss=persistence_loss)
        assert manager.report_candidate_evaluation(report).accepted
    assert manager.last_round_state is RoundState.CANCELLED
    assert registry.get_latest_weights_bytes() == (0, version, base)
    assert manager.get_round_status("a", "").state == "IDLE"


@pytest.mark.parametrize("missing_quorum", [False, True])
def test_evaluation_requires_quorum_and_beating_current(open_round, missing_quorum):
    manager, registry = open_round
    for agent in ("a", "b"):
        assert manager.submit_local_update(request_for(manager, agent)).accepted
    for agent in ("a",) if missing_quorum else ("a", "b"):
        assert manager.report_candidate_evaluation(evaluation_for(
            manager, agent, val_loss=.15, current_loss=.1, persistence_loss=.2,
        )).accepted
    if missing_quorum:
        manager._on_evaluation_deadline(manager._active_round)
    assert manager.last_round_state is RoundState.CANCELLED
    assert registry.get_latest_weights_bytes()[:2] == (0, "fl-r0000")


def test_hash_checked_before_decoding_and_scaler_must_match(open_round, monkeypatch):
    manager, registry = open_round
    corrupted = request_for(manager)
    corrupted.model_weights = b"corrupt"
    with monkeypatch.context() as patch:
        def unexpected_decode(_payload):
            raise AssertionError("decoder called before verifying upload hash")
        patch.setattr(ModelRegistry, "deserialize_checkpoint", staticmethod(unexpected_decode))
        assert "Update hash" in manager.submit_local_update(corrupted).message

    changed = request_for(manager)
    buffer = io.BytesIO()
    seed = torch.load(io.BytesIO(changed.model_weights), weights_only=True)
    seed["scaler"]["std"] += 1
    torch.save(seed, buffer)
    changed.model_weights = buffer.getvalue()
    changed.update_hash = hashlib.sha256(changed.model_weights).hexdigest()
    result = manager.submit_local_update(changed)
    assert not result.accepted
    assert "scaler" in result.message
    changed = request_for(manager)
    weights, scaler, cutoff = registry.deserialize_checkpoint(changed.model_weights)
    changed.model_weights = serialize_checkpoint(weights, scaler, train_cutoff_ts=cutoff + 300)
    changed.update_hash = hashlib.sha256(changed.model_weights).hexdigest()
    assert "training cutoff" in manager.submit_local_update(changed).message
    assert registry.get_latest_weights_bytes()[1] == "fl-r0000"
