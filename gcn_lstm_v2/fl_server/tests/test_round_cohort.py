import json
from contextlib import contextmanager
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fl_server.src.coordinator import RoundManager, cohort, round_manager
from fl_server.src.core.enums import RoundState
from fl_server.src.core.exceptions import RoundClosedError
from fl_server.src.domain.models import RemoteConfig
from fl_server.src.network.grpc_server import FederatedServiceServicer
from fl_server.src.network.proto.fl_service_pb2 import LocalUpdateRequest, StatusRequest
from fl_server.src.storage import ModelRegistry


@pytest.fixture
def clock(monkeypatch):
    value = SimpleNamespace(now=1_800_000_000.0)
    monkeypatch.setattr(round_manager, "time", SimpleNamespace(
        time=lambda: value.now,
        time_ns=lambda: round(value.now * 1_000_000_000),
        monotonic=lambda: value.now,
    ))
    monkeypatch.setattr(cohort, "sample", Random(4).sample)
    for name in (
        "ENABLE_COHORT_SELECTION", "COHORT_OVERSUBSCRIPTION_FACTOR", "COHORT_PRIORITY_RATIO",
        "SLOW_AGENT_DEADLINE_MULTIPLIER", "MAX_ROUND_DEADLINE_SEC", "AGENT_ACTIVE_TTL_SEC",
        "MAX_CONSECUTIVE_FAILURES", "BASE_COOLDOWN_ROUNDS", "MAX_COOLDOWN_ROUNDS",
    ):
        monkeypatch.delenv(name, raising=False)
    return value


@contextmanager
def manager_for(path, *, min_clients=1, max_clients=4):
    manager = RoundManager(ModelRegistry(path))
    manager.offer_config(RemoteConfig.from_mapping({
        "configVersion": 1, "training_enabled": True,
        "round": {"min_clients": min_clients, "max_clients": max_clients, "round_timeout_sec": 60,
                  "schedule_cron": "0 2 * * *", "schedule_timezone": "UTC"},
        "fedprox": {"proximal_mu": 0.01, "learning_rate": 0.01, "local_epochs": 1, "batch_size": 8},
        "quality_gate": {"mode": "ABSOLUTE", "max_abs_loss": 1},
    }))
    try:
        yield manager
    finally:
        manager.shutdown()


def update_for(manager, agent, *, loss=0.5):
    status = manager.get_round_status(agent, "")
    checkpoint = manager.get_global_model(agent, 0)
    return LocalUpdateRequest(
        agent_id=agent, round_id=status.round_id, model_weights=checkpoint.model_weights,
        num_samples=2, local_loss=loss,
    )


def expire_round(manager, clock):
    active = manager._active_round
    assert active is not None
    clock.now = active.deadline_monotonic
    manager._on_deadline(active)


def history(path):
    return json.loads((path / "cohort_history.json").read_text())


def test_cohort_rotates_between_fast_and_slow_agents(tmp_path, clock):
    fast = [f"fast-{i}" for i in range(5)]
    slow = [f"slow-{i}" for i in range(5)]
    slow_contributors = set()
    uninvited_slow = set()
    with manager_for(tmp_path) as manager:
        for number in range(1, 9):
            durations = {
                agent: base + (i - number) % len(group)
                for group, base in ((fast, 3), (slow, 47))
                for i, agent in enumerate(group)
            }
            for agent in durations:
                manager.record_agent_seen(agent)
            assert manager.start_new_round() == number
            selected = sorted(
                (agent for agent in durations if manager.get_round_status(agent, "").training_active),
                key=durations.__getitem__,
            )
            assert len(selected) == 5
            if number == 2:
                assert len(uninvited_slow.intersection(selected)) >= len(uninvited_slow) - 1
            started_at = clock.now
            for agent in selected[:4]:
                clock.now = started_at + durations[agent]
                assert manager.submit_local_update(update_for(manager, agent)).accepted
                if agent in slow:
                    slow_contributors.add(agent)
            # The fourth valid upload commits V2 immediately.
            assert manager.last_round_state is RoundState.COMMITTED
            assert manager.get_global_model("observer", 0).round_id == str(number)
            if number == 1:
                uninvited_slow = set(slow).difference(selected)
                saved = history(tmp_path)["agents"]
                assert uninvited_slow
                assert all(saved[agent]["missed_rounds"] == 1 for agent in uninvited_slow)
                assert saved[selected[-1]]["missed_rounds"] == 0
                assert saved[selected[-1]]["consecutive_failures"] == 1
    assert slow_contributors == set(slow)


def test_authenticated_poll_updates_liveness_but_cannot_join_open_cohort(tmp_path, clock):
    def context_for(agent):
        return Mock(invocation_metadata=lambda: (
            ("x-agent-id", agent), ("authorization", "Bearer key"), ("x-instance-id", "lease"),
        ))

    with manager_for(tmp_path) as manager:
        control_plane = Mock()
        service = FederatedServiceServicer(manager, control_plane)
        service.GetRoundStatus(StatusRequest(agent_id="active"), context_for("active"))
        control_plane.verify_agent.assert_called_once_with("active", "key", "lease")
        manager.start_new_round()
        assert manager.get_round_status("active", "").training_active
        context = context_for("new")
        status = service.GetRoundStatus(StatusRequest(agent_id="new"), context)
        assert not status.training_active and "not selected" in status.message
        response = service.UploadLocalUpdate(update_for(manager, "new"), context)
        assert not response.accepted and "not selected" in response.message
        assert manager.heartbeat()["validClientsCount"] == 0
        context.abort.assert_not_called()
        with pytest.raises(RoundClosedError, match="not selected"):
            manager.get_global_model("new", int(status.round_id))
        assert manager.get_global_model("new", 0).model_version == "fl-r0000"
        expire_round(manager, clock)
        manager.start_new_round()
        assert manager.get_round_status("new", "").training_active


def test_ttl_includes_300_seconds_and_excludes_older_agents(tmp_path, clock):
    with manager_for(tmp_path) as manager:
        manager.record_agent_seen("expired")
        clock.now += 1
        manager.record_agent_seen("at-limit")
        clock.now += 300
        manager.start_new_round()
        assert manager.get_round_status("at-limit", "").training_active
        assert not manager.get_round_status("expired", "").training_active
        expire_round(manager, clock)
        assert history(tmp_path)["agents"]["expired"]["missed_rounds"] == 0


def test_filtered_uploads_can_retry_and_cooldown_grows_across_restart(tmp_path, clock):
    def fail_three_rounds(manager):
        for failures in (1, 2, 0):
            manager.record_agent_seen("flaky")
            assert manager.start_new_round() == 1
            assert manager.get_round_status("flaky", "").training_active
            # Rejections free the submission slot and only count once at round close.
            for _ in range(2):
                response = manager.submit_local_update(update_for(manager, "flaky", loss=2))
                assert not response.accepted and "max_abs_loss" in response.message
            assert manager.heartbeat()["validClientsCount"] == 0
            expire_round(manager, clock)
            assert manager.last_round_state is RoundState.CANCELLED
            assert history(tmp_path)["agents"]["flaky"]["consecutive_failures"] == failures

    with manager_for(tmp_path, max_clients=1) as manager:
        fail_three_rounds(manager)
    for level, penalty in enumerate((5, 10, 20, 20), start=1):
        saved = history(tmp_path)
        assert saved["agents"]["flaky"]["cooldown_level"] == level
        assert saved["agents"]["flaky"]["cooldown_until_round"] == saved["last_round"] + penalty + 1
        with manager_for(tmp_path, max_clients=1) as manager:
            for _ in range(penalty):
                manager.record_agent_seen("flaky")
                manager.start_new_round()
                assert not manager.get_round_status("flaky", "").training_active
                expire_round(manager, clock)
            if level < 4:
                fail_three_rounds(manager)
            else:
                manager.record_agent_seen("flaky")
                manager.start_new_round()
                assert manager.get_round_status("flaky", "").training_active
                assert not manager.submit_local_update(update_for(manager, "flaky", loss=2)).accepted
                assert manager.submit_local_update(update_for(manager, "flaky")).accepted
                assert manager.last_round_state is RoundState.COMMITTED
    recovered = history(tmp_path)["agents"]["flaky"]
    assert recovered["cooldown_level"] == recovered["cooldown_until_round"] == recovered["consecutive_failures"] == 0


def test_slow_cohort_extends_deadline_with_cap_and_commits_at_quorum(tmp_path, clock, monkeypatch):
    monkeypatch.setenv("MAX_ROUND_DEADLINE_SEC", "70")
    agents = ("slow-a", "slow-b", "slow-c")
    with manager_for(tmp_path, min_clients=2) as manager:
        for agent in agents:
            manager.record_agent_seen(agent)
        manager.start_new_round()
        clock.now += 50
        for agent in agents:
            assert manager.submit_local_update(update_for(manager, agent)).accepted
        expire_round(manager, clock)
        assert manager.last_round_state is RoundState.COMMITTED
        assert manager.start_new_round() == 2
        status = manager.get_round_status(agents[0], "")
        assert status.deadline_unix_ms == (clock.now + 70) * 1_000
        clock.now += 65
        for agent in agents[:2]:
            assert manager.submit_local_update(update_for(manager, agent)).accepted
        expire_round(manager, clock)
        assert manager.get_global_model("observer", 0).round_id == "2"


def test_disabled_cohort_keeps_open_admission_and_base_deadline(tmp_path, clock, monkeypatch):
    monkeypatch.setenv("ENABLE_COHORT_SELECTION", "false")
    with manager_for(tmp_path, max_clients=1) as manager:
        manager.start_new_round()
        status = manager.get_round_status("new", "")
        assert status.training_active
        assert status.deadline_unix_ms == (clock.now + 60) * 1_000
        assert manager.submit_local_update(update_for(manager, "new")).accepted
        assert manager.last_round_state is RoundState.COMMITTED
