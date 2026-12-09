import json
from collections.abc import Iterator
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
import requests

from fl_server.src.coordinator import RoundManager
from fl_server.src.coordinator import config_manager
from fl_server.src.coordinator.config_manager import ConfigManager
from fl_server.src.domain.models import LocalConfig, RemoteConfig
from fl_server.src.network.control_plane import ControlPlaneClient
from fl_server.src.network.proto.fl_service_pb2 import LocalUpdateRequest
from fl_server.src.storage import ModelRegistry


def _snapshot(version: int, *, enabled: bool, learning_rate: float = 0.01) -> dict[str, object]:
    return {
        "configVersion": version,
        "training_enabled": enabled,
        "round": {
            "min_clients": 2,
            "max_clients": 2,
            "round_timeout_sec": 60,
            "schedule_cron": "0 2 * * *",
            "schedule_timezone": "Asia/Ho_Chi_Minh",
        },
        "fedprox": {
            "proximal_mu": 0.01,
            "learning_rate": learning_rate,
            "local_epochs": 3,
            "batch_size": 16,
        },
        "quality_gate": {"mode": "BOTH", "max_abs_loss": 1.0, "max_loss_ratio_vs_baseline": 2.0},
    }


def _response(status: int, payload: object = None, etag: str | None = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    if payload is not None:
        response._content = json.dumps(payload).encode()
    if etag is not None:
        response.headers["ETag"] = etag
    return response


@pytest.fixture
def local(tmp_path: Path) -> LocalConfig:
    return LocalConfig(uuid4(), "http://control-plane", "test-token", 0, tmp_path, tmp_path / "config.json")


@pytest.fixture
def rounds(local: LocalConfig) -> Iterator[RoundManager]:
    manager = RoundManager(ModelRegistry(local.checkpoint_dir))
    manager.start_scheduler()
    try:
        yield manager
    finally:
        manager.shutdown()


def test_etag_and_config_commit_follow_the_round_boundary(
    local: LocalConfig, rounds: RoundManager, caplog: pytest.LogCaptureFixture
) -> None:
    control_plane = ControlPlaneClient(local)
    poller = ConfigManager(local, rounds, control_plane)
    session = Mock(spec=requests.Session)
    session.get.side_effect = [
        _response(200, _snapshot(1, enabled=True), '"v1"'),
        _response(200, _snapshot(2, enabled=False, learning_rate=0.02), '"v2"'),
        _response(304),
    ]
    session.post.return_value = _response(204)

    assert rounds.start_new_round() is None
    poller._poll_once(session)
    assert rounds._scheduler is not None
    assert str(rounds._scheduler.get_job("open-round").trigger.timezone) == "Asia/Ho_Chi_Minh"
    assert rounds.start_new_round() == 1

    poller._poll_once(session)
    assert session.get.call_args.kwargs["headers"] == {"If-None-Match": '"v1"'}
    assert json.loads(local.fallback_config_path.read_bytes())["config"]["configVersion"] == 2
    stamp = local.fallback_config_path.stat().st_mtime_ns
    with caplog.at_level("INFO"):
        poller._poll_once(session)
    assert "Config unchanged" in caplog.text
    assert session.get.call_args.kwargs["headers"] == {"If-None-Match": '"v2"'}
    assert local.fallback_config_path.stat().st_mtime_ns == stamp
    assert rounds._scheduler.get_job("open-round") is not None

    checkpoint = rounds.get_global_model("agent-a", 1)
    assert checkpoint.learning_rate == 0.01
    for agent_id, baseline in (("older-agent", None), ("agent-a", 0.5), ("agent-b", 0.5)):
        request = LocalUpdateRequest(
            round_id="1", agent_id=agent_id, num_samples=2, local_loss=1,
            model_weights=checkpoint.model_weights, baseline_loss=baseline,
        )
        assert rounds.submit_local_update(request).accepted
        if agent_id == "older-agent":
            assert rounds.heartbeat()["validClientsCount"] == 0
        if agent_id == "agent-a":
            poller._send_heartbeat(session)
            assert session.post.call_args.kwargs["json"] == {
                "schemaVersion": "v1",
                "appliedConfigVersion": 1,
                "roundStatus": "TRAINING",
                "roundId": "1",
                "validClientsCount": 1,
                "modelVersion": "fl-r0000",
            }

    assert rounds.heartbeat() == {
        "schemaVersion": "v1",
        "appliedConfigVersion": 2,
        "roundStatus": "IDLE",
        "roundId": "1",
        "validClientsCount": 2,
        "modelVersion": "fl-r0001",
    }
    assert poller._heartbeat_events.get_nowait() == rounds.heartbeat()
    assert rounds.last_round_state == "COMMITTED"
    assert rounds._scheduler.get_job("open-round") is None
    assert rounds.start_new_round() is None
    assert rounds.get_global_model("agent-a", 0).learning_rate == 0.02


def test_cancelled_round_wakes_heartbeat_worker(
    local: LocalConfig, rounds: RoundManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    control_plane = ControlPlaneClient(local)
    session = MagicMock(spec=requests.Session)
    session.__enter__.return_value = session
    initial_sent, closed_sent = Event(), Event()

    def post(_url, *, json, **_kwargs):
        if json["roundStatus"] == "TRAINING":
            initial_sent.set()
        elif json.get("roundId") == "1":
            closed_sent.set()
        return _response(204)

    session.post.side_effect = post
    monkeypatch.setattr(control_plane, "session", lambda: session)
    rounds.offer_config(RemoteConfig.from_mapping(_snapshot(1, enabled=True)))
    assert rounds.start_new_round() == 1
    active = rounds._active_round
    assert active is not None
    checkpoint = rounds.get_global_model("agent-a", 1)
    assert rounds.submit_local_update(LocalUpdateRequest(
        round_id="1", agent_id="agent-a", num_samples=2, local_loss=1,
        model_weights=checkpoint.model_weights, baseline_loss=0.5,
    )).accepted

    poller = ConfigManager(local, rounds, control_plane)
    heartbeat_worker = poller._threads[1]
    heartbeat_worker.start()
    try:
        assert initial_sent.wait(2)
        rounds._on_deadline(active)
        assert closed_sent.wait(2)
        assert session.post.call_args.kwargs["json"] == rounds.heartbeat()
        assert rounds.heartbeat()["validClientsCount"] == 1
        assert rounds.last_round_state == "CANCELLED"
        assert rounds.start_new_round() == 1
        assert rounds.heartbeat()["validClientsCount"] == 0
    finally:
        poller.stop()


@pytest.mark.parametrize("cached", [True, False])
def test_offline_boot_and_backoff(
    local: LocalConfig, rounds: RoundManager, monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    control_plane = ControlPlaneClient(local)
    if cached:
        local.fallback_config_path.write_text(json.dumps({
            "endpoint": control_plane.url("config"),
            "etag": '"v4"',
            "config": _snapshot(4, enabled=True),
        }))

    session = MagicMock(spec=requests.Session)
    session.__enter__.return_value = session
    session.get.side_effect = [
        requests.ConnectionError("offline"), requests.Timeout("timeout"),
        *[requests.ConnectionError("offline") for _ in range(5)],
    ]
    monkeypatch.setattr(control_plane, "session", lambda: session)
    poller = ConfigManager(local, rounds, control_plane)
    waits: list[float] = []

    def record_wait(seconds: float) -> bool:
        waits.append(seconds)
        if len(waits) == 7:
            poller._stop.set()
        return poller._stop.is_set()

    monkeypatch.setattr(poller._stop, "wait", record_wait)
    poller._poll()

    assert waits == [10, 30, 60, 120, 240, 300, 300]
    assert rounds.heartbeat()["appliedConfigVersion"] == (4 if cached else 0)
    assert (rounds.start_new_round() == 1) is cached
    assert session.get.call_args_list[1].kwargs["headers"] == (
        {"If-None-Match": '"v4"'} if cached else {}
    )


@pytest.mark.parametrize(("finish_at", "next_poll"), [(None, 300), (45, 45), (15, 30)])
def test_polling_interval_reacts_when_the_round_ends(
    local: LocalConfig,
    rounds: RoundManager,
    monkeypatch: pytest.MonkeyPatch,
    finish_at: int | None,
    next_poll: int,
) -> None:
    rounds.offer_config(RemoteConfig.from_mapping(_snapshot(1, enabled=True)))
    assert rounds.start_new_round() == 1
    active = rounds._active_round
    assert active is not None
    poller = ConfigManager(local, rounds, ControlPlaneClient(local))
    now = 0.0

    def advance_clock(delay: float) -> bool:
        nonlocal now
        now += delay
        if now == finish_at:
            rounds._on_deadline(active)
        return False

    monkeypatch.setattr(config_manager, "monotonic", lambda: now)
    monkeypatch.setattr(poller._stop, "wait", advance_clock)
    poller._wait_for_poll_interval(0)
    assert now == next_poll


def test_loads_environment_without_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    yaml_path = tmp_path / "server.yaml"
    monkeypatch.setenv("FL_CONFIG_PATH", str(yaml_path))
    for name in (
        "FL_SERVER_ID", "SERVER_ID", "FL_SERVICE_CREDENTIALS", "FL_SERVER_API_KEY",
        "CONTROL_PLANE_URL", "NESTJS_BASE_URL", "BACKEND_URL", "FL_CONTROL_PLANE_URL",
        "FL_GRPC_PORT", "GRPC_PORT", "CHECKPOINT_DIR", "FL_CHECKPOINTS_DIR",
        "FALLBACK_CONFIG_PATH", "FL_FALLBACK_CONFIG_PATH",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError, match="FL_SERVER_ID, FL_SERVICE_CREDENTIALS, CONTROL_PLANE_URL"):
        LocalConfig.from_env_and_optional_yaml()

    alias_id = uuid4()
    monkeypatch.setenv("SERVER_ID", str(alias_id))
    monkeypatch.setenv("FL_SERVER_API_KEY", "alias-token")
    monkeypatch.setenv("BACKEND_URL", "http://backend.example/")
    config = LocalConfig.from_env_and_optional_yaml()
    assert config.server_id == alias_id
    assert config.service_credentials == "alias-token"
    assert config.control_plane_url == "http://backend.example"
    assert config.grpc_port == 50051
    assert config.checkpoint_dir == Path("/app/checkpoints")
    assert config.fallback_config_path == Path("/app/checkpoints/remote_config.json")

    primary_id = uuid4()
    monkeypatch.setenv("FL_SERVER_ID", str(primary_id))
    monkeypatch.setenv("FL_SERVICE_CREDENTIALS", "primary-token")
    monkeypatch.setenv("CONTROL_PLANE_URL", "https://primary.example")
    monkeypatch.setenv("NESTJS_BASE_URL", "https://alias.example")
    monkeypatch.setenv("FL_GRPC_PORT", "50052")
    monkeypatch.setenv("GRPC_PORT", "50053")
    monkeypatch.setenv("CHECKPOINT_DIR", "models")
    monkeypatch.setenv("FALLBACK_CONFIG_PATH", "cached.json")
    yaml_path.write_text(f"serverId: {alias_id}\ngrpc_port: 50054\n")
    config = LocalConfig.from_env_and_optional_yaml()
    assert config.server_id == primary_id
    assert config.service_credentials == "primary-token"
    assert config.control_plane_url == "https://primary.example"
    assert config.grpc_port == 50052
    assert config.checkpoint_dir == tmp_path / "models"
    assert config.fallback_config_path == tmp_path / "cached.json"

    yaml_path.unlink()
    config = LocalConfig.from_env_and_optional_yaml()
    assert config.checkpoint_dir == Path("/app/models")
    assert config.fallback_config_path == Path("/app/models/cached.json")


def test_local_training_settings_are_independent_of_round_settings() -> None:
    snapshot = _snapshot(1, enabled=False)
    snapshot.update(local_training_cron="15 4 * * mon-fri", local_training_epochs=7)
    config = RemoteConfig.from_mapping(snapshot)
    assert config.local_training_cron == "15 4 * * mon-fri"
    assert config.local_training_epochs == 7
    assert config.fedprox.local_epochs == 3


@pytest.mark.parametrize(("field", "value"), [
    ("local_training_cron", "60 3 * * *"),
    ("local_training_cron", "0 3 * jan/2 *"),
    ("local_training_cron", None),
    ("local_training_epochs", "5"),
    ("local_training_epochs", 0),
])
def test_invalid_local_training_settings_are_rejected(field, value) -> None:
    snapshot = _snapshot(1, enabled=False)
    snapshot[field] = value
    with pytest.raises(ValueError):
        RemoteConfig.from_mapping(snapshot)
