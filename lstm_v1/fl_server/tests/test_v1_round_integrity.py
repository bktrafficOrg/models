import hashlib
import io
import json
from contextlib import contextmanager

import pytest
import torch
from torch.nn.functional import huber_loss

from fl_server.src.coordinator import RoundManager
from fl_server.src.core.constants import BUCKET_GRACE_MS, BUCKET_MS
from fl_server.src.core.enums import RoundState
from fl_server.src.core.exceptions import RoundClosedError
from fl_server.src.domain.models import RemoteConfig
from fl_server.src.models.traffic_lstm import ResidualTrafficLSTM
from fl_server.src.network.proto.fl_service_pb2 import EvaluationRequest, LocalUpdateRequest
from fl_server.src.storage import ModelRegistry
from fl_server.src.storage.model_registry import serialize_checkpoint


@contextmanager
def running_round(tmp_path):
    registry = ModelRegistry(tmp_path, initial_scaler=(32, 7))
    manager = RoundManager(registry)
    manager.start_scheduler()
    manager.offer_config(RemoteConfig.from_mapping({
        "configVersion": 1, "training_enabled": True,
        "round": {"min_clients": 2, "max_clients": 2, "round_timeout_sec": 60,
                  "schedule_cron": "0 2 * * *", "schedule_timezone": "UTC"},
        "fedprox": {"proximal_mu": 0.01, "learning_rate": 0.01, "local_epochs": 1, "batch_size": 8},
        "quality_gate": {"mode": "BOTH", "max_abs_loss": 1, "max_loss_ratio_vs_baseline": 1},
    }))
    assert manager.start_new_round() == 1
    try:
        yield manager, registry
    finally:
        manager.shutdown()


@pytest.fixture
def open_round(tmp_path):
    with running_round(tmp_path) as round_state:
        yield round_state


def request_for(manager, agent="a"):
    checkpoint = manager.get_global_model(agent, 1)
    status = manager.get_round_status(agent, checkpoint.model_version)
    weights, scaler, _ = ModelRegistry.deserialize_checkpoint(checkpoint.model_weights)
    cutoff = (status.validation_end_unix_ms - 24 * BUCKET_MS) // 1_000
    update = serialize_checkpoint(weights, scaler, train_cutoff_ts=cutoff)
    return LocalUpdateRequest(
        round_id="1", agent_id=agent, num_samples=1, local_loss=0.5, baseline_loss=0.5,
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
