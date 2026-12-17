from datetime import datetime, timezone
from threading import Event

import pytest
import torch

from edge_agent.src.core.constants import BUCKET, FEATURE_COLUMNS
from edge_agent.src.core.interfaces import TrafficFrame
from edge_agent.src.domain.models import GlobalModel
from edge_agent.src.models.architecture import LightweightTrafficLSTM
from edge_agent.src.models.fedprox_loss import FedProxLoss, MaskedHuberLoss, persistence_loss
from edge_agent.src.network.grpc_client import deserialize_weights, serialize_weights
from edge_agent.src.providers.preprocessor import training_windows
from edge_agent.src.workers.training_job import _train


@pytest.mark.parametrize("nodes", [1, 3, 9])
def test_model_has_node_independent_weights_and_gradients(nodes: int) -> None:
    torch.set_num_threads(1)
    model = LightweightTrafficLSTM()
    features = torch.rand(2, nodes, 4, 3, requires_grad=True)
    edge_index = torch.stack([torch.arange(nodes), torch.arange(nodes).roll(1)])
    output = model(features, edge_index)
    assert output.shape == (2, nodes, 6)
    assert torch.logical_and(output >= 0, output <= 1).all()
    output.mean().backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()


def test_masked_huber_and_proximal_penalty() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(3)
    predicted = torch.tensor([1.0, 200.0])
    target = torch.tensor([0.0, 0.0])
    observed = torch.tensor([True, False])
    baseline = {"weight": torch.zeros_like(model.weight)}
    assert MaskedHuberLoss()(predicted, target, observed).item() == pytest.approx(0.5)
    loss = FedProxLoss(0.2)(predicted, target, observed, model, baseline)
    assert loss.item() == pytest.approx(0.5 + 0.2 / 2 * 9)
    loss.backward()
    assert model.weight.grad.item() == pytest.approx(0.6)
    assert MaskedHuberLoss()(predicted, target, ~torch.ones_like(observed)).item() == 0


def test_training_retains_checkpoint_schema_and_computes_baseline() -> None:
    torch.set_num_threads(1)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    frames = [
        TrafficFrame(
            start + i * BUCKET, torch.ones((2, 3)), torch.tensor([True, i != 5]),
            torch.ones(2, dtype=torch.bool), (1, 1), torch.full((2,), 40.0),
        ) for i in range(11)
    ]
    windows = training_windows(frames)
    assert windows is not None and windows.inputs.shape == (2, 2, 4, 3)
    assert windows.buckets_count == 11
    assert windows.targets.shape == (2, 2, 6)
    assert persistence_loss(windows.inputs, windows.targets, windows.observed).item() == 0
    assert not windows.observed[0, 1, 1]
    assert training_windows(frames[:4] + frames[5:]) is None

    checkpoint = GlobalModel(
        weights=serialize_weights(LightweightTrafficLSTM().state_dict()),
        model_version="fl-r0000", proximal_mu=0.01,
        learning_rate=0.001, local_epochs=1, batch_size=2,
    )
    result = _train(checkpoint, windows, torch.tensor([[0, 1], [1, 0]]), 0, Event())
    assert result is not None
    _, payload, evaluation = result
    assert evaluation.train_loss >= 0 and evaluation.baseline_loss == 0
    assert 0 <= evaluation.mae <= evaluation.rmse + 1e-7
    assert deserialize_weights(payload)["gcn.linear.weight"].shape == (16, len(FEATURE_COLUMNS))

    speed_result = _train(
        checkpoint, windows, torch.tensor([[0, 1], [1, 0]]), 0, Event(), speed_errors=True
    )
    assert speed_result is not None
    speed_evaluation = speed_result[2]
    assert abs(speed_evaluation.mae - 40 * evaluation.mae) < 1e-5
    assert abs(speed_evaluation.rmse - 40 * evaluation.rmse) < 1e-5
