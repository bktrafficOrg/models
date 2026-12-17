from dataclasses import replace

import pytest
import torch
from torch import Tensor

from fl_server.src.aggregation import FedProxEngine
from fl_server.src.core.enums import QualityGateMode
from fl_server.src.core.exceptions import InvalidWeightsError
from fl_server.src.domain.models import ClientUpdate, QualityConfig
from fl_server.src.storage import ModelRegistry
from fl_server.src.storage.model_registry import _serialize_weights


@pytest.fixture
def engine() -> FedProxEngine:
    return FedProxEngine(QualityConfig(QualityGateMode.BOTH, 2.5, 50.0))


def _update(weights: dict[str, Tensor], samples: int = 1, loss: float = 1.0) -> ClientUpdate:
    return ClientUpdate("1", f"agent_{samples}", _serialize_weights(weights), samples, loss, "hash", 2.0)


def test_aggregates_weighted_updates_with_original_dtypes(engine: FedProxEngine) -> None:
    first = {
        "weight": torch.tensor([1.0, 4.0], dtype=torch.float16),
        "num_batches_tracked": torch.tensor(2, dtype=torch.int64),
    }
    second = {
        "weight": torch.tensor([5.0, 8.0], dtype=torch.float16),
        "num_batches_tracked": torch.tensor(4, dtype=torch.int64),
    }
    updates = [_update(first, samples=1), _update(second, samples=3)]
    for update in updates:
        assert engine.validate_update(update, first) == (True, "OK")

    result = engine.aggregate([
        (update, ModelRegistry.deserialize_weights(update.model_weights)) for update in updates
    ])

    torch.testing.assert_close(result["weight"], torch.tensor([4.0, 7.0], dtype=torch.float16))
    torch.testing.assert_close(result["num_batches_tracked"], torch.tensor(4, dtype=torch.int64))


@pytest.mark.parametrize(
    ("weights", "expected_reason"),
    [
        ({"weight": torch.tensor([float("nan"), 0.0])}, "NaN"),
        ({"weight": torch.tensor([0.0, float("inf")])}, "Inf"),
        ({"weight": torch.zeros(3)}, "shape"),
        ({"weight": torch.zeros(2, dtype=torch.float64)}, "dtype"),
        ({"other": torch.zeros(2)}, "keys"),
    ],
)
def test_rejects_invalid_weights(
    engine: FedProxEngine, weights: dict[str, Tensor], expected_reason: str
) -> None:
    accepted, reason = engine.validate_update(_update(weights), {"weight": torch.zeros(2)})
    assert not accepted
    assert expected_reason in reason


@pytest.mark.parametrize(
    ("loss", "expected_reason"),
    [(5.0, "OK"), (5.1, "baseline-relative"), (51.0, "max_abs_loss")],
)
def test_applies_loss_thresholds(engine: FedProxEngine, loss: float, expected_reason: str) -> None:
    weights = {"weight": torch.zeros(2)}
    accepted, reason = engine.validate_update(_update(weights, loss=loss), weights)
    assert accepted == (expected_reason == "OK")
    assert expected_reason in reason


def test_rejects_aggregate_overflow(engine: FedProxEngine) -> None:
    weights = {"weight": torch.tensor([1e40], dtype=torch.float64)}
    update = _update(weights)
    assert engine.validate_update(update, weights) == (True, "OK")

    with pytest.raises(InvalidWeightsError, match="contains NaN or Inf"):
        engine.aggregate([(update, weights)])


def test_preserves_int64_max_during_dtype_conversion(engine: FedProxEngine) -> None:
    weights = {"num_batches_tracked": torch.tensor(torch.iinfo(torch.int64).max)}
    result = engine.aggregate([(_update(weights), weights)])
    torch.testing.assert_close(result["num_batches_tracked"], weights["num_batches_tracked"])


@pytest.mark.parametrize(
    ("mode", "loss", "baseline", "accepted"),
    [
        (QualityGateMode.ABSOLUTE, 1.0, None, True),
        (QualityGateMode.ABSOLUTE, 2.0, 10.0, False),
        (QualityGateMode.RATIO, 2.0, 1.0, True),
        (QualityGateMode.RATIO, 2.0, 0.5, False),
        (QualityGateMode.RATIO, 0.0, 0.0, True),
        (QualityGateMode.RATIO, 0.1, 0.0, False),
        (QualityGateMode.RATIO, 0.0, None, False),
        (QualityGateMode.RATIO, 0.0, float("nan"), False),
        (QualityGateMode.RATIO, 0.0, -1.0, False),
        (QualityGateMode.BOTH, 0.5, 0.1, False),
        (QualityGateMode.BOTH, 2.0, 2.0, False),
        (QualityGateMode.BOTH, 1.0, 0.5, True),
        (QualityGateMode.DISABLED, 2.0, None, True),
    ],
)
def test_checks_only_the_selected_loss_thresholds(
    mode: QualityGateMode, loss: float, baseline: float | None, accepted: bool
) -> None:
    engine = FedProxEngine(QualityConfig(
        mode,
        max_loss_ratio_vs_baseline=2.0 if mode.checks_ratio else None,
        max_abs_loss=1.0 if mode.checks_absolute else None,
    ))
    weights = {"weight": torch.zeros(2)}
    update = replace(_update(weights, loss=loss), baseline_loss=baseline)
    assert engine.validate_update(update, weights)[0] is accepted


def test_disabled_gate_still_checks_tensor_values() -> None:
    weights = {"weight": torch.tensor([float("nan")])}
    engine = FedProxEngine(QualityConfig(QualityGateMode.DISABLED))
    assert engine.validate_update(_update(weights), weights)[0] is False
