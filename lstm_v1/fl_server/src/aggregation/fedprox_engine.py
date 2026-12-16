"""Quality checks and sample-weighted averaging for FedProx rounds."""

from hashlib import sha256
from math import isfinite

import torch
from torch import Tensor

from ..core.exceptions import InvalidWeightsError
from ..domain.models import ClientUpdate, QualityConfig
from ..storage.model_registry import ModelRegistry


def _schema_error(weights: dict[str, Tensor], reference: dict[str, Tensor]) -> str | None:
    if weights.keys() != reference.keys():
        missing = sorted(reference.keys() - weights.keys())
        unexpected = sorted(weights.keys() - reference.keys())
        return f"State dict keys mismatch (missing={missing}, unexpected={unexpected})"

    for name, expected in reference.items():
        tensor = weights[name]
        if not isinstance(tensor, Tensor):
            return f"Value for {name!r} must be a tensor"
        if tensor.layout != torch.strided or tensor.is_quantized or tensor.is_nested:
            return f"Tensor {name!r} must be dense, non-quantized, and non-nested"
        if tensor.shape != expected.shape:
            return (
                f"Tensor {name!r} has shape {tuple(tensor.shape)}, expected {tuple(expected.shape)}"
            )
        if tensor.dtype != expected.dtype:
            return f"Tensor {name!r} has dtype {tensor.dtype}, expected {expected.dtype}"
    return None


def _is_finite(tensor: Tensor) -> bool:
    if tensor.is_floating_point() or tensor.is_complex():
        return bool(torch.isfinite(tensor).all().item())
    return True


def _restore_dtype(average: Tensor, dtype: torch.dtype) -> Tensor:
    if dtype.is_complex:
        return torch.view_as_complex(average).to(dtype=dtype)
    if dtype.is_floating_point:
        return average.to(dtype=dtype)

    average.round_()
    if dtype == torch.bool:
        return average.to(dtype=dtype)

    bounds = torch.iinfo(dtype)
    if bounds.bits < 32:
        return average.clamp_(bounds.min, bounds.max).to(dtype=dtype)

    # Float32 rounds wide integer maxima up, so restore them after casting.
    at_maximum = average >= float(bounds.max)
    average.masked_fill_(at_maximum, 0)
    result = average.clamp_min_(float(bounds.min)).to(dtype=dtype)
    if dtype in (torch.uint32, torch.uint64):
        signed_dtype = torch.int32 if dtype == torch.uint32 else torch.int64
        result.view(signed_dtype).masked_fill_(at_maximum, -1)
    else:
        result.masked_fill_(at_maximum, bounds.max)
    return result


class FedProxEngine:
    """Validate local updates and average them using their sample counts."""

    def __init__(self, quality_config: QualityConfig) -> None:
        self._quality = quality_config

    def validate_update(
        self,
        update: ClientUpdate,
        global_state_dict: dict[str, Tensor],
        base_scaler: tuple[float, float],
    ) -> tuple[bool, str]:
        """Check the uploaded checkpoint schema, tensor values, and reported loss."""
        if sha256(update.model_weights).hexdigest() != update.update_hash:
            return False, "Update hash does not match model weights"
        try:
            weights, scaler, _ = ModelRegistry.deserialize_checkpoint(update.model_weights)
        except InvalidWeightsError as exc:
            return False, str(exc)

        if scaler != base_scaler:
            return False, "Update scaler does not match round base checkpoint"

        schema_error = _schema_error(weights, global_state_dict)
        if schema_error is not None:
            return False, schema_error

        for name, tensor in weights.items():
            try:
                finite = _is_finite(tensor)
            except RuntimeError:
                return False, f"Could not check numerical values for tensor {name!r}"
            if not finite:
                return False, f"Tensor {name!r} contains NaN or Inf"

        if type(update.num_samples) is not int or update.num_samples <= 0:
            return False, "num_samples must be a positive integer"

        loss = update.local_loss
        if not isfinite(loss) or loss < 0:
            return False, "local_loss must be finite and non-negative"
        max_abs_loss = self._quality.max_abs_loss
        if self._quality.mode.checks_absolute and max_abs_loss is not None and loss > max_abs_loss:
            return False, f"local_loss {loss:g} exceeds max_abs_loss {max_abs_loss:g}"

        max_ratio = self._quality.max_loss_ratio_vs_baseline
        if self._quality.mode.checks_ratio and max_ratio is not None:
            baseline = update.baseline_loss
            if baseline is None or not isfinite(baseline) or baseline < 0:
                return False, "baseline_loss must be provided, finite, and non-negative"
            limit = baseline * max_ratio
            if loss > limit:
                return False, f"local_loss {loss:g} exceeds baseline-relative limit {limit:g}"

        return True, "OK"

    @torch.no_grad()
    def aggregate(
        self, valid_updates: list[tuple[ClientUpdate, dict[str, Tensor]]]
    ) -> dict[str, Tensor]:
        """Accumulate in CPU float32 and restore each original tensor dtype.

        Integer buffers are rounded to the nearest integer, with ties to even.
        """
        if not valid_updates:
            raise ValueError("At least one valid update is required for aggregation")
        if any(
            type(update.num_samples) is not int or update.num_samples <= 0
            for update, _ in valid_updates
        ):
            raise ValueError("Every update must have a positive integer num_samples")

        reference = valid_updates[0][1]
        if not reference:
            raise InvalidWeightsError("Cannot aggregate an empty state dict")
        for update, weights in valid_updates:
            schema_error = _schema_error(weights, reference)
            if schema_error is not None:
                raise InvalidWeightsError(
                    f"Update from {update.agent_id!r} has invalid weights. {schema_error}"
                )

        total_samples = sum(update.num_samples for update, _ in valid_updates)
        weighted_states = [
            (update.num_samples / total_samples, weights) for update, weights in valid_updates
        ]

        result: dict[str, Tensor] = {}
        for name, expected in reference.items():
            shape = (*expected.shape, 2) if expected.is_complex() else expected.shape
            average = torch.zeros(shape, dtype=torch.float32, device="cpu")
            for share, weights in weighted_states:
                tensor = weights[name]
                if tensor.is_complex():
                    tensor = torch.view_as_real(tensor.resolve_conj())
                average.add_(tensor.to(device="cpu", dtype=torch.float32), alpha=share)

            if not _is_finite(average):
                raise InvalidWeightsError(f"Aggregated tensor {name!r} contains NaN or Inf")
            restored = _restore_dtype(average, expected.dtype)
            if restored is not average and not _is_finite(restored):
                raise InvalidWeightsError(
                    f"Aggregated tensor {name!r} contains NaN or Inf after casting"
                )
            result[name] = restored
            del average

        return result
