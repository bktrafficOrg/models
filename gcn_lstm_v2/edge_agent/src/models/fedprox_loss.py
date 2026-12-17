"""Masked Huber objective and the FedProx regularizer."""

from collections.abc import Mapping

from torch import Tensor, nn
from torch.nn import functional as F


class MaskedHuberLoss(nn.Module):
    def forward(self, predicted: Tensor, target: Tensor, observed: Tensor) -> Tensor:
        if predicted.shape != target.shape or observed.shape != target.shape:
            raise ValueError("Prediction, target, and observation mask shapes must match")
        selected = predicted.masked_select(observed)
        truth = target.masked_select(observed)
        return F.huber_loss(selected, truth, reduction="sum") / max(selected.numel(), 1)


class FedProxLoss(nn.Module):
    def __init__(self, mu: float) -> None:
        super().__init__()
        self.mu = mu
        self.huber = MaskedHuberLoss()

    def forward(
        self, predicted_ratio: Tensor, target_ratio: Tensor, observed: Tensor,
        model: nn.Module, global_parameters: Mapping[str, Tensor],
    ) -> Tensor:
        loss = self.huber(1.0 - predicted_ratio, 1.0 - target_ratio, observed)
        if self.mu:
            penalty = sum(
                (weight - global_parameters[name].detach()).square().sum()
                for name, weight in model.named_parameters()
            )
            loss = loss + (self.mu / 2.0) * penalty
        return loss


def persistence_loss(inputs: Tensor, targets: Tensor, observed: Tensor) -> Tensor:
    current_speed = inputs[..., -1, 0].unsqueeze(-1).expand_as(targets)
    return MaskedHuberLoss()(1.0 - current_speed, 1.0 - targets, observed)
