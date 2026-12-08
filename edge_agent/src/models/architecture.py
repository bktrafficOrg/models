"""Node-shared GCN and recurrent residual forecast."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from ..core.constants import INPUT_FEATURES, INPUT_STEPS, OUTPUT_STEPS
from ..core.interfaces import BasePredictor


class _GraphConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.linear = nn.Linear(channels, 16, bias=False)
        self.bias = nn.Parameter(torch.zeros(16))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        projected = self.linear(x)
        nodes = torch.arange(x.size(-2), device=x.device)
        source = torch.cat((edge_index[0], nodes))
        target = torch.cat((edge_index[1], nodes))
        degree = projected.new_zeros(nodes.numel())
        degree.index_add_(0, target, projected.new_ones(target.shape))
        inverse = degree.rsqrt()
        norm = inverse[source] * inverse[target]
        messages = projected.index_select(-2, source) * norm.unsqueeze(-1)
        return torch.zeros_like(projected).index_add_(-2, target, messages) + self.bias


class LightweightTrafficLSTM(nn.Module, BasePredictor):
    def __init__(self, in_channels: int = INPUT_FEATURES) -> None:
        super().__init__()
        if in_channels != INPUT_FEATURES:
            raise ValueError(f"Model schema requires {INPUT_FEATURES} input features")
        self.gcn = _GraphConv(in_channels)
        self.lstm = nn.LSTM(16, 32, batch_first=True)
        self.head = nn.Linear(32, OUTPUT_STEPS)

    @classmethod
    def from_weights(cls, weights: Mapping[str, Tensor]) -> "LightweightTrafficLSTM":
        model = cls()
        expected = model.state_dict()
        if weights.keys() != expected.keys() or any(
            weights[name].shape != reference.shape or weights[name].dtype != reference.dtype
            for name, reference in expected.items()
        ):
            raise ValueError("Checkpoint has an incompatible model schema")
        model.load_state_dict(weights)
        return model

    def forward(self, features: Tensor, edge_index: Tensor) -> Tensor:
        """Map [B, N, 4, 3] to [B, N, 6] speed ratios."""
        if features.ndim != 4 or features.size(2) != INPUT_STEPS or features.size(3) != INPUT_FEATURES:
            raise ValueError("Expected input features of shape [B, N, 4, 3]")
        batch, nodes, steps, _ = features.shape
        spatial = self.gcn(features.transpose(1, 2), edge_index).relu()
        sequences = spatial.transpose(1, 2).reshape(batch * nodes, steps, 16)
        _, (hidden, _) = self.lstm(sequences)
        delta = self.head(hidden[-1]).sigmoid()
        return (1.0 - delta).reshape(batch, nodes, OUTPUT_STEPS)

    @torch.inference_mode()
    def predict(self, features: Tensor, edge_index: Tensor) -> Tensor:
        return self(features, edge_index)
