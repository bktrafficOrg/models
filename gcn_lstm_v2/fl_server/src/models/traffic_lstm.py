"""Graph convolution followed by a shared per-node temporal model."""

import torch
from torch import Tensor, nn

from ..core.constants import FEATURE_COLUMNS


class _GraphConv(nn.Module):
    """Unweighted GCN with symmetric degree normalization and added self-loops."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        projected = self.linear(x)
        node_count = x.size(-2)
        nodes = torch.arange(node_count, device=x.device)
        source = torch.cat((edge_index[0], nodes))
        target = torch.cat((edge_index[1], nodes))

        degree = projected.new_zeros(node_count)
        degree.index_add_(0, target, projected.new_ones(target.shape))
        inverse_sqrt_degree = degree.rsqrt()
        normalization = inverse_sqrt_degree[source] * inverse_sqrt_degree[target]

        messages = projected.index_select(-2, source) * normalization.unsqueeze(-1)
        return torch.zeros_like(projected).index_add_(-2, target, messages) + self.bias


class LightweightTrafficLSTM(nn.Module):
    """Forecast per-node traffic using the same parameters across all nodes."""

    def __init__(
        self,
        in_channels: int = len(FEATURE_COLUMNS),
        gcn_hidden: int = 16,
        lstm_hidden: int = 32,
        out_steps: int = 6,
    ) -> None:
        super().__init__()
        if any(
            type(size) is not int or size < 1
            for size in (in_channels, gcn_hidden, lstm_hidden, out_steps)
        ):
            raise ValueError("Model dimensions must be positive integers")

        self.gcn = _GraphConv(in_channels, gcn_hidden)
        self.lstm = nn.LSTM(gcn_hidden, lstm_hidden, batch_first=True)
        self.head = nn.Linear(lstm_hidden, out_steps)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Map [B, T, N, F] to [B, N, out_steps], with an optional batch axis.

        The same graph applies to every time step and batch item. Each column
        of the long tensor `edge_index` lists one source and destination node.
        """
        if x.ndim not in (3, 4) or x.size(-1) != self.gcn.linear.in_features:
            raise ValueError("x must have shape [B, T, N, in_channels] or [T, N, in_channels]")
        if (
            edge_index.ndim != 2
            or edge_index.size(0) != 2
            or edge_index.dtype != torch.long
            or edge_index.device != x.device
        ):
            raise ValueError("edge_index must be a long tensor of shape [2, E] on x's device")

        unbatched = x.ndim == 3
        if unbatched:
            x = x.unsqueeze(0)
        batch_size, time_steps, node_count, _ = x.shape
        if not time_steps or not node_count:
            raise ValueError("x must contain at least one time step and one node")

        spatial = self.gcn(x, edge_index).relu()
        sequences = spatial.transpose(1, 2).reshape(
            batch_size * node_count, time_steps, self.lstm.input_size
        )
        _, (hidden, _) = self.lstm(sequences)
        forecast = self.head(hidden[-1]).reshape(batch_size, node_count, self.head.out_features)
        return forecast.squeeze(0) if unbatched else forecast
