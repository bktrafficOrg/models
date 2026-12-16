"""Two-layer residual LSTM for the single-node model."""

import torch
from torch import Tensor, nn

from ..core.constants import FEATURE_COLUMNS

class ResidualTrafficLSTM(nn.Module):
    """Checkpoint architecture shared with the single-node Edge model."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(len(FEATURE_COLUMNS), 32, num_layers=2, batch_first=True)
        self.head = nn.Linear(32, 12)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features: Tensor) -> Tensor:
        _, (hidden, _) = self.lstm(features)
        return features[:, -1, :1] + self.head(hidden[-1])
