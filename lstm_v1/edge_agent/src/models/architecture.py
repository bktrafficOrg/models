"""Graph and single-node traffic forecasting architectures."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from ..core.constants import INPUT_FEATURES
from ..core.interfaces import BasePredictor
from ..core.model_profiles import V1
from ..providers.preprocessor import SpeedScaler


class TrafficPredictor(nn.Module, BasePredictor):
    @classmethod
    def from_weights(cls, weights: Mapping[str, Tensor]) -> "TrafficPredictor":
        model = cls()
        expected = model.state_dict()
        if weights.keys() != expected.keys() or any(
            weights[name].shape != reference.shape or weights[name].dtype != reference.dtype
            for name, reference in expected.items()
        ):
            raise ValueError("Checkpoint has an incompatible model schema")
        model.load_state_dict(weights)
        return model

    @torch.inference_mode()
    def predict(self, features: Tensor, edge_index: Tensor | None = None) -> Tensor:
        return self(features, edge_index)


class ResidualTrafficLSTM(TrafficPredictor):
    """Forecast one node with two LSTM layers and a persistence residual."""

    def __init__(self) -> None:
        super().__init__()
        self.scaler = SpeedScaler(0.0, 1.0)
        self.train_cutoff_ts = 0
        self.lstm = nn.LSTM(INPUT_FEATURES, 32, num_layers=2, batch_first=True)
        self.head = nn.Linear(32, V1.output_steps)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features: Tensor, edge_index: Tensor | None = None) -> Tensor:
        # Workers keep a shared node axis for targets and observation masks.
        grouped = features.ndim == 4
        if grouped and features.size(1) == 1:
            features = features.squeeze(1)
        if features.ndim != 3 or features.shape[1:] != (V1.input_steps, INPUT_FEATURES):
            raise ValueError("Expected input features of shape [B, 12, 3] for one node")
        _, (hidden, _) = self.lstm(features)
        forecast = features[:, -1, :1] + self.head(hidden[-1])
        return forecast.unsqueeze(1) if grouped else forecast


    @torch.inference_mode()
    def predict_kmh(self, features: Tensor) -> Tensor:
        normalized = self.scaler.scale(features)
        return self.scaler.unscale(self(normalized)).clamp_min(0)
