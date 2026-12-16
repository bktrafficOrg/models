"""Data and checkpoint contracts for the supported traffic models."""

from dataclasses import dataclass
from datetime import timedelta

from .constants import CHECKPOINT_SCHEMA

@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    minutes: int
    input_steps: int
    output_steps: int
    checkpoint_schema: str
    single_node: bool = False

    @property
    def bucket(self) -> timedelta:
        return timedelta(minutes=self.minutes)


V1 = ModelProfile("lstm-v1", 5, 12, 12, CHECKPOINT_SCHEMA, single_node=True)
