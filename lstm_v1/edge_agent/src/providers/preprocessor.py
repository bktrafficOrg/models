"""Time-grid alignment, missing values, and tensor windows."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import cos, sin, tau
from zoneinfo import ZoneInfo

import torch
from torch import Tensor

from ..core.constants import BUCKET, BUCKET_GRACE, FORWARD_FILL_STEPS
from ..core.interfaces import TrafficFrame
from ..core.model_profiles import ModelProfile, V1

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def floor_bucket(value: datetime, bucket: timedelta = BUCKET) -> datetime:
    elapsed = value.astimezone(timezone.utc) - _EPOCH
    return _EPOCH + (elapsed // bucket) * bucket


def latest_closed_bucket(now: datetime) -> datetime:
    return floor_bucket(now - BUCKET_GRACE)


def clock_features(bucket: datetime, zone: ZoneInfo) -> tuple[float, float]:
    local = bucket.astimezone(zone)
    angle = tau * (local.hour * 60 + local.minute) / (24 * 60)
    return sin(angle), cos(angle)


def fill_speed(
    bucket: datetime, observed: float | None, previous: tuple[datetime, float] | None,
) -> float | None:
    if observed is not None:
        return observed
    if previous is not None and BUCKET <= bucket - previous[0] <= FORWARD_FILL_STEPS * BUCKET:
        return previous[1]
    return None


@dataclass(frozen=True)
class SpeedScaler:
    mean: float
    std: float

    @classmethod
    def fit(cls, frames: list[TrafficFrame]) -> "SpeedScaler":
        measured = torch.cat([frame.features[:, 0][frame.observed] for frame in frames])
        if measured.numel() == 0:
            raise ValueError("No measured speeds in training partition")
        measured = measured.double()
        std = measured.std(unbiased=False).item()
        return cls(measured.mean().item(), std if std > 1e-6 else 1.0)

    def scale(self, speeds: Tensor) -> Tensor:
        return (speeds - self.mean) / self.std

    def unscale(self, normalized: Tensor) -> Tensor:
        return normalized * self.std + self.mean


def temporal_split(frames: list[TrafficFrame]) -> tuple[list[TrafficFrame], list[TrafficFrame]]:
    # Reserve complete windows in both partitions, with no shared frames.
    validation_count = max(V1.input_steps + V1.output_steps, len(frames) // 5)
    return frames[:-validation_count], frames[-validation_count:]


def inference_features(frames: list[TrafficFrame], profile: ModelProfile = V1) -> Tensor | None:
    """Use the last contiguous frames from a single normalization version."""
    tail = frames[-profile.input_steps:]
    if len(tail) != profile.input_steps or not tail[-1].observed.all().item():
        return None
    if any(right.bucket_time - left.bucket_time != profile.bucket
           for left, right in zip(tail, tail[1:])):
        return None
    if any(not frame.valid.all().item() or frame.versions != tail[-1].versions for frame in tail):
        return None
    return torch.stack([frame.features for frame in tail], dim=1).unsqueeze(0)


@dataclass(frozen=True)
class TrainingWindows:
    inputs: Tensor
    targets: Tensor
    observed: Tensor
    free_flow_speeds: Tensor
    buckets_count: int

    @property
    def num_samples(self) -> int:
        return self.inputs.size(0)


def training_windows(frames: list[TrafficFrame], profile: ModelProfile = V1) -> TrainingWindows | None:
    inputs, targets, masks = [], [], []
    bucket_offsets: set[int] = set()
    window_size = profile.input_steps + profile.output_steps
    for offset in range(len(frames) - window_size + 1):
        window = frames[offset : offset + window_size]
        if any(right.bucket_time - left.bucket_time != profile.bucket
               for left, right in zip(window, window[1:])):
            continue
        history, future = window[:profile.input_steps], window[profile.input_steps:]
        # A bucket is invalid once the causal forward-fill limit is exceeded.
        window_valid = torch.stack([frame.valid for frame in window]).all(dim=0)
        mask = torch.stack([frame.observed for frame in future], dim=1)
        mask &= (window_valid & history[-1].observed)[:, None]
        if any(frame.versions != history[-1].versions for frame in window):
            continue
        if mask.any().item():
            inputs.append(torch.stack([frame.features for frame in history], dim=1))
            targets.append(torch.stack([frame.features[:, 0] for frame in future], dim=1))
            masks.append(mask)
            bucket_offsets.update(range(offset, offset + window_size))
    if not inputs:
        return None
    return TrainingWindows(
        torch.stack(inputs), torch.stack(targets), torch.stack(masks),
        frames[0].free_flow_speeds, len(bucket_offsets),
    )
