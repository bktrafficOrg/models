"""Time-grid alignment, missing values, and tensor windows."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import cos, sin, tau
from zoneinfo import ZoneInfo

import torch
from torch import Tensor

from ..core.constants import BUCKET, SPATIAL_MAX_BUCKETS
from ..core.interfaces import TrafficFrame
from ..core.model_profiles import ModelProfile, V1

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def floor_bucket(value: datetime, bucket: timedelta = BUCKET) -> datetime:
    elapsed = value.astimezone(timezone.utc) - _EPOCH
    return _EPOCH + (elapsed // bucket) * bucket


def clock_features(bucket: datetime, zone: ZoneInfo) -> tuple[float, float]:
    local = bucket.astimezone(zone)
    angle = tau * (local.hour * 60 + local.minute) / (24 * 60)
    return sin(angle), cos(angle)


def impute_ratio(
    index: int,
    bucket: datetime,
    observations: dict[int, float],
    last_observed: dict[int, tuple[datetime, float]],
    neighbors: set[int],
    interval: timedelta = BUCKET,
) -> tuple[float, bool]:
    if index in observations:
        return observations[index], False
    if not observations:
        return 1.0, True
    previous = last_observed.get(index)
    if previous is not None:
        elapsed = bucket - previous[0]
        if elapsed == interval:
            return previous[1], True
        if interval < elapsed <= SPATIAL_MAX_BUCKETS * interval:
            nearby = [observations[node] for node in neighbors if node in observations]
            if nearby:
                return sum(nearby) / len(nearby), True
    return 1.0, True


def inference_features(frames: list[TrafficFrame], profile: ModelProfile = V1) -> Tensor | None:
    """Use the last contiguous frames from a single normalization version."""
    tail: list[TrafficFrame] = []
    for frame in reversed(frames[-profile.input_steps:]):
        if tail and tail[-1].bucket_time - frame.bucket_time != profile.bucket:
            break
        tail.append(frame)
    if not tail or not any(frame.observed.any().item() for frame in tail):
        return None
    if profile.single_node and (
        len(tail) != profile.input_steps or not tail[0].observed.all().item()
        or any(not frame.valid.all().item() or frame.versions != tail[0].versions for frame in tail)
    ):
        return None
    tail.reverse()
    features = [tail[0].features] * (profile.input_steps - len(tail))
    features.extend(frame.features for frame in tail)
    return torch.stack(features, dim=1).unsqueeze(0)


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
        if window[-1].bucket_time - window[0].bucket_time != (window_size - 1) * profile.bucket:
            continue
        history, future = window[:profile.input_steps], window[profile.input_steps:]
        history_valid = torch.stack([frame.valid for frame in history]).all(dim=0)
        mask = torch.stack([frame.observed for frame in future], dim=1) & history_valid[:, None]
        if profile.single_node:
            mask &= history[-1].observed[:, None]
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
