"""Configuration and records for the federated-learning domain."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit
from uuid import UUID
from zoneinfo import ZoneInfo

import yaml
from apscheduler.triggers.cron import CronTrigger

from ..core.constants import DEFAULT_CONFIG_PATH, DEFAULT_GRPC_PORT
from ..core.enums import QualityGateMode, RoundState
from ..core.exceptions import InvalidWeightsError


def _validate_count(name: str, value: int, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")


def _validate_number(name: str, value: float, *, positive: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        lower_bound = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {lower_bound}")


def _config_section(raw: Mapping[str, object], name: str) -> Mapping[str, Any]:
    section = raw.get(name)
    if not isinstance(section, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return section


@dataclass(frozen=True, slots=True)
class LocalConfig:
    server_id: UUID
    control_plane_url: str
    service_credentials: str = field(repr=False)
    grpc_port: int
    checkpoint_dir: Path
    fallback_config_path: Path
    config_poll_seconds: int | None = None

    @classmethod
    def from_env_and_optional_yaml(cls, path: str | Path | None = None) -> Self:
        app_dir = Path("/app")
        config_path = Path(
            path if path is not None else os.environ.get("FL_CONFIG_PATH") or app_dir / DEFAULT_CONFIG_PATH
        ).resolve()
        try:
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raw = {}
            yaml_dir = None
        else:
            yaml_dir = config_path.parent
        if not isinstance(raw, Mapping):
            raise ValueError("Server YAML must contain a top-level mapping")

        def setting(field: str, *names: str, default: object = None) -> object:
            for name in names:
                if name in os.environ:
                    return os.environ[name]
            return raw.get(field, default)

        required = {
            "FL_SERVER_ID": setting("serverId", "FL_SERVER_ID", "SERVER_ID"),
            "FL_SERVICE_CREDENTIALS": setting(
                "service_credentials", "FL_SERVICE_CREDENTIALS", "FL_SERVER_API_KEY"
            ),
            "CONTROL_PLANE_URL": setting(
                "control_plane_url", "CONTROL_PLANE_URL", "NESTJS_BASE_URL",
                "BACKEND_URL", "FL_CONTROL_PLANE_URL",
            ),
        }
        missing = [
            name for name, value in required.items()
            if value is None or (isinstance(value, str) and not value.strip())
        ]
        if missing:
            raise ValueError(f"Missing required FL server settings: {', '.join(missing)}")

        try:
            server_id = UUID(str(required["FL_SERVER_ID"]))
        except ValueError as exc:
            raise ValueError("FL_SERVER_ID must be the UUID issued by NestJS") from exc
        if server_id.version != 4:
            raise ValueError("FL_SERVER_ID must be a version 4 UUID")

        url = str(required["CONTROL_PLANE_URL"]).strip().rstrip("/")
        parts = urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
            or parts.query
            or parts.fragment
        ):
            raise ValueError("CONTROL_PLANE_URL must be an HTTP(S) base URL")

        credentials = required["FL_SERVICE_CREDENTIALS"]
        if (
            not isinstance(credentials, str)
            or not credentials.isascii()
            or any(c.isspace() for c in credentials)
        ):
            raise ValueError("FL_SERVICE_CREDENTIALS must be a token without whitespace")

        port = setting("grpc_port", "FL_GRPC_PORT", "GRPC_PORT", default=DEFAULT_GRPC_PORT)
        if isinstance(port, str) and port.isdecimal():
            port = int(port)
        if type(port) is not int or not 0 <= port <= 65_535:
            raise ValueError("FL_GRPC_PORT must be an integer between 0 and 65535")

        poll_interval = os.environ.get("CONFIG_POLL_SECONDS")
        if poll_interval is not None and (
            not poll_interval.isdecimal() or int(poll_interval) < 1
        ):
            raise ValueError("CONFIG_POLL_SECONDS must be a positive integer")

        checkpoint_path = setting(
            "checkpoint_dir", "CHECKPOINT_DIR", "FL_CHECKPOINTS_DIR",
            default=app_dir / "checkpoints",
        )
        if not isinstance(checkpoint_path, (str, Path)) or not str(checkpoint_path).strip():
            raise ValueError("CHECKPOINT_DIR must be a non-empty path")
        checkpoint_dir = (yaml_dir or app_dir) / checkpoint_path
        fallback_path = setting(
            "fallback_config_path", "FALLBACK_CONFIG_PATH", "FL_FALLBACK_CONFIG_PATH"
        )
        if fallback_path is not None and not isinstance(fallback_path, str):
            raise ValueError("FALLBACK_CONFIG_PATH must be a path")
        fallback_config_path = (
            (yaml_dir or checkpoint_dir) / fallback_path
            if fallback_path else checkpoint_dir / "remote_config.json"
        )
        return cls(
            server_id, url, credentials, port, checkpoint_dir.resolve(), fallback_config_path.resolve(),
            int(poll_interval) if poll_interval is not None else None,
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> Self:
        return cls.from_env_and_optional_yaml(path)


@dataclass(frozen=True, slots=True)
class RoundConfig:
    min_clients: int
    max_clients: int
    round_timeout_sec: int
    schedule_cron: str
    schedule_timezone: str
    trigger: CronTrigger = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_count("min_clients", self.min_clients)
        _validate_count("max_clients", self.max_clients, minimum=self.min_clients)
        _validate_count("round_timeout_sec", self.round_timeout_sec)
        if not isinstance(self.schedule_cron, str) or len(self.schedule_cron.split()) != 5:
            raise ValueError("schedule_cron must be a five-field crontab expression")
        if not isinstance(self.schedule_timezone, str):
            raise ValueError("schedule_timezone must be an IANA timezone")
        object.__setattr__(
            self, "trigger",
            CronTrigger.from_crontab(self.schedule_cron, timezone=ZoneInfo(self.schedule_timezone)),
        )


@dataclass(frozen=True, slots=True)
class FedProxConfig:
    proximal_mu: float
    learning_rate: float
    local_epochs: int
    batch_size: int

    def __post_init__(self) -> None:
        _validate_number("proximal_mu", self.proximal_mu)
        _validate_number("learning_rate", self.learning_rate, positive=True)
        _validate_count("local_epochs", self.local_epochs)
        _validate_count("batch_size", self.batch_size)


@dataclass(frozen=True, slots=True)
class QualityConfig:
    mode: QualityGateMode
    max_loss_ratio_vs_baseline: float | None = None
    max_abs_loss: float | None = None

    def __post_init__(self) -> None:
        mode = QualityGateMode(self.mode)
        object.__setattr__(self, "mode", mode)
        if mode.checks_ratio and self.max_loss_ratio_vs_baseline is None:
            raise ValueError("max_loss_ratio_vs_baseline is required for this quality gate mode")
        if mode.checks_absolute and self.max_abs_loss is None:
            raise ValueError("max_abs_loss is required for this quality gate mode")
        if self.max_loss_ratio_vs_baseline is not None:
            _validate_number(
                "max_loss_ratio_vs_baseline", self.max_loss_ratio_vs_baseline, positive=True
            )
        if self.max_abs_loss is not None:
            _validate_number("max_abs_loss", self.max_abs_loss)


@dataclass(frozen=True, slots=True)
class RemoteConfig:
    version: int
    training_enabled: bool
    round: RoundConfig
    fedprox: FedProxConfig
    quality_gate: QualityConfig
    local_training_cron: str | None = None
    local_training_epochs: int | None = None

    def __post_init__(self) -> None:
        _validate_count("configVersion", self.version)
        if type(self.training_enabled) is not bool:
            raise ValueError("training_enabled must be a boolean")

        if self.local_training_cron is not None:
            cron = self.local_training_cron
            if not isinstance(cron, str) or len(cron) > 128 or not all(
                re.fullmatch(r"(?:\*|[0-9]+(?:-[0-9]+)?)(?:/[0-9]+)?|[a-z]+(?:-[a-z]+)?", part, re.I)
                for field in cron.split() for part in field.split(",")
            ):
                raise ValueError("local_training_cron must be a five-field crontab expression")
            CronTrigger.from_crontab(cron)
        if self.local_training_epochs is not None:
            _validate_count("local_training_epochs", self.local_training_epochs)

    @classmethod
    def from_mapping(cls, raw: object) -> Self:
        """Validate a configuration snapshot from the control plane."""
        if not isinstance(raw, Mapping):
            raise ValueError("Remote configuration must be a JSON object")
        if any(key in raw and raw[key] is None
               for key in ("local_training_cron", "local_training_epochs")):
            raise ValueError("Local training configuration fields must not be null")
        try:
            return cls(
                version=raw["configVersion"],
                training_enabled=raw["training_enabled"],
                round=RoundConfig(**_config_section(raw, "round")),
                fedprox=FedProxConfig(**_config_section(raw, "fedprox")),
                quality_gate=QualityConfig(**_config_section(raw, "quality_gate")),
                **{key: raw[key] for key in ("local_training_cron", "local_training_epochs")
                   if key in raw},

            )
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid remote configuration fields") from exc


@dataclass(frozen=True, slots=True)
class ClientUpdate:
    round_id: str
    agent_id: str
    model_weights: bytes = field(repr=False)
    num_samples: int
    local_loss: float
    update_hash: str
    baseline_loss: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.round_id, str) or not self.round_id.strip():
            raise ValueError("round_id is required")
        if not isinstance(self.agent_id, str) or not self.agent_id.strip():
            raise ValueError("agent_id is required")
        if not isinstance(self.model_weights, bytes) or not self.model_weights:
            raise InvalidWeightsError("model_weights must contain a non-empty bytes payload")
        _validate_count("num_samples", self.num_samples)
        _validate_number("local_loss", self.local_loss)


@dataclass(frozen=True, slots=True)
class RoundMetrics:
    round_id: str
    state: RoundState
    collected_clients: int
    baseline_loss: float | None = None
    aggregated_loss: float | None = None
    timestamp_unix: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.round_id, str) or not self.round_id.strip():
            raise ValueError("round_id is required")
        object.__setattr__(self, "state", RoundState(self.state))
        _validate_count("collected_clients", self.collected_clients, minimum=0)
        _validate_count("timestamp_unix", self.timestamp_unix, minimum=0)
        if self.baseline_loss is not None:
            _validate_number("baseline_loss", self.baseline_loss)
        if self.aggregated_loss is not None:
            _validate_number("aggregated_loss", self.aggregated_loss)
