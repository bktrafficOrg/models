"""Select participants using their recent activity and round history."""

import json
import logging
import os
from dataclasses import asdict, dataclass
from math import ceil, isfinite
from pathlib import Path
from random import sample

from ..storage.atomic_file import atomic_write

_LOGGER = logging.getLogger(__name__)
_DURATION_ALPHA = 0.3


@dataclass(frozen=True, slots=True)
class CohortConfig:
    enabled: bool = True
    oversubscription_factor: float = 1.2
    priority_ratio: float = 0.7
    slow_deadline_multiplier: float = 1.4
    max_deadline_sec: int = 3600
    active_ttl_sec: int = 300
    max_consecutive_failures: int = 3
    base_cooldown_rounds: int = 5
    max_cooldown_rounds: int = 20

    @classmethod
    def from_env(cls) -> "CohortConfig":
        enabled = os.getenv("ENABLE_COHORT_SELECTION", "true").strip().lower()
        if enabled not in {"true", "false", "1", "0"}:
            raise ValueError("ENABLE_COHORT_SELECTION must be true, false, 1 or 0")
        return cls(
            enabled=enabled in {"true", "1"},
            oversubscription_factor=float(os.getenv("COHORT_OVERSUBSCRIPTION_FACTOR", "1.2")),
            priority_ratio=float(os.getenv("COHORT_PRIORITY_RATIO", "0.7")),
            slow_deadline_multiplier=float(os.getenv("SLOW_AGENT_DEADLINE_MULTIPLIER", "1.4")),
            max_deadline_sec=int(os.getenv("MAX_ROUND_DEADLINE_SEC", "3600")),
            active_ttl_sec=int(os.getenv("AGENT_ACTIVE_TTL_SEC", "300")),
            max_consecutive_failures=int(os.getenv("MAX_CONSECUTIVE_FAILURES", "3")),
            base_cooldown_rounds=int(os.getenv("BASE_COOLDOWN_ROUNDS", "5")),
            max_cooldown_rounds=int(os.getenv("MAX_COOLDOWN_ROUNDS", "20")),
        )

    def __post_init__(self) -> None:
        if not isfinite(self.oversubscription_factor) or self.oversubscription_factor < 1:
            raise ValueError("COHORT_OVERSUBSCRIPTION_FACTOR must be finite and at least 1")
        if not 0 <= self.priority_ratio <= 1:
            raise ValueError("COHORT_PRIORITY_RATIO must be between 0 and 1")
        if not isfinite(self.slow_deadline_multiplier) or self.slow_deadline_multiplier < 1:
            raise ValueError("SLOW_AGENT_DEADLINE_MULTIPLIER must be finite and at least 1")
        for name, value in (
            ("MAX_ROUND_DEADLINE_SEC", self.max_deadline_sec),
            ("AGENT_ACTIVE_TTL_SEC", self.active_ttl_sec),
            ("MAX_CONSECUTIVE_FAILURES", self.max_consecutive_failures),
            ("BASE_COOLDOWN_ROUNDS", self.base_cooldown_rounds),
            ("MAX_COOLDOWN_ROUNDS", self.max_cooldown_rounds),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(slots=True)
class AgentHistory:
    last_seen_at: float
    missed_rounds: int = 0
    consecutive_failures: int = 0
    cooldown_until_round: int = 0
    cooldown_level: int = 0
    avg_duration: float | None = None

    def __post_init__(self) -> None:
        counters = (self.missed_rounds, self.consecutive_failures, self.cooldown_until_round, self.cooldown_level)
        if any(type(value) is not int or value < 0 for value in counters):
            raise ValueError("Invalid cohort history counters")
        values = [self.last_seen_at]
        if self.avg_duration is not None:
            values.append(self.avg_duration)
        if any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in values):
            raise ValueError("Invalid cohort history timestamp or duration")


class CohortSelection:
    """Track participation under the round manager's lock."""

    def __init__(self, config: CohortConfig, history_path: Path) -> None:
        self._config = config
        self._history_path = history_path
        self._last_round, self._history = self._load() if config.enabled else (0, {})

    def _load(self) -> tuple[int, dict[str, AgentHistory]]:
        try:
            raw = json.loads(self._history_path.read_text(encoding="utf-8"))
            if "last_round" in raw:
                last_round = raw["last_round"]
                if type(last_round) is not int or last_round < 0:
                    raise ValueError("Invalid cohort round number")
                return last_round, {agent_id: AgentHistory(**history) for agent_id, history in raw["agents"].items()}
            # The previous format counted failed invitations as misses, so only carry forward liveness and duration.
            return 0, {
                agent_id: AgentHistory(last_seen_at=history["last_seen_at"], avg_duration=history.get("avg_duration"))
                for agent_id, history in raw.items()
            }
        except FileNotFoundError:
            return 0, {}
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            _LOGGER.warning("Could not restore cohort history from %s", self._history_path, exc_info=True)
            return 0, {}

    def next_round(self, committed_round: int) -> int:
        return max(self._last_round, committed_round) + 1

    def record_seen(self, agent_id: str, now: float) -> None:
        if not self._config.enabled:
            return
        history = self._history.get(agent_id)
        if history is None:
            self._history[agent_id] = AgentHistory(now)
        else:
            history.last_seen_at = now

    def eligible_agents(self, now: float, current_round: int) -> tuple[frozenset[str], int]:
        quarantined = {
            agent_id for agent_id, history in self._history.items()
            if current_round < history.cooldown_until_round
        }
        eligible = frozenset(
            agent_id for agent_id, history in self._history.items()
            if now - history.last_seen_at <= self._config.active_ttl_sec and agent_id not in quarantined
        )
        return eligible, len(quarantined)

    def select(self, eligible: frozenset[str], max_clients: int) -> frozenset[str] | None:
        if not self._config.enabled:
            return None
        if len(eligible) <= max_clients:
            return eligible
        factor = self._config.oversubscription_factor
        size = len(eligible) if factor >= len(eligible) / max_clients else ceil(max_clients * factor)
        priority_count = round(size * self._config.priority_ratio)
        ranked = sample(sorted(eligible), len(eligible))
        ranked.sort(key=lambda agent_id: self._history[agent_id].missed_rounds, reverse=True)
        return frozenset(ranked[:priority_count] + sample(ranked[priority_count:], size - priority_count))

    def deadline_seconds(self, selected: frozenset[str] | None, base_seconds: int) -> float:
        if selected is None or base_seconds >= self._config.max_deadline_sec:
            return base_seconds
        slow = sum((self._history[agent_id].avg_duration or 0) > 0.7 * base_seconds for agent_id in selected)
        if slow * 2 > len(selected):
            return min(base_seconds * self._config.slow_deadline_multiplier, self._config.max_deadline_sec)
        return base_seconds

    def finish_round(
        self, current_round: int, eligible: frozenset[str], selected: frozenset[str] | None,
        durations: dict[str, float],
    ) -> None:
        if selected is None:
            return
        self._last_round = current_round
        for agent_id in eligible - selected:
            self._history[agent_id].missed_rounds += 1
        for agent_id in selected.difference(durations):
            self._record_failure(agent_id, current_round)
        for agent_id, duration in durations.items():
            history = self._history[agent_id]
            history.missed_rounds = 0
            history.consecutive_failures = 0
            history.cooldown_level = 0
            history.cooldown_until_round = 0
            previous = history.avg_duration
            history.avg_duration = (
                duration if previous is None else _DURATION_ALPHA * duration + (1 - _DURATION_ALPHA) * previous
            )
        try:
            payload = {
                "last_round": current_round,
                "agents": {agent_id: asdict(history) for agent_id, history in self._history.items()},
            }
            atomic_write(self._history_path, json.dumps(payload).encode("utf-8"))
        except OSError:
            _LOGGER.warning("Could not save cohort history to %s", self._history_path, exc_info=True)

    def _record_failure(self, agent_id: str, current_round: int) -> None:
        history = self._history[agent_id]
        history.missed_rounds = 0
        history.consecutive_failures += 1
        if history.consecutive_failures < self._config.max_consecutive_failures:
            return
        history.consecutive_failures = 0
        history.cooldown_level += 1
        maximum = self._config.max_cooldown_rounds
        shift = min(history.cooldown_level - 1, maximum.bit_length())
        penalty = min(self._config.base_cooldown_rounds << shift, maximum)
        history.cooldown_until_round = current_round + penalty + 1
        _LOGGER.warning(
            "Agent entered cooldown for %d rounds (level=%d, eligible_from_round=%d)",
            penalty, history.cooldown_level, history.cooldown_until_round,
            extra={"agent_id": agent_id, "round_id": current_round},
        )
