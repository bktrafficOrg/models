"""Domain enumerations."""

from enum import Enum


class RoundState(str, Enum):
    """Lifecycle states for a federated-learning round."""

    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    AGGREGATING = "AGGREGATING"
    EVALUATING = "EVALUATING"
    COMMITTED = "COMMITTED"
    CANCELLED = "CANCELLED"


class QualityGateMode(str, Enum):
    """Loss thresholds selected in the control plane."""

    ABSOLUTE = "ABSOLUTE"
    RATIO = "RATIO"
    BOTH = "BOTH"
    DISABLED = "DISABLED"

    @property
    def checks_absolute(self) -> bool:
        return self in (self.ABSOLUTE, self.BOTH)

    @property
    def checks_ratio(self) -> bool:
        return self in (self.RATIO, self.BOTH)
