"""Custom exceptions raised by the federated-learning server."""


class FLServerError(Exception):
    """Base exception for server domain and protocol failures."""


class InvalidWeightsError(FLServerError):
    """Raised when uploaded model weights are malformed or unsafe."""


class RoundClosedError(FLServerError):
    """Raised when an operation targets a round that no longer accepts updates."""


class RoundNotFoundError(FLServerError):
    """Raised when a round identifier is unknown."""


class AuthError(FLServerError):
    """Raised when an agent cannot be authenticated."""


class AgentAccessDeniedError(FLServerError):
    """Raised when an authenticated agent lacks FL access."""


class ControlPlaneUnavailableError(FLServerError):
    """Raised when agent credentials cannot be verified with the control plane."""


class QualityCheckError(FLServerError):
    """Raised when an update fails configured quality thresholds."""


class ClientLimitError(FLServerError):
    """Raised when a round has reached its maximum number of clients."""


class ModelRegistryError(FLServerError):
    """Raised when the global checkpoint or its registry cannot be read or written."""
