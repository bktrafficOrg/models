from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Optional as _Optional

DESCRIPTOR: _descriptor.FileDescriptor

class StatusRequest(_message.Message):
    __slots__ = ("round_id", "agent_id", "current_model_version")
    ROUND_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    CURRENT_MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    round_id: str
    agent_id: str
    current_model_version: str
    def __init__(self, round_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., current_model_version: _Optional[str] = ...) -> None: ...

class StatusResponse(_message.Message):
    __slots__ = ("round_id", "state", "min_clients", "collected_clients", "deadline_unix", "message", "training_active", "target_model_version", "deadline_unix_ms", "candidate_hash", "evaluation_deadline_unix_ms", "update_accepted", "validation_end_unix_ms")
    ROUND_ID_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    MIN_CLIENTS_FIELD_NUMBER: _ClassVar[int]
    COLLECTED_CLIENTS_FIELD_NUMBER: _ClassVar[int]
    DEADLINE_UNIX_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    TRAINING_ACTIVE_FIELD_NUMBER: _ClassVar[int]
    TARGET_MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    DEADLINE_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    CANDIDATE_HASH_FIELD_NUMBER: _ClassVar[int]
    EVALUATION_DEADLINE_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    UPDATE_ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    VALIDATION_END_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    round_id: str
    state: str
    min_clients: int
    collected_clients: int
    deadline_unix: int
    message: str
    training_active: bool
    target_model_version: str
    deadline_unix_ms: int
    candidate_hash: str
    evaluation_deadline_unix_ms: int
    update_accepted: bool
    validation_end_unix_ms: int
    def __init__(self, round_id: _Optional[str] = ..., state: _Optional[str] = ..., min_clients: _Optional[int] = ..., collected_clients: _Optional[int] = ..., deadline_unix: _Optional[int] = ..., message: _Optional[str] = ..., training_active: _Optional[bool] = ..., target_model_version: _Optional[str] = ..., deadline_unix_ms: _Optional[int] = ..., candidate_hash: _Optional[str] = ..., evaluation_deadline_unix_ms: _Optional[int] = ..., update_accepted: _Optional[bool] = ..., validation_end_unix_ms: _Optional[int] = ...) -> None: ...

class DownloadRequest(_message.Message):
    __slots__ = ("round_id", "agent_id")
    ROUND_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    round_id: str
    agent_id: str
    def __init__(self, round_id: _Optional[str] = ..., agent_id: _Optional[str] = ...) -> None: ...

class GlobalModelResponse(_message.Message):
    __slots__ = ("round_id", "model_weights", "model_hash", "created_at_unix", "model_version", "proximal_mu", "learning_rate", "local_epochs", "batch_size")
    ROUND_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    MODEL_HASH_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_UNIX_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    PROXIMAL_MU_FIELD_NUMBER: _ClassVar[int]
    LEARNING_RATE_FIELD_NUMBER: _ClassVar[int]
    LOCAL_EPOCHS_FIELD_NUMBER: _ClassVar[int]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    round_id: str
    model_weights: bytes
    model_hash: str
    created_at_unix: int
    model_version: str
    proximal_mu: float
    learning_rate: float
    local_epochs: int
    batch_size: int
    def __init__(self, round_id: _Optional[str] = ..., model_weights: _Optional[bytes] = ..., model_hash: _Optional[str] = ..., created_at_unix: _Optional[int] = ..., model_version: _Optional[str] = ..., proximal_mu: _Optional[float] = ..., learning_rate: _Optional[float] = ..., local_epochs: _Optional[int] = ..., batch_size: _Optional[int] = ...) -> None: ...

class LocalUpdateRequest(_message.Message):
    __slots__ = ("round_id", "agent_id", "model_weights", "num_samples", "local_loss", "update_hash", "baseline_loss", "base_model_version", "base_model_hash", "round_deadline_unix_ms", "validation_end_unix_ms")
    ROUND_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_WEIGHTS_FIELD_NUMBER: _ClassVar[int]
    NUM_SAMPLES_FIELD_NUMBER: _ClassVar[int]
    LOCAL_LOSS_FIELD_NUMBER: _ClassVar[int]
    UPDATE_HASH_FIELD_NUMBER: _ClassVar[int]
    BASELINE_LOSS_FIELD_NUMBER: _ClassVar[int]
    BASE_MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    BASE_MODEL_HASH_FIELD_NUMBER: _ClassVar[int]
    ROUND_DEADLINE_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    VALIDATION_END_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    round_id: str
    agent_id: str
    model_weights: bytes
    num_samples: int
    local_loss: float
    update_hash: str
    baseline_loss: float
    base_model_version: str
    base_model_hash: str
    round_deadline_unix_ms: int
    validation_end_unix_ms: int
    def __init__(self, round_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., model_weights: _Optional[bytes] = ..., num_samples: _Optional[int] = ..., local_loss: _Optional[float] = ..., update_hash: _Optional[str] = ..., baseline_loss: _Optional[float] = ..., base_model_version: _Optional[str] = ..., base_model_hash: _Optional[str] = ..., round_deadline_unix_ms: _Optional[int] = ..., validation_end_unix_ms: _Optional[int] = ...) -> None: ...

class UploadResponse(_message.Message):
    __slots__ = ("accepted", "message", "round_id")
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    ROUND_ID_FIELD_NUMBER: _ClassVar[int]
    accepted: bool
    message: str
    round_id: str
    def __init__(self, accepted: _Optional[bool] = ..., message: _Optional[str] = ..., round_id: _Optional[str] = ...) -> None: ...

class EvaluationRequest(_message.Message):
    __slots__ = ("round_id", "agent_id", "candidate_hash", "round_deadline_unix_ms", "val_loss", "current_loss", "persistence_loss", "observed_count", "validation_end_unix_ms")
    ROUND_ID_FIELD_NUMBER: _ClassVar[int]
    AGENT_ID_FIELD_NUMBER: _ClassVar[int]
    CANDIDATE_HASH_FIELD_NUMBER: _ClassVar[int]
    ROUND_DEADLINE_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    VAL_LOSS_FIELD_NUMBER: _ClassVar[int]
    CURRENT_LOSS_FIELD_NUMBER: _ClassVar[int]
    PERSISTENCE_LOSS_FIELD_NUMBER: _ClassVar[int]
    OBSERVED_COUNT_FIELD_NUMBER: _ClassVar[int]
    VALIDATION_END_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    round_id: str
    agent_id: str
    candidate_hash: str
    round_deadline_unix_ms: int
    val_loss: float
    current_loss: float
    persistence_loss: float
    observed_count: int
    validation_end_unix_ms: int
    def __init__(self, round_id: _Optional[str] = ..., agent_id: _Optional[str] = ..., candidate_hash: _Optional[str] = ..., round_deadline_unix_ms: _Optional[int] = ..., val_loss: _Optional[float] = ..., current_loss: _Optional[float] = ..., persistence_loss: _Optional[float] = ..., observed_count: _Optional[int] = ..., validation_end_unix_ms: _Optional[int] = ...) -> None: ...
