"""Immutable protocol and service constants."""

from typing import Final

PROTO_PACKAGE: Final[str] = "bktraffic.fl.v1"
DEFAULT_GRPC_HOST: Final[str] = "0.0.0.0"
DEFAULT_GRPC_PORT: Final[int] = 50051
DEFAULT_CONFIG_PATH: Final[str] = "config/server.yaml"

AUTH_METADATA_KEY: Final[str] = "authorization"
AGENT_ID_METADATA_KEY: Final[str] = "x-agent-id"
BEARER_PREFIX: Final[str] = "Bearer "

SECONDS_PER_DAY: Final[int] = 24 * 60 * 60

SCHEMA_VERSION: Final = "lstm-v1"
CHECKPOINT_SCHEMA: Final = "lstm-v1-speed-zscore"
FEATURE_COLUMNS: Final = ("speed_kmh",)
SCHEMA_VERSION_METADATA_KEY: Final = "x-schema-version"
BUCKET_MS: Final = 5 * 60_000
BUCKET_GRACE_MS: Final = 60_000
