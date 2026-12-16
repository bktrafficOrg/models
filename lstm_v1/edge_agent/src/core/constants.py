"""Traffic grid and transport limits."""

from datetime import timedelta
from typing import Final

BUCKET_MS: Final = 300_000
BUCKET: Final = timedelta(milliseconds=BUCKET_MS)
BUCKET_GRACE: Final = timedelta(minutes=1)
SCHEMA_VERSION: Final = "v1"
FEATURE_COLUMNS: Final = ("speed_kmh",)
CHECKPOINT_SCHEMA: Final = "lstm-v1-speed-zscore"
FORWARD_FILL_STEPS: Final = 3
VALIDATION_HORIZONS: Final = (5, 15, 30, 60)
SCHEMA_VERSION_METADATA_KEY: Final = "x-schema-version"
INPUT_FEATURES: Final = len(FEATURE_COLUMNS)
MAX_SPEED_RATIO: Final = 1.5
MAX_PREDICTION_BATCH: Final = 100
MAX_METADATA_SYNC_SECONDS: Final = 30
MAX_GRPC_BYTES: Final = 10 * 1024 * 1024
