"""Traffic grid and transport limits."""

from datetime import timedelta
from typing import Final
from uuid import uuid4

BUCKET_MS: Final = 900_000
BUCKET: Final = timedelta(milliseconds=BUCKET_MS)
INPUT_STEPS: Final = 4
OUTPUT_STEPS: Final = 6
SCHEMA_VERSION: Final = "v1"
FEATURE_COLUMNS: Final = ("speed_ratio", "hour_sin", "hour_cos")
SCHEMA_VERSION_METADATA_KEY: Final = "x-schema-version"
INPUT_FEATURES: Final = len(FEATURE_COLUMNS)
SPATIAL_MAX_BUCKETS: Final = 4
MAX_SPEED_RATIO: Final = 1.5
MAX_PREDICTION_BATCH: Final = 100
MAX_METADATA_SYNC_SECONDS: Final = 30
INSTANCE_ID: Final = str(uuid4())
LEASE_RETRY_SECONDS: Final = 60
MAX_GRPC_BYTES: Final = 10 * 1024 * 1024
