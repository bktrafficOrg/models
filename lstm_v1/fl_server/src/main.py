"""Entry point for the BKTraffic federated learning server."""

import json
import logging
import os
import signal
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType

from .core.constants import DEFAULT_GRPC_HOST
from .domain.models import LocalConfig

_LOGGER = logging.getLogger(__name__)
_DEFAULT_SEED_PATH = Path(__file__).resolve().parents[1] / "assets" / "initial_model.pt"


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds")
        event = {
            "timestamp": timestamp,
            "level": record.levelname,
            "component": record.name,
            "round_id": getattr(record, "round_id", None),
            "agent_id": getattr(record, "agent_id", None),
            "message": record.getMessage(),
        }
        if record.exc_info:
            event["exception"] = self.formatException(record.exc_info)
        return json.dumps(event, ensure_ascii=False)


def main() -> int:
    handler = logging.StreamHandler()
    handler.setFormatter(_JsonLogFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.captureWarnings(True)

    shutdown_signal: int | None = None

    def request_shutdown(signum: int, _frame: FrameType | None) -> None:
        nonlocal shutdown_signal
        shutdown_signal = signum

    try:
        with ExitStack() as cleanup:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous = signal.signal(signum, request_shutdown)
                cleanup.callback(signal.signal, signum, previous)

            from .coordinator import RoundManager
            from .coordinator.config_manager import ConfigManager
            from .network.control_plane import ControlPlaneClient
            from .network.grpc_server import GrpcServer
            from .storage import ModelRegistry
            from .core.constants import CHECKPOINT_SCHEMA

            config = LocalConfig.from_env_and_optional_yaml()
            control_plane = ControlPlaneClient(config)
            registry = ModelRegistry(
                config.checkpoint_dir / CHECKPOINT_SCHEMA,
                initial_weights_path=os.environ.get("FL_INITIAL_WEIGHTS_PATH", str(_DEFAULT_SEED_PATH)) or None,
                initial_scaler=(
                    float(os.environ.get("FL_SCALER_MEAN_KMH", "50")),
                    float(os.environ.get("FL_SCALER_STD_KMH", "20")),
                ),
            )
            manager = RoundManager(registry)
            server = GrpcServer(config, manager, control_plane)
            config_manager = ConfigManager(config, manager, control_plane)
            cleanup.callback(config_manager.stop)
            cleanup.callback(server.stop)
            cleanup.callback(manager.shutdown)

            server.start()
            manager.start_scheduler()
            config_manager.start()
            _LOGGER.info("gRPC server listening on %s:%d", DEFAULT_GRPC_HOST, server.port)
            while shutdown_signal is None and server.wait_for_termination(timeout=0.25):
                pass
            if shutdown_signal is not None:
                _LOGGER.info("Shutdown requested by %s", signal.Signals(shutdown_signal).name)
        _LOGGER.info("Server stopped")
    except Exception:
        _LOGGER.exception("Federated learning server failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
