"""Execute commands sequentially and retry failed acknowledgements on the next poll."""

import asyncio
import logging
from datetime import datetime

import httpx

from ..domain.models import PendingCommand, utc_now
from ..network.http_client import HttpClient
from .aggregator_job import AggregatorJob
from .training_job import TrainingJob

_LOGGER = logging.getLogger(__name__)


class CommandJob:
    def __init__(self, http: HttpClient, aggregator: AggregatorJob, training: TrainingJob) -> None:
        self._http = http
        self._aggregator = aggregator
        self._training = training
        self._pending: list[PendingCommand] = []
        self._results: dict[str, tuple[datetime, str]] = {}
        self._ready = asyncio.Event()

    def receive(self, commands: list[PendingCommand]) -> None:
        self._pending = commands
        self._ready.set()

    async def run(self) -> None:
        while True:
            await self._ready.wait()
            self._ready.clear()
            now = utc_now()
            self._results = {
                key: result for key, result in self._results.items() if result[0] > now
            }
            for command in self._pending:
                if command.expires_at <= utc_now():
                    continue
                if command.command_id not in self._results:
                    status = await self._execute(command)
                    self._results[command.command_id] = (command.expires_at, status)
                _, status = self._results[command.command_id]
                try:
                    await self._http.acknowledge_command(command.command_id, status)
                except httpx.HTTPError:
                    _LOGGER.warning("Could not acknowledge command %s", command.command_id)

    async def _execute(self, command: PendingCommand) -> str:
        try:
            if command.command == "FORCE_AGGREGATE":
                await self._aggregator.force_aggregate()
            elif command.command in ("FORCE_TRAIN", "FORCE_TRAIN_IGNORE_CKPT"):
                override = command.command == "FORCE_TRAIN_IGNORE_CKPT"
                trained = await self._training.run_local_training(
                    manual_trigger=True, ignore_checkpoint=override, bypass_min_buckets=override,
                )
                if not trained:
                    return "FAILED"
            else:
                _LOGGER.warning("Unknown command %s", command.command)
                return "FAILED"
            return "COMPLETED"
        except Exception:
            _LOGGER.exception("Command %s failed", command.command_id)
            return "FAILED"
