import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock

import httpx
import pytest

from edge_agent.src.domain.models import PendingCommand, utc_now
from edge_agent.src.workers.command_job import CommandJob


@pytest.mark.asyncio
async def test_command_ack_retry_does_not_repeat_training() -> None:
    http, aggregator, training = AsyncMock(), AsyncMock(), AsyncMock()
    job = CommandJob(http, aggregator, training)
    command = PendingCommand(
        commandId="command-id",
        command="FORCE_TRAIN_IGNORE_CKPT",
        expiresAt=utc_now() + timedelta(minutes=5),
    )
    acked = asyncio.Event()

    async def acknowledge(command_id: str, status: str) -> None:
        assert command_id == command.command_id
        assert status == "COMPLETED"
        if http.acknowledge_command.await_count == 1:
            job.receive([command])
            raise httpx.ConnectError("temporary disconnect")
        acked.set()

    http.acknowledge_command.side_effect = acknowledge
    training.run_local_training.return_value = True
    job.receive([command])
    worker = asyncio.create_task(job.run())
    try:
        await asyncio.wait_for(acked.wait(), timeout=1)
        training.run_local_training.assert_awaited_once_with(
            manual_trigger=True, ignore_checkpoint=True, bypass_min_buckets=True,
        )
        assert http.acknowledge_command.await_count == 2
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


@pytest.mark.asyncio
async def test_train_now_checks_new_buckets_and_all_data_bypasses_checkpoint() -> None:
    from pathlib import Path

    import torch

    from edge_agent.src.core.constants import BUCKET, INPUT_STEPS, OUTPUT_STEPS
    from edge_agent.src.core.interfaces import TrafficFrame
    from edge_agent.src.core.runtime_state import RuntimeState
    from edge_agent.src.domain.models import Config, LocalTrainingSettings, Topology
    from edge_agent.src.providers.preprocessor import floor_bucket
    from edge_agent.src.workers.training_job import TrainingJob

    http, transport, provider = AsyncMock(), AsyncMock(), AsyncMock()
    config = Config.load(Path(__file__).resolve().parents[1] / "config/settings.yaml")
    config.local_training_epochs = 1
    job = TrainingJob(
        provider, RuntimeState(), Topology(nodes={0: "one"}, edge_index=([], [])),
        transport, config, http=http,
    )
    latest = floor_bucket(utc_now()) - BUCKET
    size = INPUT_STEPS + OUTPUT_STEPS
    frames = [
        TrafficFrame(
            latest - (size - 1 - index) * BUCKET, torch.full((1, 3), 0.5),
            torch.tensor([True]), torch.tensor([True]), (1,), torch.tensor([40.0]),
        )
        for index in range(size)
    ]

    async def load_frames(start, end):
        return [frame for frame in frames if start <= frame.bucket_time <= end]

    provider.load_frames.side_effect = load_frames
    assert not await job.run_local_training(manual_trigger=True)
    job.set_local_training_settings(LocalTrainingSettings(minTrainingBuckets=size))
    assert await job.run_local_training(manual_trigger=True)
    assert not await job.run_local_training(manual_trigger=True)
    assert await job.run_local_training(
        manual_trigger=True, ignore_checkpoint=True, bypass_min_buckets=True,
    )
    assert provider.save_training_checkpoint.await_count == 2
    assert provider.save_training_checkpoint.await_args.args[0] == latest
