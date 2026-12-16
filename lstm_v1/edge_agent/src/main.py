"""Run the camera API and background workers on one asyncio loop."""

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import FrameType
from zoneinfo import ZoneInfo

import httpx
import torch
import uvicorn
from pydantic import ValidationError
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import FastAPI

from .api.local_server import create_app
from .core.constants import BUCKET_GRACE, MAX_METADATA_SYNC_SECONDS
from .core.model_profiles import V1
from .core.runtime_state import RuntimeState, run_cpu
from .domain.models import PROJECT_ROOT, Config, TopologyCache
from .models.architecture import ResidualTrafficLSTM
from .network.grpc_client import GrpcClient
from .network.http_client import HttpClient, LeaseConflict
from .providers.sqlite_provider import SQLiteProvider
from .workers.aggregator_job import AggregatorJob
from .workers.command_job import CommandJob
from .workers.drift_monitor import DriftMonitor
from .workers.inference_job import InferenceJob
from .workers.training_job import TrainingJob

_LOGGER = logging.getLogger(__name__)
_LOCAL_TRAINING_JOB_ID = "local_training_cron"


async def _periodic(
    name: str, action: Callable[[], Awaitable[None]], interval: int | Callable[[], float],
) -> None:
    while True:
        try:
            await action()
        except Exception:
            _LOGGER.exception("%s failed", name)
        await asyncio.sleep(interval() if callable(interval) else interval)


async def _aggregate_on_signal(job: AggregatorJob, trigger: asyncio.Event) -> None:
    while True:
        await trigger.wait()
        trigger.clear()
        try:
            await job.run_once()
        except Exception:
            _LOGGER.exception("Aggregation failed")


def _read_topology_cache(path: Path, config: Config) -> TopologyCache | None:
    try:
        cache = TopologyCache.model_validate_json(path.read_bytes())
        if (
            cache.topology.agent_id == config.agent_id
            and cache.backend_url == str(config.nestjs_base_url)
        ):
            return cache
    except FileNotFoundError:
        pass
    except (OSError, ValidationError):
        _LOGGER.warning("Could not read topology cache at %s", path)
    return None


def _write_topology_cache(path: Path, cache: TopologyCache) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
        try:
            temporary.write(cache.model_dump_json(by_alias=True).encode("utf-8"))
            temporary.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


async def _startup_topology(
    http: HttpClient, cached: TopologyCache | None, stopping: asyncio.Event,
) -> tuple[TopologyCache, bool] | None:
    while not stopping.is_set():
        try:
            await http.get_metadata()
            latest = await http.pull_topology(cached.etag if cached else None)
            break
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                status = exc.response.status_code
                if isinstance(exc, LeaseConflict):
                    if cached is not None:
                        return cached, False
                    try:
                        await asyncio.wait_for(stopping.wait(), timeout=http.metadata_retry_delay)
                    except asyncio.TimeoutError:
                        pass
                    continue
                if status not in (408, 429) and status < 500:
                    raise
            if cached is None:
                raise RuntimeError("Could not fetch topology and no usable topology cache exists") from exc
            _LOGGER.warning("Control plane unavailable. Using cached topology.")
            return cached, False
    else:
        return None
    if latest is not None:
        return latest, True
    if cached is None:
        raise RuntimeError("Control plane returned 304 without a topology cache")
    return cached, False


def application(config: Config, *, stopping: asyncio.Event | None = None) -> FastAPI:
    zone = ZoneInfo(config.timezone)
    provider = SQLiteProvider(
        config.db_path, zone=zone, raw_retention_days=config.raw_retention_days,
        aggregate_retention_days=config.aggregate_retention_days,
    )

    cache_path = config.db_path.with_name("topology_cache.json")
    state = RuntimeState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with provider, httpx.AsyncClient() as session, AsyncExitStack() as cleanup:
            http = HttpClient(config, session)
            cleanup.push_async_callback(http.release)
            cached = await run_cpu(lambda: _read_topology_cache(cache_path, config))
            initial = await _startup_topology(http, cached, stopping or asyncio.Event())
            if initial is None:
                yield
                return
            current, updated = initial
            topology = current.topology
            profile = V1
            await provider.apply_topology(topology, topology.metadata())
            if updated:
                await run_cpu(lambda: _write_topology_cache(cache_path, current))
            state.fl_mode = topology.fl_mode
            state.share_node_data = topology.share_node_data
            if topology.fl_servers is not None:
                _LOGGER.info("Loaded %d eligible FL servers from topology", len(topology.fl_servers))
            grpc_client = GrpcClient(config, http.lease, schema_version=profile.model_id)
            try:
                sync_lock = asyncio.Lock()
                scheduler = AsyncIOScheduler(timezone=zone)
                local_cron = None

                def apply_training_config(epochs: int | None, cron: str | None) -> None:
                    nonlocal local_cron
                    training.set_local_training_epochs(config.effective_local_training_epochs(epochs))
                    expression = cron or config.local_training_cron
                    if expression == local_cron:
                        return
                    schedule = CronTrigger.from_crontab(expression, timezone=zone)
                    if local_cron is None:
                        scheduler.add_job(
                            training._run_local, schedule, id=_LOCAL_TRAINING_JOB_ID,
                            coalesce=True, max_instances=1,
                            **({} if topology.auto_local_train_enabled else {"next_run_time": None}),
                        )
                    elif scheduler.get_job(_LOCAL_TRAINING_JOB_ID).next_run_time is None:
                        scheduler.modify_job(_LOCAL_TRAINING_JOB_ID, trigger=schedule)
                    else:
                        scheduler.reschedule_job(_LOCAL_TRAINING_JOB_ID, trigger=schedule)
                    local_cron = expression

                async def refresh_metadata() -> None:
                    async with sync_lock:
                        metadata = await http.get_metadata()
                        state.fl_mode = metadata.fl_mode
                        state.share_node_data = metadata.share_node_data
                        training.set_local_training_settings(
                            metadata.local_training or current.topology.local_training
                        )
                        remote_epochs = metadata.local_training_epochs
                        if remote_epochs is None:
                            remote_epochs = current.topology.local_training_epochs
                        apply_training_config(
                            remote_epochs, metadata.local_training_cron or current.topology.local_training_cron
                        )
                        job = scheduler.get_job(_LOCAL_TRAINING_JOB_ID)
                        if job is not None:
                            if not metadata.auto_local_train_enabled and job.next_run_time is not None:
                                scheduler.pause_job(_LOCAL_TRAINING_JOB_ID)
                                _LOGGER.info("Automatic local training cron paused")
                            elif metadata.auto_local_train_enabled and job.next_run_time is None:
                                scheduler.resume_job(_LOCAL_TRAINING_JOB_ID)
                                _LOGGER.info("Automatic local training cron resumed")
                        commands.receive(metadata.pending_commands)

                aggregator = AggregatorJob(provider, state, http)
                inference = InferenceJob(
                    provider, state, topology, http, config.confidence, refresh_metadata,
                    profile=profile, record_predictions=provider.record_drift_predictions,
                )
                training = TrainingJob(provider, state, topology, grpc_client, config, http=http, profile=profile)
                commands = CommandJob(http, aggregator, training)
                training.set_local_training_settings(topology.local_training)
                apply_training_config(topology.local_training_epochs, topology.local_training_cron)
                try:
                    await training.load_local_checkpoint()
                except (OSError, ValueError, RuntimeError):
                    _LOGGER.exception("Could not load the local inference checkpoint")
                if state.model is None:
                    state.model = ResidualTrafficLSTM().eval()
                    state.model_version = "persistence"

                async def poll_topology() -> None:
                    nonlocal current
                    latest = await http.pull_topology(current.etag)
                    if latest is None:
                        return
                    graph = latest.topology
                    async with state.topology_lock:
                        await provider.apply_topology(graph, graph.metadata())
                        previous = current.topology
                        if graph.nodes != previous.nodes or graph.edge_index != previous.edge_index:
                            inference.set_topology(graph)
                            state.latest_predictions = []
                        training.set_topology(graph)
                        if (previous.fl_servers or [None])[0] != (graph.fl_servers or [None])[0]:
                            training.invalidate_global_sync()
                        current = latest
                        training.set_local_training_settings(graph.local_training)
                        apply_training_config(graph.local_training_epochs, graph.local_training_cron)
                        if graph.fl_servers is not None and graph.fl_servers != previous.fl_servers:
                            _LOGGER.info(
                                "Topology updated with %d eligible FL servers", len(graph.fl_servers)
                            )
                    await run_cpu(lambda: _write_topology_cache(cache_path, latest))

                async def poll_training() -> None:
                    if http.metadata_retry_delay > 0:
                        return
                    try:
                        await refresh_metadata()
                    except (httpx.HTTPError, ValueError) as exc:
                        _LOGGER.warning("FL policy refresh failed: %s", type(exc).__name__)
                        return
                    if not http.lease.token or state.fl_mode == "PRIVATE":
                        return

                    graph = current.topology
                    if not graph.fl_servers:
                        _LOGGER.debug("No eligible FL servers in topology, skipping FL sync")
                        await grpc_client.set_server_address(None, use_config=False)
                        return
                    for index, server in enumerate(graph.fl_servers):
                        if graph is not current.topology:
                            break
                        try:
                            _LOGGER.debug(
                                "Contacting FL server %s at %s", server.id, server.grpc_addr
                            )
                            await grpc_client.set_server_address(server.grpc_addr, use_config=False)
                            await training.run_federated(
                                server_id=server.id, publish_model=index == 0,
                            )
                        except Exception:
                            _LOGGER.exception(
                                "FL sync failed for server %s at %s", server.id, server.grpc_addr
                            )

                trigger = asyncio.Event()

                async def notify_aggregator() -> None:
                    trigger.set()

                grace_minutes = int(BUCKET_GRACE.total_seconds() // 60)
                scheduler.add_job(
                    notify_aggregator,
                    CronTrigger(minute=f"{grace_minutes}-59/{profile.minutes}", second=0, timezone=zone),
                    coalesce=True, max_instances=1,
                )
                scheduler.start()
                trigger.set()

                async def watch_topology() -> None:
                    await asyncio.sleep(config.topology_poll_interval_sec)
                    await _periodic("topology sync", poll_topology, config.topology_poll_interval_sec)

                def metadata_interval() -> float:
                    if http.metadata_retry_delay > 0:
                        return http.metadata_retry_delay
                    lease_interval = http.lease.ttl / 3 if http.lease.ttl else MAX_METADATA_SYNC_SECONDS
                    return min(config.metadata_sync_seconds, MAX_METADATA_SYNC_SECONDS, lease_interval)

                async def watch_metadata() -> None:
                    stop = stopping or asyncio.Event()
                    while not stop.is_set():
                        http.lease.retry_requested.clear()
                        if http.metadata_retry_delay <= 0:
                            try:
                                await refresh_metadata()
                            except (httpx.HTTPError, ValueError) as exc:
                                _LOGGER.warning("Metadata sync failed: %s", type(exc).__name__)
                        delay = metadata_interval()
                        wake = asyncio.create_task(http.lease.retry_requested.wait())
                        stopped = asyncio.create_task(stop.wait())
                        try:
                            await asyncio.wait((wake, stopped), timeout=delay, return_when=asyncio.FIRST_COMPLETED)
                        finally:
                            wake.cancel()
                            stopped.cancel()
                            await asyncio.gather(wake, stopped, return_exceptions=True)

                workers = [
                    asyncio.create_task(watch_topology()),
                    asyncio.create_task(commands.run()),
                    asyncio.create_task(watch_metadata()),
                    asyncio.create_task(_aggregate_on_signal(aggregator, trigger)),
                    asyncio.create_task(inference.run()),
                    asyncio.create_task(inference.upload_predictions()),
                    asyncio.create_task(_periodic(
                        "training poll", poll_training, config.training_poll_seconds
                    )),
                ]
                drift_monitor = DriftMonitor(provider, state, training, config)

                async def monitor_drift() -> None:
                    await drift_monitor.run_once(next(iter(current.topology.nodes.values())))

                workers.append(asyncio.create_task(_periodic("drift evaluation", monitor_drift, 300)))
                try:
                    yield
                finally:
                    scheduler.shutdown(wait=False)
                    for worker in workers:
                        worker.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)
            finally:
                await grpc_client.close()

    return create_app(provider, lifespan=lifespan, predictions=lambda: state.latest_predictions)


class EdgeAgentServer(uvicorn.Server):
    def __init__(self, config: Config) -> None:
        self.stopping = asyncio.Event()
        super().__init__(uvicorn.Config(
            application(config, stopping=self.stopping),
            host=config.local_ingest_host, port=config.local_ingest_port,
        ))

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        # Uvicorn registers this handler for SIGINT and SIGTERM.
        self.stopping.set()
        super().handle_exit(sig, frame)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    settings = Path(os.environ.get("EDGE_CONFIG_PATH", PROJECT_ROOT / "config/settings.yaml"))
    config = Config.load(settings)
    torch.set_num_threads(config.torch_threads)
    EdgeAgentServer(config).run()


if __name__ == "__main__":
    main()
