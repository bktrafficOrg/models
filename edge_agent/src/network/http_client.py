"""Async NestJS metadata and prediction requests."""

import asyncio
import logging
from time import monotonic
from urllib.parse import quote

import httpx

from ..core.constants import INSTANCE_ID, LEASE_RETRY_SECONDS, MAX_PREDICTION_BATCH, SCHEMA_VERSION
from ..domain.models import Config, ObservationRecord, PulledMetadata, PredictionRecord, PulledTopology, TopologyCache

_LOGGER = logging.getLogger(__name__)


class HttpClient:
    def __init__(self, config: Config, session: httpx.AsyncClient) -> None:
        self._config = config
        self._session = session
        secret = config.agent_api_key.get_secret_value()
        self._headers = {"x-api-key": secret, "x-instance-id": INSTANCE_ID}
        if config.nestjs_auth == "bearer":
            self._headers["authorization"] = f"Bearer {secret}"
        self._lease_conflict: httpx.Response | None = None
        self._metadata_retry_at = 0.0
        self.lease_ttl: int | None = None

    @property
    def metadata_retry_delay(self) -> float:
        return max(0.0, self._metadata_retry_at - monotonic())

    async def pull_topology(self, etag: str | None = None) -> TopologyCache | None:
        headers: dict[str, str] = {}
        if etag is not None:
            headers["if-none-match"] = etag
        response = await self._request(
            "GET", "/api/agents/me/topology", headers=headers, allow_not_modified=True
        )
        if response.status_code == 304:
            if etag is None:
                raise ValueError("Unexpected topology response: 304 without a cached ETag")
            return None
        if response.status_code != 200:
            raise ValueError(f"Unexpected topology HTTP status {response.status_code}")
        topology = PulledTopology.model_validate_json(response.content)
        if topology.agent_id != self._config.agent_id:
            raise ValueError("Topology belongs to a different agent")
        return TopologyCache(
            backend_url=str(self._config.nestjs_base_url),
            etag=response.headers.get("etag"),
            topology=topology,
        )

    async def get_metadata(self) -> PulledMetadata:
        if self._lease_conflict is not None and self.metadata_retry_delay > 0:
            self._lease_conflict.raise_for_status()
        try:
            response = await self._request("GET", "/api/agents/me/metadata")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            path = f"/agents/{quote(self._config.agent_id, safe='')}/nodes"
            response = await self._request("GET", path)
        else:
            if response.status_code == 200:
                self._lease_conflict = None
                self._metadata_retry_at = 0.0
                ttl = response.headers.get("x-agent-lease-ttl-seconds", "")
                self.lease_ttl = int(ttl) if ttl.isascii() and ttl.isdecimal() and len(ttl) <= 16 else None
        finally:
            if self._lease_conflict is not None:
                self._metadata_retry_at = monotonic() + LEASE_RETRY_SECONDS
        return PulledMetadata.model_validate(response.json())

    async def release(self) -> None:
        try:
            await asyncio.wait_for(self._request("POST", "/api/agents/me/release"), timeout=3)
        except (httpx.HTTPError, asyncio.TimeoutError):
            _LOGGER.debug("Could not release the Agent lease during shutdown")

    async def acknowledge_command(self, command_id: str, status: str) -> None:
        agent_id = quote(self._config.agent_id, safe='')
        await self._request(
            "POST", f"/agents/{agent_id}/commands/{quote(command_id, safe='')}/ack",
            body={"status": status},
        )

    async def report_training_metrics(self, report: dict[str, object]) -> None:
        path = f"/agents/{quote(self._config.agent_id, safe='')}/training-metrics"
        await self._request("POST", path, body=report)

    async def report_local_training_metrics(self, report: dict[str, object]) -> None:
        await self._request(
            "POST", "/api/agents/me/local-training-metrics", body=report,
        )

    async def send_observations(self, records: list[ObservationRecord]) -> None:
        for offset in range(0, len(records), MAX_PREDICTION_BATCH):
            if self._lease_conflict is not None:
                return
            batch = records[offset : offset + MAX_PREDICTION_BATCH]
            await self._request(
                "POST", "/nodes/observations",
                body={"observations": [record.model_dump(mode="json", by_alias=True) for record in batch]},
            )

    async def send_predictions(self, records: list[PredictionRecord]) -> None:
        for offset in range(0, len(records), MAX_PREDICTION_BATCH):
            if self._lease_conflict is not None:
                return
            batch = records[offset : offset + MAX_PREDICTION_BATCH]
            await self._request(
                "POST", self._config.predictions_path,
                body={"submissions": [record.model_dump(mode="json", by_alias=True) for record in batch]},
            )

    async def _request(
        self, method: str, path: str, *, body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None, allow_not_modified: bool = False
    ) -> httpx.Response:
        url = str(self._config.nestjs_base_url).rstrip("/") + path
        request_headers = {**(headers or {}), **self._headers, "x-schema-version": SCHEMA_VERSION}
        for attempt in range(self._config.http_retries + 1):
            try:
                response = await self._session.request(
                    method, url, headers=request_headers, json=body,
                    timeout=self._config.request_timeout_seconds,
                )
                if allow_not_modified and response.status_code == 304:
                    return response
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status == 409 and self._lease_conflict is None:
                    self._lease_conflict = exc.response
                    self._metadata_retry_at = monotonic() + LEASE_RETRY_SECONDS
                    _LOGGER.warning(
                        "Agent API key is held by another active instance or our lease has expired. "
                        "Pausing uploads until metadata sync succeeds."
                    )
                if attempt == self._config.http_retries or not (status in (408, 429) or status >= 500):
                    raise
            except httpx.TransportError:
                if attempt == self._config.http_retries:
                    raise
            await asyncio.sleep(0.25 * 2 ** attempt)
        raise RuntimeError("HTTP retry loop finished without a response")
