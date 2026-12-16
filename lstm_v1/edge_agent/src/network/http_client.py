"""Async NestJS metadata and prediction requests."""

import asyncio
import logging
from urllib.parse import quote

import httpx

from ..core.constants import MAX_PREDICTION_BATCH, SCHEMA_VERSION
from ..domain.models import Config, ObservationRecord, PulledMetadata, PredictionRecord, PulledTopology, TopologyCache

from .lease import LeaseState

_LOGGER = logging.getLogger(__name__)


class LeaseConflict(httpx.HTTPStatusError):
    """The Control Plane rejected the lease presented by this request."""


class HttpClient:
    def __init__(self, config: Config, session: httpx.AsyncClient, lease: LeaseState | None = None) -> None:
        self._config = config
        self._session = session
        secret = config.agent_api_key.get_secret_value()
        self._headers = {"x-api-key": secret}
        self.lease = lease if lease is not None else LeaseState()
        if config.nestjs_auth == "bearer":
            self._headers["authorization"] = f"Bearer {secret}"

    @property
    def metadata_retry_delay(self) -> float:
        return self.lease.retry_delay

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
        response = await self._request("GET", "/api/agents/me/metadata")
        token = response.headers.get("x-lease-token", "")
        if not token or not token.strip() or len(token) > 128:
            raise ValueError("Control plane metadata response is missing a valid lease token")
        ttl = response.headers.get("x-agent-lease-ttl-seconds", "")
        self.lease.update(token, int(ttl) if ttl.isascii() and ttl.isdecimal() and len(ttl) <= 16 else None)
        return PulledMetadata.model_validate(response.json())

    async def release(self) -> None:
        if not self.lease.token:
            return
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
            if not self.lease.token:
                return
            batch = records[offset : offset + MAX_PREDICTION_BATCH]
            await self._request(
                "POST", "/nodes/observations",
                body={"observations": [record.model_dump(mode="json", by_alias=True) for record in batch]},
            )

    async def send_predictions(self, records: list[PredictionRecord]) -> None:
        for offset in range(0, len(records), MAX_PREDICTION_BATCH):
            if not self.lease.token:
                return
            batch = records[offset : offset + MAX_PREDICTION_BATCH]
            await self._request(
                "POST", self._config.predictions_path,
                body={"submissions": [record.model_dump(mode="json", by_alias=True, exclude_none=True) for record in batch]},
            )

    async def _request(
        self, method: str, path: str, *, body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None, allow_not_modified: bool = False
    ) -> httpx.Response:
        url = str(self._config.nestjs_base_url).rstrip("/") + path
        for attempt in range(self._config.http_retries + 1):
            if self.metadata_retry_delay > 0:
                raise httpx.RequestError("Waiting for the Agent lease retry interval")
            token = self.lease.token
            if not token and path != "/api/agents/me/metadata":
                raise httpx.RequestError("Agent lease is unavailable")
            request_headers = {
                **(headers or {}), **self._headers, "x-schema-version": SCHEMA_VERSION,
                "x-instance-id": token,
            }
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
                if status == 409:
                    try:
                        error = exc.response.json()
                    except ValueError:
                        error = None
                    if isinstance(error, dict) and error.get("code") == "AGENT_LEASE_CONFLICT":
                        self.lease.reject(token, exc.response.headers.get("retry-after", ""))
                        raise LeaseConflict(str(exc), request=exc.request, response=exc.response) from exc
                if attempt == self._config.http_retries or not (status in (408, 429) or status >= 500):
                    raise
            except httpx.TransportError:
                if attempt == self._config.http_retries:
                    raise
            await asyncio.sleep(0.25 * 2 ** attempt)
        raise RuntimeError("HTTP retry loop finished without a response")
