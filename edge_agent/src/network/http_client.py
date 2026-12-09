"""Async NestJS metadata and prediction requests."""

import asyncio
from urllib.parse import quote

import httpx

from ..core.constants import MAX_PREDICTION_BATCH, SCHEMA_VERSION
from ..domain.models import Config, ObservationRecord, PulledMetadata, PredictionRecord, PulledTopology, TopologyCache


class HttpClient:
    def __init__(self, config: Config, session: httpx.AsyncClient) -> None:
        self._config = config
        self._session = session
        secret = config.agent_api_key.get_secret_value()
        self._headers = (
            {"x-api-key": secret} if config.nestjs_auth == "x-api-key"
            else {"authorization": f"Bearer {secret}"}
        )

    async def pull_topology(self, etag: str | None = None) -> TopologyCache | None:
        headers = {"x-api-key": self._config.agent_api_key.get_secret_value()}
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
        try:
            response = await self._request("GET", "/api/agents/me/metadata")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            path = f"/agents/{quote(self._config.agent_id, safe='')}/nodes"
            response = await self._request("GET", path)
        return PulledMetadata.model_validate(response.json())

    async def acknowledge_command(self, command_id: str, status: str) -> None:
        agent_id = quote(self._config.agent_id, safe='')
        await self._request(
            "POST", f"/agents/{agent_id}/commands/{quote(command_id, safe='')}/ack",
            body={"status": status},
            headers={"x-api-key": self._config.agent_api_key.get_secret_value()},
        )

    async def report_training_metrics(self, report: dict[str, object]) -> None:
        path = f"/agents/{quote(self._config.agent_id, safe='')}/training-metrics"
        await self._request("POST", path, body=report)

    async def report_local_training_metrics(self, report: dict[str, object]) -> None:
        await self._request(
            "POST", "/api/agents/me/local-training-metrics", body=report,
            headers={"x-api-key": self._config.agent_api_key.get_secret_value()},
        )

    async def send_observations(self, records: list[ObservationRecord]) -> None:
        for offset in range(0, len(records), MAX_PREDICTION_BATCH):
            batch = records[offset : offset + MAX_PREDICTION_BATCH]
            await self._request(
                "POST", "/nodes/observations",
                body={"observations": [record.model_dump(mode="json", by_alias=True) for record in batch]},
            )

    async def send_predictions(self, records: list[PredictionRecord]) -> None:
        for offset in range(0, len(records), MAX_PREDICTION_BATCH):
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
        metadata = self._headers if headers is None else headers
        request_headers = {**metadata, "x-schema-version": SCHEMA_VERSION}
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
                if attempt == self._config.http_retries or not (status in (408, 429) or status >= 500):
                    raise
            except httpx.TransportError:
                if attempt == self._config.http_retries:
                    raise
            await asyncio.sleep(0.25 * 2 ** attempt)
        raise RuntimeError("HTTP retry loop finished without a response")
