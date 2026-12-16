"""Loopback HTTP API for camera ingestion."""

from collections.abc import Callable
from typing import AsyncContextManager

from fastapi import FastAPI, HTTPException

from ..core.interfaces import BaseDataProvider
from ..domain.models import CameraPayload, PredictionRecord


def create_app(
    provider: BaseDataProvider, *,
    predictions: Callable[[], list[PredictionRecord]] | None = None,
    lifespan: Callable[[FastAPI], AsyncContextManager[None]] | None = None
) -> FastAPI:
    app = FastAPI(title="BKTraffic Edge Agent", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    if predictions is not None:
        @app.get("/internal/predictions", response_model_exclude_none=True)
        async def latest_predictions() -> list[PredictionRecord]:
            return predictions()

    @app.post("/internal/traffic-data", status_code=201)
    async def ingest(payload: CameraPayload) -> dict[str, float | None]:
        try:
            ratio = await provider.ingest(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"speed_ratio": ratio}

    return app
