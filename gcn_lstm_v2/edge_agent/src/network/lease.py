"""Lease state shared by the HTTP and gRPC clients on the asyncio loop."""

import asyncio
import logging
from random import uniform
from time import monotonic

_LOGGER = logging.getLogger(__name__)


class LeaseState:
    def __init__(self) -> None:
        self.token = ""
        self.ttl: int | None = None
        self.retry_requested = asyncio.Event()
        self._retry_at = 0.0
        self._fallback = 2.0

    @property
    def retry_delay(self) -> float:
        return max(0.0, self._retry_at - monotonic())

    def update(self, token: str, ttl: int | None) -> None:
        self.token = token
        self.ttl = ttl
        self._retry_at = 0.0
        self._fallback = 2.0
        self.retry_requested.clear()

    def reject(self, sent_token: str, retry_after: str = "") -> None:
        if sent_token != self.token:
            return
        self.token = ""
        if retry_after.isascii() and retry_after.isdecimal() and len(retry_after) <= 16:
            delay = int(retry_after)
        else:
            delay = min(15.0, self._fallback * uniform(0.8, 1.2))
            self._fallback = min(15.0, self._fallback * 2)
        self._retry_at = monotonic() + delay
        self.retry_requested.set()
        _LOGGER.warning("Agent lease is unavailable. Pausing uploads and FL until metadata sync succeeds.")
