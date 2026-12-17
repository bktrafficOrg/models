"""Poll desired configuration and report the active round state."""

from __future__ import annotations

import json
import logging
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from typing import TYPE_CHECKING

import requests

from ..domain.models import LocalConfig, RemoteConfig
from ..network.control_plane import REQUEST_TIMEOUT, ControlPlaneClient
from ..storage.atomic_file import atomic_write

if TYPE_CHECKING:
    from .round_manager import Heartbeat, RoundManager

_LOGGER = logging.getLogger(__name__)
_IDLE_POLL_SECONDS = 30
_TRAINING_POLL_SECONDS = 300
_HEARTBEAT_SECONDS = 60
_BACKOFF_SECONDS = (10, 30, 60, 120, 240, 300)


class ConfigManager:
    def __init__(
        self, config: LocalConfig, rounds: RoundManager, control_plane: ControlPlaneClient
    ) -> None:
        self._config = config
        self._rounds = rounds
        self._control_plane = control_plane
        self._etag: str | None = None
        self._stop = Event()
        self._heartbeat_events: Queue[Heartbeat | None] = Queue()
        rounds.set_round_closed_listener(self._heartbeat_events.put_nowait)
        self._threads = (
            Thread(target=self._poll, name="fl-config"),
            Thread(target=self._heartbeat, name="fl-heartbeat"),
        )

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._heartbeat_events.put_nowait(None)
        for thread in self._threads:
            if thread.ident is not None:
                thread.join()

    def _poll(self) -> None:
        failures = 0
        first_poll = True
        with self._control_plane.session() as session:
            while not self._stop.is_set():
                try:
                    self._poll_once(session)
                except (requests.RequestException, ValueError) as exc:
                    response = exc.response if isinstance(exc, requests.RequestException) else None
                    if first_poll and (response is None or response.status_code >= 500):
                        self._load_fallback()
                    delay = _BACKOFF_SECONDS[min(failures, len(_BACKOFF_SECONDS) - 1)]
                    failures += 1
                    _LOGGER.warning("Config poll failed. Retrying in %ds (%s)", delay, exc)
                    self._stop.wait(delay)
                else:
                    failures = 0
                    self._wait_for_poll_interval(monotonic())
                first_poll = False

    def _poll_once(self, session: requests.Session) -> None:
        headers = {"If-None-Match": self._etag} if self._etag is not None else {}
        response = session.get(
            self._control_plane.url("config"),
            headers=headers,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
        )
        if response.status_code == 304:
            if self._etag is None:
                raise ValueError("Control plane returned HTTP 304 without a cached ETag")
            _LOGGER.info("Config unchanged (ETag %s)", self._etag)
            return
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError(f"Unexpected config HTTP status {response.status_code}")

        raw = response.json()
        config = RemoteConfig.from_mapping(raw)
        etag = response.headers.get("ETag")
        self._rounds.offer_config(config)
        self._etag = etag
        _LOGGER.info("Fetched config version %d (ETag %s)", config.version, etag)
        self._save_fallback(raw)

    def _wait_for_poll_interval(self, last_poll: float) -> None:
        while not self._stop.is_set():
            training = self._rounds.heartbeat()["roundStatus"] == "TRAINING"
            interval = self._config.config_poll_seconds or (
                _TRAINING_POLL_SECONDS if training else _IDLE_POLL_SECONDS
            )
            remaining = last_poll + interval - monotonic()
            if remaining <= 0:
                return
            # Recheck the round state locally so returning to IDLE shortens the wait.
            self._stop.wait(min(remaining, 1.0))

    def _load_fallback(self) -> None:
        path = self._config.fallback_config_path
        try:
            raw = json.loads(path.read_bytes())
            if not isinstance(raw, dict) or raw.get("endpoint") != self._control_plane.url("config"):
                raise ValueError("Fallback belongs to another control plane or FL server")
            etag = raw.get("etag")
            if etag is not None and (not isinstance(etag, str) or any(c in etag for c in "\r\n")):
                raise ValueError("Invalid fallback ETag")
            config = RemoteConfig.from_mapping(raw.get("config"))
        except FileNotFoundError:
            _LOGGER.warning("No fallback config at %s. Rounds remain blocked", path)
            return
        except (OSError, ValueError) as exc:
            _LOGGER.warning("Cannot load fallback config at %s (%s)", path, exc)
            return

        self._rounds.offer_config(config)
        self._etag = etag
        _LOGGER.info("Loaded fallback config version %d from %s", config.version, path)

    def _save_fallback(self, config: object) -> None:
        path = self._config.fallback_config_path
        cached = {"endpoint": self._control_plane.url("config"), "etag": self._etag, "config": config}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(path, json.dumps(cached, separators=(",", ":")).encode("utf-8"))
        except OSError as exc:
            _LOGGER.warning("Could not save fallback config to %s (%s)", path, exc)

    def _heartbeat(self) -> None:
        with self._control_plane.session() as session:
            payload = self._rounds.heartbeat()
            while payload is not None:
                started_at = monotonic()
                try:
                    self._send_heartbeat(session, payload)
                except (requests.RequestException, ValueError) as exc:
                    _LOGGER.warning("Heartbeat failed (%s)", exc)
                try:
                    payload = self._heartbeat_events.get(
                        timeout=max(0, started_at + _HEARTBEAT_SECONDS - monotonic())
                    )
                except Empty:
                    payload = self._rounds.heartbeat()

    def _send_heartbeat(
        self, session: requests.Session, payload: Heartbeat | None = None
    ) -> None:
        if payload is None:
            payload = self._rounds.heartbeat()
        # The control plane accepts an omitted roundId before the first round.
        body = {key: value for key, value in payload.items() if value is not None}
        response = session.post(
            self._control_plane.url("heartbeat"),
            json=body,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
        )
        response.raise_for_status()
        if response.status_code != 204:
            raise ValueError(f"Unexpected heartbeat HTTP status {response.status_code}")
        _LOGGER.debug(
            "Heartbeat sent (config version %d, %s)",
            payload["appliedConfigVersion"], payload["roundStatus"],
        )
