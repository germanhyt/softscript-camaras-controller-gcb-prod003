"""Gestión local one-shot del event_id de una orden de captura.

Misma semántica que prod001 (`set_pending_capture_event` / `pop` / `restore`):
- set: asigna event_id y limpia estado de detección asociado (callback opcional)
- pop: consume el event_id si no expiró el TTL local
- restore: reasigna tras un fallo de POST para reintentar en la próxima detección
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

logger = logging.getLogger(__name__)


class PendingCaptureEventStore:
    """Almacén thread-safe del event_id pendiente por cámara/clave."""

    def __init__(self, ttl_seconds: int = 120) -> None:
        self._ttl_seconds = max(10, int(ttl_seconds))
        self._lock = threading.RLock()
        self._event_id: str | None = None
        self._ts: float = 0.0

    @property
    def ttl_seconds(self) -> int:
        return self._ttl_seconds

    def set(self, event_id: str, *, on_set: Callable[[], None] | None = None) -> None:
        event_id_clean = (event_id or "").strip()
        if not event_id_clean:
            return
        with self._lock:
            self._event_id = event_id_clean
            self._ts = time.time()
        logger.info("Orden local asignada event_id=%s ttl=%ss", event_id_clean, self._ttl_seconds)
        if on_set is not None:
            on_set()

    def peek(self) -> str | None:
        with self._lock:
            if not self._event_id:
                return None
            age = time.time() - self._ts
            if age > self._ttl_seconds:
                logger.info(
                    "Orden local expirada event_id=%s age=%.1fs",
                    self._event_id,
                    age,
                )
                self._event_id = None
                self._ts = 0.0
                return None
            return self._event_id

    def pop(self) -> str | None:
        """Consume el event_id (one-shot). None si no hay o expiró."""
        with self._lock:
            event_id = self.peek()
            if event_id is None:
                return None
            self._event_id = None
            self._ts = 0.0
            return event_id

    def restore(self, event_id: str) -> None:
        """Reasigna tras fallo de POST para reintentar en la próxima detección."""
        event_id_clean = (event_id or "").strip()
        if not event_id_clean:
            return
        with self._lock:
            self._event_id = event_id_clean
            # Conservar ventana restante: si no había ts, empieza de nuevo.
            if self._ts <= 0:
                self._ts = time.time()
        logger.warning("Orden local restaurada tras fallo API event_id=%s", event_id_clean)

    def clear(self) -> None:
        with self._lock:
            self._event_id = None
            self._ts = 0.0
