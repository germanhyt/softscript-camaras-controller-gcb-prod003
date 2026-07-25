"""Puente GUI/pipeline → parking: notifica placas sin bloquear el hilo de Tk.

Si `data/config.json` no existe o es inválido, el puente queda en modo
`disabled` y la captura local sigue funcionando (solo no habla con el parking).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timezone
from typing import Any

from src.camera import Camera
from src.integration.config import ParkingConfigError, load_parking_config
from src.integration.parking_client import ParkingClient
from src.integration.pending_event import PendingCaptureEventStore

logger = logging.getLogger(__name__)


class ParkingBridge:
    """Singleton liviano de proceso: una sesión HTTP + stores de event_id por clave."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._client: ParkingClient | None = None
        self._stores: dict[str, PendingCaptureEventStore] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._disabled_reason: str | None = None
        self._init_attempted = False

    @property
    def enabled(self) -> bool:
        self._ensure_client()
        return self._client is not None

    @property
    def disabled_reason(self) -> str | None:
        self._ensure_client()
        return self._disabled_reason

    def _ensure_client(self) -> ParkingClient | None:
        with self._lock:
            if self._init_attempted:
                return self._client
            self._init_attempted = True
            try:
                config = load_parking_config()
            except ParkingConfigError as exc:
                self._disabled_reason = str(exc)
                logger.warning("Parking bridge deshabilitado: %s", exc)
                return None
            self._client = ParkingClient(config)
            self._start_loop()
            logger.info(
                "Parking bridge activo agente=%s base=%s",
                config.agente_id,
                config.base_url,
            )
            return self._client

    def _start_loop(self) -> None:
        if self._thread is not None:
            return

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            loop.run_forever()

        self._thread = threading.Thread(target=_runner, name="parking-bridge", daemon=True)
        self._thread.start()
        # Esperar a que el loop exista (muy breve).
        for _ in range(50):
            if self._loop is not None:
                break
            threading.Event().wait(0.01)

    def store_for(self, camara: Camera) -> PendingCaptureEventStore:
        client = self._ensure_client()
        ttl = client.config.order_event_local_ttl_seconds if client else 120
        key = camara.poller_key
        with self._lock:
            store = self._stores.get(key)
            if store is None:
                store = PendingCaptureEventStore(ttl_seconds=ttl)
                self._stores[key] = store
            return store

    def assign_order(self, camara: Camera, event_id: str) -> None:
        self.store_for(camara).set(event_id)

    def notify_plate(
        self,
        camara: Camera,
        placa: str,
        *,
        confidence: float | None = None,
    ) -> None:
        """Encola POST recibir/detectar-salida. No bloquea al caller."""
        client = self._ensure_client()
        if client is None:
            return

        store = self.store_for(camara)
        event_id = store.pop()
        # Sin orden y sin captura continua: no spamear al backend desde captura manual.
        if event_id is None and not client.config.continuous_capture_enabled:
            logger.info(
                "Captura local sin event_id y continuous_capture_enabled=false — no se notifica"
            )
            return

        detected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        loop = self._loop
        if loop is None:
            logger.error("Parking bridge sin event loop")
            if event_id:
                store.restore(event_id)
            return

        async def _send() -> None:
            ok, data = await client.enviar_placa_segun_tipo(
                placa,
                camara.id_sede,
                camara.id_puerta,
                camara.tipo_camara,
                event_id=event_id,
                confidence=confidence,
                detected_at=detected_at,
                codigo_lugar=camara.codigo_lugar or None,
            )
            if not ok and event_id:
                store.restore(event_id)
                logger.warning(
                    "Fallo notificando placa=%s event_id=%s: %s",
                    placa,
                    event_id,
                    data,
                )
            elif ok:
                logger.info(
                    "Placa notificada al parking placa=%s event_id=%s",
                    placa,
                    event_id or "-",
                )

        asyncio.run_coroutine_threadsafe(_send(), loop)

    def notify_sin_lectura(self, camara: Camera, *, motivo: str) -> None:
        client = self._ensure_client()
        if client is None:
            return
        store = self.store_for(camara)
        event_id = store.pop()
        if event_id is None:
            return  # sin orden abierta, no tiene sentido reportar sin-lectura

        tipo_evento = (
            "salida_sin_lectura"
            if camara.tipo_camara == "salida"
            else "entrada_sin_lectura"
        )
        loop = self._loop
        if loop is None:
            store.restore(event_id)
            return

        async def _send() -> None:
            ok, data = await client.sin_lectura(
                camara.id_sede,
                camara.id_puerta,
                tipo_evento,
                event_id=event_id,
                motivo=motivo,
                codigo_lugar=camara.codigo_lugar or None,
            )
            if not ok:
                store.restore(event_id)
                logger.warning("Fallo sin-lectura event_id=%s: %s", event_id, data)

        asyncio.run_coroutine_threadsafe(_send(), loop)

    def shutdown(self) -> None:
        client = self._client
        loop = self._loop
        if loop is not None and client is not None:

            async def _close() -> None:
                await client.close()

            fut = asyncio.run_coroutine_threadsafe(_close(), loop)
            try:
                fut.result(timeout=5)
            except Exception:
                logger.exception("Error cerrando ParkingClient")
            loop.call_soon_threadsafe(loop.stop)


_bridge: ParkingBridge | None = None
_bridge_lock = threading.Lock()


def get_parking_bridge() -> ParkingBridge:
    global _bridge
    with _bridge_lock:
        if _bridge is None:
            _bridge = ParkingBridge()
        return _bridge
