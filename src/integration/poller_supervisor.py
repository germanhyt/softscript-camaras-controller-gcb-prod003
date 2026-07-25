"""Supervisor de pollers de órdenes: uno por clave sede:puerta:tipo.

Al tomar una orden dispara el callback one-shot (captura + notificación parking).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from typing import Any

from src.camera import Camera
from src.camera_repository import CameraRepository
from src.integration.bridge import ParkingBridge, get_parking_bridge
from src.integration.order_poller import ParkingOrderPoller

logger = logging.getLogger(__name__)

OrderCaptureCallback = Callable[[Camera, str], None]


class OrderPollerSupervisor:
    def __init__(
        self,
        repository: CameraRepository,
        bridge: ParkingBridge | None = None,
        *,
        on_order: OrderCaptureCallback | None = None,
    ) -> None:
        self._repository = repository
        self._bridge = bridge or get_parking_bridge()
        self._on_order = on_order
        self._pollers: dict[str, ParkingOrderPoller] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._lock = threading.Lock()
        self._started = False

    def set_on_order(self, callback: OrderCaptureCallback | None) -> None:
        self._on_order = callback

    def start_background(self) -> bool:
        """Arranca pollers en el loop del ParkingBridge. No-op si parking deshabilitado."""
        if not self._bridge.enabled or self._bridge._client is None:
            logger.info("OrderPollerSupervisor: parking deshabilitado, no se arrancan pollers")
            return False

        loop = self._bridge._loop
        if loop is None:
            logger.error("OrderPollerSupervisor: sin event loop del bridge")
            return False

        with self._lock:
            if self._started:
                return True
            self._started = True

        asyncio.run_coroutine_threadsafe(self._sync_pollers(), loop)
        logger.info("OrderPollerSupervisor iniciado (modo one-shot)")
        return True

    def refresh(self) -> None:
        """Relee cámaras y ajusta pollers (llamar tras CRUD de cámaras)."""
        if not self._started or self._bridge._loop is None:
            return
        asyncio.run_coroutine_threadsafe(self._sync_pollers(), self._bridge._loop)

    def stop(self) -> None:
        """Detiene todos los pollers (apagado ordenado)."""
        with self._lock:
            if not self._started:
                return
            self._started = False
        loop = self._bridge._loop
        if loop is None:
            self._pollers.clear()
            self._tasks.clear()
            return
        fut = asyncio.run_coroutine_threadsafe(self._stop_all(), loop)
        try:
            fut.result(timeout=5.0)
        except Exception:
            logger.exception("OrderPollerSupervisor: error al detener pollers")

    async def _stop_all(self) -> None:
        for key, poller in list(self._pollers.items()):
            poller.stop()
            task = self._tasks.pop(key, None)
            if task is not None:
                task.cancel()
            logger.info("Poller detenido clave=%s", key)
        self._pollers.clear()
        self._tasks.clear()

    async def _sync_pollers(self) -> None:
        client = self._bridge._client
        if client is None or not client.config.order_polling_enabled:
            return

        camaras = [c for c in self._repository.listar() if c.habilitada]
        keys_needed: dict[str, Camera] = {}
        for cam in camaras:
            keys_needed.setdefault(cam.poller_key, cam)

        for key in list(self._pollers.keys()):
            if key not in keys_needed:
                self._pollers[key].stop()
                task = self._tasks.pop(key, None)
                if task is not None:
                    task.cancel()
                self._pollers.pop(key, None)
                logger.info("Poller detenido clave=%s", key)

        for key, cam in keys_needed.items():
            if key in self._pollers:
                continue
            poller = ParkingOrderPoller(
                client,
                id_sede=cam.id_sede,
                id_puerta=cam.id_puerta,
                tipo_camara=cam.tipo_camara,
                agente_id=f"{client.config.agente_id}-{cam.codigo_lugar or cam.id[:8]}",
            )
            self._pollers[key] = poller

            async def _on_order(orden: dict[str, Any], camera: Camera = cam) -> None:
                event_id = (orden.get("event_id") or "").strip()
                if not event_id:
                    return
                if self._on_order is not None:
                    self._on_order(camera, event_id)
                else:
                    # Fallback: solo deja el event_id pendiente (captura manual).
                    self._bridge.assign_order(camera, event_id)

            self._tasks[key] = asyncio.create_task(
                poller.run_forever(_on_order),
                name=f"poller-{key}",
            )
            logger.info("Poller arrancado clave=%s (one-shot)", key)
