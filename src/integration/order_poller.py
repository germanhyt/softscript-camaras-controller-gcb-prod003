"""Poller de órdenes de captura (event_id) — fallback HTTP del contrato v1.

Portado desde `parking_order_poller.py` de prod001. Un poller por clave
`{id_sede}:{id_puerta}:{tipo_camara}`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from src.integration.parking_client import ParkingClient
from src.integration import event_log

logger = logging.getLogger(__name__)

OrderHandler = Callable[[dict[str, Any]], Awaitable[None]]


class ParkingOrderPoller:
    def __init__(
        self,
        client: ParkingClient,
        *,
        id_sede: int,
        id_puerta: int,
        tipo_camara: str,
        agente_id: str | None = None,
        poll_interval_seconds: int | None = None,
    ) -> None:
        self._client = client
        self.id_sede = int(id_sede)
        self.id_puerta = int(id_puerta)
        self.tipo_camara = (tipo_camara or "entrada").strip().lower()
        self.agente_id = agente_id or client.config.agente_id
        self.poll_interval_seconds = max(
            1,
            int(poll_interval_seconds or client.config.order_poll_interval_seconds),
        )
        self._stop = asyncio.Event()

    @property
    def key(self) -> str:
        return f"{self.id_sede}:{self.id_puerta}:{self.tipo_camara}"

    async def poll_once(self) -> dict[str, Any] | None:
        ok, data = await self._client.obtener_ordenes_pendientes(
            self.id_sede,
            self.id_puerta,
            self.tipo_camara,
            limit=1,
        )
        if not ok:
            logger.warning("No se pudo consultar órdenes pendientes (%s): %s", self.key, data)
            return None

        if not data:
            return None

        orden = data[0] if isinstance(data, list) else None
        if not isinstance(orden, dict):
            logger.warning("Respuesta de pendientes inesperada: %s", data)
            return None

        event_id = (orden.get("event_id") or "").strip()
        if not event_id:
            logger.warning("Orden pendiente sin event_id: %s", orden)
            return None

        ok_take, take_response, status = await self._client.tomar_orden(
            event_id,
            agente_id=self.agente_id,
        )
        if not ok_take:
            # 409 = otro agente ganó o la orden venció: no es un error de red.
            if status == 409:
                event_log.emit(
                    "order_unavailable",
                    event_id=event_id,
                    status=409,
                    clave=self.key,
                    agente=self.agente_id,
                )
                logger.info(
                    "Orden %s no disponible (HTTP 409): %s",
                    event_id,
                    take_response,
                )
            else:
                event_log.emit(
                    "order_take_fail",
                    event_id=event_id,
                    status=status,
                    clave=self.key,
                )
                logger.warning(
                    "No se pudo tomar orden %s (HTTP %s): %s",
                    event_id,
                    status,
                    take_response,
                )
            return None

        event_log.emit(
            "order_taken",
            event_id=event_id,
            agente=self.agente_id,
            clave=self.key,
        )
        logger.info(
            "Orden tomada event_id=%s agente=%s clave=%s",
            event_id,
            self.agente_id,
            self.key,
        )
        return orden

    async def run_forever(self, on_order: OrderHandler) -> None:
        logger.info(
            "Poller activo clave=%s intervalo=%ss agente=%s",
            self.key,
            self.poll_interval_seconds,
            self.agente_id,
        )
        while not self._stop.is_set():
            try:
                orden = await self.poll_once()
                if orden is not None:
                    await on_order(orden)
            except Exception as exc:
                logger.exception("Error en ciclo de poller (%s): %s", self.key, exc)

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_interval_seconds)
            except asyncio.TimeoutError:
                pass

        logger.info("Poller detenido clave=%s", self.key)

    def stop(self) -> None:
        self._stop.set()
