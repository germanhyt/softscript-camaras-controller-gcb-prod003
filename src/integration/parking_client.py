"""Cliente HTTP hacia el backend del parking (contrato ALPR v1).

Portado desde `api_integration.py` de prod001 y mejorado:
- sesión aiohttp reutilizable (keep-alive)
- reintentos con backoff + jitter solo en red/5xx/timeout
- no reintenta 4xx (409, 422, 401, etc.)
- envía confidence y sin-lectura como parte del contrato
"""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

import aiohttp

from src.integration.config import ParkingConfig
from src.integration import event_log

logger = logging.getLogger(__name__)


def formatear_placa(placa: str) -> str:
    """Formatea a XXX-XXX si tiene 6 caracteres sin guion (mismo criterio que prod001)."""
    limpia = (placa or "").strip().upper()
    if "-" not in limpia and len(limpia) == 6:
        return f"{limpia[:3]}-{limpia[3:]}"
    return limpia


def _optional_camara_fields(
    *,
    event_id: str | None = None,
    confidence: float | None = None,
    detected_at: str | None = None,
    tipo_evento: str | None = None,
    codigo_lugar: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if event_id:
        out["event_id"] = event_id
    if confidence is not None:
        out["confidence"] = confidence
    if detected_at:
        out["detected_at"] = detected_at
    if tipo_evento:
        out["tipo_evento"] = tipo_evento
    if codigo_lugar is not None and str(codigo_lugar).strip() != "":
        out["codigo_lugar"] = str(codigo_lugar).strip()
    return out


class ParkingClient:
    """Cliente HTTP del contrato v1. Una instancia por proceso/agente."""

    def __init__(self, config: ParkingConfig) -> None:
        self._config = config
        self._session: aiohttp.ClientSession | None = None
        self._session_lock = asyncio.Lock()

    @property
    def config(self) -> ParkingConfig:
        return self._config

    async def _get_session(self) -> aiohttp.ClientSession:
        async with self._session_lock:
            if self._session is None or self._session.closed:
                timeout = aiohttp.ClientTimeout(total=self._config.parking_api_timeout_seconds)
                self._session = aiohttp.ClientSession(
                    timeout=timeout,
                    headers={
                        "Authorization": self._config.auth_header,
                        "Content-Type": "application/json",
                    },
                )
            return self._session

    async def close(self) -> None:
        async with self._session_lock:
            if self._session is not None and not self._session.closed:
                await self._session.close()
            self._session = None

    async def __aenter__(self) -> ParkingClient:
        await self._get_session()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def _should_retry(self, status: int | None, exc: BaseException | None) -> bool:
        if exc is not None:
            return isinstance(
                exc,
                (
                    asyncio.TimeoutError,
                    aiohttp.ClientConnectionError,
                    aiohttp.ServerTimeoutError,
                    aiohttp.ClientPayloadError,
                ),
            )
        if status is None:
            return False
        # 429 y 5xx: reintentar. 4xx de negocio (409/422/401/404): no.
        return status == 429 or status >= 500

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[bool, Any, int | None]:
        url = f"{self._config.base_url}{path}"
        max_retries = self._config.http_max_retries
        backoff = self._config.http_retry_backoff_seconds
        last_error: Any = None
        last_status: int | None = None

        for attempt in range(max_retries + 1):
            try:
                session = await self._get_session()
                async with session.request(
                    method,
                    url,
                    json=json_body,
                    params=params,
                ) as response:
                    last_status = response.status
                    if response.status == 200:
                        try:
                            data = await response.json()
                        except Exception:
                            data = await response.text()
                        return True, data, response.status

                    body = await response.text()
                    last_error = body
                    if not self._should_retry(response.status, None) or attempt >= max_retries:
                        event_log.emit(
                            "api_fail",
                            method=method,
                            path=path,
                            status=response.status,
                            body=body[:200],
                        )
                        logger.warning(
                            "API %s %s HTTP %s: %s",
                            method,
                            path,
                            response.status,
                            body[:500],
                        )
                        return False, body, response.status

                    logger.warning(
                        "API %s %s HTTP %s (intento %s/%s), reintentando…",
                        method,
                        path,
                        response.status,
                        attempt + 1,
                        max_retries + 1,
                    )
            except Exception as exc:
                last_error = str(exc)
                last_status = None
                if not self._should_retry(None, exc) or attempt >= max_retries:
                    event_log.emit(
                        "api_error",
                        method=method,
                        path=path,
                        error=str(exc)[:200],
                    )
                    logger.error("Error %s %s: %s", method, path, exc)
                    return False, str(exc), None
                logger.warning(
                    "Error %s %s (intento %s/%s): %s — reintentando…",
                    method,
                    path,
                    attempt + 1,
                    max_retries + 1,
                    exc,
                )

            delay = backoff * (2**attempt) + random.uniform(0, backoff)
            await asyncio.sleep(delay)

        return False, last_error, last_status

    # ---------- endpoints del contrato ----------

    async def enviar_placa(
        self,
        placa: str,
        id_sede: int,
        id_puerta: int,
        *,
        event_id: str | None = None,
        confidence: float | None = None,
        detected_at: str | None = None,
        tipo_evento: str | None = "entrada_detectada",
        codigo_lugar: str | None = None,
    ) -> tuple[bool, Any]:
        """POST /placa-camara/recibir"""
        placa_fmt = formatear_placa(placa)
        payload: dict[str, Any] = {
            "placa": placa_fmt,
            "id_sede": int(id_sede),
            "id_puerta": int(id_puerta),
        }
        payload.update(
            _optional_camara_fields(
                event_id=event_id,
                confidence=confidence,
                detected_at=detected_at,
                tipo_evento=tipo_evento,
                codigo_lugar=codigo_lugar,
            )
        )
        logger.info(
            "Enviando placa %s a recibir (sede=%s puerta=%s event_id=%s conf=%s)",
            placa_fmt,
            id_sede,
            id_puerta,
            event_id or "-",
            confidence if confidence is not None else "-",
        )
        event_log.emit(
            "post_recibir",
            placa=placa_fmt,
            id_sede=id_sede,
            id_puerta=id_puerta,
            event_id=event_id or "-",
            confidence=confidence if confidence is not None else "-",
        )
        ok, data, _status = await self._request("POST", "/placa-camara/recibir", json_body=payload)
        if ok:
            event_log.emit("post_recibir_ok", event_id=event_id or "-", placa=placa_fmt)
            logger.info("API recibir OK: %s", data)
        return ok, data

    async def detectar_salida(
        self,
        placa: str,
        id_sede: int,
        id_puerta: int,
        *,
        event_id: str | None = None,
        confidence: float | None = None,
        detected_at: str | None = None,
        tipo_evento: str | None = "salida_detectada",
        codigo_lugar: str | None = None,
    ) -> tuple[bool, Any]:
        """POST /placa-camara/detectar-salida"""
        placa_fmt = formatear_placa(placa)
        payload: dict[str, Any] = {
            "placa": placa_fmt,
            "id_sede": int(id_sede),
            "id_puerta": int(id_puerta),
        }
        payload.update(
            _optional_camara_fields(
                event_id=event_id,
                confidence=confidence,
                detected_at=detected_at,
                tipo_evento=tipo_evento,
                codigo_lugar=codigo_lugar,
            )
        )
        logger.info(
            "Notificando salida detectada %s (sede=%s puerta=%s event_id=%s)",
            placa_fmt,
            id_sede,
            id_puerta,
            event_id or "-",
        )
        ok, data, _status = await self._request(
            "POST", "/placa-camara/detectar-salida", json_body=payload
        )
        if ok:
            logger.info("API detectar-salida OK: %s", data)
        return ok, data

    async def enviar_placa_segun_tipo(
        self,
        placa: str,
        id_sede: int,
        id_puerta: int,
        tipo_camara: str,
        *,
        event_id: str | None = None,
        confidence: float | None = None,
        detected_at: str | None = None,
        tipo_evento: str | None = None,
        codigo_lugar: str | None = None,
    ) -> tuple[bool, Any]:
        tipo = (tipo_camara or "entrada").strip().lower()
        if tipo == "salida":
            return await self.detectar_salida(
                placa,
                id_sede,
                id_puerta,
                event_id=event_id,
                confidence=confidence,
                detected_at=detected_at,
                tipo_evento=tipo_evento or "salida_detectada",
                codigo_lugar=codigo_lugar,
            )
        return await self.enviar_placa(
            placa,
            id_sede,
            id_puerta,
            event_id=event_id,
            confidence=confidence,
            detected_at=detected_at,
            tipo_evento=tipo_evento or "entrada_detectada",
            codigo_lugar=codigo_lugar,
        )

    async def sin_lectura(
        self,
        id_sede: int,
        id_puerta: int,
        tipo_evento: str,
        *,
        event_id: str | None = None,
        motivo: str | None = None,
        detected_at: str | None = None,
        codigo_lugar: str | None = None,
    ) -> tuple[bool, Any]:
        """POST /placa-camara/sin-lectura"""
        payload: dict[str, Any] = {
            "id_sede": int(id_sede),
            "id_puerta": int(id_puerta),
            "tipo_evento": tipo_evento,
        }
        if event_id:
            payload["event_id"] = event_id
        if motivo:
            payload["motivo"] = motivo
        if detected_at:
            payload["detected_at"] = detected_at
        if codigo_lugar:
            payload["codigo_lugar"] = str(codigo_lugar).strip()

        logger.info(
            "Notificando sin-lectura (sede=%s puerta=%s tipo=%s event_id=%s)",
            id_sede,
            id_puerta,
            tipo_evento,
            event_id or "-",
        )
        event_log.emit(
            "post_sin_lectura",
            id_sede=id_sede,
            id_puerta=id_puerta,
            tipo_evento=tipo_evento,
            event_id=event_id or "-",
            motivo=(motivo or "-")[:120],
        )
        ok, data, _status = await self._request(
            "POST", "/placa-camara/sin-lectura", json_body=payload
        )
        return ok, data

    async def obtener_ordenes_pendientes(
        self,
        id_sede: int,
        id_puerta: int,
        tipo_camara: str,
        *,
        limit: int = 1,
    ) -> tuple[bool, Any]:
        """GET /captura-placa/ordenes/pendientes"""
        params = {
            "id_sede": int(id_sede),
            "id_puerta": int(id_puerta),
            "tipo_camara": tipo_camara,
            "limit": max(1, min(20, int(limit))),
        }
        ok, data, _status = await self._request(
            "GET", "/captura-placa/ordenes/pendientes", params=params
        )
        if not ok:
            return False, data
        if isinstance(data, dict):
            return True, data.get("data", [])
        return True, data

    async def tomar_orden(
        self,
        event_id: str,
        *,
        agente_id: str | None = None,
    ) -> tuple[bool, Any, int | None]:
        """POST /captura-placa/ordenes/{eventId}/tomar

        Devuelve (ok, data, http_status). El status permite al poller distinguir 409.
        """
        event_id_norm = (event_id or "").strip()
        if not event_id_norm:
            return False, "event_id_requerido", None

        payload: dict[str, Any] = {}
        if agente_id:
            payload["agente_id"] = agente_id

        path = f"/captura-placa/ordenes/{event_id_norm}/tomar"
        ok, data, status = await self._request("POST", path, json_body=payload)
        return ok, data, status
