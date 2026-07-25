"""Tests de la capa de integración parking (contrato ALPR v1)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from aioresponses import aioresponses

from src.camera import Camera
from src.integration.config import (
    ParkingConfigError,
    load_parking_config,
    parse_parking_config,
    save_parking_config,
)
from src.integration.parking_client import ParkingClient, formatear_placa
from src.integration.pending_event import PendingCaptureEventStore
from src.integration.order_poller import ParkingOrderPoller


def _cfg(**overrides):
    base = {
        "parking_api_base_url": "https://parking.test/api/v1",
        "parking_api_token": "token-test-abc",
        "parking_api_timeout_seconds": 5,
        "http_max_retries": 2,
        "http_retry_backoff_seconds": 0.01,
        "agente_id": "alpr-prod003-test",
    }
    base.update(overrides)
    return parse_parking_config(base)


# ---------- config ----------


def test_parse_exige_base_url_con_api_v1():
    with pytest.raises(ParkingConfigError, match="/api/v1"):
        parse_parking_config(
            {
                "parking_api_base_url": "https://parking.test",
                "parking_api_token": "token-ok",
            }
        )


def test_parse_exige_token_real():
    with pytest.raises(ParkingConfigError, match="token"):
        parse_parking_config(
            {
                "parking_api_base_url": "https://parking.test/api/v1",
                "parking_api_token": "PEGAR_TOKEN_PASSPORT_AQUI",
            }
        )


def test_load_y_save_atomico(tmp_path: Path):
    path = tmp_path / "data" / "config.json"
    cfg = _cfg()
    save_parking_config(cfg, path)
    loaded = load_parking_config(path)
    assert loaded.base_url == "https://parking.test/api/v1"
    assert loaded.auth_header == "Bearer token-test-abc"
    assert "token-test-abc" not in str(loaded.redacted_dict()["parking_api_token"])


def test_load_falla_si_no_existe(tmp_path: Path):
    with pytest.raises(ParkingConfigError, match="No existe"):
        load_parking_config(tmp_path / "missing.json")


# ---------- placa ----------


def test_formatear_placa_seis_chars():
    assert formatear_placa("ABC123") == "ABC-123"
    assert formatear_placa("abc-123") == "ABC-123"
    assert formatear_placa("AB1234") == "AB1-234"


# ---------- pending event ----------


def test_pending_event_pop_one_shot():
    store = PendingCaptureEventStore(ttl_seconds=60)
    store.set("evt_test_1")
    assert store.peek() == "evt_test_1"
    assert store.pop() == "evt_test_1"
    assert store.pop() is None


def test_pending_event_restore_tras_fallo():
    store = PendingCaptureEventStore(ttl_seconds=60)
    store.set("evt_test_2")
    event_id = store.pop()
    store.restore(event_id)
    assert store.peek() == "evt_test_2"


# ---------- camera dominio ----------


def test_camera_campos_parking_y_compat_legacy():
    cam = Camera.nueva(
        "Entrada P3",
        "Garita",
        "rtsp://192.168.1.10:554/stream",
        id_sede=1,
        id_puerta=3,
        tipo_camara="entrada",
        codigo_lugar="CAM-ENT-03",
    )
    assert cam.poller_key == "1:3:entrada"
    data = cam.to_dict()
    assert data["id_puerta"] == 3
    assert data["codigo_lugar"] == "CAM-ENT-03"

    # JSON legacy sin campos parking sigue cargando con defaults.
    legacy = Camera.from_dict(
        {
            "id": "abc",
            "nombre": "Vieja",
            "ubicacion": "",
            "url_rtsp": "rtsp://192.168.1.11:554/s",
            "fecha_creacion": "2026-01-01T00:00:00+00:00",
            "fecha_modificacion": "2026-01-01T00:00:00+00:00",
        }
    )
    assert legacy.id_sede == 1
    assert legacy.tipo_camara == "entrada"


# ---------- parking client (aioresponses) ----------


@pytest.mark.asyncio
async def test_enviar_placa_ok_formatea_y_incluye_confidence():
    cfg = _cfg()
    with aioresponses() as mocked:
        mocked.post(
            "https://parking.test/api/v1/placa-camara/recibir",
            payload={"success": True, "data": {"placa": "ABC123"}},
            status=200,
        )
        async with ParkingClient(cfg) as client:
            ok, data = await client.enviar_placa(
                "ABC123",
                1,
                3,
                event_id="evt_s1_p3_entrada_x",
                confidence=0.91,
                codigo_lugar="3",
            )
        assert ok is True
        assert data["success"] is True

        call = list(mocked.requests.values())[0][0]
        payload = call.kwargs.get("json")
        assert payload["placa"] == "ABC-123"
        assert payload["id_puerta"] == 3
        assert payload["confidence"] == 0.91
        assert payload["event_id"] == "evt_s1_p3_entrada_x"
        assert payload["tipo_evento"] == "entrada_detectada"


@pytest.mark.asyncio
async def test_tomar_orden_409_no_reintenta():
    cfg = _cfg(http_max_retries=3)
    with aioresponses() as mocked:
        mocked.post(
            "https://parking.test/api/v1/captura-placa/ordenes/evt_x/tomar",
            payload={"success": False, "message": "La orden no está pendiente"},
            status=409,
        )
        async with ParkingClient(cfg) as client:
            ok, data, status = await client.tomar_orden("evt_x", agente_id="alpr-p3")
        assert ok is False
        assert status == 409
        # Una sola llamada: no reintenta 4xx
        key = list(mocked.requests.keys())[0]
        assert len(mocked.requests[key]) == 1


@pytest.mark.asyncio
async def test_reintenta_en_500_y_luego_ok():
    cfg = _cfg(http_max_retries=2, http_retry_backoff_seconds=0.01)
    url = "https://parking.test/api/v1/placa-camara/sin-lectura"
    with aioresponses() as mocked:
        mocked.post(url, status=500, body="boom", repeat=1)
        mocked.post(url, payload={"success": True}, status=200)
        async with ParkingClient(cfg) as client:
            ok, data = await client.sin_lectura(
                1,
                3,
                "entrada_sin_lectura",
                event_id="evt_x",
                motivo="OCR vacío",
            )
        assert ok is True
        key = list(mocked.requests.keys())[0]
        assert len(mocked.requests[key]) == 2


@pytest.mark.asyncio
async def test_poller_toma_orden_pendiente():
    cfg = _cfg()
    with aioresponses() as mocked:
        mocked.get(
            "https://parking.test/api/v1/captura-placa/ordenes/pendientes"
            "?id_sede=1&id_puerta=3&tipo_camara=entrada&limit=1",
            payload={
                "success": True,
                "data": [{"event_id": "evt_s1_p3_entrada_abc", "estado": "pendiente"}],
            },
            status=200,
        )
        mocked.post(
            "https://parking.test/api/v1/captura-placa/ordenes/evt_s1_p3_entrada_abc/tomar",
            payload={"success": True, "data": {"estado": "en_proceso"}},
            status=200,
        )
        async with ParkingClient(cfg) as client:
            poller = ParkingOrderPoller(
                client,
                id_sede=1,
                id_puerta=3,
                tipo_camara="entrada",
            )
            orden = await poller.poll_once()
        assert orden is not None
        assert orden["event_id"] == "evt_s1_p3_entrada_abc"


def test_event_log_emit(caplog):
    import logging

    from src.integration import event_log

    with caplog.at_level(logging.INFO, logger="alpr.events"):
        event_log.emit("order_taken", event_id="abc", agente="alpr-p3-p3")
    assert any(
        "event=order_taken" in r.message and "event_id=abc" in r.message for r in caplog.records
    )


def test_default_agente_id_is_alpr_p3():
    cfg = parse_parking_config(
        {
            "parking_api_base_url": "https://parking.test/api/v1",
            "parking_api_token": "token-ok",
        }
    )
    assert cfg.agente_id == "alpr-p3"

