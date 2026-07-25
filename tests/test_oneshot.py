"""Tests del pipeline one-shot (sin cargar YOLO/OCR reales)."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.integration.config import parse_parking_config
from src.oneshot import run_oneshot


def test_config_oneshot_defaults():
    cfg = parse_parking_config(
        {
            "parking_api_base_url": "https://parking.test/api/v1",
            "parking_api_token": "token-ok",
        }
    )
    assert cfg.continuous_capture_enabled is False
    assert cfg.ocr_min_confidence == 0.35
    assert cfg.yolo_conf == 0.25


def test_oneshot_no_detection():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    ocr_calls: list = []

    def detect_fn(*_a, **_k):
        return [], 1.0

    def ocr_fn(*_a, **_k):
        ocr_calls.append(1)
        return "X", 0.9, 1.0

    result = run_oneshot(
        frame,
        MagicMock(),
        MagicMock(),
        ocr_min_confidence=0.3,
        detect_fn=detect_fn,
        ocr_fn=ocr_fn,
    )
    assert result.ok is False
    assert result.reason == "no_detection"
    assert ocr_calls == []


def test_oneshot_low_confidence():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    def detect_fn(*_a, **_k):
        return [{"bbox": (0, 0, 10, 10), "conf": 0.9}], 2.0

    def ocr_fn(*_a, **_k):
        return "ABC123", 0.20, 3.0

    result = run_oneshot(
        frame,
        MagicMock(),
        MagicMock(),
        ocr_min_confidence=0.35,
        detect_fn=detect_fn,
        ocr_fn=ocr_fn,
    )
    assert result.ok is False
    assert result.reason == "low_confidence"


def test_oneshot_ok():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    def detect_fn(*_a, **_k):
        return [{"bbox": (1, 2, 30, 40), "conf": 0.9}], 2.0

    def ocr_fn(*_a, **_k):
        return "ABC123", 0.88, 3.0

    result = run_oneshot(
        frame,
        MagicMock(),
        MagicMock(),
        ocr_min_confidence=0.35,
        detect_fn=detect_fn,
        ocr_fn=ocr_fn,
    )
    assert result.ok is True
    assert result.plate == "ABC123"
    assert result.bbox == (1, 2, 30, 40)
    assert result.confidence == pytest.approx(0.88)


def test_oneshot_config_defaults():
    from src.integration.config import parse_parking_config

    cfg = parse_parking_config(
        {
            "parking_api_base_url": "https://parking.test/api/v1",
            "parking_api_token": "token-ok",
        }
    )
    assert cfg.oneshot_attempts == 3
    assert cfg.oneshot_frame_wait_seconds == 8.0
    assert cfg.oneshot_max_frame_age_seconds == 0.8
    assert cfg.oneshot_save_failures is True


def test_frame_fresco_rechaza_buffer_viejo():
    """Con cola de vehículos, un frame viejo pertenece al auto anterior."""
    import time as _time

    from src.video_source import VideoSource

    fuente = VideoSource.__new__(VideoSource)
    fuente._frame_lock = __import__("threading").Lock()
    fuente._finalizado = __import__("threading").Event()
    fuente._latest_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    fuente._latest_frame_ts = _time.monotonic() - 5.0

    frame, edad = fuente.esperar_frame_fresco(0.8, 0.15)
    assert frame is not None
    assert edad > 0.8  # se devuelve, pero marcado como obsoleto para descartarlo

    fuente._latest_frame_ts = _time.monotonic()
    frame, edad = fuente.esperar_frame_fresco(0.8, 0.15)
    assert edad < 0.8


def test_inference_state_gate():
    from src.inference_state import hay_inferencia, inferencia_activa

    assert hay_inferencia() is False
    with inferencia_activa():
        assert hay_inferencia() is True
    assert hay_inferencia() is False
