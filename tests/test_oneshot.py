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
    assert cfg.oneshot_save_failures is True
