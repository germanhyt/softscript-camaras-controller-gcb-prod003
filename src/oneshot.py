"""Captura one-shot: un frame → YOLO → OCR → mejor placa (sin ROI, sin loop continuo).

prod003 no hereda el pipeline de prod002 (ROI/throttle/votos en ventana deslizante).
Aquí la unidad de trabajo es una sola disparada sobre el frame completo.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OneShotResult:
    """Resultado de una disparada one-shot."""

    ok: bool
    plate: str | None
    confidence: float
    detections: int
    reason: str  # ok | no_detection | empty_ocr | low_confidence
    bbox: tuple[int, int, int, int] | None = None
    yolo_ms: float = 0.0
    ocr_ms: float = 0.0


def run_oneshot(
    frame: np.ndarray,
    yolo_model: Any,
    recognizer: Any,
    *,
    yolo_conf: float = 0.25,
    ocr_min_confidence: float = 0.0,
    detect_fn: Any | None = None,
    ocr_fn: Any | None = None,
) -> OneShotResult:
    """Ejecuta detección + OCR sobre un frame BGR completo.

    `ocr_min_confidence` filtra lecturas débiles (escala de fast-plate-ocr,
    típicamente `char_probs.mean()` ∈ [0, 1]).
    `detect_fn` / `ocr_fn` permiten inyectar mocks en tests sin cargar ultralytics.
    """
    if detect_fn is None or ocr_fn is None:
        from src import detector as detector_mod
        from src import ocr as ocr_mod

        detect_fn = detect_fn or detector_mod.detect_plates
        ocr_fn = ocr_fn or ocr_mod.run_ocr

    detections, yolo_ms = detect_fn(
        yolo_model, frame, conf_threshold=float(yolo_conf)
    )
    if not detections:
        return OneShotResult(
            ok=False,
            plate=None,
            confidence=0.0,
            detections=0,
            reason="no_detection",
            yolo_ms=yolo_ms,
        )

    had_text = False
    candidates: list[tuple[str, float, tuple[int, int, int, int]]] = []
    ocr_ms_total = 0.0
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        crop = frame[y1:y2, x1:x2]
        plate_text, confidence, ocr_ms = ocr_fn(recognizer, crop)
        ocr_ms_total += ocr_ms
        text = (plate_text or "").strip()
        conf = float(confidence or 0.0)
        if not text:
            continue
        had_text = True
        if conf < float(ocr_min_confidence):
            logger.info(
                "OCR descartado por confidence baja placa=%s conf=%.3f min=%.3f",
                text,
                conf,
                ocr_min_confidence,
            )
            continue
        candidates.append((text, conf, det["bbox"]))

    if not candidates:
        return OneShotResult(
            ok=False,
            plate=None,
            confidence=0.0,
            detections=len(detections),
            reason="empty_ocr" if not had_text else "low_confidence",
            yolo_ms=yolo_ms,
            ocr_ms=ocr_ms_total,
        )

    best_plate, best_conf, best_bbox = max(candidates, key=lambda c: c[1])
    return OneShotResult(
        ok=True,
        plate=best_plate,
        confidence=best_conf,
        detections=len(detections),
        reason="ok",
        bbox=best_bbox,
        yolo_ms=yolo_ms,
        ocr_ms=ocr_ms_total,
    )
