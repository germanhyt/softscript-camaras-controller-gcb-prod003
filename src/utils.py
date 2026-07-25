"""Utilidades: imagen de muestra y dibujo de anotaciones."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_URL = "https://raw.githubusercontent.com/ankandrew/fast-alpr/master/assets/test_image.png"
SAMPLE_PATH = Path("assets/sample.jpg")


class PlateResult(TypedDict):
    bbox: tuple[int, int, int, int]
    plate: str
    confidence: float


def get_sample_image() -> Path:
    """Devuelve la ruta de una imagen de muestra, descargandola si no existe todavia."""
    if not SAMPLE_PATH.exists():
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Descargando imagen de muestra a %s", SAMPLE_PATH)
        urllib.request.urlretrieve(SAMPLE_URL, SAMPLE_PATH)
    return SAMPLE_PATH


def draw_annotations(image_bgr: np.ndarray, results: list[PlateResult]) -> np.ndarray:
    """Dibuja bbox + texto + confianza de cada placa detectada sobre la imagen."""
    annotated = image_bgr.copy()
    for result in results:
        x1, y1, x2, y2 = result["bbox"]
        label = f"{result['plate']} ({result['confidence']:.2f})"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated
