"""Detección de placas con YOLO (ultralytics)."""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = Path("modelos/pytorch/best.pt")
FALLBACK_WEIGHTS = "yolov8n.pt"

OpenvinoVariant = Literal["fp16", "fp32", "int8"]
OPENVINO_DIR = Path("modelos/openvino")
OV_LINK_DIR = Path(".ov_cache")


class Detection(TypedDict):
    bbox: tuple[int, int, int, int]
    conf: float


def load_detector(weights_path: Path = DEFAULT_WEIGHTS) -> YOLO:
    """Carga el modelo YOLO. Si `weights_path` no es compatible, cae a `yolov8n.pt`."""
    try:
        return YOLO(str(weights_path))
    except Exception:
        logger.warning(
            "No se pudo cargar %s, usando fallback %s", weights_path, FALLBACK_WEIGHTS
        )
        return YOLO(FALLBACK_WEIGHTS)


def ensure_openvino_variant(variant: OpenvinoVariant) -> Path:
    """Crea (si falta) un symlink `<variant>_openvino_model` que apunta a `modelos/openvino/<variant>`.

    Ultralytics detecta el formato OpenVINO por el sufijo del nombre de carpeta, no por su
    contenido, asi que la carpeta original (que no debemos renombrar) se referencia via symlink.
    En Windows sin modo Desarrollador/admin `symlink_to` falla (WinError 1314): en ese caso
    se cae a copiar el directorio, que funciona siempre aunque duplique los pesos en disco.
    """
    OV_LINK_DIR.mkdir(exist_ok=True)
    link_path = OV_LINK_DIR / f"{variant}_openvino_model"
    target = (OPENVINO_DIR / variant).resolve()
    # `exists()` sigue el symlink: un enlace colgado (target movido o re-exportado)
    # da False y luego `symlink_to` estalla con FileExistsError porque el nombre ya
    # existe. `is_symlink()` lo ve aunque este roto; se recrea si apunta a otro sitio.
    if link_path.is_symlink():
        if Path(os.readlink(link_path)) == target:
            return link_path
        link_path.unlink()
    elif link_path.is_dir():
        # Copia real de una corrida anterior (fallback sin symlinks): reusar si coincide.
        marker = link_path / ".copied_from"
        if marker.is_file() and marker.read_text() == str(target):
            return link_path
        shutil.rmtree(link_path)
    elif link_path.exists():
        raise RuntimeError(f"{link_path} existe y no es un symlink ni una carpeta; movelo o borralo.")
    try:
        link_path.symlink_to(target, target_is_directory=True)
    except OSError:
        logger.warning("symlink no disponible (%s), copiando %s en su lugar", link_path, target)
        shutil.copytree(target, link_path)
        (link_path / ".copied_from").write_text(str(target))
    return link_path


def load_openvino_detector(variant: OpenvinoVariant) -> YOLO:
    """Carga el detector YOLO usando el export OpenVINO de la variante indicada (fp16/fp32/int8)."""
    link_path = ensure_openvino_variant(variant)
    return YOLO(str(link_path), task="detect")


def detect_plates(
    model: YOLO, image_bgr: np.ndarray, conf_threshold: float = 0.25
) -> tuple[list[Detection], float]:
    """Ejecuta la detección y devuelve las placas encontradas + tiempo de inferencia (ms)."""
    start = time.perf_counter()
    results = model(image_bgr, conf=conf_threshold, verbose=False)
    elapsed_ms = (time.perf_counter() - start) * 1000

    detections: list[Detection] = []
    alto, ancho = image_bgr.shape[:2]
    boxes = results[0].boxes
    for xyxy, conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
        # Se acota al frame y se descartan cajas de area cero: un recorte vacio hace
        # estallar el cvtColor del OCR y aborta toda la captura. Clampar aca cubre a
        # los dos llamadores (GUI y CLI) de una sola vez.
        bbox = _clamp_bbox((int(v) for v in xyxy), ancho, alto)
        if bbox is None:
            continue
        detections.append({"bbox": bbox, "conf": float(conf)})

    return detections, elapsed_ms


def _clamp_bbox(
    xyxy, ancho: int, alto: int
) -> tuple[int, int, int, int] | None:
    """Acota una caja al frame. Devuelve None si el area util es cero (recorte vacio)."""
    x1, y1, x2, y2 = xyxy
    x1, x2 = max(0, min(x1, x2)), min(ancho, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(alto, max(y1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _self_check_ensure_openvino_variant() -> None:
    """Valida el fallback a copia cuando symlink_to falla (simula Windows sin privilegios)."""
    import tempfile
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        target_dir = tmp_path / "modelos" / "openvino" / "fp16"
        target_dir.mkdir(parents=True)
        (target_dir / "best.xml").write_text("dummy")
        cwd = Path.cwd()
        os.chdir(tmp_path)
        try:
            with patch.object(Path, "symlink_to", side_effect=OSError("WinError 1314 simulado")):
                link_path = ensure_openvino_variant("fp16")
            assert link_path.is_dir() and not link_path.is_symlink(), "debio caer a copia real"
            assert (link_path / "best.xml").read_text() == "dummy", "la copia perdio contenido"
            # Segunda llamada: debe reusar la copia existente sin volver a copiar (marker coincide).
            link_path_2 = ensure_openvino_variant("fp16")
            assert link_path_2 == link_path
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    # Self-check del clamp: cajas degeneradas o fuera de rango no deben producir
    # recortes vacios ni coordenadas negativas.
    assert _clamp_bbox((10, 10, 50, 40), 100, 100) == (10, 10, 50, 40)
    assert _clamp_bbox((10, 10, 10, 10), 100, 100) is None, "area cero se descarta"
    assert _clamp_bbox((50, 40, 10, 10), 100, 100) == (10, 10, 50, 40), "se ordena x1<x2"
    assert _clamp_bbox((-5, -5, 50, 40), 100, 100) == (0, 0, 50, 40), "sin negativos"
    assert _clamp_bbox((90, 90, 200, 200), 100, 100) == (90, 90, 100, 100), "acotado al frame"
    assert _clamp_bbox((120, 10, 200, 40), 100, 100) is None, "toda fuera del frame"
    print("detector._clamp_bbox: OK")

    _self_check_ensure_openvino_variant()
    print("detector.ensure_openvino_variant (fallback a copia): OK")
