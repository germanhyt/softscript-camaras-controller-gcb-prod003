"""OCR de placas con fast-plate-ocr, forzando el backend OpenVINO (CPU Intel)."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import os
import sys

# En Windows, onnxruntime_providers_openvino.dll busca openvino.dll en el PATH del proceso.
# El paquete PyPI de openvino pone sus DLLs en openvino/libs/, directorio que no está en PATH.
# Usamos os.add_dll_directory() (Windows ≥ 3.8) para registrarlo antes de cargar onnxruntime.
if sys.platform == "win32":
    try:
        import openvino as _ov  # noqa: F401
        _ov_libs = os.path.join(os.path.dirname(_ov.__file__), "libs")
        if os.path.isdir(_ov_libs):
            os.add_dll_directory(_ov_libs)
    except Exception:
        pass  # si openvino no está instalado, el error vendrá después en verify_openvino_available()

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer
from fast_plate_ocr.inference import hub

logger = logging.getLogger(__name__)

OCR_MODEL_NAME = "cct-xs-v2-global-model"
OCR_MODEL_DIR = Path("modelos/fast-ocr")
OPENVINO_PROVIDERS = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]

INSTALL_HINT = 'uv add "fast-plate-ocr[onnx-openvino]"'


def verify_openvino_available() -> None:
    """Verifica que OpenVINOExecutionProvider esté disponible. Termina la ejecución si no."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "OpenVINOExecutionProvider" not in available:
        print(
            "ERROR: OpenVINOExecutionProvider no esta disponible en esta instalacion de "
            "onnxruntime.\n"
            f"Providers encontrados: {available}\n\n"
            "Instala el soporte OpenVINO correcto con:\n"
            f"  {INSTALL_HINT}\n"
            "(asegurate de no tener tambien 'onnxruntime' u 'onnxruntime-gpu' instalados, "
            "son mutuamente excluyentes con 'onnxruntime-openvino').",
            file=sys.stderr,
        )
        sys.exit(1)


def ensure_ocr_model(
    model_name: str = OCR_MODEL_NAME, model_dir: Path = OCR_MODEL_DIR
) -> tuple[Path, Path]:
    """Descarga el modelo OCR a `modelos/fast-ocr/<model_name>/` si aun no existe."""
    save_directory = model_dir / model_name
    onnx_path, config_path = hub.download_model(model_name, save_directory=save_directory)
    return onnx_path, config_path


def load_recognizer(onnx_path: Path, config_path: Path) -> LicensePlateRecognizer:
    """Carga el recognizer forzando OpenVINO explicitamente, sin fallback silencioso."""
    recognizer = LicensePlateRecognizer(
        onnx_model_path=onnx_path,
        plate_config_path=config_path,
        providers=OPENVINO_PROVIDERS,
    )
    active_providers = recognizer.model.get_providers()
    if not active_providers or active_providers[0] != "OpenVINOExecutionProvider":
        raise RuntimeError(
            "La sesion de ONNX Runtime no quedo activa sobre OpenVINOExecutionProvider "
            f"(providers activos: {active_providers}). Revisa la instalacion de "
            f"onnxruntime-openvino ({INSTALL_HINT})."
        )
    return recognizer


def run_ocr(
    recognizer: LicensePlateRecognizer, plate_crop_bgr: np.ndarray
) -> tuple[str, float, float]:
    """Ejecuta OCR sobre un recorte BGR de placa. Devuelve (texto, confianza, ms)."""
    color_mode = recognizer.config.image_color_mode
    if color_mode == "rgb":
        crop = cv2.cvtColor(plate_crop_bgr, cv2.COLOR_BGR2RGB)
    else:
        crop = cv2.cvtColor(plate_crop_bgr, cv2.COLOR_BGR2GRAY)

    start = time.perf_counter()
    prediction = recognizer.run_one(crop, return_confidence=True)
    elapsed_ms = (time.perf_counter() - start) * 1000

    confidence = float(prediction.char_probs.mean()) if prediction.char_probs is not None else 0.0
    return prediction.plate, confidence, elapsed_ms
