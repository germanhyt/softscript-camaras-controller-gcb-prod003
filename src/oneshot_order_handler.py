"""Servicio one-shot disparado por orden de captura del parking.

Flujo: orden tomada → asignar event_id → obtener frame de la cámara →
YOLO+OCR → notificar parking (o sin-lectura).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from src.camera import Camera
from src.camera_manager import CameraManager
from src.integration.bridge import ParkingBridge, get_parking_bridge
from src.oneshot import OneShotResult, run_oneshot

logger = logging.getLogger(__name__)

# Cuánto esperar un frame fresco tras abrir/disparar (ms de sondeo).
_FRAME_WAIT_SECONDS = 2.0
_FRAME_POLL_SECONDS = 0.05


class OneShotOrderHandler:
    """Ejecuta una captura one-shot cuando el poller toma una orden."""

    def __init__(
        self,
        camera_manager: CameraManager,
        *,
        bridge: ParkingBridge | None = None,
        get_detector: Callable[[], Any],
        get_recognizer: Callable[[], Any],
        yolo_conf: float = 0.25,
        ocr_min_confidence: float = 0.0,
        on_result: Callable[[Camera, OneShotResult], None] | None = None,
    ) -> None:
        self._camera_manager = camera_manager
        self._bridge = bridge or get_parking_bridge()
        self._get_detector = get_detector
        self._get_recognizer = get_recognizer
        self._yolo_conf = yolo_conf
        self._ocr_min_confidence = ocr_min_confidence
        self._on_result = on_result
        self._busy_lock = threading.Lock()

    def handle_order(self, camera: Camera, event_id: str) -> None:
        """Asigna la orden y dispara one-shot en un hilo daemon (no bloquea el poller)."""
        event_id = (event_id or "").strip()
        if not event_id:
            return
        self._bridge.assign_order(camera, event_id)
        threading.Thread(
            target=self._run_safe,
            args=(camera, event_id),
            name=f"oneshot-{camera.codigo_lugar or camera.id[:8]}",
            daemon=True,
        ).start()

    def _run_safe(self, camera: Camera, event_id: str) -> None:
        if not self._busy_lock.acquire(blocking=False):
            logger.warning(
                "One-shot ocupado; orden event_id=%s queda pendiente para la próxima captura",
                event_id,
            )
            return
        try:
            self._run(camera, event_id)
        except Exception:
            logger.exception("Fallo one-shot event_id=%s camara=%s", event_id, camera.nombre)
            self._bridge.notify_sin_lectura(camera, motivo="Error interno en captura one-shot")
        finally:
            self._busy_lock.release()

    def _obtener_frame(self, camera: Camera) -> np.ndarray | None:
        try:
            if not self._camera_manager.esta_activa(camera.id):
                self._camera_manager.abrir(camera.id)
        except Exception as exc:
            logger.error("No se pudo abrir cámara %s: %s", camera.nombre, exc)
            return None

        deadline = time.monotonic() + _FRAME_WAIT_SECONDS
        while time.monotonic() < deadline:
            frame = self._camera_manager.frame_de(camera.id)
            if frame is not None:
                return frame
            time.sleep(_FRAME_POLL_SECONDS)
        return None

    def _run(self, camera: Camera, event_id: str) -> None:
        logger.info(
            "One-shot disparado camara=%s event_id=%s sede=%s puerta=%s",
            camera.nombre,
            event_id,
            camera.id_sede,
            camera.id_puerta,
        )
        frame = self._obtener_frame(camera)
        if frame is None:
            self._bridge.notify_sin_lectura(
                camera, motivo="Sin frame disponible para captura one-shot"
            )
            if self._on_result:
                self._on_result(
                    camera,
                    OneShotResult(False, None, 0.0, 0, "no_detection"),
                )
            return

        # Releer umbral por si el bridge ya cargó config.
        min_conf = self._ocr_min_confidence
        client = self._bridge._client
        if client is not None:
            min_conf = getattr(client.config, "ocr_min_confidence", min_conf)

        result = run_oneshot(
            frame,
            self._get_detector(),
            self._get_recognizer(),
            yolo_conf=self._yolo_conf,
            ocr_min_confidence=min_conf,
        )

        if result.ok and result.plate:
            self._bridge.notify_plate(
                camera, result.plate, confidence=result.confidence
            )
        else:
            motivo = {
                "no_detection": "Sin placa detectada (one-shot)",
                "empty_ocr": "OCR vacío tras detección (one-shot)",
                "low_confidence": f"OCR bajo umbral {min_conf:.2f} (one-shot)",
            }.get(result.reason, f"Fallo one-shot ({result.reason})")
            self._bridge.notify_sin_lectura(camera, motivo=motivo)

        if self._on_result:
            self._on_result(camera, result)
