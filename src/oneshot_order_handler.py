"""Servicio one-shot disparado por orden de captura del parking.

Flujo: orden tomada → asignar event_id → obtener frame de la cámara →
YOLO+OCR (con ráfaga corta) → notificar parking (o sin-lectura).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.camera import Camera
from src.camera_manager import CameraManager
from src.integration import event_log
from src.integration.bridge import ParkingBridge, get_parking_bridge
from src.oneshot import OneShotResult, run_oneshot

logger = logging.getLogger(__name__)

# Warmup RTSP: el primer frame suele tardar 1–4 s y a veces es basura.
_DEFAULT_FRAME_WAIT_SECONDS = 8.0
_DEFAULT_ATTEMPTS = 3
_DEFAULT_ATTEMPT_INTERVAL_SECONDS = 0.45
_FAIL_DIR = Path("output/oneshot_fail")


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
        frame_wait_seconds: float = _DEFAULT_FRAME_WAIT_SECONDS,
        attempts: int = _DEFAULT_ATTEMPTS,
        attempt_interval_seconds: float = _DEFAULT_ATTEMPT_INTERVAL_SECONDS,
        save_failures: bool = True,
        on_result: Callable[[Camera, OneShotResult], None] | None = None,
    ) -> None:
        self._camera_manager = camera_manager
        self._bridge = bridge or get_parking_bridge()
        self._get_detector = get_detector
        self._get_recognizer = get_recognizer
        self._yolo_conf = yolo_conf
        self._ocr_min_confidence = ocr_min_confidence
        self._frame_wait_seconds = frame_wait_seconds
        self._attempts = max(1, int(attempts))
        self._attempt_interval_seconds = max(0.05, float(attempt_interval_seconds))
        self._save_failures = save_failures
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

    def _sync_thresholds_from_config(self) -> tuple[float, float, float, int, float, bool]:
        """Lee umbrales vivos desde data/config.json (si el bridge ya cargó)."""
        yolo_conf = self._yolo_conf
        min_conf = self._ocr_min_confidence
        wait_s = self._frame_wait_seconds
        attempts = self._attempts
        interval = self._attempt_interval_seconds
        save_failures = self._save_failures
        client = self._bridge._client
        if client is not None:
            cfg = client.config
            yolo_conf = getattr(cfg, "yolo_conf", yolo_conf)
            min_conf = getattr(cfg, "ocr_min_confidence", min_conf)
            wait_s = getattr(cfg, "oneshot_frame_wait_seconds", wait_s)
            attempts = getattr(cfg, "oneshot_attempts", attempts)
            interval = getattr(cfg, "oneshot_attempt_interval_seconds", interval)
            save_failures = getattr(cfg, "oneshot_save_failures", save_failures)
        return (
            float(yolo_conf),
            float(min_conf),
            float(wait_s),
            max(1, int(attempts)),
            max(0.05, float(interval)),
            bool(save_failures),
        )

    def _obtener_frame(
        self, camera: Camera, wait_s: float, *, want_new: bool
    ) -> np.ndarray | None:
        try:
            just_opened = not self._camera_manager.esta_activa(camera.id)
            if just_opened:
                self._camera_manager.abrir(camera.id)
                return self._camera_manager.esperar_frame(camera.id, wait_s)
            if want_new:
                return self._camera_manager.esperar_frame_nuevo(
                    camera.id, max(wait_s, self._attempt_interval_seconds)
                )
            return self._camera_manager.esperar_frame(camera.id, min(wait_s, 2.0))
        except Exception as exc:
            logger.error("No se pudo obtener frame %s: %s", camera.nombre, exc)
            return None

    def _describe_frame(self, frame: np.ndarray) -> str:
        h, w = frame.shape[:2]
        mean = float(frame.mean())
        return f"{w}x{h} mean={mean:.1f}"

    def _save_fail_frame(self, camera: Camera, event_id: str, frame: np.ndarray, reason: str) -> None:
        try:
            _FAIL_DIR.mkdir(parents=True, exist_ok=True)
            safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in event_id)[:80]
            path = _FAIL_DIR / f"{safe_id}_{camera.nombre}_{reason}.jpg"
            cv2.imwrite(str(path), frame)
            logger.info("Frame one-shot fallido guardado en %s", path)
        except Exception:
            logger.exception("No se pudo guardar frame fallido event_id=%s", event_id)

    def _run(self, camera: Camera, event_id: str) -> None:
        yolo_conf, min_conf, wait_s, attempts, interval, save_failures = (
            self._sync_thresholds_from_config()
        )
        logger.info(
            "One-shot disparado camara=%s event_id=%s sede=%s puerta=%s "
            "attempts=%s wait=%.1fs yolo_conf=%.2f ocr_min=%.2f",
            camera.nombre,
            event_id,
            camera.id_sede,
            camera.id_puerta,
            attempts,
            wait_s,
            yolo_conf,
            min_conf,
        )
        event_log.emit(
            "oneshot_start",
            event_id=event_id,
            camara=camera.nombre,
            attempts=attempts,
        )

        last_result: OneShotResult | None = None
        last_frame: np.ndarray | None = None

        for attempt in range(1, attempts + 1):
            frame = self._obtener_frame(
                camera,
                wait_s if attempt == 1 else max(interval * 2, 1.0),
                want_new=(attempt > 1),
            )
            if frame is None:
                logger.warning(
                    "One-shot sin frame attempt=%s/%s camara=%s",
                    attempt,
                    attempts,
                    camera.nombre,
                )
                last_result = OneShotResult(False, None, 0.0, 0, "no_frame")
                if attempt < attempts:
                    time.sleep(interval)
                continue

            last_frame = frame
            mean = float(frame.mean())
            logger.info(
                "One-shot frame attempt=%s/%s camara=%s %s",
                attempt,
                attempts,
                camera.nombre,
                self._describe_frame(frame),
            )
            # Frames casi negros / saturados suelen ser basura de warmup RTSP.
            if mean < 3.0 or mean > 252.0:
                logger.warning(
                    "One-shot frame descartado por luminosidad anómala mean=%.1f attempt=%s",
                    mean,
                    attempt,
                )
                last_result = OneShotResult(False, None, 0.0, 0, "no_detection")
                if attempt < attempts:
                    time.sleep(interval)
                continue

            result = run_oneshot(
                frame,
                self._get_detector(),
                self._get_recognizer(),
                yolo_conf=yolo_conf,
                ocr_min_confidence=min_conf,
            )
            last_result = result
            event_log.emit(
                "oneshot_attempt",
                event_id=event_id,
                attempt=attempt,
                reason=result.reason,
                detections=result.detections,
                conf=f"{result.confidence:.3f}" if result.plate else "-",
                yolo_ms=f"{result.yolo_ms:.0f}",
            )

            if result.ok and result.plate:
                self._bridge.notify_plate(
                    camera, result.plate, confidence=result.confidence
                )
                if self._on_result:
                    self._on_result(camera, result)
                return

            # Si hubo detecciones pero OCR flojo, conviene reintentar con otro frame.
            if attempt < attempts:
                time.sleep(interval)

        # Agotados los intentos.
        assert last_result is not None
        if last_result.reason == "no_frame":
            motivo = "Sin frame disponible para captura one-shot"
        else:
            motivo = {
                "no_detection": "Sin placa detectada (one-shot)",
                "empty_ocr": "OCR vacío tras detección (one-shot)",
                "low_confidence": f"OCR bajo umbral {min_conf:.2f} (one-shot)",
            }.get(last_result.reason, f"Fallo one-shot ({last_result.reason})")

        if save_failures and last_frame is not None:
            self._save_fail_frame(camera, event_id, last_frame, last_result.reason)

        event_log.emit(
            "oneshot_fail",
            event_id=event_id,
            reason=last_result.reason,
            detections=last_result.detections,
            motivo=motivo[:120],
        )
        self._bridge.notify_sin_lectura(camera, motivo=motivo)
        if self._on_result:
            self._on_result(camera, last_result)
