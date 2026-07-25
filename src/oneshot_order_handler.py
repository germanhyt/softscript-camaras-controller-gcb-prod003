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
from src.inference_state import inferencia_activa
from src.integration import event_log
from src.integration.bridge import ParkingBridge, get_parking_bridge
from src.oneshot import OneShotResult, run_oneshot

logger = logging.getLogger(__name__)

# Warmup RTSP: el primer frame suele tardar 1–4 s y a veces es basura.
_DEFAULT_FRAME_WAIT_SECONDS = 8.0
_DEFAULT_ATTEMPTS = 3
_DEFAULT_ATTEMPT_INTERVAL_SECONDS = 0.45
_DEFAULT_MAX_FRAME_AGE_SECONDS = 0.8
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
        max_frame_age_seconds: float = _DEFAULT_MAX_FRAME_AGE_SECONDS,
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
        self._max_frame_age_seconds = max(0.1, float(max_frame_age_seconds))
        self._save_failures = save_failures
        self._on_result = on_result
        self._busy_lock = threading.Lock()

    def handle_order(self, camera: Camera, event_id: str) -> None:
        """Asigna la orden y dispara one-shot en un hilo daemon (no bloquea el poller)."""
        event_id = (event_id or "").strip()
        if not event_id:
            return
        # Momento de llegada: ningún frame anterior a esto sirve para esta orden.
        orden_ts = time.monotonic()
        self._bridge.assign_order(camera, event_id)
        threading.Thread(
            target=self._run_safe,
            args=(camera, event_id, orden_ts),
            name=f"oneshot-{camera.codigo_lugar or camera.id[:8]}",
            daemon=True,
        ).start()

    def _run_safe(self, camera: Camera, event_id: str, orden_ts: float) -> None:
        if not self._busy_lock.acquire(blocking=False):
            logger.warning(
                "One-shot ocupado; se responde sin-lectura para no dejar colgada event_id=%s",
                event_id,
            )
            event_log.emit("oneshot_busy", event_id=event_id, camara=camera.nombre)
            self._bridge.notify_sin_lectura(
                camera, motivo="Agente ocupado con la captura anterior"
            )
            return
        try:
            with inferencia_activa():
                self._run(camera, event_id, orden_ts)
        except Exception:
            logger.exception("Fallo one-shot event_id=%s camara=%s", event_id, camera.nombre)
            self._bridge.notify_sin_lectura(camera, motivo="Error interno en captura one-shot")
        finally:
            self._busy_lock.release()

    def _sync_thresholds_from_config(self) -> dict[str, Any]:
        """Lee umbrales vivos desde data/config.json (si el bridge ya cargó)."""
        params: dict[str, Any] = {
            "yolo_conf": self._yolo_conf,
            "min_conf": self._ocr_min_confidence,
            "wait_s": self._frame_wait_seconds,
            "attempts": self._attempts,
            "interval": self._attempt_interval_seconds,
            "max_age": self._max_frame_age_seconds,
            "save_failures": self._save_failures,
        }
        client = self._bridge._client
        if client is not None:
            cfg = client.config
            params["yolo_conf"] = getattr(cfg, "yolo_conf", params["yolo_conf"])
            params["min_conf"] = getattr(cfg, "ocr_min_confidence", params["min_conf"])
            params["wait_s"] = getattr(cfg, "oneshot_frame_wait_seconds", params["wait_s"])
            params["attempts"] = getattr(cfg, "oneshot_attempts", params["attempts"])
            params["interval"] = getattr(
                cfg, "oneshot_attempt_interval_seconds", params["interval"]
            )
            params["max_age"] = getattr(
                cfg, "oneshot_max_frame_age_seconds", params["max_age"]
            )
            params["save_failures"] = getattr(
                cfg, "oneshot_save_failures", params["save_failures"]
            )
        params["yolo_conf"] = float(params["yolo_conf"])
        params["min_conf"] = float(params["min_conf"])
        params["wait_s"] = float(params["wait_s"])
        params["attempts"] = max(1, int(params["attempts"]))
        params["interval"] = max(0.05, float(params["interval"]))
        params["max_age"] = max(0.1, float(params["max_age"]))
        params["save_failures"] = bool(params["save_failures"])
        return params

    def _obtener_frame(
        self,
        camera: Camera,
        wait_s: float,
        max_age: float,
        *,
        no_antes_de: float | None,
    ) -> tuple[np.ndarray | None, float]:
        """Frame reciente y posterior a la orden; devuelve (frame, edad_segundos)."""
        try:
            if not self._camera_manager.esta_activa(camera.id):
                self._camera_manager.abrir(camera.id)
                frame = self._camera_manager.esperar_frame(camera.id, wait_s)
                return frame, 0.0 if frame is not None else float("inf")
            return self._camera_manager.esperar_frame_fresco(
                camera.id,
                max_age,
                wait_s,
                no_antes_de=no_antes_de,
            )
        except Exception as exc:
            logger.error("No se pudo obtener frame %s: %s", camera.nombre, exc)
            return None, float("inf")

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

    def _run(self, camera: Camera, event_id: str, orden_ts: float) -> None:
        cfg = self._sync_thresholds_from_config()
        yolo_conf = cfg["yolo_conf"]
        min_conf = cfg["min_conf"]
        wait_s = cfg["wait_s"]
        attempts = cfg["attempts"]
        interval = cfg["interval"]
        max_age = cfg["max_age"]
        save_failures = cfg["save_failures"]

        logger.info(
            "One-shot disparado camara=%s event_id=%s sede=%s puerta=%s "
            "attempts=%s wait=%.1fs max_age=%.2fs yolo_conf=%.2f ocr_min=%.2f",
            camera.nombre,
            event_id,
            camera.id_sede,
            camera.id_puerta,
            attempts,
            wait_s,
            max_age,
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
            frame, edad = self._obtener_frame(
                camera,
                wait_s if attempt == 1 else max(interval * 2, 1.0),
                max_age,
                no_antes_de=orden_ts,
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
                "One-shot frame attempt=%s/%s camara=%s %s edad=%.2fs",
                attempt,
                attempts,
                camera.nombre,
                self._describe_frame(frame),
                edad,
            )
            # Un frame viejo es el vehículo anterior de la cola, no el que pidió el operador.
            if edad > max_age * 3:
                logger.warning(
                    "One-shot frame obsoleto edad=%.2fs (max=%.2fs) attempt=%s: se descarta",
                    edad,
                    max_age,
                    attempt,
                )
                event_log.emit(
                    "oneshot_stale_frame",
                    event_id=event_id,
                    attempt=attempt,
                    edad=f"{edad:.2f}",
                )
                last_result = OneShotResult(False, None, 0.0, 0, "stale_frame")
                if attempt < attempts:
                    time.sleep(interval)
                continue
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
        motivo = {
            "no_frame": "Sin frame disponible para captura one-shot",
            "stale_frame": "Video atrasado: no se obtuvo imagen actual del vehículo",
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
