"""Agente headless one-shot: pollers + captura sin GUI.

Carga modelos una vez, mantiene cámaras habilitadas abiertas (o bajo demanda),
escucha órdenes del parking y dispara `OneShotOrderHandler`.

Imports pesados (GStreamer/`gi`, ultralytics, OCR) se cargan lazy para que
tests unitarios del cableado no exijan el stack de visión en la máquina de CI/dev.
"""

from __future__ import annotations

import logging
import signal
import threading
from typing import Any

from src.camera_repository import CameraRepository
from src.integration.bridge import ParkingBridge, get_parking_bridge
from src.integration.config import ParkingConfigError
from src.integration.poller_supervisor import OrderPollerSupervisor

logger = logging.getLogger(__name__)

DEFAULT_DETECTOR_VARIANT = "fp16"
DEFAULT_OCR_MODEL = "cct-xs-v2-global-model"


class HeadlessAgent:
    """Proceso de producción sin tkinter."""

    def __init__(
        self,
        *,
        detector_variant: str = DEFAULT_DETECTOR_VARIANT,
        ocr_model: str = DEFAULT_OCR_MODEL,
        keep_cameras_open: bool = True,
        bridge: ParkingBridge | None = None,
        repository: CameraRepository | None = None,
        camera_manager: Any | None = None,
        load_models: bool = True,
    ) -> None:
        self._detector_variant = detector_variant
        self._ocr_model = ocr_model
        self._keep_cameras_open = keep_cameras_open
        self._load_models_enabled = load_models
        self._bridge = bridge or get_parking_bridge()
        self._repository = repository or CameraRepository()
        self._camera_manager = camera_manager
        self._stop = threading.Event()
        self._detector: Any | None = None
        self._recognizer: Any | None = None
        self._oneshot: Any | None = None
        self._supervisor: OrderPollerSupervisor | None = None

    def _ensure_camera_manager(self) -> Any:
        if self._camera_manager is None:
            from src.camera_manager import CameraManager

            self._camera_manager = CameraManager(self._repository)
        return self._camera_manager

    def _load_models(self) -> None:
        if not self._load_models_enabled:
            self._detector = object()
            self._recognizer = object()
            return
        from src.detector import ensure_openvino_variant, load_detector
        from src.ocr import ensure_ocr_model, load_recognizer, verify_openvino_available

        verify_openvino_available()
        ov_path = ensure_openvino_variant(self._detector_variant)  # type: ignore[arg-type]
        logger.info("Cargando detector OpenVINO %s → %s", self._detector_variant, ov_path)
        self._detector = load_detector(ov_path)
        onnx_path, config_path = ensure_ocr_model(model_name=self._ocr_model)
        logger.info("Cargando OCR %s", self._ocr_model)
        self._recognizer = load_recognizer(onnx_path, config_path)

    def _get_detector(self) -> Any:
        if self._detector is None:
            raise RuntimeError("Detector no cargado")
        return self._detector

    def _get_recognizer(self) -> Any:
        if self._recognizer is None:
            raise RuntimeError("OCR no cargado")
        return self._recognizer

    def _open_enabled_cameras(self) -> None:
        if not self._keep_cameras_open:
            return
        manager = self._ensure_camera_manager()
        for cam in self._repository.listar():
            if not cam.habilitada:
                continue
            try:
                manager.abrir(cam.id)
                logger.info("Cámara abierta «%s» (%s)", cam.nombre, cam.poller_key)
            except Exception as exc:
                logger.error("No se pudo abrir «%s»: %s", cam.nombre, exc)

    def start(self) -> None:
        if not self._bridge.enabled:
            raise ParkingConfigError(
                self._bridge.disabled_reason
                or "Parking bridge deshabilitado (falta data/config.json)"
            )

        from src.oneshot_order_handler import OneShotOrderHandler

        self._load_models()
        assert self._bridge._client is not None
        cfg = self._bridge._client.config
        camera_manager = self._ensure_camera_manager()

        self._oneshot = OneShotOrderHandler(
            camera_manager,
            bridge=self._bridge,
            get_detector=self._get_detector,
            get_recognizer=self._get_recognizer,
            yolo_conf=cfg.yolo_conf,
            ocr_min_confidence=cfg.ocr_min_confidence,
            on_result=self._on_result,
        )
        self._supervisor = OrderPollerSupervisor(
            self._repository,
            self._bridge,
            on_order=self._oneshot.handle_order,
        )
        self._open_enabled_cameras()
        if not self._supervisor.start_background():
            raise RuntimeError("No se pudieron arrancar los pollers de órdenes")
        logger.info(
            "Agente headless activo agente_id=%s variant=%s ocr_min=%.2f",
            cfg.agente_id,
            self._detector_variant,
            cfg.ocr_min_confidence,
        )

    def _on_result(self, camera, result) -> None:
        if result.ok and result.plate:
            logger.info(
                "One-shot OK camara=%s placa=%s conf=%.3f yolo=%.0fms ocr=%.0fms",
                camera.nombre,
                result.plate,
                result.confidence,
                result.yolo_ms,
                result.ocr_ms,
            )
        else:
            logger.warning(
                "One-shot FAIL camara=%s reason=%s detections=%s",
                camera.nombre,
                result.reason,
                result.detections,
            )

    def run_forever(self) -> None:
        self.start()

        def _handle_signal(signum: int, _frame: object) -> None:
            logger.info("Señal %s recibida — apagando", signum)
            self._stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass  # no disponible en todos los contextos Windows/hilos

        while not self._stop.is_set():
            self._stop.wait(timeout=1.0)
        self.shutdown()

    def request_stop(self) -> None:
        """Señaliza el bucle principal para apagar (útil desde tests/señales)."""
        self._stop.set()

    def shutdown(self) -> None:
        logger.info("Apagado ordenado del agente headless…")
        self._stop.set()
        if self._supervisor is not None:
            try:
                self._supervisor.stop()
            except Exception:
                logger.exception("Error deteniendo pollers")
        if self._camera_manager is not None:
            try:
                self._camera_manager.cerrar_todas()
            except Exception:
                logger.exception("Error cerrando cámaras")
        try:
            self._bridge.shutdown()
        except Exception:
            logger.exception("Error cerrando parking bridge")
        logger.info("Agente headless detenido")
