"""Interfaz grafica (tkinter) del PoC ALPR: YOLO (OpenVINO) + fast-plate-ocr (OpenVINO).

Este archivo es solo el armazon de la aplicacion: crea la ventana, arma las pestañas y
cablea las dependencias (repositorio -> manager -> vistas). La logica de cada pestaña
vive en `ui/monitor_view.py` y `ui/cameras_view.py`.
"""

from __future__ import annotations

import logging
import tkinter as tk
from tkinter import ttk

import psutil

from src import ocr
from src.camera_manager import CameraManager
from src.camera_repository import CameraRepository
from src.integration.bridge import get_parking_bridge
from src.integration.poller_supervisor import OrderPollerSupervisor
from src.oneshot_order_handler import OneShotOrderHandler
from ui import theme
from ui.cameras_view import CamerasView
from ui.monitor_view import MonitorView

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_STATS_REFRESH_MS = 1000


class App:
    """Ventana principal: cabecera con estado del sistema + pestañas Monitor y Cámaras."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Lector de Placas · ALPR PoC")
        self.root.configure(bg=theme.BG)

        # configure_style deduce la escala del monitor: todo lo que dimensione la ventana
        # tiene que ir despues.
        theme.configure_style(root)
        self._dimensionar_ventana()

        # Cableado de dependencias: un solo repositorio y un solo manager para toda la app.
        self.repository = CameraRepository()
        self.camera_manager = CameraManager(self.repository)
        self._parking_bridge = get_parking_bridge()

        self.system_stats_var = tk.StringVar(value="CPU  —    RAM  —")
        self._build_layout()

        # One-shot: al tomar una orden del parking se dispara captura automática.
        yolo_conf = 0.25
        ocr_min = 0.35
        if self._parking_bridge.enabled and self._parking_bridge._client is not None:
            yolo_conf = self._parking_bridge._client.config.yolo_conf
            ocr_min = self._parking_bridge._client.config.ocr_min_confidence

        self._oneshot_handler = OneShotOrderHandler(
            self.camera_manager,
            bridge=self._parking_bridge,
            get_detector=self.monitor._get_detector,
            get_recognizer=self.monitor._get_recognizer,
            yolo_conf=yolo_conf,
            ocr_min_confidence=ocr_min,
            on_result=self._on_oneshot_result,
        )
        self._poller_supervisor = OrderPollerSupervisor(
            self.repository,
            self._parking_bridge,
            on_order=self._oneshot_handler.handle_order,
        )

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<F11>", self._alternar_pantalla_completa)
        self.root.bind("<Escape>", self._salir_de_pantalla_completa)

        psutil.cpu_percent(interval=None)  # primera llamada de referencia, siempre da 0.0
        self._update_system_stats()
        if self._poller_supervisor.start_background():
            logger.info("Pollers parking activos → captura one-shot automática")
            self._preabrir_camaras_habilitadas()
        elif self._parking_bridge.disabled_reason:
            logger.info("Parking offline: %s", self._parking_bridge.disabled_reason)

    def _preabrir_camaras_habilitadas(self) -> None:
        """Mantiene RTSP calientes para que la orden no pague el warmup completo."""
        for cam in self.repository.listar():
            if not cam.habilitada:
                continue
            try:
                self.camera_manager.abrir(cam.id)
                logger.info("Cámara preabierta «%s» (%s)", cam.nombre, cam.poller_key)
            except Exception as exc:
                logger.warning("No se pudo preabrir «%s»: %s", cam.nombre, exc)

    def _on_oneshot_result(self, camera, result) -> None:
        """Feedback en la barra del Monitor (thread-safe vía after)."""
        if result.ok and result.plate:
            msg = (
                f"One-shot OK «{camera.nombre}»: {result.plate} "
                f"(conf={result.confidence:.2f})"
            )
            kind = "ok"
        else:
            msg = f"One-shot «{camera.nombre}»: {result.reason}"
            kind = "error"

        def _ui() -> None:
            try:
                self.monitor._set_status(msg, kind=kind)
            except Exception:
                logger.exception("No se pudo actualizar status one-shot")

        self.root.after(0, _ui)

    def _dimensionar_ventana(self) -> None:
        """Arranca maximizada, con un tamaño razonable para cuando se la restaure."""
        self._pantalla_completa = False
        ancho_pantalla = self.root.winfo_screenwidth()
        alto_pantalla = self.root.winfo_screenheight()
        self.root.geometry(f"{theme.px(1280)}x{theme.px(800)}")
        # El mínimo se acota a la pantalla: escalado sin tope (2000x1300 en un monitor
        # HiDPI) dejaría la ventana más grande que la pantalla en equipos más chicos.
        self.root.minsize(
            min(theme.px(1000), ancho_pantalla - theme.px(40)),
            min(theme.px(650), alto_pantalla - theme.px(60)),
        )
        theme.maximizar(self.root)

    def _alternar_pantalla_completa(self, _event: tk.Event | None = None) -> None:
        """F11: pantalla completa sin bordes. No se dispara mientras se escribe.

        El estado se lleva en un atributo propio: leer `attributes("-fullscreen")` justo
        después de escribirlo devuelve el valor anterior hasta que el gestor de ventanas
        procesa el cambio, y el interruptor se quedaría trabado.
        """
        if isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry, tk.Text)):
            return
        self._pantalla_completa = not self._pantalla_completa
        self.root.attributes("-fullscreen", self._pantalla_completa)

    def _salir_de_pantalla_completa(self, _event: tk.Event | None = None) -> None:
        if self._pantalla_completa:
            self._pantalla_completa = False
            self.root.attributes("-fullscreen", False)

    def _build_layout(self) -> None:
        header = ttk.Frame(self.root, padding=(theme.px(16), theme.px(12)))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="LECTOR DE PLACAS · ALPR PoC", style="Header.TLabel").pack(
            side="left"
        )
        ttk.Label(header, text="● OpenVINO · CPU", style="Badge.TLabel").pack(side="right")
        ttk.Separator(header, orient="vertical").pack(side="right", fill="y", padx=theme.px(12))
        ttk.Label(header, textvariable=self.system_stats_var, style="HeaderMono.TLabel").pack(
            side="right"
        )

        self.notebook = ttk.Notebook(self.root, style="Notebook.TNotebook")
        self.notebook.grid(row=1, column=0, sticky="nsew")

        self.monitor = MonitorView(self.notebook, self.camera_manager)
        self.cameras = CamerasView(
            self.notebook,
            self.repository,
            self.camera_manager,
            al_abrir_camara=self._abrir_en_monitor,
            al_cambiar_camaras=self._refrescar_pollers,
        )
        self.notebook.add(self.monitor, text="Monitor")
        self.notebook.add(self.cameras, text="Cámaras")

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

    def _refrescar_pollers(self) -> None:
        supervisor = getattr(self, "_poller_supervisor", None)
        if supervisor is not None:
            supervisor.refresh()

    def _abrir_en_monitor(self, camera_id: str) -> None:
        """Unico puente entre pestañas: la lista pide ver una cámara, el visor la abre."""
        self.monitor.mostrar_camara(camera_id)
        self.notebook.select(self.monitor)

    def _update_system_stats(self) -> None:
        cpu = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory().percent
        self.system_stats_var.set(f"CPU {cpu:4.0f}%   RAM {ram:4.0f}%")
        self.root.after(_STATS_REFRESH_MS, self._update_system_stats)

    def _on_close(self) -> None:
        self.monitor.cerrar()
        self.camera_manager.cerrar_todas()
        try:
            self._parking_bridge.shutdown()
        except Exception:
            logger.exception("Error cerrando parking bridge")
        self.root.destroy()


def main() -> None:
    ocr.verify_openvino_available()
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
