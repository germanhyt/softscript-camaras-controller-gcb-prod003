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

        self.system_stats_var = tk.StringVar(value="CPU  —    RAM  —")
        self._build_layout()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<F11>", self._alternar_pantalla_completa)
        self.root.bind("<Escape>", self._salir_de_pantalla_completa)

        psutil.cpu_percent(interval=None)  # primera llamada de referencia, siempre da 0.0
        self._update_system_stats()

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
        )
        self.notebook.add(self.monitor, text="Monitor")
        self.notebook.add(self.cameras, text="Cámaras")

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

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
        self.root.destroy()


def main() -> None:
    ocr.verify_openvino_available()
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
