"""Pestaña Monitor: visor de video + detección de placas + OCR.

Es la interfaz que ya existía, movida a su propio frame para convivir con la pestaña
de cámaras. La fuente de video puede venir de un archivo (que abre esta vista) o de una
cámara registrada (que abre y cierra `CameraManager`); `_fuente_propietario` recuerda
cuál de los dos es el dueño, para no parar un pipeline que no nos pertenece.
"""

from __future__ import annotations

import logging
import os
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from src import detector, ocr, utils
from src.camera import CameraError
from src.camera_manager import CameraManager
from src.inference_state import hay_inferencia, inferencia_activa
from src.integration.bridge import get_parking_bridge
from src.video_source import VideoSource
from ui import theme

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output")

DETECTOR_VARIANTS = ["fp16", "fp32", "int8"]
OCR_MODELS = ["cct-xs-v2-global-model", "cct-s-v2-global-model"]

PRESETS = {
    "rapido": {
        "label": "Rápido y económico",
        "detector": "int8",
        "ocr": "cct-xs-v2-global-model",
    },
    "equilibrado": {
        "label": "Equilibrado",
        "detector": "fp16",
        "ocr": "cct-xs-v2-global-model",
    },
    "preciso": {
        "label": "Preciso y potente",
        "detector": "fp32",
        "ocr": "cct-s-v2-global-model",
    },
}

DEFAULT_CONFIDENCE = 0.25

PHOTO_FILETYPES = [("Imagenes", "*.jpg *.jpeg *.png *.bmp")]
VIDEO_FILETYPES = [("Videos", "*.mp4 *.avi *.mov *.mkv")]

MIN_PREVIEW_SIZE = (320, 240)  # medidas del diseño (96 DPI); se escalan al usarlas

# Polling de la GUI hacia VideoSource: ya no depende del FPS de la fuente
# (get_latest_frame no bloquea), asi que un valor fijo cercano a 30fps alcanza.
_PREVIEW_POLL_MS = 33

# Mientras corre una captura one-shot se deja de dibujar: el preview compite por CPU
# con la inferencia y hace que el hilo de captura entregue frames atrasados.
_PREVIEW_POLL_INFERENCIA_MS = 200

# Holgura que se le deja al mainloop entre frames. Dibujar a pantalla completa cuesta
# mas que el ciclo de 33ms, y sin esto el bucle de preview se encadenaria sin pausa: la
# ventana seguiria respondiendo (medido: 0ms de latencia) pero sin margen para nada mas.
# Con 1.15 el intervalo se estira solo cuando el frame es caro y se queda en 30fps
# cuando es barato.
_FACTOR_HOLGURA_PREVIEW = 1.15

# Techo de area del preview: el tamaño del video en pantalla se cambia por fluidez.
#
# Dibujar cuesta ~18ms por megapixel (medido en esta maquina, subiendo los pixeles a X).
# A pantalla completa en un monitor 3K, llenar el visor entero cuesta ~47ms por frame:
# 14 fps. Con este tope el video ocupa el 94% de la altura disponible -- apenas se nota --
# y sube a ~20 fps. Lo que se recorta es ampliacion interpolada, no detalle de la fuente:
# el video de una camara no tiene mas informacion por estirarlo.
#
# LECTOR_PREVIEW_MAX_MP lo ajusta: 0 llena el visor entero (mas grande, menos fluido),
# un valor menor prioriza los fps.
_MAX_MEGAPIXELES_PREVIEW = 1.5


def _leer_tope_megapixeles() -> float:
    crudo = os.environ.get("LECTOR_PREVIEW_MAX_MP")
    if not crudo:
        return _MAX_MEGAPIXELES_PREVIEW
    try:
        return max(0.0, float(crudo))
    except ValueError:
        logger.warning("LECTOR_PREVIEW_MAX_MP=%r no es un número; se usa el valor por defecto", crudo)
        return _MAX_MEGAPIXELES_PREVIEW


class MonitorView(ttk.Frame):
    """Visor principal: preview, controles de detección/OCR y barra de resultados."""

    def __init__(self, parent: tk.Misc, camera_manager: CameraManager) -> None:
        super().__init__(parent)
        self.root = self.winfo_toplevel()
        self._camera_manager = camera_manager

        self.detector_var = tk.StringVar(value=DETECTOR_VARIANTS[0])
        self.ocr_var = tk.StringVar(value=OCR_MODELS[0])
        self.confidence_var = tk.DoubleVar(value=DEFAULT_CONFIDENCE)
        self.source_var = tk.StringVar(value="foto")
        self.status_var = tk.StringVar(value="Carga una foto o video para empezar.")
        self.fuente_var = tk.StringVar(value="Sin fuente")

        self._detector_cache: dict[str, object] = {}
        self._ocr_cache: dict[str, object] = {}
        self._preset_buttons: dict[str, ttk.Button] = {}

        self.current_frame = None  # np.ndarray BGR actualmente mostrado
        self._photo: ImageTk.PhotoImage | None = None  # buffer reutilizado del preview
        self.video_source: VideoSource | None = None
        self._fuente_propietario: str | None = None  # "archivo" | "camara"
        self._camara_activa_id: str | None = None
        self._video_after_id: str | None = None
        self.paused = False

        self._build_layout()
        self.root.bind("<space>", self._atajo_capturar)
        self.root.bind("<p>", self._atajo_pausar)
        self.root.bind("<P>", self._atajo_pausar)
        self.preview_label.bind("<Configure>", self._on_preview_resize)

        self.detector_var.trace_add("write", lambda *_: self._refresh_preset_highlight())
        self.ocr_var.trace_add("write", lambda *_: self._refresh_preset_highlight())
        self._refresh_preset_highlight()

        self._prewarm_default_models()

    def _prewarm_default_models(self) -> None:
        """Carga el detector+OCR por defecto al arrancar, antes de que el usuario haga nada.

        Sin esto, la primera captura con una combinacion nueva bloquea el mainloop (ver
        `_set_loading`) justo cuando puede haber un video reproduciendose -- se ve como si
        el video se hubiera colgado. Precalentar el combo inicial elimina ese freeze para
        el caso mas comun (usar los valores por defecto sin cambiar nada).

        Cargar el modelo (`_get_detector`/`_get_recognizer`) no alcanza: ultralytics arma su
        `Predictor` recien en la PRIMERA inferencia real, no al construir `YOLO(...)` -- medido,
        esa primera llamada sola tarda ~600ms (vs. ~50ms las siguientes). Por eso corremos una
        deteccion (y un OCR) de prueba sobre un frame negro aca, para absorber ese costo ahora
        y no durante la primera captura real del usuario.
        """
        try:
            model = self._get_detector()
            recognizer = self._get_recognizer()
            dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
            detector.detect_plates(model, dummy_frame, conf_threshold=self.confidence_var.get())
            ocr.run_ocr(recognizer, dummy_frame)
            self._set_status("Listo.")
        except Exception:
            logger.exception("No se pudo precargar el modelo por defecto")
            self._set_loading(None)
            self._set_status(
                "No se pudo precargar el modelo por defecto; se cargara al capturar.",
                kind="error",
            )

    # ---------- construccion de la UI ----------

    def _build_layout(self) -> None:
        # Rótulo de la fuente sobre el video, como en cualquier VMS: identifica lo que
        # se está viendo sin robarle sitio a la columna de controles.
        self.fuente_row = ttk.Frame(self, style="Panel.TFrame", padding=(theme.px(12), theme.px(6)))
        self.fuente_label = ttk.Label(
            self.fuente_row, textvariable=self.fuente_var, style="Muted.TLabel"
        )
        self.fuente_label.pack(side="left")
        self.desconectar_button = ttk.Button(
            self.fuente_row,
            text="Desconectar",
            style="CardAction.TButton",
            command=self.desconectar_camara,
        )

        self.preview_label = tk.Label(self, bg="black", bd=0)
        self.preview_label.grid(
            row=1, column=0, padx=(theme.px(16), theme.px(8)), pady=(0, theme.px(8)), sticky="nsew"
        )

        controls = ttk.Frame(self, style="Panel.TFrame", padding=theme.px(12))
        controls.grid(
            row=0, column=1, rowspan=2, padx=(theme.px(8), theme.px(16)),
            pady=theme.px(8), sticky="nsew",
        )
        self._build_controls(controls)

        result_bar = ttk.Frame(self, style="Panel.TFrame", padding=theme.px(12))
        result_bar.grid(
            row=2, column=0, columnspan=2, padx=theme.px(16), pady=(0, theme.px(16)), sticky="ew"
        )
        self._build_result_bar(result_bar)

        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        self._show_placeholder()

    def _build_group(self, parent: ttk.Frame, title: str) -> ttk.Frame:
        """Crea una sub-seccion con eyebrow + marco de borde fino, agrupando controles
        relacionados en vez de repetir un eyebrow suelto por cada campo."""
        ttk.Label(parent, text=title, style="GroupTitle.TLabel").pack(anchor="w", pady=(0, theme.px(4)))
        group = ttk.Frame(parent, style="Group.TFrame", borderwidth=1, padding=theme.px(10))
        group.pack(fill="x", pady=(0, theme.px(8)))
        return group

    def _build_controls(self, parent: ttk.Frame) -> None:
        deteccion = self._build_group(parent, "DETECCIÓN")

        for key, preset in PRESETS.items():
            button = ttk.Button(
                deteccion,
                text=preset["label"],
                style="Preset.TButton",
                command=lambda k=key: self._on_preset_click(k),
            )
            button.pack(fill="x", pady=(0, theme.px(4)))
            self._preset_buttons[key] = button

        detector_combo = ttk.Combobox(
            deteccion,
            textvariable=self.detector_var,
            values=DETECTOR_VARIANTS,
            state="readonly",
            font=theme.FONT_UI,
        )
        detector_combo.pack(fill="x", pady=(theme.px(6), theme.px(8)))

        confidence_header = ttk.Frame(deteccion, style="Panel.TFrame")
        confidence_header.pack(fill="x")
        ttk.Label(confidence_header, text="Confianza mínima", style="Muted.TLabel").pack(
            side="left"
        )
        self.confidence_label_var = tk.StringVar(value=f"{DEFAULT_CONFIDENCE * 100:.0f}%")
        ttk.Label(confidence_header, textvariable=self.confidence_label_var, style="Muted.TLabel").pack(
            side="right"
        )
        ttk.Scale(
            deteccion,
            from_=0.05,
            to=0.95,
            orient="horizontal",
            variable=self.confidence_var,
            command=self._on_confidence_change,
        ).pack(fill="x", pady=(theme.px(4), 0))

        reconocimiento = self._build_group(parent, "RECONOCIMIENTO")
        ocr_combo = ttk.Combobox(
            reconocimiento,
            textvariable=self.ocr_var,
            values=OCR_MODELS,
            state="readonly",
            font=theme.FONT_UI,
        )
        ocr_combo.pack(fill="x")

        entrada = self._build_group(parent, "ENTRADA")
        source_row = ttk.Frame(entrada, style="Panel.TFrame")
        source_row.pack(fill="x", pady=(0, theme.px(8)))
        ttk.Radiobutton(
            source_row, text="Foto", value="foto", variable=self.source_var
        ).pack(side="left")
        ttk.Radiobutton(
            source_row, text="Video", value="video", variable=self.source_var
        ).pack(side="left", padx=(theme.px(12), 0))

        ttk.Button(entrada, text="Cargar…", command=self.on_load).pack(fill="x", pady=(0, theme.px(6)))

        self.pause_button = ttk.Button(entrada, text="Pausar  (P)", command=self._toggle_pause)
        self.pause_button.pack(fill="x")

    def _build_result_bar(self, parent: ttk.Frame) -> None:
        # CAPTURAR y el estado viven en la barra inferior, no en la columna de
        # controles: ahí el contenido ya no entraba en pantallas de 800px de alto y la
        # acción principal quedaba fuera de vista. Además, el resultado aparece a un
        # palmo del botón que lo produce.
        self.plate_chip = tk.Label(
            parent,
            text="— — — —",
            font=theme.FONT_PLATE,
            bg=theme.PLATE_BG,
            fg=theme.PLATE_FG,
            padx=theme.px(18),
            pady=theme.px(8),
            highlightbackground=theme.BORDER,
            highlightthickness=theme.px(2),
        )
        self.plate_chip.pack(side="left")

        timings = ttk.Frame(parent, style="Panel.TFrame")
        timings.pack(side="left", padx=theme.px(24))
        self.yolo_ms_var = tk.StringVar(value="YOLO   —")
        self.ocr_ms_var = tk.StringVar(value="OCR    —")
        self.total_ms_var = tk.StringVar(value="Total  —")
        ttk.Label(timings, textvariable=self.yolo_ms_var, style="Mono.TLabel").pack(anchor="w")
        ttk.Label(timings, textvariable=self.ocr_ms_var, style="Mono.TLabel").pack(anchor="w")
        ttk.Label(timings, textvariable=self.total_ms_var, style="Mono.TLabel").pack(anchor="w")

        self.capture_button = ttk.Button(
            parent, text="CAPTURAR  (espacio)", style="Capture.TButton", command=self.on_capture
        )
        self.capture_button.pack(side="right", padx=(theme.px(16), 0))

        mensajes = ttk.Frame(parent, style="Panel.TFrame")
        mensajes.pack(side="right", anchor="e")
        self.status_label = ttk.Label(
            mensajes, textvariable=self.status_var, style="Muted.TLabel",
            wraplength=theme.px(360), justify="right", anchor="e",
        )
        self.status_label.pack(anchor="e")
        self.saved_var = tk.StringVar(value="")
        ttk.Label(
            mensajes, textvariable=self.saved_var, style="Muted.TLabel", anchor="e"
        ).pack(anchor="e")

    # ---------- presets y confianza ----------

    def _on_preset_click(self, key: str) -> None:
        preset = PRESETS[key]
        self.detector_var.set(preset["detector"])
        self.ocr_var.set(preset["ocr"])

    def _refresh_preset_highlight(self) -> None:
        current = (self.detector_var.get(), self.ocr_var.get())
        for key, button in self._preset_buttons.items():
            preset = PRESETS[key]
            active = (preset["detector"], preset["ocr"]) == current
            button.configure(style="PresetActive.TButton" if active else "Preset.TButton")

    def _on_confidence_change(self, _value: str) -> None:
        self.confidence_label_var.set(f"{self.confidence_var.get() * 100:.0f}%")

    # ---------- status ----------

    def _set_status(self, text: str, kind: str = "info") -> None:
        self.status_var.set(text)
        self.status_label.configure(style="Error.TLabel" if kind == "error" else "Muted.TLabel")

    # ---------- atajos de teclado ----------

    def _atajo_habilitado(self) -> bool:
        """Los atajos globales no deben dispararse mientras se escribe en un campo.

        Sin esto, escribir un espacio en el formulario de la pestaña Cámaras lanzaría
        una captura.
        """
        foco = self.root.focus_get()
        if isinstance(foco, (tk.Entry, ttk.Entry, tk.Text)):
            return False
        return self.winfo_ismapped()

    def _atajo_capturar(self, _event: tk.Event) -> None:
        if self._atajo_habilitado():
            self.on_capture()

    def _atajo_pausar(self, _event: tk.Event) -> None:
        if self._atajo_habilitado():
            self._toggle_pause()

    # ---------- modelos (carga perezosa + cache) ----------

    def _set_loading(self, message: str | None) -> None:
        """Muestra (o quita) un indicador de carga en el boton de captura.

        La carga de un modelo nuevo (compilar el detector OpenVINO, bajar/cargar el OCR)
        es sincrona y bloquea el mainloop de Tk unos segundos la primera vez -- eso incluye
        el loop de reproduccion de video, que se ve "congelado" mientras tanto. No podemos
        evitar el bloqueo sin reescribir esto con hilos, pero al menos lo hacemos visible
        (boton deshabilitado + "Cargando...") en vez de un freeze silencioso que parece un
        cuelgue. Ademas precalentamos la combinacion por defecto al arrancar (ver __init__)
        para que este freeze no ocurra a mitad de una reproduccion en el caso comun.
        """
        if message:
            self.capture_button.configure(state="disabled", text="CARGANDO…")
            self._set_status(message)
        else:
            self.capture_button.configure(state="normal", text="CAPTURAR  (espacio)")
        self.root.update_idletasks()

    def _get_detector(self):
        variant = self.detector_var.get()
        if variant not in self._detector_cache:
            self._set_loading(f"Cargando detector {variant}…")
            # finally: si la carga falla, el boton debe volver a estar usable. Sin esto
            # queda clavado en «CARGANDO…» y la app no vuelve a capturar hasta reiniciar.
            try:
                self._detector_cache[variant] = detector.load_openvino_detector(variant)
            finally:
                self._set_loading(None)
        return self._detector_cache[variant]

    def _get_recognizer(self):
        model_name = self.ocr_var.get()
        if model_name not in self._ocr_cache:
            self._set_loading(f"Cargando OCR {model_name}…")
            try:
                onnx_path, config_path = ocr.ensure_ocr_model(model_name=model_name)
                self._ocr_cache[model_name] = ocr.load_recognizer(onnx_path, config_path)
            finally:
                self._set_loading(None)
        return self._ocr_cache[model_name]

    # ---------- carga de fuente (foto/video/camara) ----------

    def on_load(self) -> None:
        self._liberar_fuente()
        self.paused = False
        self.pause_button.configure(text="Pausar  (P)")
        if self.source_var.get() == "foto":
            path = filedialog.askopenfilename(title="Elegir foto", filetypes=PHOTO_FILETYPES)
            if not path:
                return
            frame = cv2.imread(path)
            if frame is None:
                self._set_status("No se pudo leer la imagen.", kind="error")
                return
            self.current_frame = frame
            self._render_frame(frame)
            self._set_status(f"Foto cargada: {Path(path).name}")
            self._set_fuente(f"Foto · {Path(path).name}")
        else:
            path = filedialog.askopenfilename(title="Elegir video", filetypes=VIDEO_FILETYPES)
            if not path:
                return
            self.video_source = VideoSource(path)
            self._fuente_propietario = "archivo"
            self._set_status(f"Video cargado: {Path(path).name}")
            self._set_fuente(f"Video · {Path(path).name}")
            self._advance_video()

    def mostrar_camara(self, camera_id: str) -> None:
        """Carga una cámara registrada en el visor. La abre y cierra el CameraManager."""
        self._liberar_fuente()
        self.paused = False
        self.pause_button.configure(text="Pausar  (P)")
        try:
            camara = self._camera_manager.camara(camera_id)
            # Con parking activo no cerramos las demás: el one-shot necesita RTSP caliente.
            if get_parking_bridge().enabled:
                self.video_source = self._camera_manager.abrir(camera_id)
            else:
                self.video_source = self._camera_manager.abrir_exclusiva(camera_id)
        except CameraError as exc:
            self._set_status(str(exc), kind="error")
            self._set_fuente(None)
            return

        self._fuente_propietario = "camara"
        self._camara_activa_id = camera_id
        ubicacion = f" · {camara.ubicacion}" if camara.ubicacion else ""
        self._set_fuente(f"Cámara · {camara.nombre}{ubicacion}", con_desconectar=True)
        self._set_status(f"Conectando con «{camara.nombre}»…")
        self._advance_video()

    def desconectar_camara(self) -> None:
        self._liberar_fuente()
        self._show_placeholder()
        self.current_frame = None
        self._set_status("Cámara desconectada.")

    @property
    def camara_activa_id(self) -> str | None:
        """Id de la cámara que se está viendo, o None si la fuente no es una cámara."""
        return self._camara_activa_id

    def _set_fuente(self, texto: str | None, *, con_desconectar: bool = False) -> None:
        """Muestra el rótulo de la fuente activa. `None` lo esconde (no hay fuente)."""
        if texto is None:
            self.fuente_row.grid_remove()
            return
        self.fuente_var.set(texto)
        self.fuente_row.grid(
            row=0, column=0, padx=(theme.px(16), theme.px(8)),
            pady=(theme.px(8), theme.px(6)), sticky="ew",
        )
        if con_desconectar:
            self.desconectar_button.pack(side="right")
        else:
            self.desconectar_button.pack_forget()

    def _advance_video(self) -> None:
        if self.video_source is None or self.paused:
            return
        if self._camara_activa_id is not None and not self._camera_manager.esta_activa(
            self._camara_activa_id
        ):
            # Alguien cerró esta cámara por fuera del visor (se la deshabilitó o se la
            # eliminó desde la otra pestaña). Sin esto quedaría el último frame en
            # pantalla, indistinguible de una imagen en vivo.
            self._liberar_fuente()
            self._show_placeholder()
            self.current_frame = None
            self._set_status("La cámara se cerró desde Administración de cámaras.")
            return
        inicio = time.perf_counter()
        # Durante una captura one-shot, YOLO+OCR se lleva los núcleos: si además
        # dibujamos a 30fps, el hilo de captura RTSP se atrasa y el video se traba.
        en_inferencia = hay_inferencia()
        if not en_inferencia:
            frame = self.video_source.get_latest_frame()
            if frame is not None:
                if self.current_frame is None and self._fuente_propietario == "camara":
                    self._set_status("Transmitiendo.")
                self.current_frame = frame
                self._render_frame(frame)
        dibujo_ms = (time.perf_counter() - inicio) * 1000

        # El intervalo es lo que FALTA para el próximo ciclo, no el ciclo entero: sumarle
        # la espera al tiempo ya gastado dibujando bajaría los fps a la mitad.
        poll_ms = _PREVIEW_POLL_INFERENCIA_MS if en_inferencia else _PREVIEW_POLL_MS
        ciclo_ms = max(poll_ms, dibujo_ms * _FACTOR_HOLGURA_PREVIEW)
        self._video_after_id = self.root.after(
            max(1, round(ciclo_ms - dibujo_ms)), self._advance_video
        )

    def _cancel_video_after(self) -> None:
        if self._video_after_id is not None:
            self.root.after_cancel(self._video_after_id)
            self._video_after_id = None

    def _liberar_fuente(self) -> None:
        """Suelta la fuente actual, respetando quién es su dueño.

        Un `VideoSource` de cámara pertenece al `CameraManager`: pararlo desde acá lo
        dejaría en el diccionario del manager como si siguiera vivo.
        """
        self._cancel_video_after()
        if self._fuente_propietario == "camara" and self._camara_activa_id is not None:
            # Con parking: no matar RTSP al cambiar de vista (one-shot lo necesita).
            if not get_parking_bridge().enabled:
                self._camera_manager.cerrar(self._camara_activa_id)
        elif self._fuente_propietario == "archivo" and self.video_source is not None:
            self.video_source.stop()
        self.video_source = None
        self._fuente_propietario = None
        self._camara_activa_id = None
        self._set_fuente(None)

    def _toggle_pause(self) -> None:
        if self.video_source is None:
            self._set_status("No hay video cargado.", kind="error")
            return
        if self.paused:
            self.paused = False
            self.pause_button.configure(text="Pausar  (P)")
            self._advance_video()
        else:
            self.paused = True
            self.pause_button.configure(text="Reanudar  (P)")
            self._cancel_video_after()

    def cerrar(self) -> None:
        """Libera la fuente de video. La llama el shell al cerrar la ventana."""
        self._liberar_fuente()

    # ---------- preview ----------

    def _show_placeholder(self) -> None:
        self.preview_label.configure(
            image="",
            text="Carga una foto o video…",
            fg=theme.TEXT_MUTED,
            bg="black",
            font=theme.FONT_UI,
        )
        self.preview_label.image = None
        self._photo = None  # el label ya no la muestra: la proxima hay que reasignarla

    def _render_frame(self, frame_bgr, target_size: tuple[int, int] | None = None) -> None:
        if target_size is None:
            target_size = (self.preview_label.winfo_width(), self.preview_label.winfo_height())
        width = max(target_size[0], theme.px(MIN_PREVIEW_SIZE[0]))
        height = max(target_size[1], theme.px(MIN_PREVIEW_SIZE[1]))
        frame_h, frame_w = frame_bgr.shape[:2]
        # Reescalamos con cv2 (numpy) antes de pasar a PIL: mucho mas rapido que
        # PIL.Image.resize/thumbnail, imprescindible para que el video no se trabe.
        # thumbnail() nunca agranda, por eso el escalado (achicar o agrandar) es manual.
        scale = min(width / frame_w, height / frame_h)
        tope_mp = _leer_tope_megapixeles()
        if tope_mp:
            # Se recorta la ampliación, no la imagen: misma proporción, menos píxeles.
            scale = min(scale, ((tope_mp * 1_000_000) / (frame_w * frame_h)) ** 0.5)
        new_size = (max(1, int(frame_w * scale)), max(1, int(frame_h * scale)))
        resized = cv2.resize(frame_bgr, new_size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        # Se reutiliza la misma PhotoImage y se le vuelca el frame con paste(). Crear una
        # nueva por frame y reasignarla al label cuesta ~44ms a pantalla completa (medido)
        # -- mas que el ciclo de 33ms, o sea video a tirones; con paste() son ~12ms. Solo
        # se recrea cuando cambia el tamaño (redimension de la ventana u otra fuente).
        if self._photo is None or (self._photo.width(), self._photo.height()) != new_size:
            self._photo = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=self._photo, text="")
        else:
            self._photo.paste(image)
        self.preview_label.image = self._photo  # evita garbage-collection

    def _on_preview_resize(self, event: tk.Event) -> None:
        if self.current_frame is not None:
            self._render_frame(self.current_frame, target_size=(event.width, event.height))

    # ---------- captura ----------

    def on_capture(self) -> None:
        if self.current_frame is None:
            self._set_status("Carga una foto o video primero.", kind="error")
            return
        try:
            self._capturar()
        except Exception:
            # Un fallo de carga de modelo o de inferencia no debe tumbar el callback de
            # Tk ni dejar la app muda: se reporta en la barra de estado y sigue usable.
            logger.exception("Fallo durante la captura")
            self._set_status("No se pudo completar la captura. Reintentá.", kind="error")

    def _capturar(self) -> None:
        frame = self.current_frame.copy()
        min_conf = 0.0
        yolo_conf = float(self.confidence_var.get())
        try:
            from src.integration.bridge import get_parking_bridge

            bridge = get_parking_bridge()
            if bridge.enabled and bridge._client is not None:
                min_conf = bridge._client.config.ocr_min_confidence
        except Exception:
            pass

        from src.oneshot import run_oneshot

        with inferencia_activa():
            result = run_oneshot(
                frame,
                self._get_detector(),
                self._get_recognizer(),
                yolo_conf=yolo_conf,
                ocr_min_confidence=min_conf,
            )

        if not result.ok:
            self._set_status(
                {
                    "no_detection": "Sin placa detectada.",
                    "empty_ocr": "OCR vacío tras detección.",
                    "low_confidence": f"OCR bajo umbral ({min_conf:.2f}).",
                }.get(result.reason, "Captura sin placa usable."),
            )
            self._set_no_plate(result.yolo_ms)
            self._notificar_parking_sin_lectura(
                {
                    "no_detection": "Sin placa detectada por YOLO/OCR",
                    "empty_ocr": "OCR vacío tras detección YOLO",
                    "low_confidence": f"OCR bajo umbral {min_conf:.2f}",
                }.get(result.reason, result.reason)
            )
            return

        plate_results = [
            {
                "bbox": result.bbox or (0, 0, frame.shape[1], frame.shape[0]),
                "plate": result.plate or "",
                "confidence": result.confidence,
            }
        ]
        annotated = utils.draw_annotations(frame, plate_results)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        filename = OUTPUT_DIR / f"capture_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(filename), annotated)

        self._set_result(plate_results, result.yolo_ms, result.ocr_ms, filename)
        self._set_status("Captura guardada.")
        self._notificar_parking_placa(plate_results)

    def _camara_activa(self):
        """Devuelve la Camera registrada abierta en el visor, o None (foto/archivo)."""
        if not self._camara_activa_id:
            return None
        try:
            return self._camera_manager.camara(self._camara_activa_id)
        except Exception:
            return None

    def _notificar_parking_placa(self, results: list[utils.PlateResult]) -> None:
        camara = self._camara_activa()
        if camara is None:
            return
        bridge = get_parking_bridge()
        if not bridge.enabled:
            return
        best = max(results, key=lambda r: r["confidence"])
        plate = (best.get("plate") or "").strip()
        if not plate:
            self._notificar_parking_sin_lectura("OCR vacío tras detección YOLO")
            return
        bridge.notify_plate(camara, plate, confidence=float(best.get("confidence") or 0.0))
        self._set_status(f"Captura guardada · notificando parking ({camara.tipo_camara})…")

    def _notificar_parking_sin_lectura(self, motivo: str) -> None:
        camara = self._camara_activa()
        if camara is None:
            return
        bridge = get_parking_bridge()
        if not bridge.enabled:
            return
        bridge.notify_sin_lectura(camara, motivo=motivo)

    def _set_no_plate(self, yolo_ms: float) -> None:
        self.plate_chip.configure(text="— — — —", fg=theme.PLATE_FG, bg=theme.PLATE_BG)
        self.yolo_ms_var.set(f"YOLO   {yolo_ms:6.1f} ms")
        self.ocr_ms_var.set("OCR       —")
        self.total_ms_var.set(f"Total  {yolo_ms:6.1f} ms")
        self.saved_var.set("")

    def _set_result(self, results: list[utils.PlateResult], yolo_ms: float, ocr_ms: float, filename: Path) -> None:
        best = max(results, key=lambda r: r["confidence"])
        label = best["plate"] if len(results) == 1 else f"{best['plate']} (+{len(results) - 1})"
        self.plate_chip.configure(text=label, fg=theme.PLATE_FG, bg=theme.PLATE_BG)
        self.yolo_ms_var.set(f"YOLO   {yolo_ms:6.1f} ms")
        self.ocr_ms_var.set(f"OCR    {ocr_ms:6.1f} ms")
        self.total_ms_var.set(f"Total  {yolo_ms + ocr_ms:6.1f} ms")
        self.saved_var.set(f"guardado en {filename}")
