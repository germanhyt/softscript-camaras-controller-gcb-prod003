"""Pestaña Administración de cámaras: alta, edición, baja, habilitación y prueba.

Habla con `CameraRepository` (persistencia), `camera_probe` (validación) y
`CameraManager` (saber cuál se está viendo). No abre pipelines ni toca el JSON: para
eso están esas tres piezas.

Toda validación que bloquea corre en un hilo aparte y vuelve al hilo de Tk con
`after(0, ...)`; ningún widget se toca desde el hilo de la prueba.
"""

from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from src.camera import Camera, CameraError, validar_url_rtsp
from src.camera_manager import CameraManager
from src.camera_probe import TIMEOUT_POR_DEFECTO_S, ProbeResult, probar_camara
from src.camera_repository import CameraRepository
from ui import theme
from ui.camera_card import CameraCard

logger = logging.getLogger(__name__)

ANCHO_MINIMO_TARJETA = 320  # medida del diseño (96 DPI); se escala al usarla
_INTERVALO_DRENAJE_MS = 100
EJEMPLO_URL = "rtsp://usuario:clave@192.168.1.64:554/Streaming/Channels/101"


class CamerasView(ttk.Frame):
    """Lista de cámaras registradas + formulario de alta/edición."""

    def __init__(
        self,
        parent: tk.Misc,
        repository: CameraRepository,
        camera_manager: CameraManager,
        *,
        al_abrir_camara: Callable[[str], None],
        al_cambiar_camaras: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent, padding=(theme.px(16), theme.px(12)))
        self._repository = repository
        self._camera_manager = camera_manager
        self._al_abrir_camara = al_abrir_camara
        self._al_cambiar_camaras = al_cambiar_camaras

        # Estado volátil: el resultado de la última prueba de cada cámara. No se
        # persiste a propósito -- mostrar un "Conectada" de hace tres días como si
        # fuera de ahora sería peor que no mostrar nada.
        self._pruebas: dict[str, ProbeResult] = {}
        self._probando: set[str] = set()
        self._cola_resultados: queue.Queue[tuple[Callable[[ProbeResult], None], ProbeResult]] = (
            queue.Queue()
        )
        self._pruebas_pendientes = 0
        self._editando_id: str | None = None
        self._tarjetas: list[CameraCard] = []
        self._columnas = 0

        self.nombre_var = tk.StringVar()
        self.ubicacion_var = tk.StringVar()
        self.url_var = tk.StringVar()
        self.id_sede_var = tk.StringVar(value="1")
        self.id_puerta_var = tk.StringVar(value="1")
        self.tipo_camara_var = tk.StringVar(value="entrada")
        self.codigo_lugar_var = tk.StringVar()
        self.form_status_var = tk.StringVar(value="")
        self.resumen_var = tk.StringVar(value="")

        self._build_layout()
        # Al volver a esta pestaña, el frame se mapea: es el momento de releer qué
        # cámara quedó abierta en el visor y refrescar el chip EN VIVO.
        self.bind("<Map>", lambda _e: self.refrescar())
        self.refrescar()

    # ---------- construccion ----------

    def _build_layout(self) -> None:
        encabezado = ttk.Frame(self)
        encabezado.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, theme.px(12)))
        ttk.Label(encabezado, text="Cámaras registradas", style="Header.TLabel").pack(side="left")
        ttk.Label(encabezado, textvariable=self.resumen_var, style="HeaderMono.TLabel").pack(
            side="left", padx=(theme.px(12), 0)
        )
        self.boton_agregar = ttk.Button(
            encabezado, text="Agregar cámara", style="Primary.TButton", command=self.nueva_camara
        )
        self.boton_agregar.pack(side="right")

        self._build_lista()
        self._build_formulario()

        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, minsize=theme.px(320))
        self.rowconfigure(1, weight=1)

    def _build_lista(self) -> None:
        contenedor = ttk.Frame(self)
        contenedor.grid(row=1, column=0, sticky="nsew", padx=(0, theme.px(16)))
        contenedor.rowconfigure(0, weight=1)
        contenedor.columnconfigure(0, weight=1)

        # Tkinter no sabe scrollear un Frame: la unica via es un Canvas con el frame
        # dentro como window.
        self._canvas = tk.Canvas(contenedor, bg=theme.BG, highlightthickness=0, bd=0)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        self._scrollbar = ttk.Scrollbar(contenedor, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=self._scrollbar.set)

        self._grilla = ttk.Frame(self._canvas)
        self._ventana_grilla = self._canvas.create_window((0, 0), window=self._grilla, anchor="nw")

        self._grilla.bind("<Configure>", lambda _e: self._actualizar_scroll())
        self._canvas.bind("<Configure>", self._on_canvas_resize)
        for evento in ("<Button-4>", "<Button-5>", "<MouseWheel>"):
            self._canvas.bind_all(evento, self._on_scroll)

    def _build_formulario(self) -> None:
        panel = ttk.Frame(self, style="Panel.TFrame", padding=theme.px(16))
        panel.grid(row=1, column=1, sticky="nsew")

        self.form_titulo_var = tk.StringVar(value="NUEVA CÁMARA")
        ttk.Label(panel, textvariable=self.form_titulo_var, style="GroupTitle.TLabel").pack(
            anchor="w", pady=(0, theme.px(10))
        )

        self.entrada_nombre = self._campo(panel, "Nombre", self.nombre_var, "Entrada A")
        self._campo(panel, "Ubicación", self.ubicacion_var, "Garita norte")
        self._campo(panel, "URL RTSP", self.url_var, EJEMPLO_URL)

        ttk.Label(panel, text="Integración parking", style="GroupTitle.TLabel").pack(
            anchor="w", pady=(theme.px(4), theme.px(8))
        )
        self._campo(panel, "ID sede", self.id_sede_var, "1")
        self._campo(panel, "ID puerta (PK de tabla puertas)", self.id_puerta_var, "3")
        self._campo(panel, "Tipo cámara (entrada|salida)", self.tipo_camara_var, "entrada")
        self._campo(panel, "Código lugar", self.codigo_lugar_var, "CAM-ENT-03")

        ttk.Label(
            panel,
            text=(
                "Antes de guardarla, el sistema se conecta a la cámara y espera "
                f"imágenes hasta {TIMEOUT_POR_DEFECTO_S:.0f} segundos."
            ),
            style="Muted.TLabel",
            wraplength=theme.px(280),
            justify="left",
        ).pack(anchor="w", pady=(theme.px(4), theme.px(12)))

        self.progreso = ttk.Progressbar(
            panel, mode="indeterminate", style="Camera.Horizontal.TProgressbar"
        )

        self.boton_guardar = ttk.Button(
            panel, text="Probar y guardar", style="Primary.TButton", command=self.guardar
        )
        self.boton_guardar.pack(fill="x")
        self.boton_cancelar = ttk.Button(
            panel, text="Cancelar edición", command=self.nueva_camara
        )

        self.form_status = ttk.Label(
            panel, textvariable=self.form_status_var, style="Muted.TLabel",
            wraplength=theme.px(280), justify="left",
        )
        self.form_status.pack(anchor="w", pady=(theme.px(12), 0))

    def _campo(
        self, parent: ttk.Frame, etiqueta: str, variable: tk.StringVar, ejemplo: str
    ) -> ttk.Entry:
        ttk.Label(parent, text=etiqueta, style="Muted.TLabel").pack(anchor="w")
        entrada = ttk.Entry(parent, textvariable=variable, font=theme.FONT_UI)
        entrada.pack(fill="x", pady=(theme.px(2), theme.px(10)))
        # El ejemplo va como tooltip-de-pobre: al enfocar un campo vacío se muestra
        # abajo, en vez de un placeholder que se confunde con un valor real.
        entrada.bind("<FocusIn>", lambda _e: self._mostrar_ejemplo(etiqueta, ejemplo))
        entrada.bind("<Return>", lambda _e: self.guardar())
        return entrada

    def _mostrar_ejemplo(self, etiqueta: str, ejemplo: str) -> None:
        if not self.form_status_var.get():
            self._set_form_status(f"Ejemplo de {etiqueta.lower()}: {ejemplo}")

    def _enfocar_nombre(self) -> None:
        """Deja el cursor listo para escribir, salvo que el usuario ya esté en un campo."""
        if isinstance(self.focus_get(), (ttk.Entry, tk.Entry)):
            return
        self.entrada_nombre.focus_set()

    # ---------- lista ----------

    def refrescar(self) -> None:
        """Vuelve a dibujar la lista con lo que hay en el repositorio."""
        for tarjeta in self._tarjetas:
            tarjeta.destroy()
        self._tarjetas.clear()
        for hijo in self._grilla.winfo_children():
            hijo.destroy()

        try:
            camaras = self._repository.listar()
        except CameraError as exc:
            self.resumen_var.set("")
            ttk.Label(
                self._grilla, text=str(exc), style="Error.TLabel",
                wraplength=theme.px(520), justify="left",
            ).grid(row=0, column=0, sticky="w", padx=theme.px(4), pady=theme.px(4))
            return

        self.resumen_var.set(_resumen(len(camaras)))
        if not camaras:
            # Sin cámaras, el botón del encabezado repetiría al del estado vacío.
            self.boton_agregar.pack_forget()
            self._dibujar_estado_vacio()
            return
        self.boton_agregar.pack(side="right")

        activa = self._camera_manager.activas()
        for camara in camaras:
            tarjeta = CameraCard(
                self._grilla,
                camara,
                probe=self._pruebas.get(camara.id),
                en_vivo=camara.id in activa,
                probando=camara.id in self._probando,
                al_abrir=self._abrir,
                al_editar=self.editar,
                al_probar=self._probar,
                al_alternar_habilitada=self._alternar_habilitada,
                al_eliminar=self._eliminar,
            )
            self._tarjetas.append(tarjeta)
        self._reordenar(forzar=True)

    def _dibujar_estado_vacio(self) -> None:
        vacio = ttk.Frame(self._grilla, style="Panel.TFrame", padding=theme.px(24))
        vacio.grid(row=0, column=0, sticky="ew", padx=theme.px(4), pady=theme.px(4))
        ttk.Label(vacio, text="Todavía no hay cámaras", style="Panel.TLabel").pack(anchor="w")
        ttk.Label(
            vacio,
            text=(
                "Registrá la primera con su URL RTSP. La encontrás en el manual de la "
                "cámara o en su interfaz web, y suele verse así:"
            ),
            style="Muted.TLabel",
            wraplength=theme.px(420),
            justify="left",
        ).pack(anchor="w", pady=(theme.px(6), theme.px(8)))
        ttk.Label(vacio, text=EJEMPLO_URL, style="Mono.TLabel").pack(anchor="w")
        ttk.Button(
            vacio, text="Agregar cámara", style="Primary.TButton", command=self.nueva_camara
        ).pack(anchor="w", pady=(theme.px(16), 0))
        self.after_idle(self._enfocar_nombre)

    def _actualizar_scroll(self) -> None:
        """Ajusta la región scrolleable y muestra la barra solo si sobra contenido."""
        region = self._canvas.bbox("all")
        if region is None:
            return
        self._canvas.configure(scrollregion=region)
        if region[3] - region[1] > self._canvas.winfo_height():
            self._scrollbar.grid(row=0, column=1, sticky="ns")
        else:
            self._scrollbar.grid_remove()
            self._canvas.yview_moveto(0)

    def _on_canvas_resize(self, event: tk.Event) -> None:
        self._canvas.itemconfigure(self._ventana_grilla, width=event.width)
        self._reordenar()
        self._actualizar_scroll()

    def _reordenar(self, *, forzar: bool = False) -> None:
        """Acomoda las tarjetas en tantas columnas como entren en el ancho actual."""
        if not self._tarjetas:
            return
        ancho = self._canvas.winfo_width()
        columnas = max(1, ancho // theme.px(ANCHO_MINIMO_TARJETA))
        if columnas == self._columnas and not forzar:
            return
        self._columnas = columnas

        for indice, tarjeta in enumerate(self._tarjetas):
            tarjeta.grid(
                row=indice // columnas, column=indice % columnas,
                sticky="new", padx=theme.px(4), pady=theme.px(4),
            )
        for columna in range(columnas):
            self._grilla.columnconfigure(columna, weight=1, uniform="tarjetas")
        for columna in range(columnas, 8):
            self._grilla.columnconfigure(columna, weight=0, uniform="")

    def _on_scroll(self, event: tk.Event) -> None:
        if not self.winfo_ismapped():
            return  # el bind es global (bind_all): no scrollear desde la otra pestaña
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            self._canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0:
            self._canvas.yview_scroll(1, "units")

    # ---------- acciones sobre una camara ----------

    def _abrir(self, camera_id: str) -> None:
        # No hace falta refrescar acá: al volver a esta pestaña, `<Map>` la redibuja
        # y el chip EN VIVO queda al día (verificado).
        self._al_abrir_camara(camera_id)

    def editar(self, camera_id: str) -> None:
        try:
            camara = self._repository.obtener(camera_id)
        except CameraError as exc:
            self._set_form_status(str(exc), error=True)
            return
        self._editando_id = camera_id
        self.nombre_var.set(camara.nombre)
        self.ubicacion_var.set(camara.ubicacion)
        self.url_var.set(camara.url_rtsp)
        self.id_sede_var.set(str(camara.id_sede))
        self.id_puerta_var.set(str(camara.id_puerta))
        self.tipo_camara_var.set(camara.tipo_camara)
        self.codigo_lugar_var.set(camara.codigo_lugar)
        self.form_titulo_var.set(f"EDITAR · {camara.nombre.upper()}")
        self.boton_guardar.configure(text="Probar y guardar cambios")
        self.boton_cancelar.pack(fill="x", pady=(theme.px(8), 0))
        self._set_form_status("")

    def nueva_camara(self) -> None:
        self._editando_id = None
        self.nombre_var.set("")
        self.ubicacion_var.set("")
        self.url_var.set("")
        self.id_sede_var.set("1")
        self.id_puerta_var.set("1")
        self.tipo_camara_var.set("entrada")
        self.codigo_lugar_var.set("")
        self.form_titulo_var.set("NUEVA CÁMARA")
        self.boton_guardar.configure(text="Probar y guardar")
        self.boton_cancelar.pack_forget()
        self._set_form_status("")
        self.entrada_nombre.focus_set()

    def _alternar_habilitada(self, camera_id: str) -> None:
        try:
            camara = self._repository.obtener(camera_id)
            if camara.habilitada and self._camera_manager.esta_activa(camera_id):
                # Deshabilitar una cámara que se está viendo la cierra: si no, seguiría
                # transmitiendo pese a estar marcada como fuera de servicio.
                self._camera_manager.cerrar(camera_id)
            self._repository.establecer_habilitada(camera_id, not camara.habilitada)
        except CameraError as exc:
            self._set_form_status(str(exc), error=True)
        self.refrescar()
        self._avisar_cambio_camaras()

    def _eliminar(self, camera_id: str) -> None:
        try:
            self._camera_manager.cerrar(camera_id)
            nombre = self._repository.obtener(camera_id).nombre
            self._repository.eliminar(camera_id)
            self._pruebas.pop(camera_id, None)
            if self._editando_id == camera_id:
                self.nueva_camara()
            self._set_form_status(f"Se eliminó «{nombre}».")
        except CameraError as exc:
            self._set_form_status(str(exc), error=True)
        self.refrescar()
        self._avisar_cambio_camaras()

    def _probar(self, camera_id: str) -> None:
        """Prueba de conexión de una cámara ya registrada, desde su tarjeta."""
        if camera_id in self._probando:
            return
        try:
            camara = self._repository.obtener(camera_id)
        except CameraError as exc:
            self._set_form_status(str(exc), error=True)
            return

        self._probando.add(camera_id)
        self.refrescar()

        def al_terminar(resultado: ProbeResult) -> None:
            self._probando.discard(camera_id)
            self._pruebas[camera_id] = resultado
            self.refrescar()

        self._probar_en_hilo(camara.url_rtsp, al_terminar)

    # ---------- alta / edicion ----------

    def guardar(self) -> None:
        """Valida el formulario, prueba la conexión y recién ahí persiste."""
        try:
            url = validar_url_rtsp(self.url_var.get())
            id_sede = int(self.id_sede_var.get().strip())
            id_puerta = int(self.id_puerta_var.get().strip())
            tipo_camara = self.tipo_camara_var.get().strip().lower()
            codigo_lugar = self.codigo_lugar_var.get().strip()
            if self._editando_id is None:
                candidata = Camera.nueva(
                    self.nombre_var.get(),
                    self.ubicacion_var.get(),
                    url,
                    id_sede=id_sede,
                    id_puerta=id_puerta,
                    tipo_camara=tipo_camara,
                    codigo_lugar=codigo_lugar,
                )
            else:
                candidata = self._repository.obtener(self._editando_id).con_cambios(
                    nombre=self.nombre_var.get(),
                    ubicacion=self.ubicacion_var.get(),
                    url_rtsp=url,
                    id_sede=id_sede,
                    id_puerta=id_puerta,
                    tipo_camara=tipo_camara,
                    codigo_lugar=codigo_lugar,
                )
        except (ValueError, CameraError) as exc:
            self._set_form_status(str(exc), error=True)
            return

        self._set_formulario_ocupado(True)
        self._set_form_status(f"Probando la conexión con {candidata.url_enmascarada}…")
        self._probar_en_hilo(
            candidata.url_rtsp, lambda resultado: self._al_validar(candidata, resultado)
        )

    def _al_validar(self, candidata: Camera, resultado: ProbeResult) -> None:
        """Se ejecuta ya en el hilo de Tk: guarda solo si la cámara respondió."""
        self._set_formulario_ocupado(False)
        self._pruebas[candidata.id] = resultado

        if not resultado.ok:
            self._set_form_status(f"No se guardó. {resultado.mensaje}", error=True)
            self.refrescar()
            return

        try:
            if self._editando_id is None:
                self._repository.agregar(candidata)
                mensaje = f"Se guardó «{candidata.nombre}». {resultado.mensaje}"
            else:
                self._repository.actualizar(candidata)
                mensaje = f"Se actualizó «{candidata.nombre}». {resultado.mensaje}"
        except CameraError as exc:
            self._set_form_status(str(exc), error=True)
            self.refrescar()
            return

        self.nueva_camara()
        self._set_form_status(mensaje)
        self.refrescar()
        self._avisar_cambio_camaras()

    def _avisar_cambio_camaras(self) -> None:
        if self._al_cambiar_camaras is not None:
            try:
                self._al_cambiar_camaras()
            except Exception:
                logger.exception("Callback al_cambiar_camaras falló")

    def _probar_en_hilo(self, url: str, al_terminar: Callable[[ProbeResult], None]) -> None:
        """Corre la validación fuera del hilo de Tk y entrega el resultado por una cola.

        `probar_camara` bloquea varios segundos; hacerlo en el mainloop congelaría la
        ventana entera, incluido el video de la otra pestaña.

        El resultado NO se devuelve con `after()` desde el hilo de trabajo: Tk registra
        ese evento en la cola del hilo que lo crea, y el mainloop nunca lo ejecuta (se
        comprobó: el callback no llegaba nunca y la prueba quedaba colgada en
        "Probando conexión…"). El patrón que sí funciona es este: cola + un `after`
        periódico registrado desde el hilo de Tk, que es quien toca los widgets.
        """
        self._pruebas_pendientes += 1
        if self._pruebas_pendientes == 1:
            self._drenar_resultados()

        def trabajo() -> None:
            try:
                resultado = probar_camara(url)
            except Exception as exc:  # pragma: no cover - probar_camara ya atrapa lo suyo
                logger.exception("Fallo inesperado al probar %s", url)
                resultado = ProbeResult(False, f"Fallo inesperado al probar: {exc}")
            self._cola_resultados.put((al_terminar, resultado))

        threading.Thread(target=trabajo, name="probe-camara", daemon=True).start()

    def _drenar_resultados(self) -> None:
        """Entrega en el hilo de Tk los resultados que dejaron los hilos de prueba."""
        while True:
            try:
                callback, resultado = self._cola_resultados.get_nowait()
            except queue.Empty:
                break
            self._pruebas_pendientes -= 1
            if not self.winfo_exists():
                continue  # la ventana se cerró mientras se probaba
            try:
                callback(resultado)
            except Exception:
                logger.exception("Fallo al procesar el resultado de la prueba de conexión")

        if self._pruebas_pendientes > 0 and self.winfo_exists():
            self.after(_INTERVALO_DRENAJE_MS, self._drenar_resultados)

    # ---------- estado del formulario ----------

    def _set_formulario_ocupado(self, ocupado: bool) -> None:
        if ocupado:
            self.boton_guardar.configure(state="disabled", text="Probando conexión…")
            self.progreso.pack(fill="x", pady=(0, theme.px(8)), before=self.boton_guardar)
            self.progreso.start(12)
        else:
            self.progreso.stop()
            self.progreso.pack_forget()
            texto = "Probar y guardar" if self._editando_id is None else "Probar y guardar cambios"
            self.boton_guardar.configure(state="normal", text=texto)

    def _set_form_status(self, texto: str, *, error: bool = False) -> None:
        self.form_status_var.set(texto)
        self.form_status.configure(style="Error.TLabel" if error else "Muted.TLabel")


def _resumen(cantidad: int) -> str:
    if cantidad == 0:
        return ""
    return "1 cámara" if cantidad == 1 else f"{cantidad} cámaras"
