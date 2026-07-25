"""Captura de video desacoplada via GStreamer nativo (PyGObject + GstAppSink).

No usa cv2.VideoCapture. Cada VideoSource tiene su propio pipeline, hilo de
captura, appsink y estado -- sin compartir nada entre instancias, para poder
escalar a varias camaras sin coordinacion entre hilos.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from enum import Enum
from urllib.parse import unquote, urlparse, urlunparse

import gi
import numpy as np

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import Gst, GstApp, GstVideo  # noqa: E402

logger = logging.getLogger(__name__)

_gst_init_lock = threading.Lock()
_gst_initialized = False


def _ensure_gst_initialized() -> None:
    global _gst_initialized
    with _gst_init_lock:
        if not _gst_initialized:
            Gst.init(None)
            _gst_initialized = True


class SourceKind(Enum):
    RTSP = "rtsp"
    FILE = "file"
    WEBCAM = "webcam"


def _detect_source_kind(source: str | int) -> SourceKind:
    if isinstance(source, int) or str(source).isdigit():
        return SourceKind.WEBCAM
    if str(source).startswith("rtsp://"):
        return SourceKind.RTSP
    return SourceKind.FILE


class _RestartPipeline(Exception):
    """Senal interna: reconstruir el pipeline (error de bus o EOS sin loop)."""


_APPSINK_TAIL = (
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false"
)

_RECONNECT_BACKOFF_S = (0.5, 1, 2, 4, 8)
_PULL_TIMEOUT_NS = Gst.SECOND // 10 if hasattr(Gst, "SECOND") else 100_000_000

# Watchdog: una camara puede negociar RTSP y despues dejar de enviar (o nunca enlazar
# el pad de video) sin producir ERROR ni EOS en el bus. Sin esto el pipeline se queda
# entregando el ultimo frame para siempre, indistinguible de video en vivo. Si en
# PLAYING no llega ningun frame en este tiempo, se fuerza la reconexion. Cubre tambien
# la conexion inicial: el primer frame de una camara RTSP suele tardar 1-4 s.
_WATCHDOG_SIN_FRAMES_S = 15.0

# Ajustes del origen RTSP.
# `protocols=0x1` fuerza transporte UDP puro (GstRtspLowerTrans.UDP). Elimina la
# negociacion TCP y reduce la latencia de red al minimo. Si la camara no soporta
# UDP (o hay un NAT que lo bloquea), la conexion fallara sin fallback a TCP -- en
# ese caso cambiar a 0x5 (udp+tcp) o eliminar la propiedad para volver al defecto.
_LATENCIA_RTSP_MS = 50       # jitterbuffer minimo viable en LAN; subir a 100-200 si hay jitter en WiFi
_PROTOCOLS_RTSP   = 0x1      # 0x1=udp | 0x4=tcp | 0x5=udp+tcp | 0x7=udp+udp-mcast+tcp (defecto)
_TIMEOUT_UDP_US   = 5_000_000  # espera de datos UDP antes de declarar error
_TIMEOUT_TCP_US   = 10_000_000  # la mitad del defecto: no dejar el alta colgada 20s


def separar_credenciales(url: str) -> tuple[str, str | None, str | None]:
    """Parte `rtsp://usuario:clave@host/ruta` en (url sin credenciales, usuario, clave).

    Las credenciales viajan a rtspsrc como propiedades y no dentro de la URL: asi una
    contraseña con `@`, `:` o `/` -- habituales en camaras -- no rompe el parseo.
    """
    partes = urlparse(url)
    if not partes.hostname:
        return url, None, None

    autoridad = partes.hostname
    if partes.port:
        autoridad = f"{autoridad}:{partes.port}"
    limpia = urlunparse(partes._replace(netloc=autoridad))
    usuario = unquote(partes.username) if partes.username else None
    clave = unquote(partes.password) if partes.password else None
    return limpia, usuario, clave


class VideoSource:
    """Fuente de video respaldada por un pipeline GStreamer y un hilo propio.

    Uso: video = VideoSource(source); frame = video.get_latest_frame()
    El origen (rtsp://, ruta de archivo, o indice de webcam) se detecta solo
    y arma el pipeline adecuado -- el resto de la app nunca sabe cual se usa.

    `max_reintentos=None` (por defecto) reintenta para siempre, que es lo que se
    quiere en un visor en produccion. Un numero limita los reintentos y hace que
    el hilo termine solo; `max_reintentos=0` (un unico intento) es lo que usa la
    validacion de camaras nuevas, que necesita un veredicto en pocos segundos.
    """

    def __init__(
        self,
        source: str | int,
        *,
        loop_file: bool = True,
        max_reintentos: int | None = None,
    ) -> None:
        _ensure_gst_initialized()
        self._source = source
        self._kind = _detect_source_kind(source)
        self._loop_file = loop_file
        self._max_reintentos = max_reintentos

        self._pipeline: Gst.Pipeline | None = None
        self._appsink: Gst.Element | None = None
        self._bus: Gst.Bus | None = None
        self._usuario: str | None = None  # credenciales RTSP, fuera de la URI
        self._clave: str | None = None

        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_ts: float = 0.0
        self._ultimo_error: str | None = None

        self._stop_requested = threading.Event()
        self._running = threading.Event()
        self._frame_disponible = threading.Event()
        self._finalizado = threading.Event()
        self._thread = threading.Thread(
            target=self._run_capture_thread,
            name=f"VideoSource-{source}",
            daemon=True,
        )
        self._thread.start()

    # ---------- API publica ----------

    def get_latest_frame(self) -> np.ndarray | None:
        with self._frame_lock:
            return self._latest_frame

    def esperar_frame(self, timeout: float) -> np.ndarray | None:
        """Bloquea hasta que llegue el primer frame, o hasta `timeout` segundos.

        Devuelve None si se agoto el tiempo o si el hilo de captura se rindio
        (`max_reintentos` alcanzado), para no esperar de gusto cuando ya se sabe
        que la fuente no responde.
        """
        limite = time.monotonic() + timeout
        while True:
            restante = limite - time.monotonic()
            if restante <= 0:
                return None
            if self._frame_disponible.wait(min(restante, 0.1)):
                return self.get_latest_frame()
            if self._finalizado.is_set():
                return None

    def frame_con_edad(self) -> tuple[np.ndarray | None, float]:
        """Último frame y su antigüedad en segundos (inf si nunca llegó ninguno)."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None, float("inf")
            return self._latest_frame, time.monotonic() - self._latest_frame_ts

    def esperar_frame_nuevo(self, timeout: float) -> np.ndarray | None:
        """Espera un frame distinto al actual (útil en ráfagas one-shot)."""
        previo = self.get_latest_frame()
        prev_id = id(previo) if previo is not None else None
        limite = time.monotonic() + timeout
        while time.monotonic() < limite:
            if self._finalizado.is_set():
                return None
            frame = self.get_latest_frame()
            if frame is not None and id(frame) != prev_id:
                return frame
            time.sleep(0.03)
        return self.get_latest_frame()

    def esperar_frame_fresco(
        self, max_age: float, timeout: float, *, no_antes_de: float | None = None
    ) -> tuple[np.ndarray | None, float]:
        """Espera un frame reciente de verdad.

        Con cola de vehículos, el buffer puede contener el auto anterior si el hilo de
        captura quedó sin CPU: exigir edad máxima evita leer una placa ya procesada.
        `no_antes_de` (reloj monotónico) descarta frames capturados antes de ese
        instante, típicamente el momento en que llegó la orden.
        """
        limite = time.monotonic() + timeout
        while True:
            with self._frame_lock:
                frame = self._latest_frame
                ts = self._latest_frame_ts
            if frame is not None:
                edad = time.monotonic() - ts
                bastante_nuevo = no_antes_de is None or ts >= no_antes_de
                if edad <= max_age and bastante_nuevo:
                    return frame, edad
            if self._finalizado.is_set():
                break
            if time.monotonic() >= limite:
                break
            time.sleep(0.02)

        frame, edad = self.frame_con_edad()
        return frame, edad

    @property
    def ultimo_error(self) -> str | None:
        """Ultimo error reportado por GStreamer, o None si nunca fallo."""
        return self._ultimo_error

    def is_running(self) -> bool:
        return self._running.is_set()

    def stop(self) -> None:
        self._stop_requested.set()
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            logger.error("VideoSource: el hilo de captura no termino a tiempo (%s)", self._source)
        self._running.clear()

    # ---------- ciclo de vida (solo lo toca el hilo de captura) ----------

    def _run_capture_thread(self) -> None:
        attempt = 0
        try:
            while not self._stop_requested.is_set():
                try:
                    self._build_pipeline()
                    self._running.set()
                    attempt = 0
                    self._pump_loop()
                except _RestartPipeline:
                    pass  # el motivo ya quedo en _ultimo_error
                except Exception as exc:
                    self._ultimo_error = str(exc)
                    logger.exception("VideoSource: fallo en pipeline (%s)", self._source)
                finally:
                    self._teardown_pipeline()
                    self._running.clear()

                if self._stop_requested.is_set():
                    break
                if self._max_reintentos is not None and attempt >= self._max_reintentos:
                    logger.warning(
                        "VideoSource: se agotaron los reintentos (%s)", self._source
                    )
                    break
                delay = _RECONNECT_BACKOFF_S[min(attempt, len(_RECONNECT_BACKOFF_S) - 1)]
                attempt += 1
                logger.warning("VideoSource: reconectando en %.1fs (%s)", delay, self._source)
                self._stop_requested.wait(delay)
        finally:
            self._finalizado.set()

    def _pump_loop(self) -> None:
        ultimo_frame_ts = time.monotonic()
        while not self._stop_requested.is_set():
            sample = self._appsink.try_pull_sample(_PULL_TIMEOUT_NS)
            if sample is not None:
                self._store_frame(sample)
                ultimo_frame_ts = time.monotonic()
            elif (
                self._kind != SourceKind.FILE
                and time.monotonic() - ultimo_frame_ts > _WATCHDOG_SIN_FRAMES_S
            ):
                self._ultimo_error = f"Sin imágenes en {_WATCHDOG_SIN_FRAMES_S:.0f} s."
                logger.warning(
                    "VideoSource watchdog: sin frames en %.0fs, reconectando (%s)",
                    _WATCHDOG_SIN_FRAMES_S, self._source,
                )
                raise _RestartPipeline()

            msg = self._bus.timed_pop_filtered(
                0, Gst.MessageType.ERROR | Gst.MessageType.EOS | Gst.MessageType.WARNING
            )
            if msg is not None:
                self._handle_bus_message(msg)

    def _handle_bus_message(self, message: Gst.Message) -> None:
        if message.type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            self._ultimo_error = err.message
            logger.error("VideoSource ERROR (%s): %s (%s)", self._source, err, debug)
            raise _RestartPipeline()
        if message.type == Gst.MessageType.EOS:
            if self._kind == SourceKind.FILE and self._loop_file:
                self._seek_to_start()
            else:
                raise _RestartPipeline()
        elif message.type == Gst.MessageType.WARNING:
            warn, debug = message.parse_warning()
            logger.warning("VideoSource WARNING (%s): %s (%s)", self._source, warn, debug)

    def _seek_to_start(self) -> None:
        self._pipeline.seek_simple(
            Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0
        )

    def _build_pipeline(self) -> None:
        if self._kind == SourceKind.RTSP:
            self._pipeline = self._build_rtsp_pipeline()
        else:
            pipeline_str = self._pipeline_str()
            logger.debug("VideoSource: pipeline: %s", pipeline_str)
            self._pipeline = Gst.parse_launch(pipeline_str)

        self._appsink = self._pipeline.get_by_name("sink")
        self._bus = self._pipeline.get_bus()
        if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError(f"No se pudo iniciar el pipeline para {self._source}")

    def _build_rtsp_pipeline(self) -> Gst.Pipeline:
        """Arma el pipeline RTSP con la API, no interpolando la URL en una cadena.

        `Gst.parse_launch` interpreta la descripcion como sintaxis propia, asi que una URL
        con espacios o `!` -- o una contraseña con simbolos -- la rompia con un error
        incomprensible. Aca la URL va como propiedad y las credenciales como usuario y
        contraseña del rtspsrc que `uridecodebin` crea por dentro (senal `source-setup`).

        Se usa `uridecodebin` y no `rtspsrc` suelto porque entrega el pad ya decodificado
        (video/x-raw): enlazar el pad RTP crudo a un bin con decodebin falla con NOFORMAT.
        """
        url, self._usuario, self._clave = separar_credenciales(str(self._source))
        origen = Gst.ElementFactory.make("uridecodebin", "origen")
        if origen is None:
            raise RuntimeError(
                "Falta el elemento uridecodebin de GStreamer (paquete gst-plugins-base)."
            )
        origen.set_property("uri", url)
        origen.connect("source-setup", self._on_source_setup)

        cola = Gst.parse_bin_from_description(_APPSINK_TAIL, True)
        pipeline = Gst.Pipeline.new("rtsp")
        pipeline.add(origen)
        pipeline.add(cola)
        origen.connect("pad-added", self._on_pad_added, cola)
        logger.debug("VideoSource: uri=%s usuario=%s", url, self._usuario)
        return pipeline

    def _on_source_setup(self, _origen: Gst.Element, fuente: Gst.Element) -> None:
        """Configura el rtspsrc interno en cuanto uridecodebin lo crea."""
        for nombre, valor in (
            ("user-id",   self._usuario),
            ("user-pw",   self._clave),
            ("latency",   _LATENCIA_RTSP_MS),
            ("protocols", _PROTOCOLS_RTSP),
            ("timeout",   _TIMEOUT_UDP_US),
            ("tcp-timeout", _TIMEOUT_TCP_US),
        ):
            if valor is not None and fuente.find_property(nombre) is not None:
                fuente.set_property(nombre, valor)

    def _on_pad_added(self, _origen: Gst.Element, pad: Gst.Pad, cola: Gst.Bin) -> None:
        """Engancha el pad de video ya decodificado; ignora audio y pads repetidos."""
        caps = pad.get_current_caps()
        if caps is not None and not caps.get_structure(0).get_name().startswith("video/"):
            return  # una camara con audio publica tambien ese pad: no nos sirve

        destino = cola.get_static_pad("sink")
        if destino is None or destino.is_linked():
            return
        resultado = pad.link(destino)
        if resultado != Gst.PadLinkReturn.OK:
            logger.error("VideoSource: no se pudo enlazar el pad de video (%s)", resultado)

    def _teardown_pipeline(self) -> None:
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
        self._pipeline = None
        self._appsink = None
        self._bus = None

    def _pipeline_str(self) -> str:
        """Descripcion para las fuentes locales. RTSP se arma en `_build_rtsp_pipeline`."""
        if self._kind == SourceKind.WEBCAM:
            device = int(self._source)
            return f"v4l2src device=/dev/video{device} ! {_APPSINK_TAIL}"
        uri = Gst.filename_to_uri(os.path.abspath(str(self._source)))
        return f"uridecodebin uri={uri} ! {_APPSINK_TAIL}"

    # ---------- conversion de buffer GStreamer -> numpy BGR ----------

    def _store_frame(self, sample: Gst.Sample) -> None:
        frame = _sample_to_bgr_ndarray(sample)
        with self._frame_lock:
            self._latest_frame = frame
            self._latest_frame_ts = time.monotonic()
        self._frame_disponible.set()


def _sample_to_bgr_ndarray(sample: Gst.Sample) -> np.ndarray:
    buf = sample.get_buffer()
    info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
    width, height, stride = info.width, info.height, info.stride[0]

    ok, mapinfo = buf.map(Gst.MapFlags.READ)
    if not ok:
        raise RuntimeError("No se pudo mapear el buffer de GStreamer")
    try:
        arr = np.frombuffer(mapinfo.data, dtype=np.uint8)
        # El stride puede incluir padding de alineacion; si coincide con el
        # ancho el reshape directo es valido, si no, hay que recortarlo.
        # Se copia siempre porque el buffer se recicla al hacer unmap().
        if stride == width * 3:
            frame = arr.reshape((height, width, 3)).copy()
        else:
            frame = arr.reshape((height, stride))[:, : width * 3].reshape((height, width, 3)).copy()
    finally:
        buf.unmap(mapinfo)
    return frame


if __name__ == "__main__":
    import sys
    import time

    logging.basicConfig(level=logging.DEBUG)
    raw = sys.argv[1] if len(sys.argv) > 1 else 0
    vs = VideoSource(int(raw) if str(raw).isdigit() else raw)
    try:
        for _ in range(50):
            frame = vs.get_latest_frame()
            print(frame.shape if frame is not None else "sin frame aun")
            time.sleep(0.1)
    finally:
        vs.stop()
