"""Validacion de una camara: comprobar que la URL entrega imagenes de verdad.

Comprueba por capas, de la mas barata a la mas cara, para poder decir en cual fallo:

    1. el nombre resuelve
    2. el puerto acepta conexiones            <- socket, ~3s
    3. la negociacion RTSP y el decodificado  <- GStreamer
    4. llegan frames de verdad

Sin el paso 2, un equipo apagado y una contraseña incorrecta daban el mismo mensaje
generico despues de esperar los 8 segundos completos.

Se apoya en el mismo `VideoSource` (GStreamer) que usa el visor, en modo de un solo
intento, para no mantener dos formas distintas de abrir un stream. No usa OpenCV.

Es una funcion y no una clase porque no hay estado que conservar entre llamadas: el
resultado se modela como valor (`ProbeResult`).
"""

from __future__ import annotations

import logging
import socket
import time
from dataclasses import dataclass
from urllib.parse import urlparse

from src.video_source import VideoSource

logger = logging.getLogger(__name__)

TIMEOUT_POR_DEFECTO_S = 8.0
TIMEOUT_PUERTO_S = 3.0
PUERTO_RTSP_ESTANDAR = 554


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Veredicto de una prueba de conexion, con el mensaje ya listo para mostrar."""

    ok: bool
    mensaje: str
    resolucion: tuple[int, int] | None = None
    tardanza_ms: float = 0.0

    @property
    def resolucion_texto(self) -> str:
        if self.resolucion is None:
            return "—"
        ancho, alto = self.resolucion
        return f"{ancho}×{alto}"


def probar_camara(url_rtsp: str, timeout_s: float = TIMEOUT_POR_DEFECTO_S) -> ProbeResult:
    """Abre la URL, espera un frame real y cierra todo. Nunca lanza excepciones.

    Bloquea hasta `timeout_s` segundos, asi que hay que llamarla desde un hilo
    aparte si quien la usa es la GUI.
    """
    inicio = time.monotonic()

    fallo_de_red = comprobar_puerto(url_rtsp)
    if fallo_de_red is not None:
        return fallo_de_red

    fuente: VideoSource | None = None
    try:
        fuente = VideoSource(url_rtsp, max_reintentos=0)
        frame = fuente.esperar_frame(timeout_s)
        tardanza_ms = (time.monotonic() - inicio) * 1000

        if frame is not None:
            alto, ancho = frame.shape[:2]
            segundos = f"{tardanza_ms / 1000:.1f}".replace(".", ",")
            return ProbeResult(
                ok=True,
                mensaje=f"Conectada · {ancho}×{alto} en {segundos} s",
                resolucion=(ancho, alto),
                tardanza_ms=tardanza_ms,
            )
        return ProbeResult(
            ok=False,
            mensaje=_mensaje_de_fallo(fuente.ultimo_error, timeout_s),
            tardanza_ms=tardanza_ms,
        )
    except Exception as exc:  # pragma: no cover - fallo al construir el pipeline
        logger.exception("No se pudo probar la cámara %s", url_rtsp)
        return ProbeResult(
            ok=False,
            mensaje=f"No se pudo iniciar la conexión: {exc}",
            tardanza_ms=(time.monotonic() - inicio) * 1000,
        )
    finally:
        # Siempre, incluso si el usuario cierra la ventana a mitad de la prueba:
        # stop() espera al hilo y deja el pipeline en Gst.State.NULL.
        if fuente is not None:
            fuente.stop()


def comprobar_puerto(url: str, timeout_s: float = TIMEOUT_PUERTO_S) -> ProbeResult | None:
    """Comprueba que haya algo escuchando antes de gastar tiempo en GStreamer.

    Devuelve None si el puerto acepta conexiones (o si la URL no es RTSP, p.ej. un
    archivo local) y un `ProbeResult` ya explicado si no. Distinguir aca "no hay
    servidor" de "no responde" de "el nombre no existe" es lo que evita el mensaje
    generico de "revisá la IP y el puerto" cuando el problema es otro.
    """
    partes = urlparse(url)
    if partes.scheme not in ("rtsp", "rtsps") or not partes.hostname:
        return None

    host = partes.hostname
    puerto = partes.port or PUERTO_RTSP_ESTANDAR
    inicio = time.monotonic()
    try:
        with socket.create_connection((host, puerto), timeout=timeout_s):
            return None
    except ConnectionRefusedError:
        mensaje = (
            f"{host} respondió, pero no hay ningún servicio escuchando en el puerto {puerto}. "
            "Si el emisor es una app del teléfono, abrila y dejala en primer plano: "
            "suele cambiar de puerto cada vez que arranca."
        )
    except socket.gaierror:
        mensaje = f"No se pudo resolver el nombre «{host}». Revisá que esté bien escrito."
    except (TimeoutError, socket.timeout):
        mensaje = (
            f"No hay respuesta de {host}:{puerto} en {timeout_s:.0f} s. "
            "Revisá que esté encendida y en la misma red."
        )
    except OSError as exc:
        mensaje = f"No se pudo llegar a {host}:{puerto}: {exc.strerror or exc}."

    return ProbeResult(
        ok=False, mensaje=mensaje, tardanza_ms=(time.monotonic() - inicio) * 1000
    )


def _mensaje_de_fallo(error_gst: str | None, timeout_s: float) -> str:
    """Traduce el error de GStreamer (o su ausencia) a algo que el usuario pueda accionar."""
    if error_gst is None:
        # Sin error en el bus no se sabe si la camara acepto y no envia nada, o si el
        # intento de conexion sigue en curso: el mensaje no debe afirmar ninguna de las dos.
        return (
            f"No llegaron imágenes en {timeout_s:.0f} s. Puede que la cámara no responda "
            "en esa dirección, que las credenciales sean incorrectas, o que el códec no "
            "sea H.264 ni H.265."
        )

    error = error_gst.lower()
    if "unauthorized" in error or "not authorized" in error or "401" in error:
        return "Usuario o contraseña incorrectos. Corregí las credenciales en la URL."
    if "not found" in error or "404" in error:
        return "La cámara respondió, pero esa ruta de stream no existe. Revisá el canal en la URL."
    if "supported stream" in error or "transport" in error:
        return (
            "La cámara aceptó la conexión pero no ofrece ningún flujo compatible. "
            "Revisá el canal de la URL y que emita H.264, H.265, VP8 o MJPEG."
        )
    if "could not open resource" in error or "connect" in error or "refused" in error:
        return (
            "La cámara aceptó la conexión pero después la cortó. Suele pasar cuando ya "
            "hay otro programa viendo el mismo stream: cerralo y volvé a probar."
        )
    return f"No se pudo conectar: {error_gst}"


def _diagnostico(url: str, timeout_s: float) -> None:
    """Imprime el resultado etapa por etapa, para saber dónde se corta."""
    partes = urlparse(url)
    host = partes.hostname or "—"
    puerto = partes.port or (PUERTO_RTSP_ESTANDAR if partes.scheme.startswith("rtsp") else "—")
    usuario = partes.username or "(sin usuario)"

    print(f"URL        {url}")
    print(f"Servidor   {host}:{puerto}   usuario: {usuario}")

    fallo_red = comprobar_puerto(url)
    if fallo_red is not None:
        print(f"Puerto     ✗  {fallo_red.mensaje}")
        return
    print("Puerto     ✓  acepta conexiones")

    resultado = probar_camara(url, timeout_s=timeout_s)
    marca = "✓" if resultado.ok else "✗"
    print(f"Stream     {marca}  {resultado.mensaje}")
    if resultado.ok:
        print(f"Resolución    {resultado.resolucion_texto}")
    print(f"Tardó         {resultado.tardanza_ms / 1000:.1f} s".replace(".", ","))


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")
    if len(sys.argv) < 2:
        print("Uso: python -m src.camera_probe <url rtsp> [segundos de espera]")
        raise SystemExit(2)
    _diagnostico(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else TIMEOUT_POR_DEFECTO_S)
