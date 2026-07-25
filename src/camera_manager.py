"""Ciclo de vida de los streams de camara.

El unico lugar del sistema que crea, guarda y destruye `VideoSource` de camaras
registradas. La interfaz pide `abrir(camera_id)` y recibe una fuente ya andando;
nunca arma pipelines ni conoce la URL.

Hoy el visor muestra una camara a la vez (`abrir_exclusiva`), pero el estado interno
ya es un diccionario de fuentes activas: un mosaico de 12-20 camaras es llamar
`abrir()` varias veces, sin tocar esta clase.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from src.camera import Camera, CameraDisabledError
from src.camera_repository import CameraRepository
from src.video_source import VideoSource

logger = logging.getLogger(__name__)


class CameraManager:
    """Abre, cierra y entrega los streams de las camaras registradas.

    Uso:
        manager = CameraManager(CameraRepository())
        fuente = manager.abrir_exclusiva(camera_id)
        frame = fuente.get_latest_frame()
        manager.cerrar_todas()
    """

    def __init__(self, repository: CameraRepository) -> None:
        self._repository = repository
        self._fuentes: dict[str, VideoSource] = {}
        self._lock = threading.RLock()

    # ---------- apertura y cierre ----------

    def abrir(self, camera_id: str) -> VideoSource:
        """Abre la camara (o devuelve la fuente ya abierta).

        Lanza `CameraNotFoundError` si el id no existe y `CameraDisabledError` si la
        camara esta deshabilitada -- deshabilitada significa que no se conecta, no
        solo que se ve en gris.
        """
        with self._lock:
            camara = self._repository.obtener(camera_id)
            if not camara.habilitada:
                raise CameraDisabledError(
                    f"«{camara.nombre}» está deshabilitada. Habilitala para verla."
                )
            fuente = self._fuentes.get(camera_id)
            if fuente is not None:
                return fuente
            logger.info("Abriendo cámara «%s» (%s)", camara.nombre, camara.url_enmascarada)
            fuente = VideoSource(camara.url_rtsp)
            self._fuentes[camera_id] = fuente
            return fuente

    def abrir_exclusiva(self, camera_id: str, *, preservar: set[str] | None = None) -> VideoSource:
        """Cierra las demas camaras y deja abierta solo esta.

        `preservar`: ids que no se cierran (p. ej. camaras usadas por pollers one-shot).
        """
        preservar = preservar or set()
        with self._lock:
            for otro_id in [i for i in self._fuentes if i != camera_id and i not in preservar]:
                self.cerrar(otro_id)
            return self.abrir(camera_id)

    def cerrar(self, camera_id: str) -> None:
        """Cierra la camara si estaba abierta. No falla si no lo estaba.

        `stop()` puede tardar hasta unos segundos con un stream RTSP colgado (join del
        hilo de captura + set_state(NULL)). Como esto lo llama la GUI al cambiar de
        camara, se hace en un hilo daemon para no congelar la ventana. La fuente ya
        salio del diccionario bajo el lock, asi que no hay carrera con una apertura
        posterior de la misma camara.
        """
        with self._lock:
            fuente = self._fuentes.pop(camera_id, None)
        if fuente is not None:
            logger.info("Cerrando cámara %s", camera_id)
            threading.Thread(
                target=fuente.stop, name=f"cerrar-{camera_id}", daemon=True
            ).start()

    def cerrar_todas(self) -> None:
        """Libera todos los pipelines. Se llama al cerrar la aplicacion.

        Aca si se espera a que terminen: al cerrar el proceso no queremos dejar
        pipelines GStreamer vivos. Se paran en paralelo y se hace un join acotado.
        """
        with self._lock:
            fuentes = list(self._fuentes.values())
            self._fuentes.clear()
        hilos = [
            threading.Thread(target=f.stop, name="cerrar-todas", daemon=True)
            for f in fuentes
        ]
        for hilo in hilos:
            hilo.start()
        for hilo in hilos:
            hilo.join(timeout=6)

    # ---------- consulta ----------

    def activas(self) -> list[str]:
        with self._lock:
            return list(self._fuentes)

    def esta_activa(self, camera_id: str) -> bool:
        with self._lock:
            return camera_id in self._fuentes

    def esta_recibiendo(self, camera_id: str) -> bool:
        """True si la camara esta abierta y su pipeline esta reproduciendo ahora."""
        with self._lock:
            fuente = self._fuentes.get(camera_id)
        return fuente is not None and fuente.is_running()

    def frame_de(self, camera_id: str) -> np.ndarray | None:
        with self._lock:
            fuente = self._fuentes.get(camera_id)
        return fuente.get_latest_frame() if fuente is not None else None

    def esperar_frame(self, camera_id: str, timeout_s: float) -> np.ndarray | None:
        """Espera un frame real de una cámara ya abierta (o la abre)."""
        fuente = self.abrir(camera_id)
        return fuente.esperar_frame(timeout_s)

    def esperar_frame_nuevo(self, camera_id: str, timeout_s: float) -> np.ndarray | None:
        """Espera un frame distinto al actual (ráfaga one-shot)."""
        fuente = self.abrir(camera_id)
        return fuente.esperar_frame_nuevo(timeout_s)

    def esperar_frame_fresco(
        self,
        camera_id: str,
        max_age_s: float,
        timeout_s: float,
        *,
        no_antes_de: float | None = None,
    ) -> tuple[np.ndarray | None, float]:
        """Frame reciente + su edad. Evita analizar el vehículo anterior de la cola."""
        fuente = self.abrir(camera_id)
        return fuente.esperar_frame_fresco(max_age_s, timeout_s, no_antes_de=no_antes_de)

    def camara(self, camera_id: str) -> Camera:
        """Atajo de lectura al repositorio, para no exponerlo entero a la vista."""
        return self._repository.obtener(camera_id)
