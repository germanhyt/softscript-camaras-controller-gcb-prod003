"""Persistencia de camaras en `data/cameras.json`.

Este modulo es el UNICO que abre ese archivo. El resto del sistema (manager, GUI)
pide camaras aca y nunca toca el JSON, para que cambiar el almacenamiento (SQLite,
un servicio remoto) no obligue a tocar nada mas.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path

from src.camera import (
    Camera,
    CameraError,
    CameraNotFoundError,
    DuplicateCameraError,
)

logger = logging.getLogger(__name__)

DEFAULT_STORE_PATH = Path("data/cameras.json")


class CameraRepositoryError(CameraError):
    """El archivo de camaras no se pudo leer o escribir."""


class CameraRepository:
    """Almacen de camaras respaldado por un archivo JSON.

    Uso:
        repo = CameraRepository()
        repo.agregar(Camera.nueva("Entrada A", "Garita", "rtsp://..."))
        for camara in repo.listar(): ...

    Carga el archivo la primera vez que se lo consulta y mantiene las camaras en
    memoria; cada escritura vuelca el archivo completo de forma atomica. Con 12-20
    camaras el archivo pesa unos pocos KB, asi que reescribirlo entero es mas simple
    y mas seguro que un formato incremental.

    Todos los metodos publicos toman un `RLock`: el manager y el hilo de validacion
    pueden consultar el repositorio mientras la GUI lo modifica.
    """

    def __init__(self, path: Path | str = DEFAULT_STORE_PATH) -> None:
        self._path = Path(path)
        self._lock = threading.RLock()
        self._camaras: dict[str, Camera] | None = None  # None = todavia no se cargo

    @property
    def path(self) -> Path:
        return self._path

    # ---------- lectura ----------

    def listar(self) -> list[Camera]:
        """Todas las camaras registradas, ordenadas por nombre."""
        with self._lock:
            return sorted(self._cargadas().values(), key=lambda c: c.nombre.lower())

    def obtener(self, camera_id: str) -> Camera:
        with self._lock:
            camara = self._cargadas().get(camera_id)
            if camara is None:
                raise CameraNotFoundError(f"No existe ninguna cámara con id {camera_id!r}.")
            return camara

    def existe(self, camera_id: str) -> bool:
        with self._lock:
            return camera_id in self._cargadas()

    def buscar_por_url(self, url_rtsp: str) -> Camera | None:
        with self._lock:
            for camara in self._cargadas().values():
                if camara.url_rtsp == url_rtsp:
                    return camara
        return None

    # ---------- escritura ----------

    def agregar(self, camara: Camera) -> Camera:
        """Registra una camara nueva. Rechaza URLs ya registradas."""
        with self._lock:
            camaras = self._cargadas()
            if camara.id in camaras:
                raise DuplicateCameraError(f"Ya existe una cámara con id {camara.id!r}.")
            existente = self.buscar_por_url(camara.url_rtsp)
            if existente is not None:
                raise DuplicateCameraError(
                    f"Esa URL ya está registrada como «{existente.nombre}»."
                )
            camaras[camara.id] = camara
            self._guardar(camaras)
            return camara

    def actualizar(self, camara: Camera) -> Camera:
        """Reemplaza una camara existente (identificada por su id)."""
        with self._lock:
            camaras = self._cargadas()
            if camara.id not in camaras:
                raise CameraNotFoundError(f"No existe ninguna cámara con id {camara.id!r}.")
            colision = self.buscar_por_url(camara.url_rtsp)
            if colision is not None and colision.id != camara.id:
                raise DuplicateCameraError(
                    f"Esa URL ya está registrada como «{colision.nombre}»."
                )
            camaras[camara.id] = camara
            self._guardar(camaras)
            return camara

    def eliminar(self, camera_id: str) -> None:
        with self._lock:
            camaras = self._cargadas()
            if camera_id not in camaras:
                raise CameraNotFoundError(f"No existe ninguna cámara con id {camera_id!r}.")
            del camaras[camera_id]
            self._guardar(camaras)

    def establecer_habilitada(self, camera_id: str, habilitada: bool) -> Camera:
        with self._lock:
            camara = self.obtener(camera_id).con_cambios(habilitada=habilitada)
            return self.actualizar(camara)

    def recargar(self) -> None:
        """Descarta la copia en memoria; la proxima consulta relee el archivo."""
        with self._lock:
            self._camaras = None

    # ---------- acceso al archivo ----------

    def _cargadas(self) -> dict[str, Camera]:
        if self._camaras is None:
            self._camaras = self._leer()
        return self._camaras

    def _leer(self) -> dict[str, Camera]:
        if not self._path.exists():
            return {}
        try:
            crudo = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CameraRepositoryError(
                f"No se pudo leer {self._path}: {exc}. "
                "Corregí el archivo o movelo para empezar con una lista vacía."
            ) from exc

        registros = crudo.get("camaras") if isinstance(crudo, dict) else crudo
        if not isinstance(registros, list):
            raise CameraRepositoryError(
                f"{self._path} no tiene el formato esperado (una lista de cámaras)."
            )

        camaras: dict[str, Camera] = {}
        for registro in registros:
            try:
                camara = Camera.from_dict(registro)
            except (ValueError, TypeError, AttributeError) as exc:
                # Un registro roto no debe tirar abajo el resto del archivo: se avisa
                # y se sigue, porque perder 19 camaras por una mal escrita es peor.
                logger.error("Registro de cámara inválido en %s: %s", self._path, exc)
                continue
            camaras[camara.id] = camara
        return camaras

    def _guardar(self, camaras: dict[str, Camera]) -> None:
        """Vuelca el archivo completo de forma atomica (tmp + os.replace).

        Escribir en el sitio dejaria el JSON truncado si el proceso muere a mitad;
        `os.replace` sobre el mismo sistema de archivos es atomico, asi que el archivo
        siempre queda entero (version vieja o version nueva, nunca a medias).
        """
        contenido = json.dumps(
            {"camaras": [c.to_dict() for c in camaras.values()]},
            indent=2,
            ensure_ascii=False,
        )
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self._path.parent, delete=False, suffix=".tmp"
            ) as tmp:
                tmp.write(contenido)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp_path = Path(tmp.name)
            os.replace(tmp_path, self._path)
        except OSError as exc:
            raise CameraRepositoryError(f"No se pudo guardar {self._path}: {exc}") from exc


if __name__ == "__main__":
    # Autocomprobacion: alta -> lectura -> edicion -> duplicado -> baja -> relectura.
    import tempfile as _tempfile

    logging.basicConfig(level=logging.INFO)

    with _tempfile.TemporaryDirectory() as tmpdir:
        store = Path(tmpdir) / "data" / "cameras.json"
        repo = CameraRepository(store)
        assert repo.listar() == [], "un repositorio nuevo arranca vacío"

        entrada = repo.agregar(
            Camera.nueva("Entrada A", "Garita norte", "rtsp://admin:clave@192.168.1.64:554/Streaming/Channels/101")
        )
        porton = repo.agregar(Camera.nueva("Portón sur", "Estacionamiento", "rtsp://192.168.1.65:554/stream"))
        assert store.exists(), "la primera alta crea data/cameras.json"
        assert [c.nombre for c in repo.listar()] == ["Entrada A", "Portón sur"], "ordenadas por nombre"

        assert repo.obtener(entrada.id).ubicacion == "Garita norte"
        assert repo.buscar_por_url(porton.url_rtsp).id == porton.id
        assert repo.existe(entrada.id) and not repo.existe("inexistente")

        editada = repo.actualizar(entrada.con_cambios(nombre="Entrada principal"))
        assert editada.nombre == "Entrada principal"
        assert editada.fecha_creacion == entrada.fecha_creacion, "la fecha de creación no cambia"

        deshabilitada = repo.establecer_habilitada(porton.id, False)
        assert deshabilitada.habilitada is False

        try:
            repo.agregar(Camera.nueva("Clon", "", entrada.url_rtsp))
        except DuplicateCameraError:
            pass
        else:
            raise AssertionError("una URL repetida debe rechazarse")

        try:
            repo.obtener("no-existe")
        except CameraNotFoundError:
            pass
        else:
            raise AssertionError("obtener un id inexistente debe fallar")

        # Un repositorio nuevo sobre el mismo archivo ve exactamente lo mismo.
        releido = CameraRepository(store)
        assert len(releido.listar()) == 2
        assert releido.obtener(entrada.id).nombre == "Entrada principal"
        assert releido.obtener(porton.id).habilitada is False

        repo.eliminar(porton.id)
        assert len(CameraRepository(store).listar()) == 1, "la baja se persiste"

        # Formato invalido -> error explicito, no arranque silencioso en vacio.
        store.write_text("{no es json", encoding="utf-8")
        try:
            CameraRepository(store).listar()
        except CameraRepositoryError:
            pass
        else:
            raise AssertionError("un JSON corrupto debe reportarse")

    print("camera_repository: OK")
