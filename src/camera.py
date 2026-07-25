"""Modelo de dominio de una camara IP y sus errores.

Sin dependencias de GStreamer, tkinter ni del archivo JSON: esto es solo el dato
y sus reglas. `Camera` es inmutable a proposito -- una instancia puede viajar al
hilo de validacion (ver `camera_probe`) sin que el hilo de la GUI la mute debajo.

prod003 es one-shot sobre frame completo: no hay ROI ni gate de polígono.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

TIPOS_CAMARA_VALIDOS = frozenset({"entrada", "salida"})


class CameraError(Exception):
    """Error base del modulo de camaras."""


class CameraNotFoundError(CameraError):
    """No existe ninguna camara con ese id."""


class DuplicateCameraError(CameraError):
    """Ya hay una camara registrada con esa URL RTSP."""


class CameraDisabledError(CameraError):
    """La camara existe pero esta deshabilitada."""


def _ahora_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validar_url_rtsp(url: str) -> str:
    """Valida el FORMATO de una URL RTSP y la devuelve normalizada (sin espacios).

    Solo comprueba la sintaxis; que la camara responda lo decide `camera_probe`.
    Lanza `ValueError` con un mensaje listo para mostrarle al usuario.
    """
    limpia = url.strip()
    if not limpia:
        raise ValueError("Escribí la URL RTSP de la cámara.")
    partes = urlparse(limpia)
    if partes.scheme != "rtsp":
        raise ValueError("La URL tiene que empezar con rtsp:// (por ejemplo rtsp://192.168.1.64:554/stream).")
    if not partes.hostname:
        raise ValueError("Falta la dirección IP o el nombre del equipo después de rtsp://.")
    return limpia


def enmascarar_url(url: str) -> str:
    """Devuelve la URL sin la contraseña y con la ruta acortada, para mostrarla en pantalla.

    rtsp://admin:secreta@192.168.1.64:554/Streaming/Channels/101
        -> rtsp://admin:•••@192.168.1.64:554/…/101
    """
    partes = urlparse(url)
    if not partes.hostname:
        return url

    autoridad = partes.hostname
    if partes.port:
        autoridad = f"{autoridad}:{partes.port}"
    if partes.username:
        credencial = partes.username if partes.password is None else f"{partes.username}:•••"
        autoridad = f"{credencial}@{autoridad}"

    ruta = partes.path or ""
    segmentos = [s for s in ruta.split("/") if s]
    if len(segmentos) > 1:
        ruta = f"/…/{segmentos[-1]}"
    elif segmentos:
        ruta = f"/{segmentos[0]}"

    return f"rtsp://{autoridad}{ruta}"


def _normalizar_tipo_camara(tipo: str | None) -> str:
    valor = (tipo or "entrada").strip().lower()
    if valor not in TIPOS_CAMARA_VALIDOS:
        raise ValueError("tipo_camara debe ser 'entrada' o 'salida'.")
    return valor


@dataclass(frozen=True, slots=True)
class Camera:
    """Una camara IP registrada. Los nombres de campo son los del archivo JSON."""

    id: str
    nombre: str
    ubicacion: str
    url_rtsp: str
    fecha_creacion: str
    fecha_modificacion: str
    habilitada: bool = True
    # Campos de integración con el parking (contrato ALPR v1).
    # Defaults seguros: una cámara vieja sin estos campos sigue cargando.
    id_sede: int = 1
    id_puerta: int = 1
    tipo_camara: str = "entrada"
    codigo_lugar: str = ""

    @classmethod
    def nueva(
        cls,
        nombre: str,
        ubicacion: str,
        url_rtsp: str,
        *,
        habilitada: bool = True,
        id_sede: int = 1,
        id_puerta: int = 1,
        tipo_camara: str = "entrada",
        codigo_lugar: str = "",
    ) -> Camera:
        """Crea una camara con id y fechas generados. Valida nombre y URL."""
        nombre_limpio = nombre.strip()
        if not nombre_limpio:
            raise ValueError("Poné un nombre para identificar la cámara.")
        ahora = _ahora_iso()
        return cls(
            id=str(uuid.uuid4()),
            nombre=nombre_limpio,
            ubicacion=ubicacion.strip(),
            url_rtsp=validar_url_rtsp(url_rtsp),
            fecha_creacion=ahora,
            fecha_modificacion=ahora,
            habilitada=habilitada,
            id_sede=int(id_sede),
            id_puerta=int(id_puerta),
            tipo_camara=_normalizar_tipo_camara(tipo_camara),
            codigo_lugar=str(codigo_lugar or "").strip(),
        )

    def con_cambios(self, **campos: Any) -> Camera:
        """Copia con los campos indicados y `fecha_modificacion` al dia.

        No permite tocar `id` ni `fecha_creacion`: son la identidad del registro.
        """
        for prohibido in ("id", "fecha_creacion"):
            if prohibido in campos:
                raise ValueError(f"No se puede modificar '{prohibido}' de una cámara existente.")
        if "nombre" in campos:
            campos["nombre"] = campos["nombre"].strip()
            if not campos["nombre"]:
                raise ValueError("Poné un nombre para identificar la cámara.")
        if "ubicacion" in campos:
            campos["ubicacion"] = campos["ubicacion"].strip()
        if "url_rtsp" in campos:
            campos["url_rtsp"] = validar_url_rtsp(campos["url_rtsp"])
        if "tipo_camara" in campos:
            campos["tipo_camara"] = _normalizar_tipo_camara(campos["tipo_camara"])
        if "id_sede" in campos:
            campos["id_sede"] = int(campos["id_sede"])
        if "id_puerta" in campos:
            campos["id_puerta"] = int(campos["id_puerta"])
        if "codigo_lugar" in campos:
            campos["codigo_lugar"] = str(campos["codigo_lugar"] or "").strip()
        # Ignorar 'roi' si llega de JSON legacy o callers antiguos: prod003 no usa ROI.
        campos.pop("roi", None)
        return replace(self, fecha_modificacion=_ahora_iso(), **campos)

    @property
    def url_enmascarada(self) -> str:
        return enmascarar_url(self.url_rtsp)

    @property
    def poller_key(self) -> str:
        """Clave compartida por cámaras de la misma sede/puerta/tipo."""
        return f"{self.id_sede}:{self.id_puerta}:{self.tipo_camara}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "nombre": self.nombre,
            "ubicacion": self.ubicacion,
            "url_rtsp": self.url_rtsp,
            "fecha_creacion": self.fecha_creacion,
            "fecha_modificacion": self.fecha_modificacion,
            "habilitada": self.habilitada,
            "id_sede": self.id_sede,
            "id_puerta": self.id_puerta,
            "tipo_camara": self.tipo_camara,
            "codigo_lugar": self.codigo_lugar,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Camera:
        """Reconstruye desde el JSON. Ignora claves extra (p.ej. roi legacy)."""
        try:
            return cls(
                id=str(data["id"]),
                nombre=str(data["nombre"]),
                ubicacion=str(data.get("ubicacion", "")),
                url_rtsp=str(data["url_rtsp"]),
                fecha_creacion=str(data["fecha_creacion"]),
                fecha_modificacion=str(data["fecha_modificacion"]),
                habilitada=bool(data.get("habilitada", True)),
                id_sede=int(data.get("id_sede", 1)),
                id_puerta=int(data.get("id_puerta", 1)),
                tipo_camara=_normalizar_tipo_camara(str(data.get("tipo_camara", "entrada"))),
                codigo_lugar=str(data.get("codigo_lugar", "") or "").strip(),
            )
        except KeyError as exc:
            raise ValueError(f"Falta el campo {exc} en el registro de cámara.") from exc
