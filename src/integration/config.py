"""Configuración de integración parking desde `data/config.json`.

Convención del proyecto: la configuración vive en JSON dentro de `data/`
(ignorado por git), no en `.env`. La plantilla versionada es `config.example.json`
en la raíz del repo.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("data/config.json")
EXAMPLE_CONFIG_PATH = Path("config.example.json")


class ParkingConfigError(Exception):
    """Configuración de parking ausente, incompleta o inválida."""


@dataclass(frozen=True, slots=True)
class ParkingConfig:
    """Parámetros de integración con el backend del parking."""

    parking_api_base_url: str
    parking_api_token: str
    parking_api_timeout_seconds: int = 10
    order_polling_enabled: bool = True
    order_poll_interval_seconds: int = 2
    order_event_local_ttl_seconds: int = 120
    continuous_capture_enabled: bool = False
    agente_id: str = "alpr-p3"
    http_max_retries: int = 3
    http_retry_backoff_seconds: float = 0.5
    # Umbral de fast-plate-ocr (char_probs.mean()). 0.0 = no filtrar.
    # Recalibrar en sede; no copiar MIN_OCR_SCORE de PaddleOCR/prod002.
    ocr_min_confidence: float = 0.35
    yolo_conf: float = 0.25
    # One-shot: warmup RTSP + ráfaga corta antes de sin-lectura.
    oneshot_frame_wait_seconds: float = 8.0
    oneshot_attempts: int = 3
    oneshot_attempt_interval_seconds: float = 0.45
    # Edad máxima aceptable del frame: con cola de autos, un frame viejo es el vehículo previo.
    oneshot_max_frame_age_seconds: float = 0.8
    oneshot_save_failures: bool = True

    @property
    def base_url(self) -> str:
        return self.parking_api_base_url.rstrip("/")

    @property
    def auth_header(self) -> str:
        token = self.parking_api_token.strip()
        if token.lower().startswith("bearer "):
            return token
        return f"Bearer {token}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def redacted_dict(self) -> dict[str, Any]:
        """Para logs/diagnóstico: nunca expone el token completo."""
        data = self.to_dict()
        token = data.get("parking_api_token", "")
        if token:
            data["parking_api_token"] = f"{token[:6]}…({len(token)} chars)"
        return data


def _clamp_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(maximum, int(value)))
    except (TypeError, ValueError):
        return default


def _clamp_float(value: Any, *, default: float, minimum: float, maximum: float) -> float:
    try:
        return max(minimum, min(maximum, float(value)))
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "si", "sí", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _env_override(raw: dict[str, Any]) -> dict[str, Any]:
    """Permite override puntual por entorno sin abandonar el JSON como fuente de verdad."""
    mapping = {
        "PARKING_API_BASE_URL": "parking_api_base_url",
        "PARKING_API_TOKEN": "parking_api_token",
        "PARKING_API_TIMEOUT_SECONDS": "parking_api_timeout_seconds",
        "ORDER_POLLING_ENABLED": "order_polling_enabled",
        "ORDER_POLL_INTERVAL_SECONDS": "order_poll_interval_seconds",
        "ORDER_EVENT_LOCAL_TTL_SECONDS": "order_event_local_ttl_seconds",
        "CONTINUOUS_CAPTURE_ENABLED": "continuous_capture_enabled",
        "AGENTE_ID": "agente_id",
    }
    out = dict(raw)
    for env_key, json_key in mapping.items():
        value = os.getenv(env_key)
        if value is not None and value.strip() != "":
            out[json_key] = value.strip()
    return out


def parse_parking_config(raw: dict[str, Any]) -> ParkingConfig:
    """Construye y valida un ParkingConfig desde un dict (JSON o overrides)."""
    data = _env_override(raw)

    base_url = str(data.get("parking_api_base_url") or "").strip().rstrip("/")
    token = str(data.get("parking_api_token") or "").strip()

    if not base_url:
        raise ParkingConfigError(
            "Falta parking_api_base_url en data/config.json "
            "(debe incluir /api/v1, sin barra final)."
        )
    if "/api/v1" not in base_url:
        raise ParkingConfigError(
            f"parking_api_base_url debe incluir /api/v1 (recibido: {base_url!r})."
        )
    if not token or token in {"PEGAR_TOKEN_PASSPORT_AQUI", "CHANGE_ME", "changeme"}:
        raise ParkingConfigError(
            "Falta parking_api_token válido en data/config.json "
            "(token Passport del usuario de servicio)."
        )

    return ParkingConfig(
        parking_api_base_url=base_url,
        parking_api_token=token,
        parking_api_timeout_seconds=_clamp_int(
            data.get("parking_api_timeout_seconds", 10),
            default=10,
            minimum=3,
            maximum=120,
        ),
        order_polling_enabled=_as_bool(data.get("order_polling_enabled"), True),
        order_poll_interval_seconds=_clamp_int(
            data.get("order_poll_interval_seconds", 2),
            default=2,
            minimum=1,
            maximum=60,
        ),
        order_event_local_ttl_seconds=_clamp_int(
            data.get("order_event_local_ttl_seconds", 120),
            default=120,
            minimum=10,
            maximum=600,
        ),
        continuous_capture_enabled=_as_bool(data.get("continuous_capture_enabled"), False),
        agente_id=str(data.get("agente_id") or "alpr-p3").strip() or "alpr-p3",
        http_max_retries=_clamp_int(
            data.get("http_max_retries", 3),
            default=3,
            minimum=0,
            maximum=8,
        ),
        http_retry_backoff_seconds=_clamp_float(
            data.get("http_retry_backoff_seconds", 0.5),
            default=0.5,
            minimum=0.1,
            maximum=10.0,
        ),
        ocr_min_confidence=_clamp_float(
            data.get("ocr_min_confidence", 0.35),
            default=0.35,
            minimum=0.0,
            maximum=1.0,
        ),
        yolo_conf=_clamp_float(
            data.get("yolo_conf", 0.25),
            default=0.25,
            minimum=0.05,
            maximum=0.95,
        ),
        oneshot_frame_wait_seconds=_clamp_float(
            data.get("oneshot_frame_wait_seconds", 8.0),
            default=8.0,
            minimum=1.0,
            maximum=30.0,
        ),
        oneshot_attempts=_clamp_int(
            data.get("oneshot_attempts", 3),
            default=3,
            minimum=1,
            maximum=10,
        ),
        oneshot_attempt_interval_seconds=_clamp_float(
            data.get("oneshot_attempt_interval_seconds", 0.45),
            default=0.45,
            minimum=0.05,
            maximum=3.0,
        ),
        oneshot_max_frame_age_seconds=_clamp_float(
            data.get("oneshot_max_frame_age_seconds", 0.8),
            default=0.8,
            minimum=0.1,
            maximum=5.0,
        ),
        oneshot_save_failures=_as_bool(data.get("oneshot_save_failures"), True),
    )


def load_parking_config(path: Path | str = DEFAULT_CONFIG_PATH) -> ParkingConfig:
    """Lee y valida `data/config.json`. Falla de forma ruidosa si falta o está incompleto."""
    config_path = Path(path)
    if not config_path.exists():
        hint = ""
        if EXAMPLE_CONFIG_PATH.exists():
            hint = f" Copiá {EXAMPLE_CONFIG_PATH} a {config_path} y completá el token."
        raise ParkingConfigError(
            f"No existe {config_path}.{hint}"
        )

    try:
        crudo = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ParkingConfigError(f"No se pudo leer {config_path}: {exc}") from exc

    if not isinstance(crudo, dict):
        raise ParkingConfigError(f"{config_path} debe ser un objeto JSON.")

    config = parse_parking_config(crudo)
    logger.info("Parking config cargada: %s", config.redacted_dict())
    return config


def save_parking_config(config: ParkingConfig, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
    """Persiste la config de forma atómica (tmp + os.replace), mismo patrón que cameras.json."""
    config_path = Path(path)
    contenido = json.dumps(config.to_dict(), indent=2, ensure_ascii=False)
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=config_path.parent,
            delete=False,
            suffix=".tmp",
        ) as tmp:
            tmp.write(contenido)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, config_path)
    except OSError as exc:
        raise ParkingConfigError(f"No se pudo guardar {config_path}: {exc}") from exc
