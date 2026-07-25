"""Eventos operativos estructurados (greppables) para canary y diagnóstico.

Formato estable: `event=<nombre> key=value …` en una sola línea.
No incluye tokens ni URLs RTSP con credenciales.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("alpr.events")


def emit(event: str, **fields: Any) -> None:
    """Registra un evento operativo con campos clave=valor."""
    parts = [f"event={event}"]
    for key, value in fields.items():
        if value is None:
            continue
        text = str(value).replace("\n", " ").strip()
        if " " in text or "=" in text:
            text = f'"{text}"'
        parts.append(f"{key}={text}")
    logger.info(" ".join(parts))
