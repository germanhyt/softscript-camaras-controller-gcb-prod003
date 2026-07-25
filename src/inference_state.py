"""Señal de proceso: hay una inferencia pesada corriendo.

YOLO+OCR sobre 1080p satura los núcleos y deja sin CPU al hilo de captura y al
preview de Tk. Las vistas consultan esto para bajar su ritmo mientras dura.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

_lock = threading.Lock()
_activas = 0


@contextmanager
def inferencia_activa():
    global _activas
    with _lock:
        _activas += 1
    try:
        yield
    finally:
        with _lock:
            _activas -= 1


def hay_inferencia() -> bool:
    with _lock:
        return _activas > 0
