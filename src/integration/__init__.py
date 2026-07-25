"""Integración HTTP con el backend del parking (contrato ALPR v1).

Este paquete es la frontera hacia Laravel. El resto del agente (visión, GUI)
no debe construir URLs ni headers: pasa por `ParkingClient` y `ParkingConfig`.
"""

from src.integration.config import ParkingConfig, ParkingConfigError, load_parking_config
from src.integration.parking_client import ParkingClient
from src.integration.order_poller import ParkingOrderPoller
from src.integration.pending_event import PendingCaptureEventStore
from src.integration.bridge import ParkingBridge, get_parking_bridge

__all__ = [
    "ParkingConfig",
    "ParkingConfigError",
    "load_parking_config",
    "ParkingClient",
    "ParkingOrderPoller",
    "PendingCaptureEventStore",
    "ParkingBridge",
    "get_parking_bridge",
]
