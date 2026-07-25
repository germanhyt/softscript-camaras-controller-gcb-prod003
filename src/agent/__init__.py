"""Paquete del agente headless (sin GUI)."""

__all__ = ["HeadlessAgent"]


def __getattr__(name: str):
    if name == "HeadlessAgent":
        from src.agent.runner import HeadlessAgent

        return HeadlessAgent
    raise AttributeError(name)
