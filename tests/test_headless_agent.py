"""Tests del agente headless (sin modelos ni GStreamer reales)."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from src.agent.runner import HeadlessAgent
from src.integration.config import ParkingConfigError


def _stub_gi() -> None:
    """Permite importar video_source/camera_manager en máquinas sin PyGObject."""
    if "gi" in sys.modules and hasattr(sys.modules["gi"], "require_version"):
        return
    gi = types.ModuleType("gi")
    gi.require_version = lambda *_a, **_k: None  # type: ignore[attr-defined]
    repo = types.ModuleType("gi.repository")
    for name in ("Gst", "GstApp", "GstVideo"):
        setattr(repo, name, MagicMock())
    gi.repository = repo  # type: ignore[attr-defined]
    sys.modules["gi"] = gi
    sys.modules["gi.repository"] = repo
    sys.modules["gi.repository.Gst"] = getattr(repo, "Gst")
    sys.modules["gi.repository.GstApp"] = getattr(repo, "GstApp")
    sys.modules["gi.repository.GstVideo"] = getattr(repo, "GstVideo")


def test_headless_requires_enabled_bridge():
    bridge = MagicMock()
    bridge.enabled = False
    bridge.disabled_reason = "falta data/config.json"

    agent = HeadlessAgent(
        bridge=bridge,
        repository=MagicMock(),
        camera_manager=MagicMock(),
        load_models=False,
        keep_cameras_open=False,
    )
    with pytest.raises(ParkingConfigError, match="falta data/config"):
        agent.start()


def test_headless_start_wires_supervisor_and_shutdown():
    _stub_gi()

    bridge = MagicMock()
    bridge.enabled = True
    bridge._client = MagicMock()
    bridge._client.config.agente_id = "alpr-test"
    bridge._client.config.yolo_conf = 0.25
    bridge._client.config.ocr_min_confidence = 0.35

    repo = MagicMock()
    repo.listar.return_value = []
    cam_mgr = MagicMock()

    fake_supervisor = MagicMock()
    fake_supervisor.start_background.return_value = True
    fake_oneshot = MagicMock()

    with patch("src.agent.runner.OrderPollerSupervisor", return_value=fake_supervisor):
        with patch(
            "src.oneshot_order_handler.OneShotOrderHandler",
            return_value=fake_oneshot,
        ) as osh_cls:
            agent = HeadlessAgent(
                bridge=bridge,
                repository=repo,
                camera_manager=cam_mgr,
                load_models=False,
                keep_cameras_open=False,
            )
            agent.start()
            osh_cls.assert_called_once()
            fake_supervisor.start_background.assert_called_once()
            agent.shutdown()
            fake_supervisor.stop.assert_called_once()
            cam_mgr.cerrar_todas.assert_called_once()
            bridge.shutdown.assert_called_once()


def test_agent_main_parse_args():
    from agent_main import parse_args

    args = parse_args(["--log-level", "DEBUG", "--no-log-file", "--detector-variant", "int8"])
    assert args.log_level == "DEBUG"
    assert args.no_log_file is True
    assert args.detector_variant == "int8"
