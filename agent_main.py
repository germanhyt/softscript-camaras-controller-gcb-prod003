"""Punto de entrada headless: pollers + one-shot sin GUI tkinter.

Uso:
  python agent_main.py
  python agent_main.py --log-level DEBUG --detector-variant fp16
  python agent_main.py --log-file logs/agent.log

Requisitos en edge:
  - data/config.json (copiar desde config.example.json)
  - data/cameras.json con cámaras habilitadas y id_sede / id_puerta / tipo_camara
"""

from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.agent.runner import DEFAULT_DETECTOR_VARIANT, DEFAULT_OCR_MODEL, HeadlessAgent
from src.integration.config import ParkingConfigError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Agente ALPR headless (one-shot) — softscript-camaras-controller-gcb-prod003"
    )
    parser.add_argument(
        "--detector-variant",
        choices=("fp16", "fp32", "int8"),
        default=DEFAULT_DETECTOR_VARIANT,
        help="Variante OpenVINO del detector YOLO",
    )
    parser.add_argument(
        "--ocr-model",
        default=DEFAULT_OCR_MODEL,
        help="Nombre del modelo fast-plate-ocr",
    )
    parser.add_argument(
        "--no-keep-cameras-open",
        action="store_true",
        help="Abrir cámara solo al recibir orden (más latencia, menos RTSP idle)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("logs/agent.log"),
        help="Ruta del log rotativo (además de consola)",
    )
    parser.add_argument(
        "--no-log-file",
        action="store_true",
        help="Solo consola (sin archivo)",
    )
    return parser.parse_args(argv)


def setup_logging(*, level: str, log_file: Path | None) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(
        level=args.log_level,
        log_file=None if args.no_log_file else args.log_file,
    )
    logger = logging.getLogger("agent_main")
    try:
        agent = HeadlessAgent(
            detector_variant=args.detector_variant,
            ocr_model=args.ocr_model,
            keep_cameras_open=not args.no_keep_cameras_open,
        )
        agent.run_forever()
    except ParkingConfigError as exc:
        logger.error("Config parking inválida: %s", exc)
        return 2
    except KeyboardInterrupt:
        logger.info("Interrumpido por teclado")
        return 0
    except Exception:
        logger.exception("Agente headless terminó con error")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
