"""CLI ALPR: detecta placas con YOLO y reconoce el texto con fast-plate-ocr (OpenVINO)."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from src import detector, ocr, utils

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_PATH = Path("output/output.jpg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ALPR PoC: YOLO + fast-plate-ocr (OpenVINO)")
    parser.add_argument("--image", type=Path, default=None, help="Ruta a la imagen de entrada")
    return parser.parse_args()


def print_banner() -> None:
    print("=" * 40)
    print(f"OCR Backend      : OpenVINO")
    print(f"Device           : CPU")
    print(f"Detector         : YOLO")
    print(f"OCR Model        : {ocr.OCR_MODEL_NAME}")
    print("=" * 40)


def print_result(yolo_ms: float, ocr_ms: float, plate: str, confidence: float) -> None:
    total_ms = yolo_ms + ocr_ms
    print("=" * 40)
    print(f"YOLO inference   : {yolo_ms:.1f} ms")
    print(f"OCR inference    : {ocr_ms:.1f} ms")
    print(f"Total            : {total_ms:.1f} ms")
    print()
    print(f"Plate            : {plate}")
    print(f"Confidence       : {confidence:.2f}")
    print("=" * 40)


def main() -> None:
    args = parse_args()

    ocr.verify_openvino_available()
    print_banner()

    image_path = args.image if args.image is not None else utils.get_sample_image()
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")

    yolo_model = detector.load_detector()
    onnx_path, config_path = ocr.ensure_ocr_model()
    recognizer = ocr.load_recognizer(onnx_path, config_path)

    detections, yolo_ms = detector.detect_plates(yolo_model, image_bgr)

    if not detections:
        print("No se detecto ninguna placa en la imagen.")
        return

    plate_results: list[utils.PlateResult] = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        crop = image_bgr[y1:y2, x1:x2]
        plate_text, confidence, ocr_ms = ocr.run_ocr(recognizer, crop)
        print_result(yolo_ms, ocr_ms, plate_text, confidence)
        plate_results.append(
            {"bbox": detection["bbox"], "plate": plate_text, "confidence": confidence}
        )

    annotated = utils.draw_annotations(image_bgr, plate_results)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_PATH), annotated)
    print(f"\nImagen anotada guardada en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
