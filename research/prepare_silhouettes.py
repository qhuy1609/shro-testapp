from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT / "src"))

from shro_testapp.config import load_config
from shro_testapp.pose import MediaPipePoseEstimator

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def binary_mask(result, shape, threshold):
    """Threshold segmentation without copying any source pixels."""
    if result.segmentation_mask is None:
        return np.zeros(shape, dtype=np.uint8)
    return (result.segmentation_mask >= threshold).astype(np.uint8) * 255


def convert_video(source: Path, destination: Path, estimator, threshold: float) -> None:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        print(f"Skip unreadable file: {source}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination.with_suffix(".mp4")),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
        True,
    )
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = estimator.process(frame)
        mask = binary_mask(result, frame.shape[:2], threshold)
        output = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        writer.write(output)
        del frame
    writer.release()
    cap.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cfg = load_config(ROOT)
    estimator = MediaPipePoseEstimator(cfg["pose"])
    threshold = float(cfg["pose"]["segmentation_threshold"])
    try:
        for source in args.input.rglob("*"):
            if source.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            relative = source.relative_to(args.input)
            destination = args.output / relative
            print(f"Convert {relative}")
            convert_video(source, destination, estimator, threshold)
    finally:
        estimator.close()


if __name__ == "__main__":
    main()
