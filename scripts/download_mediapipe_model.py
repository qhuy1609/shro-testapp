from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


SEGMENTER_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/1/selfie_segmenter.tflite"
)
SEGMENTER_SHA256 = "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b"


def download(url: str, output: Path, expected: str | None = None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    print(f"Downloading MediaPipe model to {output} ...")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise ValueError("Unexpected segmentation model checksum.")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Model ready: {output} ({output.stat().st_size / 1_000_000:.1f} MB)")
    print(f"SHA-256: {digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the official MediaPipe pose and human segmentation models.")
    parser.add_argument("--output", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--segmenter-only", action="store_true", help="Add segmentation to an existing installation.")
    args = parser.parse_args()
    if not args.segmenter_only:
        download(MODEL_URL, args.output)
    download(SEGMENTER_URL, args.output.with_name("selfie_segmenter.tflite"), SEGMENTER_SHA256)


if __name__ == "__main__":
    main()
