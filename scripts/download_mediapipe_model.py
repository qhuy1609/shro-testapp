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


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the official MediaPipe Pose Landmarker Lite bundle.")
    parser.add_argument("--output", type=Path, default=Path("models/pose_landmarker_lite.task"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    print(f"Downloading MediaPipe model to {args.output} ...")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Model ready: {args.output} ({args.output.stat().st_size / 1_000_000:.1f} MB)")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
