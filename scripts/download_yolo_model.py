from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an optional YOLO model explicitly.")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install requirements-yolo.txt first") from exc

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    source = Path(model.ckpt_path)
    destination = output / source.name
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    print(f"Model ready at {destination}")


if __name__ == "__main__":
    main()
