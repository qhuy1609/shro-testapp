from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shro_testapp.config import load_config
from shro_testapp.pipeline import FallDetectionPipeline


def percentile(values, q):
    return float(np.percentile(np.asarray(values), q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--seconds", type=float, default=60.0)
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {source}")
    pipeline = FallDetectionPipeline(load_config(ROOT))
    latencies = []
    started = time.perf_counter()
    try:
        while time.perf_counter() - started < args.seconds:
            ok, frame = cap.read()
            if not ok:
                break
            wall = time.perf_counter()
            pipeline.process(frame)
            latencies.append((time.perf_counter() - wall) * 1000.0)
            del frame
    finally:
        cap.release()
        pipeline.close()
    if not latencies:
        raise SystemExit("No frames processed")
    print(f"Frames: {len(latencies)}")
    print(f"Median: {statistics.median(latencies):.1f} ms")
    print(f"p95: {percentile(latencies, 95):.1f} ms")
    print(f"p99: {percentile(latencies, 99):.1f} ms")
    print(f"Max: {max(latencies):.1f} ms")


if __name__ == "__main__":
    main()
