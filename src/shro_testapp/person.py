from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from .models import Box

logger = logging.getLogger(__name__)


class OptionalYoloPersonDetector:
    """Optional YOLO ROI detector. It never auto-downloads a model."""

    def __init__(self, config: dict):
        self.enabled = bool(config.get("use_yolo", False))
        self.confidence = float(config.get("confidence", 0.35))
        self.padding = float(config.get("padding_fraction", 0.08))
        self.model = None
        self.last_box: Optional[Box] = None

        if not self.enabled:
            return

        path = Path(str(config.get("model_path", "")))
        if not path.exists():
            logger.warning("YOLO model not found at %s; continuing without YOLO", path)
            self.enabled = False
            return

        try:
            from ultralytics import YOLO
        except ImportError:
            logger.warning("Ultralytics is not installed; continuing without YOLO")
            self.enabled = False
            return

        self.model = YOLO(str(path))

    def detect(self, frame: np.ndarray) -> Optional[Box]:
        if not self.enabled or self.model is None:
            return None

        height, width = frame.shape[:2]
        results = self.model.predict(
            frame,
            classes=[0],
            conf=self.confidence,
            verbose=False,
            device="cpu",
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return self.last_box

        candidates = boxes.xyxy.cpu().numpy()
        x1, y1, x2, y2 = max(
            candidates,
            key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]),
        )
        pad_x = int((x2 - x1) * self.padding)
        pad_y = int((y2 - y1) * self.padding)
        box = (
            max(0, int(x1) - pad_x),
            max(0, int(y1) - pad_y),
            min(width, int(x2) + pad_x),
            min(height, int(y2) + pad_y),
        )
        self.last_box = box
        return box
