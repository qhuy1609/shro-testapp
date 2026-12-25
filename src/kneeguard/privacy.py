from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from .models import Box, DetectorState, FallDecision, Landmark

POSE_CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32),
)

STATE_TEXT = {
    DetectorState.SAFE: "SAFE",
    DetectorState.FALLING: "CHECKING POSSIBLE FALL",
    DetectorState.CONFIRMED: "FALL DETECTED",
    DetectorState.RECOVERY: "RECOVERY CHECK",
    DetectorState.NO_POSE: "NO PERSON / POSE",
}

STATE_COLORS = {
    DetectorState.SAFE: (70, 210, 120),
    DetectorState.FALLING: (0, 180, 255),
    DetectorState.CONFIRMED: (40, 40, 235),
    DetectorState.RECOVERY: (220, 190, 60),
    DetectorState.NO_POSE: (150, 150, 150),
}


def render_privacy_frame(
    shape: tuple[int, int, int],
    mask: Optional[np.ndarray],
    landmarks: Dict[int, Landmark],
    box: Optional[Box],
    decision: FallDecision,
    metrics: dict,
    segmentation_threshold: float,
    show_landmarks: bool = True,
    show_metrics: bool = True,
) -> np.ndarray:
    height, width = shape[:2]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    if mask is not None:
        binary = (mask >= segmentation_threshold).astype(np.uint8) * 255
        kernel = np.ones((5, 5), dtype=np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        canvas[binary > 0] = (225, 225, 225)

    color = STATE_COLORS[decision.state]
    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    if show_landmarks:
        points = {}
        for index, lm in landmarks.items():
            if lm.visibility < 0.35:
                continue
            px = int(np.clip(lm.x, 0.0, 1.0) * (width - 1))
            py = int(np.clip(lm.y, 0.0, 1.0) * (height - 1))
            points[index] = (px, py)
        for a, b in POSE_CONNECTIONS:
            if a in points and b in points:
                cv2.line(canvas, points[a], points[b], (50, 190, 255), 2, cv2.LINE_AA)
        for point in points.values():
            cv2.circle(canvas, point, 3, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (width, 58), (15, 15, 15), -1)
    cv2.putText(
        canvas,
        STATE_TEXT[decision.state],
        (16, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        color,
        2,
        cv2.LINE_AA,
    )

    if show_metrics:
        line = (
            f"score {decision.score:.2f} | angle {metrics.get('angle', 0):.1f} deg | "
            f"ratio {metrics.get('ratio', 0):.2f} | latency {metrics.get('latency_ms', 0):.0f} ms"
        )
        cv2.rectangle(canvas, (0, height - 34), (width, height), (15, 15, 15), -1)
        cv2.putText(
            canvas,
            line,
            (12, height - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )

    return canvas
