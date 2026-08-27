from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .models import Box, Landmark

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24


def midpoint(a: Landmark, b: Landmark) -> Landmark:
    return Landmark(
        x=(a.x + b.x) / 2.0,
        y=(a.y + b.y) / 2.0,
        z=(a.z + b.z) / 2.0,
        visibility=min(a.visibility, b.visibility),
    )


def torso_angle_from_vertical_deg(shoulder: Landmark, hip: Landmark) -> float:
    """Return torso tilt relative to image vertical: 0° upright, 90° horizontal."""
    dx = shoulder.x - hip.x
    dy = shoulder.y - hip.y
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return 0.0
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def central_landmarks(landmarks: Dict[int, Landmark]) -> Optional[Tuple[Landmark, Landmark]]:
    required = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
    if not all(index in landmarks for index in required):
        return None
    shoulder = midpoint(landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER])
    hip = midpoint(landmarks[LEFT_HIP], landmarks[RIGHT_HIP])
    return shoulder, hip


def bbox_from_mask(mask: np.ndarray, threshold: float = 0.5) -> Optional[Box]:
    if mask is None or mask.size == 0:
        return None
    ys, xs = np.where(mask >= threshold)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def bbox_from_landmarks(
    landmarks: Dict[int, Landmark], width: int, height: int, min_visibility: float = 0.3
) -> Optional[Box]:
    points = [
        (lm.x * width, lm.y * height)
        for lm in landmarks.values()
        if lm.visibility >= min_visibility and 0 <= lm.x <= 1 and 0 <= lm.y <= 1
    ]
    if not points:
        return None
    xs, ys = zip(*points)
    return (
        max(0, int(min(xs))),
        max(0, int(min(ys))),
        min(width, int(max(xs)) + 1),
        min(height, int(max(ys)) + 1),
    )


def aspect_ratio(box: Optional[Box]) -> float:
    if box is None:
        return 0.0
    x1, y1, x2, y2 = box
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    return width / height


def mean_visibility(landmarks: Iterable[Landmark]) -> float:
    values = [max(0.0, min(1.0, lm.visibility)) for lm in landmarks]
    return float(np.mean(values)) if values else 0.0
