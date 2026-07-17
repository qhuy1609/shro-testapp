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


def aspect_ratio(box: Optional[Box]) -> float:
    if box is None:
        return 0.0
    x1, y1, x2, y2 = box
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    return width / height

