from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass
class PoseResult:
    landmarks: Dict[int, Landmark] = field(default_factory=dict)
    segmentation_mask: Optional[np.ndarray] = None
    confidence: float = 0.0

    @property
    def found(self) -> bool:
        return bool(self.landmarks)



Box = Tuple[int, int, int, int]
