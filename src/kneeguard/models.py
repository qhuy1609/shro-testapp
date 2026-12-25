from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np


class DetectorState(str, Enum):
    SAFE = "safe"
    FALLING = "falling"
    CONFIRMED = "fall_confirmed"
    RECOVERY = "recovery"
    NO_POSE = "no_pose"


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


@dataclass
class FallObservation:
    timestamp: float
    pose_found: bool
    confidence: float = 0.0
    torso_angle_deg: float = 0.0
    aspect_ratio: float = 0.0
    hip_y_norm: float = 0.0
    downward_velocity: float = 0.0


@dataclass
class FallDecision:
    state: DetectorState
    score: float
    confirmed_now: bool = False
    reason: str = ""
    components: Dict[str, float] = field(default_factory=dict)


@dataclass
class ProcessedFrame:
    image: np.ndarray
    decision: FallDecision
    observation: FallObservation
    inference_ms: float
    event_payload: Optional[dict] = None
    has_center: bool = False
    has_velocity: bool = False
    has_box: bool = False


Box = Tuple[int, int, int, int]
