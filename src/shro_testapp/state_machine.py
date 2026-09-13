from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

from .models import DetectorState, FallDecision, FallObservation


def _scale(value: float, start: float, full: float) -> float:
    if full <= start:
        return 1.0 if value >= full else 0.0
    return max(0.0, min(1.0, (value - start) / (full - start)))


@dataclass
class LogicConfig:
    candidate_score: float = 0.62
    confirm_seconds: float = 0.75
    recovery_seconds: float = 1.5
    cooldown_seconds: float = 12.0
    torso_angle_start_deg: float = 42.0
    torso_angle_full_deg: float = 78.0
    aspect_ratio_start: float = 0.85
    aspect_ratio_full: float = 1.35
    hip_low_start: float = 0.48
    hip_low_full: float = 0.78
    downward_velocity_start: float = 0.15
    downward_velocity_full: float = 0.85
    minimum_pose_confidence: float = 0.45
    require_dynamic_or_floor_evidence: bool = True

    @classmethod
    def from_dict(cls, values: dict) -> "LogicConfig":
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: values[key] for key in allowed if key in values})


VELOCITY_WINDOW_SECONDS = 1.25
VELOCITY_WINDOW_FRAMES = 45
SCORE_WEIGHTS = {"angle": 0.38, "aspect": 0.25, "low": 0.22, "velocity": 0.15}


class FallStateMachine:
    def __init__(self, config: LogicConfig):
        self.cfg = config

    def _score(self, obs: FallObservation) -> tuple[float, dict[str, float]]:
        angle = _scale(
            obs.torso_angle_deg,
            self.cfg.torso_angle_start_deg,
            self.cfg.torso_angle_full_deg,
        )
        aspect = _scale(
            obs.aspect_ratio,
            self.cfg.aspect_ratio_start,
            self.cfg.aspect_ratio_full,
        )
        low = _scale(obs.hip_y_norm, self.cfg.hip_low_start, self.cfg.hip_low_full)
        velocity = _scale(
            max(0.0, obs.downward_velocity),
            self.cfg.downward_velocity_start,
            self.cfg.downward_velocity_full,
        )
        # Posture is dominant, while movement and floor-level position provide context.
        components = {"angle": angle, "aspect": aspect, "low": low, "velocity": velocity}
        score = (
            SCORE_WEIGHTS["angle"] * angle
            + SCORE_WEIGHTS["aspect"] * aspect
            + SCORE_WEIGHTS["low"] * low
            + SCORE_WEIGHTS["velocity"] * velocity
        )
        return score, components

