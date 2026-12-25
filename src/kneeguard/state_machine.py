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
    """Temporal fall classifier with duplicate-alert suppression."""

    def __init__(self, config: LogicConfig):
        self.cfg = config
        self.state = DetectorState.SAFE
        self.candidate_since: Optional[float] = None
        self.safe_since: Optional[float] = None
        self.last_confirmed_at: float = -1e12
        self.recent_velocity: Deque[tuple[float, float]] = deque(maxlen=VELOCITY_WINDOW_FRAMES)

    def reset(self) -> None:
        self.state = DetectorState.SAFE
        self.candidate_since = None
        self.safe_since = None
        self.recent_velocity.clear()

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

    def update(self, obs: FallObservation) -> FallDecision:
        now = obs.timestamp
        while self.recent_velocity and now - self.recent_velocity[0][0] > VELOCITY_WINDOW_SECONDS:
            self.recent_velocity.popleft()
        self.recent_velocity.append((now, max(0.0, obs.downward_velocity)))

        if not obs.pose_found or obs.confidence < self.cfg.minimum_pose_confidence:
            if self.state == DetectorState.SAFE:
                return FallDecision(DetectorState.NO_POSE, 0.0, reason="Pose unavailable")
            # Do not instantly cancel an active candidate because brief occlusion is common.
            return FallDecision(self.state, 0.0, reason="Pose temporarily unavailable")

        score, components = self._score(obs)
        max_recent_velocity = max((v for _, v in self.recent_velocity), default=0.0)
        dynamic_evidence = max_recent_velocity >= self.cfg.downward_velocity_start
        floor_evidence = (
            obs.hip_y_norm >= self.cfg.hip_low_start
            and obs.torso_angle_deg >= self.cfg.torso_angle_start_deg
        )
        evidence_ok = (
            not self.cfg.require_dynamic_or_floor_evidence
            or dynamic_evidence
            or floor_evidence
        )
        candidate = score >= self.cfg.candidate_score and evidence_ok
        confirmed_now = False
        reason = "Normal posture"

        if self.state in {DetectorState.SAFE, DetectorState.NO_POSE}:
            if candidate:
                self.state = DetectorState.FALLING
                self.candidate_since = now
                self.safe_since = None
                reason = "Possible fall; confirming across frames"
            else:
                self.state = DetectorState.SAFE

        elif self.state == DetectorState.FALLING:
            if candidate:
                elapsed = now - (self.candidate_since if self.candidate_since is not None else now)
                reason = f"Possible fall held for {elapsed:.2f}s"
                outside_cooldown = now - self.last_confirmed_at >= self.cfg.cooldown_seconds
                if elapsed >= self.cfg.confirm_seconds and outside_cooldown:
                    self.state = DetectorState.CONFIRMED
                    self.last_confirmed_at = now
                    confirmed_now = True
                    reason = "Fall confirmed by posture, context, and persistence"
            else:
                self.state = DetectorState.SAFE
                self.candidate_since = None
                reason = "Transient posture rejected"

        elif self.state == DetectorState.CONFIRMED:
            if candidate:
                self.safe_since = None
                reason = "Confirmed fall remains active"
            else:
                if self.safe_since is None:
                    self.safe_since = now
                self.state = DetectorState.RECOVERY
                reason = "Recovery posture observed"

        elif self.state == DetectorState.RECOVERY:
            if candidate:
                self.state = DetectorState.CONFIRMED
                self.safe_since = None
                reason = "Fall posture returned"
            else:
                elapsed = now - (self.safe_since if self.safe_since is not None else now)
                reason = f"Recovery held for {elapsed:.2f}s"
                if elapsed >= self.cfg.recovery_seconds:
                    self.state = DetectorState.SAFE
                    self.candidate_since = None
                    self.safe_since = None
                    reason = "Recovered to safe state"

        return FallDecision(
            state=self.state,
            score=score,
            confirmed_now=confirmed_now,
            reason=reason,
            components=components,
        )
