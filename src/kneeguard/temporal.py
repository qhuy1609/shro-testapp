"""Causal research rules. Keep pose-v2 aligned with static/temporal.mjs."""

import math
from collections import deque
from statistics import median

import cv2
import numpy as np

from .models import PoseResult

DEFAULTS = {
    "visibility": 0.55, "min_height": 0.08, "mask_min": 0.01, "mask_max": 0.90,
    "anisotropy": 0.18, "smoothing": 0.10, "gap": 0.30, "reference": 2.0,
    "arm": 0.50, "upright_angle": 30.0, "upright_ratio": 0.75,
    "angle": [40.0, 75.0], "aspect": [0.75, 1.35], "loss": [0.20, 0.55],
    "drop": [0.10, 0.35], "weights": [0.35, 0.20, 0.20, 0.25],
    "gate": 0.60, "fast_drop": 0.20, "speed": 0.60, "fast_window": 1.25,
    "slow_drop": 0.30, "slow_window": 4.0, "fast_hold": 0.75,
    "slow_hold": 1.50, "recover": 1.50, "cooldown": 12.0,
    "shape_change": 0.10, "head_weight": 0.25,
}


def pose_features(pose: PoseResult, width: int, height: int, cfg: dict) -> dict:
    visible = {i: p for i, p in pose.landmarks.items()
               if 0 <= p.x <= 1 and 0 <= p.y <= 1 and cfg["visibility"] <= p.visibility <= 1}
    core = (11, 12, 23, 24)
    confidence = min((pose.landmarks[i].visibility if i in pose.landmarks else 0 for i in core))
    if not all(i in visible for i in core):
        return dict(valid=False, confidence=confidence, reason="unreliable torso")

    def midpoint(i: int, j: int) -> tuple[float, float]:
        return ((visible[i].x + visible[j].x) * width / 2,
                (visible[i].y + visible[j].y) * height / 2)

    sx, sy = midpoint(11, 12)
    hx, hy = midpoint(23, 24)
    xs = [p.x * width for p in visible.values()]
    ys = [p.y * height for p in visible.values()]
    size = max(ys) - min(ys)
    if size < cfg["min_height"] * height or (sx == hx and sy == hy):
        return dict(valid=False, confidence=confidence, reason="degenerate pose")
    face = [visible[i] for i in range(11) if i in visible]
    return dict(valid=True, confidence=confidence, angle=math.degrees(math.atan2(abs(sx-hx), abs(sy-hy))),
                aspect=(max(xs)-min(xs))/size, height=size, hip=hy,
                head=median(p.y for p in face)*height if face else None,
                head_confidence=min((p.visibility for p in face), default=None),
                reason="" if face else "head unavailable")


class MaskFeatures:
    """Only binary foreground and a clock reach this extractor."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.previous = None
        self.time = None

    def extract(self, mask: np.ndarray, now: float) -> dict:
        area = cv2.countNonZero(mask)
        fraction = area / mask.size
        if not self.cfg["mask_min"] <= fraction <= self.cfg["mask_max"]:
            self.previous = None
            return dict(valid=False, fraction=fraction, reason="empty mask" if not area else "mask area")
        x, y, width, height = cv2.boundingRect(mask)
        m = cv2.moments(mask, binaryImage=True)
        a, b, d = m["mu20"], m["mu11"], m["mu02"]
        quality = math.hypot(a-d, 2*b) / max(a+d, 1)
        angle = math.degrees(math.atan2(abs(2*b), d-a)) / 2
        change = None
        if self.previous is not None and 0 < now - self.time <= self.cfg["gap"]:
            intersection = cv2.countNonZero(cv2.bitwise_and(mask, self.previous))
            change = 1 - intersection / (area + cv2.countNonZero(self.previous) - intersection)
        self.previous = mask.copy()
        self.time = now
        reliable = quality >= self.cfg["anisotropy"]
        large = height >= self.cfg["min_height"] * mask.shape[0]
        if not large:
            self.previous = None
            return dict(valid=False, fraction=fraction, reason="mask too short")
        return dict(valid=True,
                    fraction=fraction, confidence=quality, angle=angle if reliable else None,
                    aspect=width/height, height=height, centroid=m["m01"]/area,
                    centroid_x=m["m10"]/area, change=change,
                    reason="" if reliable else "ambiguous orientation")


def ramp(value: float | None, limits: list) -> float:
    if value is None:
        return 0.0
    return min(1.0, max(0.0, (value-limits[0])/(limits[1]-limits[0])))


class Temporal:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.latest = -math.inf
        self.last_alert = -math.inf
        self.active = False
        self.reset_history()

    def reset_history(self) -> None:
        self.previous = None
        self.reference = deque()
        self.start = self.since = self.recovery = None
        self.armed = False
        self.path = ""
        self.peak = self.shape = 0.0

    def update(self, t: float, obs: dict) -> dict:
        c = self.cfg
        result = dict(obs, score=None, confirmed_now=False, path="", persistence=0.0)
        prev = self.previous
        if not math.isfinite(t) or t <= self.latest:
            raise ValueError("Time must increase.")
        self.latest = t
        if prev and t - prev["time"] > c["gap"] + 1e-9:
            self.reset_history()
            prev = None
        if not obs["valid"]:
            self.since = self.start = self.recovery = None
            self.peak = self.shape = 0.0
            self.path = ""
            return dict(result, state="tracking_unavailable")
        dt = t - prev["time"] if prev else None
        alpha = 1 - math.exp(-dt/c["smoothing"]) if dt else 1
        for key in ("hip", "head", "centroid", "angle", "height", "aspect"):
            if obs.get(key) is not None and prev and prev.get(key) is not None:
                result[key] = prev[key] + alpha * (obs[key] - prev[key])
        angle, aspect = result["angle"], result["aspect"]
        if prev and angle is not None and prev["angle"] is not None:
            result["angle_rate"] = (angle-prev["angle"])/dt
        result["time"] = t
        self.previous = result
        upright = angle is not None and angle <= c["upright_angle"] and aspect <= c["upright_ratio"]
        if upright and not self.active and (not self.armed or result["height"] >= self.scale * (1-c["loss"][0])):
            if self.start is None:
                self.start = t
            if not self.armed and self.start == t:
                self.reference.clear()
            self.reference.append(result)
            while self.reference and t - self.reference[0]["time"] > c["reference"]:
                self.reference.popleft()
            self.scale = median(r["height"] for r in self.reference)
            self.armed = t - self.start + 1e-9 >= c["arm"] or self.armed
            self.origin = t
            self.peak = self.shape = 0.0
        else:
            self.start = None
        if not self.armed and self.active:
            return self.recover_posture(t, upright, result)
        if not self.armed:
            return dict(result, state="normal",
                        reason=obs["reason"] or "awaiting upright reference")
        elapsed = t - self.origin
        result.update(scale=self.scale, loss=1-result["height"]/self.scale)
        for key in ("hip", "head", "centroid"):
            if result.get(key) is None:
                continue
            ref = [r[key] for r in self.reference if r.get(key) is not None]
            if ref:
                result[key+"_drop"] = (result[key]-median(ref))/self.scale
            if prev and prev.get(key) is not None:
                result[key+"_velocity"] = (result[key]-prev[key])/dt/self.scale
        drop, speed, changed = self.motion(result)
        result["motion_drop"] = drop
        self.peak = max(self.peak, speed)
        result["peak_speed"] = self.peak
        result["transition_seconds"] = elapsed
        self.shape = max(self.shape, result.get("change") or 0)
        values = (angle, aspect, result["loss"], drop)
        parts = [ramp(v, c[k]) for v, k in zip(values, ("angle", "aspect", "loss", "drop"))]
        for name, value in zip(("angle", "aspect", "loss", "drop"), parts):
            result[name+"_component"] = value
        result["score"] = sum(w*p for w, p in zip(c["weights"], parts))
        posture = parts[0] > 0 or (parts[1] > 0 and parts[2] > 0)
        abnormal = posture and result["score"] >= c["gate"]
        if self.active:
            return self.recover_posture(t, upright, result)
        if not abnormal or t-self.last_alert < c["cooldown"]:
            self.since = None
            self.path = ""
            if posture:
                result["reason"] = "transient or uncertain posture"
            return dict(result, state="normal")
        if self.since is None and changed:
            if elapsed <= c["fast_window"] and drop >= c["fast_drop"] and self.peak >= c["speed"]:
                self.path = "rapid"
            elif elapsed <= c["slow_window"] and drop >= c["slow_drop"]:
                self.path = "slow"
            if self.path:
                self.since = t
        if self.since is None:
            return dict(result, state="normal", reason="insufficient transition evidence")
        result.update(path=self.path, persistence=t-self.since)
        if result["persistence"] < c["fast_hold" if self.path == "rapid" else "slow_hold"]:
            return dict(result, state="possible_fall")
        self.active = True
        self.last_alert = t
        return dict(result, state="confirmed_fall", confirmed_now=True,
                    reason="intent indistinguishable from posture alone")

    def recover_posture(self, t: float, upright: bool, result: dict) -> dict:
        if upright:
            if self.recovery is None:
                self.recovery = t
            if t-self.recovery >= self.cfg["recover"]:
                self.active = False
                self.reset_history()
                return dict(result, state="normal")
            return dict(result, state="recovery")
        self.recovery = None
        return dict(result, state="confirmed_fall")

    def motion(self, result: dict) -> tuple[float, float, bool]:
        # Revert to hip alone when the head was obscured.
        weight = self.cfg["head_weight"]
        drop = result["hip_drop"]
        if "head_drop" in result:
            drop += weight * (result["head_drop"] - drop)
        speed = result.get("hip_velocity", 0)
        if "head_velocity" in result:
            speed += weight * (result["head_velocity"] - speed)
        return drop, speed, True


class MaskTemporal(Temporal):
    def motion(self, result: dict) -> tuple[float, float, bool]:
        changed = max(self.shape, result.get("change") or 0) >= self.cfg["shape_change"]
        return result["centroid_drop"], result.get("centroid_velocity", 0), changed
