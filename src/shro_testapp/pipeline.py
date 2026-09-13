from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from .geometry import (
    aspect_ratio,
    bbox_from_landmarks,
    bbox_from_mask,
    central_landmarks,
    torso_angle_from_vertical_deg,
)
from .models import FallObservation, Landmark, PoseResult, ProcessedFrame
from .person import OptionalYoloPersonDetector
from .pose import MediaPipePoseEstimator


class FallDetectionPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.person = OptionalYoloPersonDetector(config["person_detector"])
        self.pose = MediaPipePoseEstimator(config["pose"])
        self.last_hip_y: Optional[float] = None
        self.last_timestamp: Optional[float] = None
        self.frame_number = 0
        self.last_yolo_box = None

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        target_width = int(self.config["processing"].get("target_width", 640))
        height, width = frame.shape[:2]
        if width <= target_width:
            return frame
        scale = target_width / width
        return cv2.resize(frame, (target_width, int(height * scale)), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _crop_and_map_pose(
        frame: np.ndarray,
        roi: Optional[tuple[int, int, int, int]],
        estimator: MediaPipePoseEstimator,
        timestamp: Optional[float] = None,
    ) -> PoseResult:
        if roi is None:
            return estimator.process(frame, timestamp)
        x1, y1, x2, y2 = roi
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return estimator.process(frame, timestamp)
        result = estimator.process(crop, timestamp)
        if not result.found:
            return result

        frame_h, frame_w = frame.shape[:2]
        crop_h, crop_w = crop.shape[:2]
        mapped = {
            index: Landmark(
                x=(x1 + lm.x * crop_w) / frame_w,
                y=(y1 + lm.y * crop_h) / frame_h,
                z=lm.z,
                visibility=lm.visibility,
            )
            for index, lm in result.landmarks.items()
        }
        full_mask = None
        if result.segmentation_mask is not None:
            roi_mask = cv2.resize(result.segmentation_mask, (crop_w, crop_h))
            full_mask = np.zeros((frame_h, frame_w), dtype=np.float32)
            full_mask[y1:y2, x1:x2] = roi_mask
        return PoseResult(mapped, full_mask, result.confidence)

    def process(self, raw_frame: np.ndarray, timestamp: Optional[float] = None) -> FallObservation:
        now = time.monotonic() if timestamp is None else float(timestamp)
        frame = self._resize(raw_frame)
        self.frame_number += 1

        every = max(1, int(self.config["person_detector"].get("detect_every_n_frames", 3)))
        if self.person.enabled and (self.frame_number % every == 1 or self.last_yolo_box is None):
            self.last_yolo_box = self.person.detect(frame)

        pose_result = self._crop_and_map_pose(frame, self.last_yolo_box, self.pose, timestamp)
        height, width = frame.shape[:2]
        mask_box = bbox_from_mask(
            pose_result.segmentation_mask,
            threshold=float(self.config["pose"].get("segmentation_threshold", 0.55)),
        )
        body_box = mask_box or bbox_from_landmarks(pose_result.landmarks, width, height)

        angle = 0.0
        hip_y = 0.0
        central = central_landmarks(pose_result.landmarks)
        if central is not None:
            shoulder, hip = central
            angle = torso_angle_from_vertical_deg(shoulder, hip)
            hip_y = hip.y

        has_velocity = self.last_hip_y is not None and central is not None
        velocity = 0.0
        if self.last_hip_y is not None and self.last_timestamp is not None and central is not None:
            dt = max(1e-3, now - self.last_timestamp)
            velocity = (hip_y - self.last_hip_y) / dt
        if central is not None:
            self.last_hip_y = hip_y
            self.last_timestamp = now

        observation = FallObservation(
            timestamp=now,
            pose_found=pose_result.found,
            confidence=pose_result.confidence,
            torso_angle_deg=angle,
            aspect_ratio=aspect_ratio(body_box),
            hip_y_norm=hip_y,
            downward_velocity=velocity,
        )
        return observation
    def close(self) -> None:
        self.pose.close()
