from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from .models import FallObservation, Landmark, PoseResult
from .person import OptionalYoloPersonDetector
from .pose import MediaPipePoseEstimator


class FallDetectionPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.person = OptionalYoloPersonDetector(config["person_detector"])
        self.pose = MediaPipePoseEstimator(config["pose"])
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

    def process(self, raw_frame: np.ndarray, timestamp: Optional[float] = None) -> PoseResult:
        frame = self._resize(raw_frame)
        self.frame_number += 1

        every = max(1, int(self.config["person_detector"].get("detect_every_n_frames", 3)))
        if self.person.enabled and (self.frame_number % every == 1 or self.last_yolo_box is None):
            self.last_yolo_box = self.person.detect(frame)

        pose_result = self._crop_and_map_pose(frame, self.last_yolo_box, self.pose, timestamp)
        return pose_result

    def close(self) -> None:
        self.pose.close()
