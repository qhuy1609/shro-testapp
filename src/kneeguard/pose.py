from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .geometry import mean_visibility
from .models import Landmark, PoseResult


def person_mask_path(config: dict) -> Path:
    return Path(config["model_path"]).with_name("selfie_segmenter.tflite")


class PersonSegmenter:
    """Generate foreground probabilities without estimating landmarks on the source."""

    def __init__(self, config: dict) -> None:
        import mediapipe as mp

        path = person_mask_path(config)
        if not path.is_file():
            raise FileNotFoundError("Run scripts/download_mediapipe_model.py --segmenter-only.")
        self.mp = mp
        self.model = mp.tasks.vision.ImageSegmenter.create_from_options(
            mp.tasks.vision.ImageSegmenterOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
        )

    def probabilities(self, frame: np.ndarray, timestamp: float) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.model.segment_for_video(image, round(timestamp * 1000))
        if not result.confidence_masks:
            return None
        return result.confidence_masks[0].numpy_view().reshape(frame.shape[:2]).copy()

    def close(self) -> None:
        self.model.close()


class MediaPipePoseEstimator:
    """MediaPipe pose wrapper supporting the current Tasks API and legacy Solutions API."""

    def __init__(self, config: dict):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self._mp = mp
        self._mode = ""
        self._last_timestamp_ms = -1
        model_path = Path(str(config.get("model_path", "models/pose_landmarker_lite.task")))

        # Current MediaPipe releases use the Tasks API and a separate model bundle.
        if model_path.exists() and hasattr(mp, "tasks"):
            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=float(
                    config.get("min_detection_confidence", 0.55)
                ),
                min_pose_presence_confidence=float(
                    config.get("min_presence_confidence", 0.55)
                ),
                min_tracking_confidence=float(
                    config.get("min_tracking_confidence", 0.55)
                ),
                output_segmentation_masks=True,
            )
            self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
            self._mode = "tasks"
            return

        # Compatibility path for older 0.10.x builds that still bundle mp.solutions.pose.
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            self._legacy_pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=int(config.get("model_complexity", 0)),
                smooth_landmarks=True,
                enable_segmentation=True,
                smooth_segmentation=True,
                min_detection_confidence=float(config.get("min_detection_confidence", 0.55)),
                min_tracking_confidence=float(config.get("min_tracking_confidence", 0.55)),
            )
            self._mode = "legacy"
            return

        raise RuntimeError(
            f"MediaPipe pose model is missing at {model_path}. "
            "Run: python scripts/download_mediapipe_model.py"
        )

    @property
    def mode(self) -> str:
        return self._mode

    def _next_timestamp_ms(self) -> int:
        current = int(time.monotonic() * 1000)
        self._last_timestamp_ms = max(self._last_timestamp_ms + 1, current)
        return self._last_timestamp_ms

    def _process_tasks(self, frame_bgr: np.ndarray, timestamp: Optional[float]) -> PoseResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if timestamp is None:
            timestamp_ms = self._next_timestamp_ms()
        else:
            timestamp_ms = round(timestamp * 1000)
            if timestamp_ms <= self._last_timestamp_ms:
                raise ValueError("Video timestamps must increase at millisecond precision")
            self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        del mp_image, rgb

        if not result.pose_landmarks:
            return PoseResult()

        first_pose = result.pose_landmarks[0]
        landmarks = {
            index: Landmark(
                x=float(item.x),
                y=float(item.y),
                z=float(item.z),
                visibility=float(item.visibility or 0.0),
            )
            for index, item in enumerate(first_pose)
        }
        mask: Optional[np.ndarray] = None
        if result.segmentation_masks:
            mask = np.squeeze(
                np.asarray(result.segmentation_masks[0].numpy_view(), dtype=np.float32)
            ).copy()
        return PoseResult(
            landmarks=landmarks,
            segmentation_mask=mask,
            confidence=mean_visibility(landmarks.values()),
        )

    def _process_legacy(self, frame_bgr: np.ndarray) -> PoseResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._legacy_pose.process(rgb)
        del rgb
        if result.pose_landmarks is None:
            return PoseResult()
        landmarks = {
            index: Landmark(
                x=float(item.x),
                y=float(item.y),
                z=float(item.z),
                visibility=float(item.visibility),
            )
            for index, item in enumerate(result.pose_landmarks.landmark)
        }
        mask: Optional[np.ndarray] = None
        if result.segmentation_mask is not None:
            mask = np.asarray(result.segmentation_mask, dtype=np.float32).copy()
        return PoseResult(landmarks, mask, mean_visibility(landmarks.values()))

    def process(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> PoseResult:
        if self._mode == "tasks":
            return self._process_tasks(frame_bgr, timestamp)
        return self._process_legacy(frame_bgr)

    def close(self) -> None:
        if self._mode == "tasks":
            self._landmarker.close()
        elif self._mode == "legacy":
            self._legacy_pose.close()
