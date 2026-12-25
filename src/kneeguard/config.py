from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # optional for core tests
    load_dotenv = None


DEFAULTS: Dict[str, Any] = {
    "app": {
        "max_upload_mb": 250,
        "allowed_video_extensions": ["mp4", "avi", "mov", "mkv", "webm"],
        "output_jpeg_quality": 82,
        "default_camera_index": 0,
    },
    "privacy": {
        "allow_temp_uploads": False,
        "allow_rgb_preview": True,
        "save_silhouette_snapshots": False,
        "event_retention_days": 30,
        "show_landmarks": True,
        "show_metrics": True,
    },
    "pose": {
        "model_path": "models/pose_landmarker_lite.task",
        "model_complexity": 0,
        "min_detection_confidence": 0.55,
        "min_presence_confidence": 0.55,
        "min_tracking_confidence": 0.55,
        "segmentation_threshold": 0.55,
    },
    "person_detector": {
        "use_yolo": False,
        "model_path": "models/yolov8n.pt",
        "confidence": 0.35,
        "detect_every_n_frames": 3,
        "padding_fraction": 0.08,
    },
    "processing": {"target_width": 640, "max_fps": 15, "process_every_n_frames": 1},
    "fall_logic": {
        "candidate_score": 0.62,
        "confirm_seconds": 0.75,
        "recovery_seconds": 1.5,
        "cooldown_seconds": 12.0,
        "torso_angle_start_deg": 42.0,
        "torso_angle_full_deg": 78.0,
        "aspect_ratio_start": 0.85,
        "aspect_ratio_full": 1.35,
        "hip_low_start": 0.48,
        "hip_low_full": 0.78,
        "downward_velocity_start": 0.15,
        "downward_velocity_full": 0.85,
        "minimum_pose_confidence": 0.45,
        "require_dynamic_or_floor_evidence": True,
    },
    "mqtt": {
        "enabled": False,
        "host": "broker.emqx.io",
        "port": 1883,
        "topic": "kneeguard/demo",
        "username": "",
        "password": "",
        "tls": False,
    },
}


def _merge(base: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_config(root: Path) -> Dict[str, Any]:
    if load_dotenv:
        load_dotenv(root / ".env")

    from .temporal import DEFAULTS as pose_defaults

    cfg = copy.deepcopy(DEFAULTS)
    cfg["pose_v2"] = copy.deepcopy(pose_defaults)
    path = root / "config.yaml"
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        _merge(cfg, loaded)

    cfg["privacy"]["allow_temp_uploads"] = _env_bool(
        "ALLOW_TEMP_UPLOADS", cfg["privacy"]["allow_temp_uploads"]
    )
    cfg["privacy"]["save_silhouette_snapshots"] = _env_bool(
        "SAVE_SILHOUETTE_SNAPSHOTS", cfg["privacy"]["save_silhouette_snapshots"]
    )
    cfg["person_detector"]["use_yolo"] = _env_bool(
        "USE_YOLO", cfg["person_detector"]["use_yolo"]
    )
    cfg["person_detector"]["model_path"] = os.getenv(
        "YOLO_MODEL_PATH", cfg["person_detector"]["model_path"]
    )
    cfg["app"]["default_camera_index"] = int(
        os.getenv("CAMERA_INDEX", cfg["app"]["default_camera_index"])
    )

    cfg["mqtt"]["enabled"] = _env_bool("MQTT_ENABLED", cfg["mqtt"]["enabled"])
    cfg["mqtt"]["host"] = os.getenv("MQTT_HOST", cfg["mqtt"]["host"])
    cfg["mqtt"]["port"] = int(os.getenv("MQTT_PORT", cfg["mqtt"]["port"]))
    cfg["mqtt"]["topic"] = os.getenv("MQTT_TOPIC", cfg["mqtt"]["topic"])
    cfg["mqtt"]["username"] = os.getenv("MQTT_USERNAME", cfg["mqtt"]["username"])
    cfg["mqtt"]["password"] = os.getenv("MQTT_PASSWORD", cfg["mqtt"]["password"])
    cfg["mqtt"]["tls"] = _env_bool("MQTT_TLS", cfg["mqtt"]["tls"])

    model_path = Path(cfg["person_detector"]["model_path"])
    if not model_path.is_absolute():
        cfg["person_detector"]["model_path"] = str(root / model_path)

    pose_model_path = Path(cfg["pose"]["model_path"])
    if not pose_model_path.is_absolute():
        cfg["pose"]["model_path"] = str(root / pose_model_path)
    return cfg
