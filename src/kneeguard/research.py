"""Offline experiments. Only numeric observations and trial metadata survive decoding."""

import csv
import hashlib
import io
import json
import math
import platform
import time
import zipfile
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median

import av
import numpy as np

from . import __version__
from .pipeline import FallDetectionPipeline
from .state_machine import (
    SCORE_WEIGHTS,
    VELOCITY_WINDOW_FRAMES,
    VELOCITY_WINDOW_SECONDS,
    LogicConfig,
)

META = (
    "participant_id",
    "activity",
    "lighting",
    "camera_angle",
    "distance_m",
    "condition",
    "notes",
)
TRIAL = (
    "trial_id",
    "filename",
    "ground_truth",
    *META,
    "onset_ms",
    "end_ms",
    "status",
    "error",
    "warning",
    "predicted_label",
    "classification",
    "max_score",
    "mean_score",
    "first_alert_ms",
    "delay_ms",
    "alerts",
    "processing_fps",
    "median_latency_ms",
    "p95_latency_ms",
    "pose_success_rate",
    "duration_ms",
    "frame_count",
    "pipeline",
    "configuration",
)
FRAME = (
    "trial_id",
    "frame_index",
    "timestamp_ms",
    "score",
    "torso_angle_deg",
    "aspect_ratio",
    "hip_y_norm",
    "downward_velocity",
    "pose_confidence",
    "pose_available",
    "state",
    "confirmed_now",
    "latency_ms",
)
PIPELINE = "Python FallDetectionPipeline / MediaPipe Tasks VIDEO"
MAX_FRAMES = 100000


class InvalidTrial(ValueError):
    pass


class Cancelled(Exception):
    pass


def configuration(cfg):
    settings = {
        key: dict(cfg[key]) for key in ("pose", "person_detector", "processing", "fall_logic")
    }
    for section in ("pose", "person_detector"):
        path = Path(settings[section]["model_path"])
        settings[section]["model_path"] = path.name
        if section == "pose" or settings[section]["use_yolo"]:
            settings[section]["sha256"] = (
                hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            )
    settings["fall_logic"] = asdict(LogicConfig.from_dict(cfg["fall_logic"]))
    settings["weights"] = SCORE_WEIGHTS
    settings["velocity_window"] = dict(
        seconds=VELOCITY_WINDOW_SECONDS, frames=VELOCITY_WINDOW_FRAMES
    )
    source = hashlib.sha256()
    for module in ("geometry", "pose", "pipeline", "models", "state_machine", "person", "research"):
        source.update(Path(__file__).with_name(module + ".py").read_bytes())
    settings["effective_processing"] = dict(process_every_n_frames=1, max_fps=None)
    settings["pose"]["backend"] = "MediaPipe Tasks VIDEO"
    settings["pose"].update(running_mode="VIDEO", num_poses=1, output_segmentation_masks=True)
    return dict(
        application_version=__version__,
        pipeline=PIPELINE,
        model_version=version("mediapipe"),
        detector_source_sha256=source.hexdigest(),
        numpy=np.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        pyav=av.__version__,
        detection=settings,
        timestamp="presentation time relative to first video frame",
        sampling="All decoded frames; live rate limits disabled",
        segmentation=True,
    )


def metadata(item):
    allowed = ("filename", "ground_truth", *META, "onset_ms", "end_ms")
    if not isinstance(item, dict) or any(
        key not in allowed or not isinstance(value, str) or len(value) > 240
        for key, value in item.items()
    ):
        raise InvalidTrial("Metadata must contain short text fields (240 characters maximum).")
    name = item.get("filename", "")
    if not name or any(ord(c) < 32 or c in "/\\:" for c in name):
        raise InvalidTrial("Invalid filename.")
    ext = Path(name).suffix.lower()
    if ext not in (".mp4", ".mov", ".avi", ".webm"):
        raise InvalidTrial("Choose MP4, MOV, AVI or WEBM.")
    label = item.get("ground_truth", "").strip().lower()
    if label not in ("fall", "non-fall"):
        raise InvalidTrial("Choose Fall or Non-fall.")
    row = {k: item.get(k, "").strip() for k in META}
    row.update(filename=name, ground_truth=label)
    for key in ("distance_m", "onset_ms", "end_ms"):
        raw = item.get(key, "").strip()
        row[key] = None
        if raw:
            try:
                value = float(raw)
            except ValueError:
                raise InvalidTrial(f"Invalid {key}.") from None
            if not math.isfinite(value) or value < 0 or (key == "distance_m" and value == 0):
                raise InvalidTrial(f"Invalid {key}.")
            if key != "distance_m" and label != "fall":
                raise InvalidTrial("Only fall clips accept annotations.")
            row[key] = value
    if (
        row["end_ms"] is not None
        and row["onset_ms"] is not None
        and row["end_ms"] < row["onset_ms"]
    ):
        raise InvalidTrial("End precedes onset.")
    return row


def frame_row(trial_id, index, result, elapsed):
    obs, decision = result.observation, result.decision
    return dict(
        trial_id=trial_id,
        frame_index=index,
        timestamp_ms=obs.timestamp * 1000,
        score=decision.score,
        torso_angle_deg=obs.torso_angle_deg if result.has_center else None,
        aspect_ratio=obs.aspect_ratio if result.has_box else None,
        hip_y_norm=obs.hip_y_norm if result.has_center else None,
        downward_velocity=obs.downward_velocity if result.has_velocity else None,
        pose_confidence=obs.confidence if obs.pose_found else None,
        pose_available=obs.pose_found,
        state=decision.state.value,
        confirmed_now=decision.confirmed_now,
        latency_ms=elapsed,
    )


def classify(row, frames, duration, seconds):
    alerts = [f["timestamp_ms"] for f in frames if f["confirmed_now"]]
    first = alerts[0] if alerts else None
    onset = row["onset_ms"]
    positive = row["ground_truth"] == "fall"
    scores = [f["score"] for f in frames]
    latencies = [f["latency_ms"] for f in frames]
    row.update(
        status="completed",
        predicted_label="fall" if alerts else "non-fall",
        classification=("T" if positive == bool(alerts) else "F") + ("P" if alerts else "N"),
        max_score=max(scores),
        mean_score=fmean(scores),
        first_alert_ms=first,
        delay_ms=first - onset
        if first is not None and onset is not None and first >= onset
        else None,
        alerts=len(alerts),
        processing_fps=len(frames) / seconds if seconds > 0 else None,
        median_latency_ms=median(latencies),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        pose_success_rate=fmean(f["pose_available"] for f in frames),
        duration_ms=duration,
        frame_count=len(frames),
    )
    if first is not None and onset is not None and first < onset:
        row["warning"] = row.get("warning", "") + " First alert precedes onset. Delay excluded."


def video_format(file, filename):
    ext = Path(filename).suffix.lower()
    header = file.read(16)
    file.seek(0)
    valid = {
        ".avi": header.startswith(b"RIFF") and header[8:12] == b"AVI ",
        ".webm": header.startswith(b"\x1aE\xdf\xa3"),
        ".mp4": header[4:8] == b"ftyp",
        ".mov": header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide"),
    }
    if not valid[ext]:
        raise InvalidTrial("Invalid video header or extension.")
    formats = {".mp4": "mov", ".mov": "mov", ".avi": "avi", ".webm": "matroska"}
    return formats[ext]


def process_video(file, cfg, row, frames, cancelled, budget):
    """Decode the bounded upload in memory with a new detector per trial."""
    decoder = video_format(file, row["filename"])
    with av.open(
        file, mode="r", format=decoder, options={"protocol_whitelist": "pipe"}
    ) as video:
        if not video.streams.video:
            raise InvalidTrial("No video stream.")
        stream = video.streams.video[0]
        if not 0 < stream.width * stream.height <= 4096 * 2160:
            raise InvalidTrial("Invalid dimensions or resolution above 4K.")
        if not Path(cfg["pose"]["model_path"]).is_file():
            raise InvalidTrial("Missing pose model. Run scripts/download_mediapipe_model.py.")
        pipeline = FallDetectionPipeline(cfg)
        try:
            if (
                pipeline.pose.mode != "tasks"
                or pipeline.person.enabled != cfg["person_detector"]["use_yolo"]
            ):
                raise InvalidTrial("Configured model backend unavailable.")
            start = time.perf_counter()
            first = previous = None
            for frame in video.decode(stream):
                if cancelled.is_set():
                    raise Cancelled()
                if len(frames) >= min(18000, budget):
                    raise InvalidTrial("Frame limit reached. Split the clip or batch.")
                if frame.pts is None or not frame.time_base or frame.is_corrupt:
                    raise InvalidTrial("Corrupt frame or missing presentation timestamp.")
                pts = frame.pts * frame.time_base
                if first is None:
                    first = pts
                timestamp = float(pts - first)
                if previous is not None and round(timestamp * 1000) <= round(previous * 1000):
                    raise InvalidTrial(
                        "Non-increasing presentation timestamps at millisecond precision."
                    )
                previous = timestamp
                if frame.width * frame.height > 4096 * 2160:
                    raise InvalidTrial("Frame exceeds 4K.")
                started = time.perf_counter()
                result = pipeline.process(frame.to_ndarray(format="bgr24"), timestamp=timestamp)
                frames.append(
                    frame_row(
                        row["trial_id"], len(frames), result, (time.perf_counter() - started) * 1000
                    )
                )
                last_length = float(frame.duration * frame.time_base) if frame.duration else None
            seconds = time.perf_counter() - start
            if cancelled.is_set():
                raise Cancelled()
            if not frames:
                raise InvalidTrial("No decoded frames.")
            # AVI can count empty time slots as frames when presentation times have gaps.
            if decoder == "mov" and stream.frames and len(frames) < stream.frames:
                raise InvalidTrial("Truncated clip: fewer frames decoded than declared.")
            duration = None
            if last_length and last_length > 0:
                duration = (previous + last_length) * 1000
            elif stream.duration:
                duration = float(stream.duration * stream.time_base) * 1000
            if duration is not None and duration < previous * 1000:
                raise InvalidTrial("Duration contradicts presentation timestamps.")
            if duration is None:
                row["warning"] = "Duration unavailable. Check the source timestamps."
            elif duration < 8000:
                row["warning"] = "Short clip: less than 8 seconds."
            for key in ("onset_ms", "end_ms"):
                if row[key] is not None and row[key] > (
                    duration if duration is not None else previous * 1000
                ):
                    raise InvalidTrial(f"{key} exceeds the clip timeline.")
            classify(row, frames, duration, seconds)
        finally:
            pipeline.close()


def ratio(n, d):
    return n / d if d else None


def summary(rows, frames):
    valid = [r for r in rows if r["status"] == "completed"]
    counts = Counter(r["classification"] for r in valid)
    tp, tn, fp, fn = (counts[k] for k in ("TP", "TN", "FP", "FN"))
    delays = [r["delay_ms"] for r in valid if r["delay_ms"] is not None]
    ids = {r["trial_id"] for r in valid}
    times = [f["latency_ms"] for f in frames if f["trial_id"] in ids]
    return dict(
        completed=len(valid),
        failed=len(rows) - len(valid),
        TP=tp,
        TN=tn,
        FP=fp,
        FN=fn,
        accuracy=ratio(tp + tn, len(valid)),
        sensitivity=ratio(tp, tp + fn),
        specificity=ratio(tn, tn + fp),
        precision=ratio(tp, tp + fp),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        false_positive_rate=ratio(fp, fp + tn),
        delay_count=len(delays),
        median_delay_ms=median(delays) if delays else None,
        median_latency_ms=median(times) if times else None,
        p95_latency_ms=float(np.percentile(times, 95)) if times else None,
    )


def breakdown(rows, frames):
    yield dict(group="overall", value="all", **summary(rows, frames))
    for key in ("activity", "lighting", "camera_angle", "distance_m", "condition"):
        groups = {}
        for row in rows:
            if row.get(key) and row["status"] == "completed":
                groups.setdefault(row[key], []).append(row)
        for value, group in groups.items():
            if len(group) >= 2:
                yield dict(group=key, value=value, **summary(group, frames))


def csv_bytes(columns, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        safe = {}
        for key in columns:
            value = row.get(key)
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                value = "'" + value
            safe[key] = value
        writer.writerow(safe)
    return output.getvalue().encode("utf-8")


def export(batch, name):
    def table(filename):
        if filename == "trial_results.csv":
            return csv_bytes(TRIAL, batch.rows)
        if filename == "frame_metrics.csv":
            return csv_bytes(FRAME, batch.frames)
        metrics = batch.metrics
        return csv_bytes(metrics[0].keys(), metrics)

    if name != "results.zip":
        return table(name)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename in ("trial_results.csv", "frame_metrics.csv", "summary_metrics.csv"):
            archive.writestr(filename, table(filename))
        archive.writestr(
            "configuration.json", json.dumps(batch.settings, indent=2, ensure_ascii=False)
        )
    return output.getvalue()
