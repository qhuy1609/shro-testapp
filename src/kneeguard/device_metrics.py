"""Validate browser measurements before feeding the paired study's existing reports."""

import json
import math
import re
from statistics import fmean, median
from typing import TYPE_CHECKING, BinaryIO

from .research import InvalidTrial
from .study_report import FRAME_FIELDS

if TYPE_CHECKING:
    from .study import Clip, Study

ALLOWED = frozenset(FRAME_FIELDS)

RUN_FIELDS = (
    "experiment_id", "video_id", "filename", "ground_truth", "device_id", "browser", "os",
    "cores", "source_width", "source_height", "source_fps", "width", "height",
    "representation", "repetition", "order", "processed_frames", "duration_ms",
    "effective_fps", "mean_inference_ms", "median_inference_ms", "p95_inference_ms",
    "mean_frame_ms", "mean_silhouette_ms", "repetitions",
)


def require(condition: bool) -> None:
    if not condition:
        raise InvalidTrial("Invalid device measurements. Reselect the original videos and retry.")


def device_settings(data: dict) -> dict:
    require(isinstance(data, dict))
    result = {}
    for key, limit in (("device_id", 64), ("browser", 512), ("os", 100)):
        value = data.get(key)
        require(isinstance(value, str) and 0 < len(value.strip()) <= limit and value.isprintable())
        result[key] = value.strip()
    count = data.get("repetitions")
    cores = data.get("cores")
    if type(count) is not int or not 1 <= count <= 20:
        raise InvalidTrial("Choose 1 to 20 whole repetitions per video.")
    require(cores is None or type(cores) is int and 1 <= cores <= 65536)
    return dict(result, repetitions=count, cores=cores)


def number(value: float) -> bool:
    return type(value) in (int, float) and -1e15 < value < 1e15


def checked_frames(items: list, clip: "Clip", mask: bool) -> list:
    require(isinstance(items, list) and 1 <= len(items) <= 5400)
    frames = []
    previous = -1
    for index, item in enumerate(items):
        require(isinstance(item, dict) and item.keys() <= ALLOWED)
        for key, value in item.items():
            if key in ("state", "reason", "path", "previous_state"):
                require(isinstance(value, str) and len(value) <= 90)
            else:
                require(value is None or type(value) is bool or number(value))
        for key in ("valid", "pose_available", "confirmed_now"):
            require(type(item.get(key)) is bool)
        if mask:
            require(type(item.get("mask_available")) is bool)
        require("state" in item and "reason" in item and "score" in item)
        require(item["score"] is None or number(item["score"]))
        for key in ("pose_ms", "feature_ms", "decision_ms", "segmentation_ms"):
            if key == "segmentation_ms" and not mask:
                require(item.get(key) is None)
                item[key] = None
            else:
                require(number(item.get(key)) and item[key] >= 0)
        t = item.get("timestamp_ms")
        require(number(t) and 0 <= t < 86400000 and (index or t == 0))
        clock = math.floor(t + .5)
        require(clock > previous)
        previous = clock
        item.update(frame_index=index, experiment_id=clip.experiment_id,
                    previous_state=frames[-1]["state"] if frames else "")
        frames.append(item)
    return frames


def read_measurements(stream: BinaryIO, row: dict, clip: "Clip", job: "Study") -> list:
    try:
        payload = json.load(stream)
    except (ValueError, RecursionError):
        raise InvalidTrial("Unreadable browser results.") from None
    require(isinstance(payload, dict))
    digest = payload.get("sha256")
    require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest))
    try:
        job.identify(row, digest)
    except InvalidTrial as error:
        row["error"] = str(error)
        return []
    if payload.get("failed") is True:
        row["error"] = "Browser could not decode or process this video. Check codec and device resources."
        return []
    source_width, source_height = payload.get("source_width"), payload.get("source_height")
    require(type(source_width) is int and type(source_height) is int and
            min(source_width, source_height) > 0 and source_width * source_height <= 4096 * 2160)
    width = min(source_width, clip.cfg["processing"]["target_width"])
    height = max(1, source_height * width // source_width)
    branches = payload.get("frames")
    require(isinstance(branches, dict) and branches.keys() == clip.frames.keys())
    for mode in clip.modes:
        clip.frames[mode] = checked_frames(branches[mode], clip, mode.startswith("silhouette"))
    rgb, silhouette = (clip.frames[mode] for mode in clip.modes)
    times = [f["timestamp_ms"] for f in rgb]
    require(times == [f["timestamp_ms"] for f in silhouette])
    count = len(times)
    interval = times[-1] - times[-2] if count > 1 else 0
    row.update(frames=count, width=width, height=height, last_ms=times[-1], interval_ms=interval,
               duration_ms=times[-1]+interval, empty_masks=sum(not f["mask_available"] for f in silhouette))
    if any(row[k] is not None and row[k] > row["duration_ms"] for k in ("onset_ms", "end_ms")):
        row["error"] = "Annotation exceeds decoded timeline."
    device = job.settings["device"]
    common = dict(experiment_id=clip.experiment_id, video_id=row["video_id"], filename=row["filename"],
                  ground_truth=row["ground_truth"], source_width=source_width, source_height=source_height,
                  width=width, height=height, source_fps=1000*(count-1)/times[-1] if count > 1 else None,
                  processed_frames=count, **device)
    passes = payload.get("runs")
    require(isinstance(passes, list) and len(passes) == 2 * device["repetitions"])
    measurements = []
    for i, run in enumerate(passes):
        mode = ("rgb", "silhouette")[(i//2 + i%2) % 2]
        require(isinstance(run, dict) and run.get("representation") == mode and run.get("frames") == count)
        duration = run.get("duration_ms")
        require(number(duration) and 0.001 <= duration < 86400000)
        metrics = dict(common, representation=mode, repetition=i//2+1, order=i%2+1,
                       duration_ms=duration, effective_fps=count*1000/duration)
        for key in ("mean_inference_ms", "median_inference_ms", "p95_inference_ms",
                    "mean_frame_ms", "mean_silhouette_ms"):
            value = run.get(key)
            require(number(value) and 0 <= value <= duration)
            metrics[key] = value
        require(mode == "silhouette" or metrics["mean_silhouette_ms"] == 0)
        require(metrics["median_inference_ms"] <= metrics["p95_inference_ms"])
        require(metrics["mean_frame_ms"] * count <= duration + .01)
        measurements.append(metrics)
    return measurements


def include_metrics(pairs: list, measurements: list, device: dict) -> None:
    """Keep one prediction row per clip. Pool elapsed time and frame counts across repetitions."""
    indexed = {}
    for run in measurements:
        indexed.setdefault((run["video_id"], run["representation"]), []).append(run)
    for row in pairs:
        row.update(device)
        source = indexed.get((row["video_id"], "rgb"), [])
        for key in ("source_width", "source_height", "source_fps"):
            row[key] = source[0][key] if source else None
        for mode in ("rgb", "silhouette"):
            runs = indexed.get((row["video_id"], mode), [])
            totals = dict.fromkeys((
                "duration_ms", "processed_frames", "effective_fps", "mean_inference_ms",
                "mean_frame_ms", "mean_silhouette_ms", "median_run_median_inference_ms",
                "median_run_p95_inference_ms",
            ))
            if runs:
                for key in ("duration_ms", "processed_frames"):
                    totals[key] = sum(r[key] for r in runs)
                totals["effective_fps"] = 1000 * totals["processed_frames"] / totals["duration_ms"]
                for key in ("mean_inference_ms", "mean_frame_ms", "mean_silhouette_ms"):
                    totals[key] = fmean(r[key] for r in runs)
                for key in ("median_inference_ms", "p95_inference_ms"):
                    totals["median_run_"+key] = median(r[key] for r in runs)
            for key, value in totals.items():
                row[mode+"_"+key] = value

