"""Streaming, memory-only detector comparison. Every clip owns its trackers."""

import hashlib
import io
import time
from contextlib import ExitStack
from statistics import fmean

import cv2
import numpy as np

from .comparison_data import LIMIT
from .comparison_web import Experiment
from .detector_comparison import failure, originals
from .models import PoseResult
from .pipeline import FallDetectionPipeline
from .pose import MediaPipePoseEstimator, PersonSegmenter
from .research import Cancelled, InvalidTrial
from .study_config import MODES, lock_settings
from .study_report import archive, report
from .temporal import MaskFeatures, MaskTemporal, Temporal, pose_features


def elapsed(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def infer(model: MediaPipePoseEstimator, image: np.ndarray, timestamp: float) -> tuple:
    start = time.perf_counter()
    pose = model.process(image, timestamp)
    return pose, elapsed(start)


class Native:
    def __init__(self, cfg: dict) -> None:
        self.features = MaskFeatures(cfg)
        self.rule = MaskTemporal(cfg)

    def step(self, mask: np.ndarray, timestamp: float) -> dict:
        start = time.perf_counter()
        observation = self.features.extract(mask, timestamp)
        return decide(self.rule, observation, timestamp, elapsed(start))


def decide(rule: Temporal, obs: dict, timestamp: float, feature_ms: float) -> dict:
    start = time.perf_counter()
    result = rule.update(timestamp, obs)
    result.update(decision_ms=elapsed(start), feature_ms=feature_ms)
    return result


def baseline(pipeline: FallDetectionPipeline, pose, shape: tuple, t: float) -> dict:
    start = time.perf_counter()
    obs, box, center, velocity = pipeline.observe_pose(pose, shape, t)
    features = elapsed(start)
    start = time.perf_counter()
    decision = pipeline.logic.update(obs)
    return dict(angle=obs.torso_angle_deg if center else None,
                aspect=obs.aspect_ratio if box else None, hip_y_norm=obs.hip_y_norm if center else None,
                downward_velocity=obs.downward_velocity if velocity else None,
                confidence=obs.confidence, valid=obs.pose_found, state=decision.state.value,
                score=decision.score, confirmed_now=decision.confirmed_now,
                reason=decision.reason, feature_ms=features, decision_ms=elapsed(start))


class Clip:
    def __init__(self, modes: list, settings: dict, cfg: dict) -> None:
        self.experiment_id = settings["experiment_id"]
        self.modes = modes
        self.cfg = cfg
        self.errors = {}
        self.frames = {m: [] for m in modes}
        self.estimators = {}
        self.baselines = {}
        self.rules = {}
        self.threshold = cfg["pose"]["segmentation_threshold"]
        self.paired = settings.get("rq2", False)
        self.segmenter = None
        self.params = settings["thresholds"]

    def open(self, stack: ExitStack) -> None:
        for kind in ("rgb", "silhouette", "segment"):
            modes = [m for m in self.modes if m.startswith(kind+"-")]
            if kind == "segment":
                modes = [m for m in self.modes if not m.startswith("rgb-")]
            if not modes:
                continue
            try:
                if kind == "segment" and self.paired:
                    self.segmenter = PersonSegmenter(self.cfg["pose"])
                    stack.callback(self.segmenter.close)
                    continue
                if kind+"-baseline" in modes:
                    pipe = FallDetectionPipeline(self.cfg, legacy=True)
                    stack.callback(pipe.close)
                    self.baselines[kind] = pipe
                    model = pipe.pose
                else:
                    model = MediaPipePoseEstimator(self.cfg["pose"])
                    stack.callback(model.close)
                if model.mode != "tasks":
                    raise InvalidTrial("MediaPipe Tasks VIDEO required.")
                self.estimators[kind] = model
            except Exception as exc:
                for mode in modes:
                    self.errors[mode] = failure(exc)
        for mode in self.modes:
            if mode == "native":
                self.rules[mode] = Native(self.params["mask-v1"])
            elif mode.endswith("-pose"):
                self.rules[mode] = Temporal(self.params["pose-v2"])

    def pose_pass(
        self, kind: str, image: np.ndarray, t: float, segmentation: float | None,
        mask_available: bool | None = None,
    ) -> None:
        modes = [m for m in self.modes if m.startswith(kind+"-") and m not in self.errors]
        if not modes:
            return
        try:
            pose, inference = infer(self.estimators[kind], image, t)
            # MediaPipe may extrapolate a pose onto black input from its video tracker.
            predicted_without_mask = mask_available is False and pose.found
            if mask_available is False:
                pose = PoseResult()
        except Exception as exc:
            for mode in modes:
                self.errors[mode] = failure(exc)
            return
        h, w = image.shape[:2]
        for mode in modes:
            try:
                if mode.endswith("-baseline"):
                    item = baseline(self.baselines[kind], pose, image.shape, t)
                else:
                    start = time.perf_counter()
                    obs = pose_features(pose, w, h, self.params["pose-v2"])
                    item = decide(self.rules[mode], obs, t, elapsed(start))
                available = pose.found
                if mask_available is False:
                    item["reason"] = "empty mask"
                    item["extrapolated"] = predicted_without_mask
                item.update(pose_ms=inference, segmentation_ms=segmentation, pose_available=available)
                self.frames[mode].append(item)
            except Exception as exc:
                self.errors[mode] = failure(exc)

    def process(self, image: np.ndarray, t: float, row: dict) -> None:
        self.pose_pass("rgb", image, t, None)
        affected = [m for m in self.modes if not m.startswith("rgb-") and m not in self.errors]
        if not affected:
            return
        try:
            start = time.perf_counter()
            if self.paired:
                generated = self.segmenter.probabilities(image, t)
            else:
                generated = self.estimators["segment"].process(image, t).segmentation_mask
            mask = np.zeros(image.shape[:2], np.uint8) if generated is None else (
                generated >= self.threshold).astype(np.uint8)
            if mask.shape != image.shape[:2]:
                raise InvalidTrial("Mask dimensions changed.")
            available = bool(mask.any())
            row["empty_masks"] += int(not available)
            segmentation = elapsed(start)
        except Exception as exc:
            for mode in affected:
                self.errors[mode] = "Segmentation failed. " + failure(exc)
            return
        if "native" in affected:
            try:
                item = self.rules["native"].step(mask, t)
                item.update(segmentation_ms=segmentation, pose_ms=None)
                self.frames["native"].append(item)
            except Exception as exc:
                self.errors["native"] = failure(exc)
        if any(m.startswith("silhouette-") for m in affected):
            self.pose_pass(
                "silhouette", cv2.cvtColor(mask*255, cv2.COLOR_GRAY2BGR), t, segmentation, available
            )
        for mode in affected:
            if mode not in self.errors:
                self.frames[mode][-1]["mask_available"] = available

    def run(self, content: bytes, row: dict, check) -> None:
        width = self.cfg["processing"]["target_width"]
        with ExitStack() as stack:
            self.open(stack)
            for t, image in originals(content, row["filename"]):
                check()
                h, w = image.shape[:2]
                if w > width:
                    image = cv2.resize(image, (width, max(1, int(h*width/w))), interpolation=cv2.INTER_AREA)
                if row["frames"]:
                    row["interval_ms"] = t*1000 - row["last_ms"]
                row.update(width=image.shape[1], height=image.shape[0], last_ms=t*1000)
                self.process(image, t, row)
                for mode, frames in self.frames.items():
                    if mode in self.errors:
                        continue
                    last = frames[-1]
                    last.update(experiment_id=self.experiment_id, timestamp_ms=t*1000, frame_index=row["frames"],
                                previous_state=frames[-2]["state"] if len(frames) > 1 else "")
                row["frames"] += 1
        if not row["frames"]:
            raise InvalidTrial("No decoded video frames.")
        row["duration_ms"] = row["last_ms"] + row.get("interval_ms", 0)
        if any(row[k] is not None and row[k] > row["duration_ms"] for k in ("onset_ms", "end_ms")):
            raise InvalidTrial("Annotation exceeds decoded timeline.")


def prediction(row: dict, name: str, frames: list, error: str) -> dict:
    result = dict(row, configuration=name, detector=MODES[name], status="failed", error=error)
    if error:
        result["failure_stage"] = "input" if row["error"] else "detector"
        return result
    alerts = [f["timestamp_ms"] for f in frames if f["confirmed_now"]]
    truth = row["ground_truth"] == "fall"
    onset = row["onset_ms"]
    after = next((a for a in alerts if onset is not None and a >= onset), None)
    scores = [f["score"] for f in frames if f["score"] is not None]
    result.update(status="completed", prediction="fall" if alerts else "non-fall",
                  classification=("T" if truth == bool(alerts) else "F")+("P" if alerts else "N"),
                  alerts=len(alerts), first_alert_ms=alerts[0] if alerts else None,
                  delay_ms=after-onset if after is not None else None,
                  early_alert=bool(alerts and onset is not None and alerts[0] < onset),
                  alert_times_ms="|".join(str(a) for a in alerts),
                  max_score=max(scores, default=None), tracking_success=fmean(f["valid"] for f in frames),
                  unavailable_frames=sum(not f["valid"] for f in frames),
                  tracking_status="absent" if not any(f["valid"] for f in frames) else (
                      "partial" if not all(f["valid"] for f in frames) else "available"),
                  pose_rate=fmean(f["pose_available"] for f in frames) if name != "native" else None,
                  mask_rate=fmean(f["mask_available"] for f in frames) if not name.startswith("rgb-") else None,
                  uncertain_frames=sum(f["reason"] in ("ambiguous orientation", "transient or uncertain posture",
                                       "insufficient transition evidence") for f in frames),
                  review_intent=bool(alerts and MODES[name] != "baseline-v1"))
    result["alert_outcome"] = "alert" if alerts else "no_alert"
    result["event_review"] = (
        "early alert" if result["early_alert"] else
        "tracking loss" if result["unavailable_frames"] else
        "review deliberate descent" if result["review_intent"] else ""
    )
    for key in ("segmentation_ms", "pose_ms", "feature_ms", "decision_ms"):
        values = [f[key] for f in frames if f[key] is not None]
        result[key] = fmean(values) if values else None
    return result


class Study(Experiment):
    automated = True
    exports = ("comparison_results.csv", "comparison_frame_metrics.csv",
               "comparison_summary.csv", "experiment_config.json", "comparison.zip", "plots.zip")

    def __init__(self, owner, rows, options, cfg, expiry):
        super().__init__(owner, rows, None, cfg, expiry)
        if options and options.get("rq2"):
            self.exports = (
                "rq2_comparison_results.csv", "rq2_comparison_summary.csv",
                "rq2_frame_metrics.csv", "rq2_experiment_config.json", "rq2_comparison.zip", "plots.zip",
            )
        self.chunks = []
        self.measurements = []
        if options and options.get("rq2") and "device" in options:
            self.exports += ("device_performance.csv",)
        self.used = 0
        self.message = "Ready for automated detector comparison"

    def snapshot(self) -> dict:
        with self.lock:
            extra = {}
            if "device" in self.settings:
                detection = self.settings["runtime"]["detection"]
                extra["device"] = self.settings["device"]
                if self.phase == "complete":
                    extra["measurements"] = self.measurements
                else:
                    history = self.settings["development"] if self.settings["role"] == "evaluation" else {}
                    extra["local"] = dict(
                        pose={k: v for k, v in detection["pose"].items() if k != "model_path"},
                        width=detection["processing"]["target_width"],
                        rules=self.settings["thresholds"]["pose-v2"],
                        excluded=history.get("hashes", []),
                    )
            return dict(super().snapshot(), study=True, rq2=self.settings.get("rq2", False), modes=self.settings["modes"],
                        role=self.settings["role"], exports=self.exports, **extra)

    def release(self) -> None:
        self.signer = None
        self.chunks.clear()
        self.measurements.clear()
        self.settings.clear()
        super().release()

    def collect(self, stream: io.BytesIO, row: dict, cfg: dict) -> None:
        from .device_metrics import read_measurements

        with stream:
            row = dict(row)
            # Clip owns the numeric results. Only Clip.run opens server-side trackers.
            clip = Clip(self.settings["modes"], self.settings, cfg)
            runs = read_measurements(stream, row, clip, self)
        self.record(row, clip, runs)

    def convert(self, stream: io.BytesIO, row: dict, cfg: dict) -> None:
        with stream:
            content = stream.getvalue()
            row = dict(row)
            clip = Clip(self.settings["modes"], self.settings, cfg)
            try:
                self.identify(row, hashlib.sha256(content).hexdigest())
                clip.run(content, row, self.check)
            except Cancelled:
                raise
            except Exception as exc:
                row["error"] = failure(exc)
            del content
        self.record(row, clip, [])

    def identify(self, row: dict, digest: str) -> None:
        duplicate = digest in self.settings["development"].get("hashes", [])
        duplicate |= any(other.get("sha256") == digest for other in self.rows[:self.done])
        row.update(sha256=digest, duplicate_bytes=duplicate)
        if duplicate and self.settings["role"] == "evaluation":
            raise InvalidTrial("Duplicate clip or development overlap. Excluded before inference.")

    def record(self, row: dict, clip: Clip, runs: list) -> None:
        from .study_report import pack_frames

        results = []
        chunks = []
        size = 0
        for mode, frames in clip.frames.items():
            self.check()
            error = row["error"] or clip.errors.get(mode, "")
            results.append(prediction(row, mode, frames, error))
            if frames:
                packed, length = pack_frames(row["video_id"], mode, frames)
                chunks.append(packed)
                size += length
        # Bound uncompressed CSV size so an export cannot amplify compressed memory use.
        if self.used + size > LIMIT // 2:
            raise InvalidTrial("Numeric results exceed memory limit. Use a smaller batch.")
        with self.lock:
            self.check()
            self.rows[self.done] = row
            self.measurements.extend(runs)
            self.predictions.extend(results)
            self.chunks.extend(chunks)
            self.used += size
            self.advance()
            self.message = f"Processed {self.done} of {self.total} clips"
            if self.done == self.total:
                if self.settings.get("rq2"):
                    from .study_report import rq2_report

                    self.summary, self.predictions = rq2_report(self.predictions, self.settings["modes"])
                    if "device" in self.settings:
                        from .device_metrics import include_metrics

                        include_metrics(self.predictions, self.measurements, self.settings["device"])
                    contrast = self.summary[-1]
                    contrast["dataset_role"] = self.settings["role"]
                    if self.settings["role"] != "evaluation":
                        contrast["evidence"] = "Inconclusive evidence for held-out performance. Descriptive results only."
                else:
                    self.summary = report(self.predictions, self.settings["modes"])
                self.settings["clips"] = self.rows
                self.settings["attempt_summary"] = self.summary
                if self.settings["role"] == "development":
                    self.settings["lock"] = lock_settings(self.settings, self.rows, self.summary, self.signer)
                self.phase = "complete"
                self.message = self.settings["role"].capitalize()+" comparison complete"

    def archive(self, name: str) -> bytes:
        return archive(self, name)
