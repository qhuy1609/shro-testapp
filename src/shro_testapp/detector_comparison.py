"""Full-frame, paired evaluation with independent temporal detector state."""

import io
import time
import zlib
from contextlib import closing

import cv2
import numpy as np

from .comparison_data import LIMIT, decode
from .comparison_web import Experiment
from .pipeline import FallDetectionPipeline
from .pose import MediaPipePoseEstimator
from .research import Cancelled, InvalidTrial, classify, csv_bytes, frame_row, metadata, ratio, summary


def testing_rows(items):
    if not isinstance(items, list) or not 1 <= len(items) <= 100:
        raise InvalidTrial("Choose 1 to 100 labelled testing clips.")
    rows = []
    names = set()
    for index, item in enumerate(items):
        row = metadata(item)
        name = row["filename"].casefold()
        if name in names:
            raise InvalidTrial("Use unique filenames.")
        names.add(name)
        rows.append(dict(video_id=f"V{index + 1:04d}", filename=row["filename"],
                         ground_truth=row["ground_truth"], frames=0, empty_masks=0, error=""))
    return rows


def originals(content, name):
    previous = None
    for frame in decode(io.BytesIO(content), name):
        pts = frame.pts * frame.time_base
        if previous is None:
            origin = pts
            shape = (frame.height, frame.width)
        if shape != (frame.height, frame.width):
            raise InvalidTrial("Frame dimensions changed.")
        timestamp = float(pts - origin)
        if previous is not None and round(timestamp * 1000) <= round(previous * 1000):
            raise InvalidTrial("Timestamps must increase at millisecond precision.")
        previous = timestamp
        yield timestamp, frame.to_ndarray(format="bgr24")


def generate(content, name, cfg, check, budget):
    from research.prepare_silhouettes import binary_mask

    masks = []
    used = len(content)
    empty = 0
    if used > budget:
        raise InvalidTrial("Workspace memory limit exceeded. Use fewer clips.")
    check()
    with closing(MediaPipePoseEstimator(cfg["pose"])) as estimator:
        if estimator.mode != "tasks":
            raise InvalidTrial("Requires MediaPipe Tasks VIDEO mode.")
        for timestamp, image in originals(content, name):
            check()
            pose = estimator.process(image, timestamp)
            mask = binary_mask(pose, image.shape[:2], cfg["pose"]["segmentation_threshold"])
            empty += int(not mask.any())
            packed = zlib.compress(np.packbits(mask).tobytes(), 1)
            used += len(packed) + 256
            if used > budget:
                raise InvalidTrial("Workspace memory limit exceeded. Use fewer clips.")
            masks.append((timestamp, packed))
    if not masks:
        raise InvalidTrial("No decoded frames.")
    return dict(content=content, masks=masks, shape=image.shape[:2], bytes=used, empty=empty)


def inputs(pair, name, kind):
    if kind == "rgb":
        index = -1
        source = originals(pair["content"], name)
        for index, (timestamp, image) in enumerate(source):
            if "masks" not in pair:
                yield timestamp, image
                continue
            if index >= len(pair["masks"]):
                raise InvalidTrial("RGB frame count changed.")
            expected = pair["masks"][index][0]
            if timestamp != expected or image.shape[:2] != pair["shape"]:
                raise InvalidTrial("RGB frame timeline or dimensions changed.")
            yield timestamp, image
        if "masks" in pair and index + 1 != len(pair["masks"]):
            raise InvalidTrial("RGB frame count changed.")
    else:
        height, width = pair["shape"]
        for timestamp, packed in pair["masks"]:
            bits = np.frombuffer(zlib.decompress(packed), dtype=np.uint8)
            mask = np.unpackbits(bits, count=height * width).reshape(height, width)
            yield timestamp, cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR)


def detect(pair, row, kind, cfg, check):
    frames = []
    start = time.perf_counter()
    with closing(FallDetectionPipeline(cfg)) as pipeline:
        if pipeline.pose.mode != "tasks" or pipeline.person.enabled != cfg["person_detector"]["use_yolo"]:
            raise InvalidTrial("Configured detector unavailable.")
        for timestamp, image in inputs(pair, row["filename"], kind):
            check()
            result = pipeline.process(image, timestamp=timestamp)
            frames.append(frame_row(row["video_id"], len(frames), result, result.inference_ms))
    if not frames:
        raise InvalidTrial("No decoded frames.")
    trial = dict(trial_id=row["video_id"], ground_truth=row["ground_truth"], onset_ms=None)
    classify(trial, frames, None, time.perf_counter() - start)
    return trial


def failure(exc):
    return str(exc) if isinstance(exc, InvalidTrial) else f"{type(exc).__name__}: check video and detector installation."


def metrics(rows):
    matched = [r for r in rows if r["paired"]]
    output = []
    for kind in ("rgb", "silhouette"):
        trials = [dict(status="completed", trial_id=r["video_id"], delay_ms=None,
                       classification=r[kind + "_classification"]) for r in matched]
        scores = summary(trials, [])
        tracked = sum(r[kind + "_pose_frames"] for r in matched)
        output.append(dict(
            input=kind, selected=len(rows), paired=len(matched), excluded=len(rows)-len(matched),
            failures=sum(bool(r[kind + "_error"]) for r in rows),
            **{k: scores[k] for k in ("TP", "FN", "FP", "TN", "accuracy", "precision",
                                      "sensitivity", "specificity", "f1")},
            pose_success_rate=ratio(tracked, sum(r["frames"] for r in matched)),
        ))
    rgb, silhouette = (m["accuracy"] for m in output)
    for item in output:
        item["rgb_minus_silhouette_pp"] = None if rgb is None else 100 * (rgb - silhouette)
    return output


class DetectorExperiment(Experiment):
    exports = ("detector_pairs.csv", "detector_metrics.csv")

    def convert(self, stream, row, cfg):
        remaining = LIMIT - sum(p["bytes"] for p in self.pairs.values())
        content = stream.getvalue()
        try:
            pair = generate(content, row["filename"], cfg, self.check, remaining)
            self.check()
        except Cancelled:
            raise
        except Exception as exc:
            self.check()
            row["error"] = failure(exc)
            if len(content) <= remaining:
                # A failed mask generator must not suppress a usable RGB evaluation.
                self.pairs[row["video_id"]] = dict(content=content, bytes=len(content))
        else:
            self.pairs[row["video_id"]] = pair
            row.update(frames=len(pair["masks"]), empty_masks=pair["empty"])
        with self.lock:
            self.advance()
            self.message = f"Prepared {self.done} of {self.total} clips"
            if self.done == self.total:
                self.phase = "review"
                self.message = "Silhouette generation finished"

    def evaluate(self, cfg):
        for row in self.rows[self.done:]:
            self.check()
            key = row["video_id"]
            pair = self.pairs.get(key)
            result = dict(row)
            for kind in ("rgb", "silhouette"):
                self.message = f"Evaluating {key} - {kind}"
                result.update({kind + "_" + field: None for field in
                               ("prediction", "classification", "pose_frames", "pose_rate", "first_alert_ms")})
                result[kind + "_error"] = ""
                if pair is None or (kind == "silhouette" and row["error"]):
                    result[kind + "_error"] = row["error"]
                    continue
                try:
                    trial = detect(pair, row, kind, cfg, self.check)
                    result[kind + "_prediction"] = trial["predicted_label"]
                    result[kind + "_classification"] = trial["classification"]
                    result[kind + "_pose_frames"] = round(trial["pose_success_rate"] * trial["frame_count"])
                    result[kind + "_pose_rate"] = trial["pose_success_rate"]
                    result[kind + "_first_alert_ms"] = trial["first_alert_ms"]
                except Cancelled:
                    raise
                except Exception as exc:
                    result[kind + "_error"] = failure(exc)
            result["paired"] = not (result["rgb_error"] or result["silhouette_error"])
            with self.lock:
                self.check()
                self.predictions.append(result)
                self.pairs.pop(key, None)
                self.advance()
        with self.lock:
            self.summary = metrics(self.predictions)
            self.phase = "complete"
            self.message = "Comparison complete"

    def archive(self, name):
        rows = self.predictions if name == self.exports[0] else self.summary
        return csv_bytes(rows[0].keys(), rows)
