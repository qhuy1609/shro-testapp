"""Versioned Testing Mode inputs and development/evaluation boundary."""

import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

import cv2
from itsdangerous import BadData, URLSafeSerializer

from .pose import person_mask_path
from .research import META, InvalidTrial, configuration, metadata
from .temporal import DEFAULTS

MODES = {
    "rgb-baseline": "baseline-v1", "silhouette-baseline": "baseline-v1",
    "rgb-pose": "pose-v2", "silhouette-pose": "pose-v2", "native": "mask-v1",
}
FIELDS = ("filename", "ground_truth", *META, "onset_ms", "end_ms")
GROUPS = ("participant_id", "recording_id")


def thresholds(values: dict) -> dict:
    if not isinstance(values, dict) or values.keys() - DEFAULTS.keys():
        raise InvalidTrial("Unknown threshold.")
    settings = {**DEFAULTS, **values}
    for key, default in DEFAULTS.items():
        value = settings[key]
        items = value if isinstance(default, list) else [value]
        size = len(default) if isinstance(default, list) else 1
        if not isinstance(items, list) or len(items) != size or any(
            type(x) not in (float, int) or not 0 <= x <= 10000 for x in items
        ):
            raise InvalidTrial(f"Invalid numeric values for {key}.")
        if size == 2 and items[0] >= items[1]:
            raise InvalidTrial(f"Use increasing limits for {key}.")
    if settings["angle"][1] > 90 or settings["upright_angle"] > settings["angle"][0]:
        raise InvalidTrial("Check upright and horizontal angle bounds.")
    if settings["loss"][1] > 1:
        raise InvalidTrial("Relative height loss cannot exceed one.")
    if not math.isclose(sum(settings["weights"]), 1.0):
        raise InvalidTrial("Weights must sum to one.")
    for key in ("visibility", "min_height", "mask_min", "mask_max", "anisotropy",
                "head_weight", "gate", "shape_change"):
        if settings[key] > 1:
            raise InvalidTrial(f"{key} must be at most one.")
    for key in ("smoothing", "gap", "reference", "arm", "fast_hold", "slow_hold",
                "recover", "min_height", "mask_min", "gate", "fast_drop", "slow_drop",
                "speed", "fast_window", "slow_window", "upright_ratio", "shape_change"):
        if settings[key] <= 0:
            raise InvalidTrial(f"{key} must be positive.")
    if settings["mask_min"] >= settings["mask_max"] or settings["reference"] < settings["arm"]:
        raise InvalidTrial("Check mask bounds and upright reference duration.")
    if settings["fast_window"] > settings["slow_window"] or settings["fast_hold"] > settings["slow_hold"]:
        raise InvalidTrial("Rapid windows and holds must not exceed slow ones.")
    return settings


def study_rows(items: list, role: str) -> list:
    if not isinstance(items, list) or not 1 <= len(items) <= 100:
        raise InvalidTrial("Choose 1 to 100 videos.")
    rows = []
    names = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict) or any(
            k not in (*FIELDS, "recording_id", "source_dataset") or not isinstance(v, str)
            or len(v) > 240 for k, v in item.items()
        ):
            raise InvalidTrial("Use the detector manifest and short text fields.")
        row = metadata({k: v for k, v in item.items() if k in FIELDS})
        for key in ("recording_id", "source_dataset"):
            row[key] = item.get(key, "").strip()
        if role != "exploratory" and not any(row[k] for k in GROUPS):
            raise InvalidTrial("Supply a participant or recording ID for each clip.")
        name = row["filename"].casefold()
        if name in names:
            raise InvalidTrial("Duplicate filename.")
        names.add(name)
        rows.append(dict(row, video_id=f"V{index+1:04d}", frames=0, empty_masks=0, error=""))
    if role != "exploratory" and not any(all(row[k] for row in rows) for k in GROUPS):
        raise InvalidTrial("Use one consistent grouping field for the entire batch.")
    return rows


def prepare_study(body: dict, cfg: dict, secret: str) -> tuple[list, dict]:
    role = body.get("role", "exploratory")
    if not isinstance(role, str) or role not in ("development", "exploratory", "evaluation"):
        raise InvalidTrial("Choose a dataset role.")
    rows = study_rows(body.get("clips"), role)
    if cfg["person_detector"]["use_yolo"]:
        raise InvalidTrial("Disable YOLO for matched full-frame evaluation.")
    source = hashlib.sha256()
    for module in ("temporal", "study_config", "study", "study_report", "comparison_data",
                   "comparison_metrics", "detector_comparison"):
        source.update(Path(__file__).with_name(module+".py").read_bytes())
    runtime = configuration(cfg)
    runtime.update(opencv=cv2.__version__, experiment_source_sha256=source.hexdigest())
    rq2 = body.get("mode") == "rq2"
    expected = ["rgb-pose", "silhouette-pose"]
    modes = body.get("modes", expected if rq2 else None)
    if rq2 and any(key in body for key in ("options", "split", "training")):
        raise InvalidTrial("Use only the matched recording inputs and shared pose profile.")
    if rq2 and modes != expected:
        raise InvalidTrial("Comparison requires the matched RGB and silhouette pose pair.")
    if not isinstance(modes, list) or not modes or any(
        not isinstance(mode, str) or mode not in MODES for mode in modes
    ) or len(set(modes)) != len(modes):
        raise InvalidTrial("Select distinct detector configurations.")
    params = body.get("thresholds", {})
    if not isinstance(params, dict) or params.keys() - {"pose-v2", "mask-v1"}:
        raise InvalidTrial("Invalid detector settings.")
    if role != "development" and params:
        raise InvalidTrial("Edit thresholds on development data only.")
    if rq2 and params.keys() - {"pose-v2"}:
        raise InvalidTrial("Comparison accepts one shared pose settings object.")
    if rq2:
        rules = {"pose-v2": thresholds(params.get("pose-v2", cfg.get("pose_v2", DEFAULTS)))}
        mask_path = person_mask_path(cfg["pose"])
        runtime["segmentation_model"] = dict(
            name=mask_path.name,
            sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest() if mask_path.is_file() else None,
        )
    else:
        rules = {name: thresholds(params.get(name, {})) for name in ("pose-v2", "mask-v1")}
    signer = study_signer(secret)
    if "device" in body:
        from .device_metrics import device_settings

        if not rq2:
            raise InvalidTrial("Select the paired comparison for device measurements.")
        device = device_settings(body["device"])
        runtime["execution"] = "Browser MediaPipe VIDEO, Pose v2"
        runtime["detection"]["pose"]["output_segmentation_masks"] = False
        runtime["browser_packages"] = json.loads(
            (Path(__file__).parents[2] / "package.json").read_text(encoding="utf-8")
        )["dependencies"]
        runtime["browser_source"] = hashlib.sha256(b"".join(
            (Path(__file__).parents[2] / "static" / name).read_bytes()
            for name in ("temporal.mjs", "pose-runtime.mjs", "comparison-worker.mjs")
        )).hexdigest()
    prior = {}
    if role == "exploratory" and body.get("lock"):
        raise InvalidTrial("Development locks require a grouped experiment.")
    if body.get("lock"):
        if not isinstance(body["lock"], str):
            raise InvalidTrial("Invalid settings lock.")
        try:
            prior = signer.loads(body["lock"])
        except BadData:
            raise InvalidTrial("Invalid lock. Use the original Flask installation and secret.") from None
        if rq2 and (prior.get("modes") != expected or set(prior.get("thresholds", {})) != {"pose-v2"}):
            raise InvalidTrial("This development lock uses a different protocol.")
        if rq2:
            runtime["detection"]["fall_logic"] = prior["thresholds"]["pose-v2"]
            runtime["detection"]["weights"] = prior["thresholds"]["pose-v2"]["weights"]
        if prior["runtime"] != runtime:
            raise InvalidTrial("Detector source, environment or model differs from development.")
    if role == "development" and prior:
        if not any(all(row[k] for row in rows) and prior.get("complete_"+k) for k in GROUPS):
            raise InvalidTrial("Retain one complete grouping field across development attempts.")
    if role == "evaluation":
        if not prior or body.get("unseen") is not True:
            raise InvalidTrial("Import a development lock and confirm previously unseen footage.")
        if modes != prior["modes"]:
            raise InvalidTrial("Use the locked detector selection.")
        rules = prior["thresholds"]
        for key in GROUPS:
            if any(row[key].casefold() in prior[key] for row in rows):
                raise InvalidTrial(f"Development overlap in {key}.")
        if not any(all(row[k] for row in rows) and prior.get("complete_"+k) for k in GROUPS):
            raise InvalidTrial("Use a common complete grouping field across both datasets.")
    settings = dict(role=role, modes=modes, versions={m: MODES[m] for m in modes},
                    thresholds=rules, runtime=runtime, unseen_attested=role == "evaluation",
                    development=prior, segmentation="MediaPipe RGB mask threshold, full frame",
                    sampling="Every decoded frame, relative PTS seconds, strictly increasing rounded ms")
    settings["duration"] = "Last relative PTS plus last frame interval. Single frame has zero exposure."
    settings["latency"] = "Mean milliseconds per frame. Shared stages are counted once per mode."
    settings["classification"] = "Any confirmation per clip, including early alerts. Failures excluded."
    settings["score"] = "Weighted evidence, uncalibrated. All initial thresholds are hypotheses."
    if rq2:
        runtime["detection"]["fall_logic"] = rules["pose-v2"]
        runtime["detection"]["weights"] = rules["pose-v2"]["weights"]
        settings.update(
            rq2=True,
            representation_ids={"rgb-pose": "Full RGB", "silhouette-pose": "Silhouette-only"},
            paired_denominator="Both branches completed. No tracking still counts as a completed observation.",
            binary_mask_threshold=cfg["pose"]["segmentation_threshold"],
            calibration_policy="One signed pose profile shared across both representations",
            question="Does silhouette-only input cause significant accuracy loss vs. full RGB?",
            hypothesis="<10% drop in accuracy.",
            primary_metric="relative_drop_percent = 100 * (rgb_accuracy - silhouette_accuracy) / rgb_accuracy",
            input_order=["Full RGB", "Silhouette-only"],
            silhouette_input="MediaPipe Image Segmenter, full-frame person mask, 0 or 255 replicated across channels",
            inference="Identical pose-v2 thresholds and separate MediaPipe VIDEO trackers per clip",
            bootstrap="95% paired cluster percentile interval, 2000 draws, seed 315",
        )
    else:
        settings["baseline"] = "baseline-v1"
    settings["pose"] = "Independent MediaPipe VIDEO instances per representation"
    settings["paired_seed"] = 315
    settings["browser_rules"] = "static/temporal.mjs"
    settings["dependencies"] = {name: version(name) for name in ("Flask", "itsdangerous", "av", "numpy")}
    settings["units"] = {
        "angle": "degrees from image vertical",
        "position": "pixels from image top, positive down",
        "drop": "upright heights",
        "velocity": "upright heights per second",
        "angle_rate": "degrees per second",
        "persistence": "seconds",
        "score": "weighted evidence from 0 to 1",
    }
    if "device" in body:
        settings["device"] = device
        settings["input_order"] = "Sequential, RGB first on odd repetitions, silhouette first on even"
        settings["timing"] = "Unpaced decode through decision. Setup and blank warm-up excluded."
        settings["accuracy_sample"] = "First repetition only"
        settings["run_statistics"] = "Each pass has its own median and P95. Paired rows use medians of run values."
        settings["source_fps"] = "Mean rate from presentation timestamps, (frames - 1) / last relative seconds"
        settings["pose_time"] = "Final pose inference per frame. Median and nearest-rank P95 per run."
        settings["silhouette_time"] = "Mean milliseconds for mask inference, thresholding and binary rendering"
        settings["effective_fps"] = "Frames divided by batch seconds including decode. Measure live camera separately."
    return rows, settings


def study_signer(secret: str) -> URLSafeSerializer:
    return URLSafeSerializer(secret, salt="detector-development-v1")


def lock_settings(settings: dict, rows: list, summary: list, signer: URLSafeSerializer) -> str:
    history = settings["development"]
    record = dict(runtime=settings["runtime"], thresholds=settings["thresholds"],
                  modes=settings["modes"], attempts=history.get("attempts", []) + [
                      dict(id=settings["experiment_id"], thresholds=settings["thresholds"],
                           modes=settings["modes"], summary=summary, clips=rows)])
    for key in GROUPS:
        record[key] = sorted(set(history.get(key, [])) | {r[key].casefold() for r in rows if r[key]})
        record["complete_"+key] = history.get("complete_"+key, True) and all(r[key] for r in rows)
    record["hashes"] = sorted(set(history.get("hashes", [])) | {r["sha256"] for r in rows})
    return signer.dumps(record)
