"""Clip denominators, paired comparisons and image-free research downloads."""

import csv
import io
import json
import zipfile
import zlib
from itertools import combinations

from .comparison_metrics import paired_interval
from .research import csv_bytes, ratio, summary

FRAME_FIELDS = (
    "experiment_id", "video_id", "configuration", "frame_index", "timestamp_ms", "valid", "reason",
    "pose_available", "mask_available", "extrapolated", "confidence", "head_confidence", "fraction",
    "angle", "aspect", "height", "scale", "hip", "hip_y_norm", "head", "centroid_x",
    "centroid", "angle_rate", "loss", "hip_drop", "head_drop", "centroid_drop",
    "hip_velocity", "head_velocity", "centroid_velocity", "downward_velocity", "change",
    "angle_component", "aspect_component", "loss_component", "drop_component",
    "peak_speed", "transition_seconds", "motion_drop", "path", "persistence",
    "previous_state", "state", "confirmed_now",
    "score", "segmentation_ms", "pose_ms", "feature_ms", "decision_ms",
)


def pack_frames(video: str, mode: str, frames: list) -> tuple[bytes, int]:
    records = (dict(f, video_id=video, configuration=mode) for f in frames)
    payload = csv_bytes(FRAME_FIELDS, records).split(b"\n", 1)[1]
    return zlib.compress(payload, 1), len(payload)


def independent_groups(rows: list) -> dict:
    # Link across both fields even if two people share a recording.
    if not any(all(row[k] for row in rows) for k in ("participant_id", "recording_id")):
        return {}
    groups = {}
    for row in rows:
        members = {(key, row[key].casefold()) for key in ("participant_id", "recording_id") if row[key]}
        if row.get("sha256"):
            members.add(("sha256", row["sha256"]))
        if not members:
            return {}
        for existing in groups.values():
            if existing & members:
                members |= existing
        for key in members:
            groups[key] = members
    return {r["video_id"]: min(groups[key, r[key].casefold()])
            for r in rows for key in ("participant_id", "recording_id") if r[key]}


def report(predictions: list, modes: list, *, include_activity: bool = True) -> list:
    result = []
    valid = {}
    for mode in modes:
        trials = [r for r in predictions if r["configuration"] == mode]
        completed = {r["video_id"]: r for r in trials if r["status"] == "completed"}
        valid[mode] = completed
        activities = sorted({r["activity"] for r in trials if r["activity"]}) if include_activity else []
        for activity in ["", *activities]:
            selected = [r for r in trials if not activity or r["activity"] == activity]
            rows = [dict(r, trial_id=r["video_id"]) for r in selected]
            stats = summary(rows, [])
            successes = [r for r in rows if r["status"] == "completed"]
            seconds = sum(r["duration_ms"] for r in successes if r["ground_truth"] == "non-fall") / 1000
            false_alerts = sum(r["alerts"] for r in successes if r["ground_truth"] == "non-fall")
            stats.pop("median_latency_ms", None)
            stats.pop("p95_latency_ms", None)
            recall, specificity = stats["sensitivity"], stats["specificity"]
            stats["balanced_accuracy"] = (
                (recall + specificity) / 2 if recall is not None and specificity is not None else None
            )
            stats["recall"] = recall
            stats["alerts_requiring_review"] = sum(r.get("review_intent", False) for r in successes)
            stats["failed_inputs"] = sum(r.get("failure_stage") == "input" for r in rows)
            stats["failed_detectors"] = sum(r.get("failure_stage") == "detector" for r in rows)
            stats["processing_failure_rate"] = ratio(stats["failed"], len(rows))
            stats.update(kind="activity" if activity else "overall", configuration=mode,
                         activity=activity, selected=len(rows), completion=ratio(len(successes), len(rows)),
                         false_alerts_hour=ratio(false_alerts*3600, seconds),
                         no_alert=sum(not r["alerts"] for r in successes),
                         no_tracking=sum(r["tracking_success"] == 0 for r in successes))
            for key in ("pose_rate", "mask_rate", "tracking_success"):
                available = [r for r in successes if r[key] is not None]
                stats[key] = ratio(sum(r[key]*r["frames"] for r in available),
                                   sum(r["frames"] for r in available))
            for key in ("pose_ms", "segmentation_ms", "feature_ms", "decision_ms"):
                timed = [r for r in successes if r[key] is not None]
                stats[key] = ratio(sum(r[key]*r["frames"] for r in timed), sum(r["frames"] for r in timed))
            stats["zero_pose"] = sum(r["pose_rate"] == 0 for r in successes)
            stats["zero_masks"] = sum(r["mask_rate"] == 0 for r in successes)
            result.append(stats)
    for a, b in combinations(modes, 2):
        common = sorted(valid[a].keys() & valid[b].keys())
        pairs = [(valid[a][k], valid[b][k]) for k in common]
        correct = [(x["classification"].startswith("T"), y["classification"].startswith("T"))
                   for x, y in pairs]
        left = sum(x for x, _ in correct)
        right = sum(y for _, y in correct)
        groups = independent_groups([x for x, _ in pairs])
        samples = [dict(independent_group=groups[k], rgb_correct=x, silhouette_correct=y)
                   for k, (x, y) in zip(common, correct)] if groups else []
        intervals, note = paired_interval(samples, 315)
        low, high = intervals.get("loss_pp", [None, None])
        result.append(dict(kind="paired", configuration=a, comparator=b, paired=len(common),
                           excluded=len(predictions)//len(modes)-len(common),
                           reference_accuracy=ratio(left, len(common)), other_accuracy=ratio(right, len(common)),
                           difference_pp=ratio(100*(left-right), len(common)),
                           relative_reduction_pct=ratio(100*(left-right), left),
                           both_correct=correct.count((True, True)), both_wrong=correct.count((False, False)),
                           reference_only=correct.count((True, False)), other_only=correct.count((False, True)),
                           interval_low_pp=low, interval_high_pp=high, interval_note=note))
    return result


def rq2_report(predictions: list, modes: list) -> tuple[list, list]:
    """Compute both matrices on one intersected set, keeping every attempted file."""
    from .comparison_metrics import MIN_GROUPS

    rgb, silhouette = modes
    indexed = {}
    for item in predictions:
        indexed.setdefault(item["video_id"], {})[item["configuration"]] = item
    pairs = []
    shared = []
    for trials in indexed.values():
        a, b = trials[rgb], trials[silhouette]
        complete = all(r["status"] == "completed" for r in (a, b))
        if complete:
            shared.extend((a, b))
        row = {k: v for k, v in a.items() if k in (
            "video_id", "filename", "ground_truth", "participant_id", "recording_id", "source_dataset",
            "activity", "lighting", "camera_angle", "distance_m", "condition", "notes",
            "onset_ms", "end_ms", "sha256", "frames", "width", "height", "empty_masks",
        )}
        row.update(paired=complete, processing_status="completed" if complete else "incomplete",
                   disagreement=a["prediction"] != b["prediction"] if complete else None)
        for prefix, trial in (("rgb", a), ("silhouette", b)):
            for key in ("prediction", "classification", "first_alert_ms", "delay_ms", "tracking_success",
                        "tracking_status", "failure_stage", "alerts", "max_score", "alert_outcome",
                        "pose_rate", "mask_rate", "status", "error", "unavailable_frames", "early_alert",
                        "segmentation_ms", "pose_ms", "feature_ms", "decision_ms"):
                row[prefix + "_" + key] = trial.get(key)
            row[prefix + "_correct"] = (
                trial["classification"].startswith("T") if trial["status"] == "completed" else None
            )
        pairs.append(row)

    common = [row for row in pairs if row["paired"]]
    details = report(shared, modes, include_activity=False)
    contrast = details[-1]
    contrast["excluded"] = len(pairs) - len(common)
    contrast["submitted"] = len(pairs)
    contrast["paired_fraction"] = ratio(len(common), len(pairs))
    summaries = []
    for mode, label in zip(modes, ("Full RGB", "Silhouette-only")):
        stats = next(r for r in details if r["kind"] == "overall" and r["configuration"] == mode)
        failed = sum(r["status"] != "completed" for r in predictions if r["configuration"] == mode)
        stats.update(representation=label, detector="pose-v2", technical_failures=failed,
                     technical_failure_rate=ratio(failed, len(pairs)), submitted=len(pairs))
        stats["valid_pairs"] = len(common)
        stats["excluded_count"] = len(pairs) - len(common)
        summaries.append(stats)
    rgb_accuracy, silhouette_accuracy = (s["accuracy"] for s in summaries)
    groups = independent_groups(common)
    samples = [dict(independent_group=groups[r["video_id"]], rgb_correct=r["rgb_correct"],
                    silhouette_correct=r["silhouette_correct"]) for r in common] if groups else []
    bounds, note = paired_interval(samples, 315)
    low, high = bounds.get("relative_loss_pct", [None, None])
    loss = contrast["relative_reduction_pct"]
    evidence = "Inconclusive evidence"
    if high is not None and high < 10:
        evidence = "Interval supports a loss below 10%"
    elif low is not None and low >= 10:
        evidence = "Interval supports a loss of at least 10%"
    contrast.update(
        rgb_accuracy=rgb_accuracy, silhouette_accuracy=silhouette_accuracy,
        absolute_drop_pp=contrast["difference_pp"], relative_drop_percent=loss,
        primary_metric="relative_drop_percent", hypothesis="<10% drop in accuracy.",
        observed_below_10=None if loss is None else loss < 10,
        excluded_fraction=ratio(len(pairs)-len(common), len(pairs)),
        groups=len(set(groups.values())), group_minimum=MIN_GROUPS,
        relative_ci_low_percent=low, relative_ci_high_percent=high, evidence=evidence,
        interval_note=note if low is not None or len(set(groups.values())) < MIN_GROUPS else
        "Relative interval unavailable for constant draws or zero resampled RGB accuracy.",
    )
    for item in summaries:
        item.update(
            processing_failure_rate=item["technical_failure_rate"], failed=item["technical_failures"],
            completion=ratio(len(common), len(pairs)), selected=len(pairs),
            tracking_availability=item["tracking_success"],
        )
        coverage = item["tracking_success"]
        item["tracking_failure_rate"] = None if coverage is None else 1 - coverage
    contrast["observed_result"] = (
        "undefined" if loss is None else "below 10%" if loss < 10 else "at least 10%"
    )
    contrast["interval_method"] = "95% paired cluster bootstrap, 2000 resamples"
    contrast["metric_definition"] = "Relative loss = 100 * (accuracy RGB - accuracy silhouette) / accuracy RGB"
    contrast["nominal_threshold_percent"] = 10
    contrast["absolute_drop_formula"] = "100 * (RGB accuracy - silhouette accuracy) percentage points"
    return [*summaries, contrast], pairs


def svg(title: str, marks: list) -> str:
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="820" height="340" '
            'font-family="sans-serif" fill="#173243"><rect width="100%" height="100%" fill="white"/>'
            f'<text x="20" y="28" font-size="18">{title}</text>' + "".join(marks) + "</svg>")


def plots(job, bundle: zipfile.ZipFile) -> None:
    differences = []
    for item in job.summary:
        mode = item.get("representation", item["configuration"])
        if item["kind"] == "overall":
            cells = []
            for i, key in enumerate(("TP", "FN", "FP", "TN")):
                x, y = 50+i%2*360, 60+i//2*120
                color = "#cef0e6" if i in (0, 3) else "#ffe0d6"
                cells.append(f'<rect x="{x}" y="{y}" width="355" height="115" fill="{color}"/>'
                             f'<text x="{x+30}" y="{y+70}" font-size="28">{key} {item[key]}</text>')
            bundle.writestr(f"{mode}-confusion.svg", svg(mode+" / completed clips", cells))
        if item["kind"] == "paired" and not job.settings.get("rq2"):
            delta = item["difference_pp"]
            y = 70+26*len(differences)
            bar = "" if delta is None else (
                f'<rect x="{590+min(0,delta*2)}" y="{y-12}" width="{abs(delta)*2}" height="14" fill="#157a70"/>')
            value = "n/a" if delta is None else f"{delta:+.2f}"
            differences.append(f'<text x="20" y="{y}">{mode} vs {item["comparator"]}  {value}</text>'+bar)
    if not job.settings.get("rq2"):
        differences.append('<path d="M590 45 V315" stroke="#456"/>')
        bundle.writestr("differences.svg", svg("Paired accuracy difference (first minus second, pp)", differences))
    if job.settings.get("rq2"):
        bars = []
        for index, item in enumerate(job.summary[:2]):
            y = 80 + 103 * index
            value = item["accuracy"]
            label = "undefined" if value is None else f"{value:.2%}"
            bars.append(f'<text x="28" y="{y}">{item["representation"]}   {label}</text>')
            if value is not None:
                bars.append(f'<rect x="28" y="{y+12}" width="{value*740}" height="36" fill="#157a70"/>')
        bundle.writestr("rq2_performance.svg", svg("Accuracy on matched recordings", bars))
        return
    for chunk in job.chunks:
        data = list(csv.DictReader(io.StringIO(zlib.decompress(chunk).decode()), fieldnames=FRAME_FIELDS))
        key = data[0]["video_id"]+"-"+data[0]["configuration"]
        duration = max(float(data[-1]["timestamp_ms"]), 1)
        fields = ("score", "angle", "aspect", "loss", "motion_drop", "hip_velocity",
                  "head_velocity", "centroid_velocity", "change")
        for field in fields:
            values = [(float(r["timestamp_ms"]), float(r[field]) if r[field] else None) for r in data]
            visible = [v for _, v in values if v is not None]
            if not visible:
                continue
            low, high = min(0, min(visible)), max(1, max(visible))
            marks = ['<path d="M75 50 V290 H785" stroke="#456" fill="none"/>',
                     f'<text x="5" y="60">{high:.2f}</text><text x="5" y="290">{low:.2f}</text>',
                     f'<text x="75" y="320">0</text><text x="655" y="320">{duration/1000:.3f} s</text>']
            path = []
            move = "M"
            for t, v in values:
                if v is None:
                    move = "M"
                    continue
                path.append(f"{move}{75+710*t/duration:.2f} {290-240*(v-low)/(high-low):.2f}")
                move = "L"
            marks.append(f'<path d="{" ".join(path)}" fill="none" stroke="#157a70" stroke-width="2"/>')
            bundle.writestr(f"{key}-{field}.svg", svg(key+" / "+field, marks))


def archive(job, name: str) -> bytes:
    rq2 = job.settings.get("rq2", False)
    if name in ("experiment_config.json", "rq2_experiment_config.json"):
        return json.dumps(job.settings, indent=2, allow_nan=False).encode()
    if name.endswith(".csv"):
        if name == "device_performance.csv":
            from .device_metrics import RUN_FIELDS

            return csv_bytes(RUN_FIELDS, job.measurements)
        if name in ("comparison_frame_metrics.csv", "rq2_frame_metrics.csv"):
            data = io.BytesIO()
            data.write(csv_bytes(FRAME_FIELDS, []))
            for chunk in job.chunks:
                data.write(zlib.decompress(chunk))
            return data.getvalue()
        rows = job.predictions if name.endswith("_results.csv") else job.summary
        columns = list(dict.fromkeys(k for row in rows for k in row))
        if name == "comparison_results.csv":
            for field in (
                "prediction", "alert_outcome", "classification", "first_alert_ms",
                "max_score", "tracking_success", "delay_ms", "pose_rate", "mask_rate",
                "status", "error",
            ):
                if field not in columns:
                    columns.append(field)
        return csv_bytes(["experiment_id", "role", *columns], (
            dict(row, experiment_id=job.settings["experiment_id"], role=job.settings["role"])
            for row in rows
        ))
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as bundle:
        if name == "plots.zip" or rq2:
            plots(job, bundle)
        if name != "plots.zip":
            for key in job.exports:
                if key.endswith((".csv", ".json")):
                    bundle.writestr(key, archive(job, key))
    return output.getvalue()
