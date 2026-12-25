"""Clip-level paired evaluation. Seeds never multiply the independent group count."""

from collections import defaultdict
from statistics import fmean

import numpy as np

from research.evaluate_predictions import binary_counts

MODES = ("rgb", "silhouette")
MIN_GROUPS = 10
REPEATS = 2000


def divide(a, b):
    return a / b if b else None


def threshold(y, scores):
    # Maximum balanced accuracy, ties nearest 0.5, then higher threshold.
    if set(y) != {0, 1}:
        raise ValueError("Validation requires both classes.")

    def key(t):
        tn, fp, fn, tp = binary_counts(y, np.asarray(scores) >= t)
        return (tp * (tn + fp) + tn * (tp + fn), -abs(t - 0.5), t)

    return max([0.0, 0.5, 1.0, *scores], key=key)


def metrics(rows, mode):
    y = np.array([r["truth"] for r in rows])
    scores = np.array([r[mode + "_probability"] for r in rows])
    tn, fp, fn, tp = binary_counts(y, [r[mode + "_prediction"] for r in rows])
    pos = scores[y == 1]
    neg = scores[y == 0]
    auc = None
    if len(pos) and len(neg):
        delta = pos[:, None] - neg
        auc = float((np.mean(delta > 0) + 0.5 * np.mean(delta == 0)))
    return dict(
        accuracy=(tp + tn) / len(y),
        sensitivity=divide(tp, tp + fn),
        specificity=divide(tn, tn + fp),
        precision=divide(tp, tp + fp),
        f1=divide(2 * tp, 2 * tp + fp + fn),
        false_positive_rate=divide(fp, fp + tn),
        roc_auc=auc,
        latency_ms=fmean(r[mode + "_latency_ms"] for r in rows),
        TP=tp,
        TN=tn,
        FP=fp,
        FN=fn,
    )


def paired_interval(rows, seed):
    # Resample whole clusters, with the same draw for both classifiers.
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["independent_group"]].append(row)
    count = len(by_group)
    if count < MIN_GROUPS:
        return (
            {},
            f"Only {count} independent test groups. At least {MIN_GROUPS} required for descriptive intervals.",
        )
    totals = np.array(
        [
            [len(group)] + [sum(r[m + "_correct"] for r in group) for m in MODES]
            for group in by_group.values()
        ]
    )
    indices = np.random.default_rng(seed).integers(count, size=(REPEATS, count))
    n, a, b = totals[indices].sum(axis=1).T
    intervals = {}
    for key, sample in (("rgb", a / n), ("silhouette", b / n), ("loss_pp", 100 * (a - b) / n)):
        if np.ptp(sample) > 0:
            intervals[key] = np.percentile(sample, [2.5, 97.5]).tolist()
    if (a > 0).all():
        relative = 100 * (a - b) / a
        if np.ptp(relative) > 0:
            intervals["relative_loss_pct"] = np.percentile(relative, [2.5, 97.5]).tolist()
    return (
        intervals,
        "Paired cluster bootstrap. Constant resamples have no interval. Descriptive only.",
    )


def summarize(rows, seed):
    bounds, note = paired_interval(rows, seed)
    results = []
    for group in ("overall", "activity"):
        for value in sorted(
            {r["activity"] or "unspecified" for r in rows} if group == "activity" else {"all"}
        ):
            subset = (
                rows
                if group == "overall"
                else [r for r in rows if (r["activity"] or "unspecified") == value]
            )
            rgb, mask = (metrics(subset, mode) for mode in MODES)
            for key, a in rgb.items():
                b = mask[key]
                rate = key not in ("TP", "TN", "FP", "FN", "latency_ms")
                loss = a - b if a is not None and b is not None else None
                entry = dict(
                    training_seed=seed,
                    group=group,
                    value=value,
                    clips=len(subset),
                    groups=len({r["independent_group"] for r in subset}),
                    metric=key,
                    rgb=a,
                    silhouette=b,
                    absolute_difference=abs(loss) if loss is not None else None,
                    difference=loss,
                    loss_pp=100 * loss if rate and loss is not None else None,
                    relative_loss_pct=divide(100 * loss, a) if loss is not None else None,
                    rgb_low=None,
                    rgb_high=None,
                    silhouette_low=None,
                    silhouette_high=None,
                    loss_pp_low=None,
                    loss_pp_high=None,
                    relative_loss_pct_low=None,
                    relative_loss_pct_high=None,
                    observed_under_10pct=None,
                    limitation="",
                )
                if group == "overall" and key == "accuracy":
                    for field, pair in bounds.items():
                        entry[field + "_low"], entry[field + "_high"] = pair
                    relative = entry["relative_loss_pct"]
                    entry.update(
                        limitation=note,
                        observed_under_10pct=round(relative, 10) < 10
                        if relative is not None
                        else None,
                    )
                results.append(entry)
    return results
