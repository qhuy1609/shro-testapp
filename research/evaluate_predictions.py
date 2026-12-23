from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def binary_counts(y_true, y_pred):
    truth, pred = np.asarray(y_true), np.asarray(y_pred)
    return tuple(int(np.sum((truth == a) & (pred == b))) for a,b in ((0,0),(0,1),(1,0),(1,1)))


def bootstrap_ci(y_true, y_pred, metric, repeats=2000, seed=315):
    rng = np.random.default_rng(seed)
    values = []
    n = len(y_true)
    for _ in range(repeats):
        index = rng.integers(0, n, n)
        values.append(metric(y_true[index], y_pred[index]))
    return np.percentile(values, [2.5, 97.5])


def sensitivity(y_true, y_pred):
    tn, fp, fn, tp = binary_counts(y_true, y_pred)
    return tp / max(1, tp + fn)


def false_alarm_rate(y_true, y_pred):
    tn, fp, fn, tp = binary_counts(y_true, y_pred)
    return fp / max(1, fp + tn)


def main():
    import pandas as pd
    from sklearn.metrics import precision_recall_fscore_support
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path, help="Columns: y_true,y_pred")
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    y_true = frame["y_true"].to_numpy(dtype=int)
    y_pred = frame["y_pred"].to_numpy(dtype=int)
    tn, fp, fn, tp = binary_counts(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    sens_ci = bootstrap_ci(y_true, y_pred, sensitivity)
    far_ci = bootstrap_ci(y_true, y_pred, false_alarm_rate)
    print(f"Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"Sensitivity: {recall:.3f} (95% CI {sens_ci[0]:.3f}-{sens_ci[1]:.3f})")
    print(f"False alarm rate: {false_alarm_rate(y_true, y_pred):.3f} (95% CI {far_ci[0]:.3f}-{far_ci[1]:.3f})")
    print(f"Precision: {precision:.3f}")
    print(f"F1: {f1:.3f}")


if __name__ == "__main__":
    main()
