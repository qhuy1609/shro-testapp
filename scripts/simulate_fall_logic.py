from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shro_testapp.models import FallObservation
from shro_testapp.state_machine import FallStateMachine, LogicConfig


def main() -> None:
    logic = FallStateMachine(LogicConfig())
    rows = []
    fps = 15
    for frame in range(90):
        t = frame / fps
        if t < 2.0:
            angle, ratio, hip, velocity = 8.0, 0.42, 0.52, 0.0
        elif t < 2.7:
            p = (t - 2.0) / 0.7
            angle = 8 + 76 * p
            ratio = 0.42 + 1.1 * p
            hip = 0.52 + 0.24 * p
            velocity = 0.75
        else:
            angle, ratio, hip, velocity = 84.0, 1.52, 0.76, 0.0
        obs = FallObservation(t, True, 0.9, angle, ratio, hip, velocity)
        decision = logic.update(obs)
        rows.append([frame, t, angle, ratio, hip, velocity, decision.score, decision.state.value, decision.confirmed_now])
        marker = "  <-- ALERT" if decision.confirmed_now else ""
        print(f"{t:4.2f}s  {decision.state.value:15s} score={decision.score:.2f}{marker}")

    output = ROOT / "instance" / "simulated_fall_trace.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "time_s", "angle_deg", "aspect_ratio", "hip_y", "velocity", "score", "state", "alert"])
        writer.writerows(rows)
    print(f"\nTrace saved to {output}")


if __name__ == "__main__":
    main()
