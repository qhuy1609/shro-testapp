"""Cross-check the on-device classifier against the server's reference decisions."""
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from shro_testapp.models import FallObservation
from shro_testapp.state_machine import FallStateMachine, LogicConfig


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for browser logic")
def test_device_decisions_match_server():
    config = LogicConfig()
    machine = FallStateMachine(config)
    timeline = [
        FallObservation(0, False),
        FallObservation(0.1, True, 1, 5, 0.4, 0.5, 0),
        FallObservation(0.2, True, 1, 82, 1.5, 0.8, 0.9),
        FallObservation(0.4, True, 1, 5, 0.4, 0.5, 0),
        FallObservation(0.6, True, 1, 82, 1.5, 0.8, 0.9),
        FallObservation(1, False),
        FallObservation(1.4, True, 1, 82, 1.5, 0.8, 0),
        FallObservation(1.6, True, 1, 82, 1.5, 0.8, 0),
        FallObservation(2, True, 1, 5, 0.4, 0.5, 0),
        FallObservation(3.6, True, 1, 5, 0.4, 0.5, 0),
        FallObservation(4, True, 1, 82, 1.5, 0.8, 0),
        FallObservation(5, True, 1, 82, 1.5, 0.8, 0),
        FallObservation(14, True, 1, 82, 1.5, 0.8, 0),
    ]
    script = """
        import {FallDetector, observe} from './static/fall-logic.mjs';
        import {readFileSync} from 'node:fs';
        import assert from 'node:assert/strict';
        const {settings, frames} = JSON.parse(readFileSync(0, 'utf8'));
        const machine = new FallDetector(settings);
        const points = Array.from({length: 33}, () => ({x: .5, y: .75, visibility: 1}));
        points[11].x = points[12].x = .25;
        const obs = observe(points, 3, 2, [0,1,1,0,0,0], .55, 1, {timestamp: .5, hip_y_norm: .5});
        assert.equal(obs.torso_angle_deg, 90);
        assert.equal(obs.aspect_ratio, 2);
        assert.equal(obs.downward_velocity, .5);
        console.log(JSON.stringify(frames.map(frame => machine.update(frame))));
    """
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=Path(__file__).resolve().parents[1],
        input=json.dumps({"settings": asdict(config), "frames": [asdict(f) for f in timeline]}),
        capture_output=True, text=True, check=True,
    )
    for frame, actual in zip(timeline, json.loads(result.stdout), strict=True):
        expected = machine.update(frame)
        assert actual["state"] == expected.state.value
        assert actual["score"] == pytest.approx(expected.score)
        assert actual["confirmed_now"] == expected.confirmed_now
