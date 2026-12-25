"""Browser study boundary and paired clip accounting on synthetic data."""

import csv
import io
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import pytest
from test_research import app, researcher
from test_study import BASE, wait

ROOT = Path(__file__).resolve().parents[1]


def frame(timestamp: int, alert: bool = False) -> dict:
    return dict(timestamp_ms=timestamp, valid=True, pose_available=True,
                confirmed_now=alert, reason="", state="confirmed_fall" if alert else "normal",
                score=.91 if alert else None, pose_ms=3, feature_ms=.2, decision_ms=.1,
                segmentation_ms=None)


def test_device_collection(app, monkeypatch) -> None:
    from kneeguard.study import Clip

    def reject_server_inference(*args) -> None:
        pytest.fail("Video inference must stay in the browser")

    monkeypatch.setattr(Clip, "run", reject_server_inference)
    client = researcher(app)
    payload = dict(mode="rq2", consent=True, clips=[dict(filename="a.mp4", ground_truth="fall", onset_ms="20")])
    device = dict(device_id="phone", browser="mobile browser", os="Android", cores=4, repetitions=2)
    for count in (0, 1.5, True, 21):
        assert client.post(BASE+"/new", json=dict(payload, device=dict(device, repetitions=count))).status_code == 400
    response = client.post(BASE+"/new", json=dict(payload, device=device))
    assert response.status_code == 200, response.data
    job = BASE+"/"+response.json["id"]
    assert response.json["local"]["rules"]["weights"]
    assert "model_path" not in response.json["local"]["pose"]
    assert client.post(job+"/clip/0", data=b"never decode").status_code == 415
    assert app.test_client().post(job+"/clip/0", json={}).status_code == 403
    runs = [
        dict(representation=mode, frames=2, duration_ms=duration, mean_inference_ms=3,
             median_inference_ms=3, p95_inference_ms=4, mean_frame_ms=8,
             mean_silhouette_ms=2 if mode == "silhouette" else 0)
        for mode, duration in zip(("rgb", "silhouette", "silhouette", "rgb"), (20, 50, 60, 30))
    ]
    rgb = [frame(0), frame(40, True)]
    silhouette = [dict(frame(t), mask_available=True, segmentation_ms=2) for t in (0, 40)]
    result = dict(sha256="b"*64, source_width=1280, source_height=720, runs=runs,
                  frames={"rgb-pose": rgb, "silhouette-pose": silhouette})
    for invalid in (dict(result, runs=runs[:-1]), dict(result, runs=[runs[1], runs[0], *runs[2:]]),
                    dict(result, runs=[dict(runs[0], duration_ms=-1), *runs[1:]])):
        assert client.post(job+"/clip/0", json=invalid).status_code == 202
        for _ in range(100):
            snapshot = client.get(BASE+"/status").json
            if not snapshot["busy"]:
                break
            time.sleep(.02)
        assert snapshot["error"] and snapshot["done"] == 0
    assert client.post(job+"/clip/0", json=result).status_code == 202
    data = wait(client)
    assert data["summary"][-1]["paired"] == 1
    assert len(data["predictions"]) == 1
    pair = data["predictions"][0]
    assert pair["rgb_classification"] == "TP" and pair["silhouette_classification"] == "FN"
    assert pair["rgb_delay_ms"] == 20
    assert pair["rgb_effective_fps"] == 80
    assert pair["silhouette_processed_frames"] == 4
    assert pair["source_fps"] == 25
    assert len(data["measurements"]) == 4
    with zipfile.ZipFile(io.BytesIO(client.get(job+"/download/comparison.zip").data)) as bundle:
        def rows(filename: str) -> list:
            return list(csv.DictReader(io.StringIO(bundle.read(filename).decode())))

        assert len(rows("rq2_frame_metrics.csv")) == 4
        assert rows("rq2_comparison_results.csv")[0]["rgb_effective_fps"] == "80.0"
        detailed = rows("device_performance.csv")
        assert [r["order"] for r in detailed] == ["1", "2", "1", "2"]
        assert [r["representation"] for r in detailed] == ["rgb", "silhouette", "silhouette", "rgb"]
        assert detailed[0]["device_id"] == "phone"
        assert detailed[0]["effective_fps"] == "100.0"
        assert detailed[1]["mean_silhouette_ms"] == "2"


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required")
def test_pass_order_and_steady_state_statistics() -> None:
    script = """
      import assert from 'node:assert/strict';
      import {sequentialPasses} from './static/device-study.mjs';
      globalThis.self = {};
      const {summarize} = await import('./static/comparison-worker.mjs');
      const order = [];
      let active = false;
      const pair = await sequentialPasses(3, async (mode, rep) => {
        assert.equal(active, false);
        active = true;
        await Promise.resolve();
        order.push(mode);
        active = false;
        return {frames: [rep], run: summarize(mode, [5, 1, 2, 4], 50, 40, mode === 'rgb' ? 0 : 12)};
      });
      assert.deepEqual(order, ['rgb', 'silhouette', 'silhouette', 'rgb', 'rgb', 'silhouette']);
      let attempts = 0;
      const failed = await sequentialPasses(2, async () => {
        attempts++;
        return {failed: true};
      });
      assert.deepEqual(failed, {failed: true});
      assert.equal(attempts, 1);
      assert.deepEqual(pair.frames, {'rgb-pose':[1], 'silhouette-pose':[1]});
      const result = pair.runs[1];
      assert.equal(result.mean_inference_ms, 3);
      assert.equal(result.median_inference_ms, 3);
      assert.equal(result.p95_inference_ms, 5);
      assert.equal(result.mean_silhouette_ms, 3);
      assert.equal(result.mean_frame_ms, 10);
      assert.equal(result.frames, 4);
      assert.equal(result.duration_ms, 50);
    """
    subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, check=True)

