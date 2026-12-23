"""Synthetic inputs for software verification only."""

import csv
import io
import json
import time
import zipfile
import zlib
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from test_research import ROOT, clip, researcher
from test_research import app as app

from shro_testapp import comparison_data as pairs
from shro_testapp import comparison_metrics as metrics
from shro_testapp.comparison_web import ARCHIVE, CONFIG, FILES
from shro_testapp.config import load_config
from shro_testapp.research import InvalidTrial

BASE = "/research/comparison"
SETTINGS = dict(
    size=32, frames=4, lr=0.0002, batch=2, epochs=1, device="cpu", seeds="3", split_seed=315
)


def dataset():
    return [
        dict(
            filename=f"{i}.mp4",
            source_dataset="source",
            participant_id=str(i // 2),
            recording_id=f"r{i // 2}",
            ground_truth="fall" if i % 2 else "non-fall",
        )
        for i in range(6)
    ]


def test_no_leakage():
    data = dataset()
    a = pairs.annotations(data)
    b = pairs.annotations(data[::-1])
    pairs.partition(a)
    pairs.partition(b)
    assert a == b
    assert {r["split"] for r in a} == set(pairs.PARTITIONS)
    for row in a:
        for other in a:
            if row["participant_id"] == other["participant_id"]:
                assert row["split"] == other["split"]
    data[0]["participant_id"] = ""
    data[0]["recording_id"] = ""
    with pytest.raises(InvalidTrial):
        pairs.annotations(data)
    for index, row in enumerate(a):
        row["split"] = pairs.PARTITIONS[index % 3]
    with pytest.raises(InvalidTrial):
        pairs.partition(a)


def test_paired_statistics():
    rows = []
    for i in range(10):
        y = i % 2
        row = dict(truth=y, independent_group=i, activity="exercise")
        for m in metrics.MODES:
            guess = 1 - y if m == "silhouette" and i == 0 else y
            row.update(
                {
                    m + "_prediction": guess,
                    m + "_probability": float(guess),
                    m + "_correct": guess == y,
                    m + "_latency_ms": 2,
                }
            )
        rows.append(row)
    stats = metrics.metrics(rows, "silhouette")
    assert stats["FP"] == 1 and stats["accuracy"] == 0.9
    assert stats["specificity"] == 0.8 and stats["roc_auc"] == 0.9
    assert metrics.paired_interval(rows[:3], 3)[0] == {}
    assert metrics.paired_interval(rows, 3) == metrics.paired_interval(rows, 3)
    assert "loss_pp" in metrics.paired_interval(rows, 3)[0]
    assert metrics.metrics(rows[:1], "rgb")["roc_auc"] is None
    assert metrics.threshold([1, 0], [0.8, 0.2]) == 0.5


def test_binary_only_and_shared_sampling(monkeypatch):
    pytest.importorskip("torch")
    from shro_testapp.comparison_train import inputs
    from shro_testapp.models import PoseResult

    class Estimator:
        mode = "tasks"

        def __init__(self, cfg):
            self.index = 0

        def process(self, image, timestamp):
            self.index += 1
            if self.index == 1:
                return PoseResult()
            mask = np.zeros(image.shape[:2], np.float32)
            mask[:, : image.shape[1] // 2] = 0.98
            return PoseResult(segmentation_mask=mask)

        def close(self):
            pass

    monkeypatch.setattr(pairs, "MediaPipePoseEstimator", Estimator)
    cfg = load_config(ROOT)
    cfg["pose"]["model_path"] = str(Path(__file__))
    with io.BytesIO(clip()) as data:
        item = pairs.prepare(
            data, dataset()[0], cfg, SETTINGS, Event(), pairs.LIMIT, lambda n: None
        )
    assert item["measurements"]["missing_masks"] == 1
    assert item["measurements"]["sampled_ms"] == [0, 40, 200, 400]
    rgb = inputs(item, "rgb", 32)
    del item["rgb"]
    mask = inputs(item, "silhouette", 32)
    assert rgb.shape == mask.shape == (3, 4, 32, 32)
    assert np.array_equal(mask[0], mask[2]) and set(mask.unique().tolist()) == {0, 1}
    assert not mask[:, 0].any()
    with pytest.raises(InvalidTrial):
        pairs.validate_pair(item, {"duplicate": item})


def test_research_only_workspace(app):
    user = app.test_client()
    for route in ("", "/status", "/labels", "/id/download/comparison.zip"):
        assert user.get(BASE + route).status_code == 403
    for route in ("/new", "/id/train", "/id/cancel", "/id/clip/0", "/id/delete"):
        assert user.post(BASE + route).status_code == 403
    client = researcher(app)
    assert client.get(BASE).status_code == 200
    assert client.post(BASE + "/new", json={}).status_code == 400
    assert (
        client.post(BASE + "/new", json={}, headers={"X-Research-Token": "bad"}).status_code == 403
    )


def wait(client):
    end = time.monotonic() + 45
    while time.monotonic() < end:
        data = client.get(BASE + "/status").json
        if not data["busy"]:
            assert not data["error"], data["error"]
            return data
        time.sleep(0.05)
    pytest.fail("worker timeout")


def test_matched_training_resume_and_archive(app, monkeypatch):
    pytest.importorskip("torch")
    from shro_testapp import comparison_web as web

    client = researcher(app)
    original = web.Experiment.__init__

    def init(self, owner, rows, opts, settings, expiry):
        settings["pose"]["model_path"] = str(Path(__file__))
        original(self, owner, rows, opts, settings, expiry)

    monkeypatch.setattr(web.Experiment, "__init__", init)

    def conversion(data, row, cfg, opts, cancel, budget, report):
        index = int(Path(row["filename"]).stem)
        rng = np.random.default_rng(index)
        measurements = dict(
            sampled_indices=list(range(4)), frame_count=4, decoded_sha256=str(index)
        )
        return dict(
            rgb=rng.integers(256, size=(4, 32, 32, 3), dtype=np.uint8),
            masks=[zlib.compress(bytes(128))] * 4,
            measurements=measurements,
            bytes=17000,
            signatures=set(),
        )

    monkeypatch.setattr(web, "prepare", conversion)
    created = client.post(BASE + "/new", json=dict(consent=True, clips=dataset(), options=SETTINGS))
    assert created.status_code == 200, created.data
    path = BASE + "/" + created.json["id"]
    assert client.post(path + "/train", json={"reviewed": True}).status_code == 409
    for i in range(6):
        assert client.post(path + "/clip/" + str(i), data=b"fixture").status_code == 202
        state = wait(client)
    assert state["phase"] == "review"
    assert not state["predictions"]
    advance = web.Experiment.advance

    def pause(self):
        advance(self)
        if self.phase == "training" and self.done == 1:
            self.cancel.set()

    monkeypatch.setattr(web.Experiment, "advance", pause)
    assert client.post(path + "/train", json={"reviewed": True}).status_code == 202
    stopped = wait(client)
    assert len(stopped["history"]) == 1 and not stopped["predictions"]
    assert client.get(path + "/download/" + ARCHIVE).status_code == 404
    assert client.post(path + "/train", json={}).status_code == 202
    finished = wait(client)
    assert finished["phase"] == "complete" and len(finished["history"]) == 2
    assert len(finished["predictions"]) == 2
    assert client.post(path + "/train", json={}).status_code == 409
    assert client.get(path + "/download/" + finished["checkpoints"][0] + ".pt").status_code == 200
    with zipfile.ZipFile(io.BytesIO(client.get(path + "/download/" + ARCHIVE).data)) as z:
        assert set(z.namelist()) == set(FILES) | {CONFIG}
        config = json.loads(z.read(CONFIG))
        assert len(config["selection"]) == 2 and config["device"] == "cpu"
        for filename in FILES:
            assert list(csv.DictReader(io.StringIO(z.read(filename).decode())))
    assert researcher(app).get(path + "/download/" + ARCHIVE).status_code == 404
    client.post(path + "/delete")
    assert client.get(BASE + "/status").json is None


def test_group_chain_and_manifest_review():
    data = dataset()
    data.extend(
        [
            dict(
                r,
                filename="alt" + r["filename"],
                participant_id="other" + r["participant_id"],
                recording_id="other" + r["recording_id"],
            )
            for r in dataset()
        ]
    )
    # Same participant connects two recordings; recording B links a second subject.
    data[0]["recording_id"] = data[6]["recording_id"]
    prepared = pairs.annotations(data)
    pairs.partition(prepared)
    linked = {
        r["split"] for r in prepared if r["filename"] in ("0.mp4", "1.mp4", "alt0.mp4", "alt1.mp4")
    }
    assert len(linked) == 1
    prepared[0]["split"] = ""
    with pytest.raises(InvalidTrial):
        pairs.partition(prepared)


def test_boundary_and_undefined_loss():
    data = []
    for i in range(10):
        truth = i % 2
        sample = dict(truth=truth, activity="trial", independent_group=i)
        for model in metrics.MODES:
            pred = 1 - truth if model == "silhouette" and i == 0 else truth
            sample[model + "_probability"] = float(pred)
            sample[model + "_prediction"] = pred
            sample[model + "_correct"] = truth == pred
            sample[model + "_latency_ms"] = 1
        data.append(sample)

    def accuracy():
        return next(
            x
            for x in metrics.summarize(data, 42)
            if x["metric"] == "accuracy" and x["group"] == "overall"
        )

    assert accuracy()["observed_under_10pct"] is False
    assert accuracy()["absolute_difference"] == pytest.approx(0.1)
    for item in data:
        item["rgb_prediction"] = 1 - item["truth"]
        item["rgb_correct"] = False
    assert accuracy()["relative_loss_pct"] is None
    assert accuracy()["observed_under_10pct"] is None


def test_rejects_pair_overlap_and_limits():
    sample = dict(measurements={"decoded_sha256": "one"}, signatures={b"overlap"})
    other = dict(measurements={"decoded_sha256": "two"}, signatures={b"overlap"})
    with pytest.raises(InvalidTrial):
        pairs.validate_pair(sample, {"other": other})
    from shro_testapp.comparison_web import options

    for overrides in ({"lr": "nan"}, {"seeds": "0,0"}, {"frames": 9999}, {"device": "unknown"}):
        with pytest.raises(InvalidTrial):
            options({**SETTINGS, **overrides})


def test_workspace_upload_failure_cleanup_and_logout(app, monkeypatch):
    from shro_testapp import comparison_web as web

    previous = web.Experiment.__init__

    def init(self, owner, rows, opts, cfg, expiry):
        cfg["pose"]["model_path"] = str(Path(__file__))
        previous(self, owner, rows, opts, cfg, expiry)

    monkeypatch.setattr(web.Experiment, "__init__", init)
    client = researcher(app)
    body = dict(consent=True, clips=dataset(), options=SETTINGS)
    created = client.post(BASE + "/new", json=body)
    if created.status_code == 400 and "torch" in created.get_data(as_text=True).lower():
        pytest.skip("Requires PyTorch")
    path = BASE + "/" + created.json["id"]
    assert client.post(path + "/clip/1", data=b"wrong order").status_code == 409
    buffers = []

    def fail(stream, *args):
        buffers.append(stream)
        raise InvalidTrial("invalid conversion")

    monkeypatch.setattr(web, "prepare", fail)
    assert client.post(path + "/clip/0", data=b"private").status_code == 202
    for _ in range(100):
        state = client.get(BASE + "/status").json
        if not state["busy"]:
            break
        time.sleep(0.02)
    assert buffers[0].closed and state["error"] and state["done"] == 0
    assert not state["predictions"] and not state["history"]
    assert "private" not in str(state)
    client.get("/logout")
    assert client.get(BASE + "/status").status_code == 403
    assert researcher(app).get(BASE + "/status").json is None


def test_existing_detector_workspace(app, monkeypatch):
    from types import SimpleNamespace
    from shro_testapp import detector_comparison as detector

    client = researcher(app)
    default = client.get(BASE).data
    assert b"Generate silhouettes" in default and b"Epochs" not in default
    assert b"Experiment settings" in client.get(BASE + "/advanced").data

    class Segmenter:
        mode = "tasks"

        def __init__(self, config):
            pass

        def process(self, image, timestamp):
            mask = np.zeros(image.shape[:2], dtype=np.float32)
            mask[:, :60] = 1
            return SimpleNamespace(segmentation_mask=mask)

        def close(self):
            pass

    runs = []

    class Detector:
        def __init__(self, config):
            self.pose = SimpleNamespace(mode="tasks")
            self.person = SimpleNamespace(enabled=False)
            self.frames = []
            runs.append(self.frames)

        def process(self, image, timestamp):
            self.frames.append((timestamp, image))
            return SimpleNamespace(inference_ms=1)

        def close(self):
            pass

    def observe(key, index, result, elapsed):
        return dict(confirmed_now=len(runs) == 1 and index == 1, timestamp_ms=index * 40,
                    pose_available=len(runs) == 1, score=0.5, latency_ms=elapsed)

    monkeypatch.setattr(detector, "MediaPipePoseEstimator", Segmenter)
    monkeypatch.setattr(detector, "FallDetectionPipeline", Detector)
    monkeypatch.setattr(detector, "frame_row", observe)
    clips = [dict(filename="a.mp4", ground_truth="fall"),
             dict(filename="b.mp4", ground_truth="non-fall")]
    created = client.post(BASE + "/new", json=dict(mode="detector", consent=True, clips=clips))
    assert created.status_code == 200
    path = BASE + "/" + created.json["id"]
    for i, content in enumerate([clip(), b"broken"]):
        assert client.post(path + "/clip/" + str(i), data=content).status_code == 202
        state = wait(client)
    assert state["phase"] == "review"
    assert client.post(path + "/compare", json={}).status_code == 202
    state = wait(client)
    assert state["phase"] == "complete"
    assert runs.pop() == []  # The corrupt upload yielded no RGB frames.
    assert len(runs) == 2
    assert [t for t, _ in runs[0]] == [t for t, _ in runs[1]]
    assert len(runs[0]) == 4
    for (_, rgb), (_, mask) in zip(*runs):
        assert not rgb.any()
        assert (mask[:, :60] == 255).all() and not mask[:, 60:].any()
    first, failed = state["predictions"]
    assert first["paired"] and first["rgb_classification"] == "TP"
    assert first["silhouette_classification"] == "FN"
    assert failed["rgb_error"] and failed["silhouette_error"]
    rgb, silhouette = state["summary"]
    assert rgb["paired"] == 1 and rgb["rgb_minus_silhouette_pp"] == 100
    assert rgb["pose_success_rate"] == 1 and silhouette["pose_success_rate"] == 0
    for name in detector.DetectorExperiment.exports:
        response = client.get(path + "/download/" + name)
        assert response.status_code == 200
        assert len(list(csv.DictReader(io.StringIO(response.data.decode())))) == 2
