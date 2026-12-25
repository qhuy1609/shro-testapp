import csv
import io
import json
import uuid
import zipfile
from fractions import Fraction
from pathlib import Path
from threading import Event

import av
import numpy as np
import pytest

from kneeguard import research
from kneeguard.config import load_config
from kneeguard.webapp import create_app

ROOT = Path(__file__).resolve().parents[1]


def clip(container="mp4"):
    # Blank, variable-rate video exercises decoding and clocks, never experimental data.
    output = io.BytesIO()
    with av.open(output, "w", format=container) as video:
        stream = video.add_stream("libvpx-vp9" if container == "webm" else "mpeg4", rate=25)
        stream.width, stream.height = 160, 120
        for pts in (10, 11, 15, 20):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((120, 160, 3), dtype=np.uint8), format="bgr24"
            )
            frame.pts = pts
            frame.time_base = Fraction(1, 25)
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    return output.getvalue()


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_USERNAME", "lab-account")
    monkeypatch.setenv("RESEARCH_PASSWORD", uuid.uuid4().hex)
    monkeypatch.setenv("USE_YOLO", "false")
    instance = create_app(tmp_path)
    instance.template_folder = str(ROOT / "templates")
    instance.testing = True
    return instance


def researcher(app):
    import os

    client = app.test_client()
    result = client.post(
        "/login", data=dict(username="lab-account", password=os.environ["RESEARCH_PASSWORD"])
    )
    assert result.location == "/research"
    page = client.get("/research")
    assert page.status_code == 200 and os.environ["RESEARCH_PASSWORD"].encode() not in page.data
    with client.session_transaction() as session:
        client.environ_base["HTTP_X_RESEARCH_TOKEN"] = session["csrf"]
    return client


def test_roles_and_ownership(app):
    user = app.test_client()
    assert user.get("/research").status_code == 403
    assert (
        user.post(
            "/register", data=dict(username=" LAB-ACCOUNT ", password="password1")
        ).status_code
        == 200
    )
    login = dict(username="regular", password="password1", role="researcher")
    user.post("/register", data=login)
    assert user.post("/login", data=login).location == "/"
    assert user.get("/").status_code == 200
    for method, path in [
        ("get", ""),
        ("post", "/batch"),
        ("post", "/b/trial/0"),
        ("post", "/b/cancel"),
        ("get", "/b/results"),
        ("get", "/b/download/results.zip"),
    ]:
        assert user.open("/research" + path, method=method.upper()).status_code == 403
    client = researcher(app)
    assert (
        client.post("/research/batch", json={}, headers={"X-Research-Token": "bad"}).status_code
        == 403
    )
    batch = client.post("/research/batch", json={"clips": [{}]}).json
    path = "/research/" + batch["batch_id"]
    assert researcher(app).get(path + "/results").status_code == 404
    assert client.post(path + "/cancel").status_code == 200
    assert client.post(path + "/trial/0").status_code == 409
    client.get("/logout")
    assert client.get(path + "/results").status_code == 403


def test_failed_upload_and_exports(app):
    client = researcher(app)
    items = [dict(filename="bad.mp4", ground_truth="fall", participant_id="=1+2")]
    response = client.post("/research/batch", json={"clips": items})
    path = "/research/" + response.json["batch_id"]
    assert client.post(path + "/trial/0", data=b"invalid").json["status"] == "failed"
    assert client.get(path + "/results").json["metrics"][0]["TN"] == 0
    with zipfile.ZipFile(io.BytesIO(client.get(path + "/download/results.zip").data)) as archive:
        assert len(archive.namelist()) == 4
        for name in ("trial_results.csv", "frame_metrics.csv", "summary_metrics.csv"):
            assert archive.read(name) == client.get(path + "/download/" + name).data
        rows = list(csv.DictReader(io.StringIO(archive.read("trial_results.csv").decode())))
        assert rows[0]["predicted_label"] == rows[0]["delay_ms"] == ""
        assert rows[0]["participant_id"].startswith("'")
        assert json.loads(archive.read("configuration.json"))["pipeline"] == research.PIPELINE


def test_video_clock_reset_and_cleanup(tmp_path, monkeypatch):
    cfg = load_config(tmp_path)
    cfg["person_detector"]["use_yolo"] = False
    cfg["pose"]["model_path"] = str(tmp_path / "model.task")
    Path(cfg["pose"]["model_path"]).touch()
    instances = []

    class Pose:
        mode = "tasks"

        def __init__(self, settings):
            self.times = []
            self.closed = False
            instances.append(self)

        def process(self, image, timestamp):
            from kneeguard.models import Landmark, PoseResult

            self.times.append(timestamp)
            # An upright initial sample followed by a candidate at the end of
            # the first trial. Trial two begins upright with a different hip.
            hip = 0.5 if len(instances) == 2 else 0.4 + 0.06 * (len(self.times) - 1)
            marks = {
                11: Landmark(0.5, hip - 0.25),
                12: Landmark(0.5, hip - 0.25),
                23: Landmark(0.5, hip),
                24: Landmark(0.5, hip),
            }
            if len(instances) == 1 and len(self.times) == 4:
                marks[11] = marks[12] = Landmark(0.1, hip)
            return PoseResult(landmarks=marks, confidence=1.0)

        def close(self):
            self.closed = True

    monkeypatch.setattr("kneeguard.pipeline.MediaPipePoseEstimator", Pose)
    data = clip()
    for index in range(2):
        row = dict(
            trial_id=str(index), **research.metadata(dict(filename="a.mp4", ground_truth="fall"))
        )
        frames = []
        with io.BytesIO(data) as stream:
            research.process_video(stream, cfg, row, frames, Event(), 100)
        assert stream.closed and instances[index].closed
        assert instances[index].times == pytest.approx([0, 0.04, 0.2, 0.4])
        assert row["classification"] == "FN" and row["delay_ms"] is None
        assert row["warning"] and row["frame_count"] == 4
        assert frames[0]["downward_velocity"] is None
        assert frames[0]["state"] == "safe"
        # Four frames over 400 ms cannot arm pose-v2's upright reference.
        assert all(f["downward_velocity"] is None for f in frames)
        assert frames[-1]["state"] == ("no_pose" if index == 0 else "safe")
        assert not any(f["confirmed_now"] for f in frames)
        assert research.configuration(cfg)["detection"]["detector"] == "pose-v2"
    assert not list(tmp_path.rglob("*.mp4"))


def test_metrics():
    rows, frames = [], []
    for i, (truth, alert, onset) in enumerate(
        [("fall", 100, 40), ("fall", None, 10), ("non-fall", None, None), ("non-fall", 100, None)]
    ):
        row = dict(trial_id=str(i), ground_truth=truth, onset_ms=onset)
        sample = [
            dict(
                trial_id=str(i),
                timestamp_ms=100,
                confirmed_now=alert is not None,
                score=0.7,
                latency_ms=i + 1,
                pose_available=True,
            )
        ]
        research.classify(row, sample, 200, 1)
        rows.append(row)
        frames.extend(sample)
    result = research.summary(rows + [{"status": "failed"}], frames)
    assert [result[k] for k in ("TP", "TN", "FP", "FN", "failed")] == [1] * 5
    assert all(
        result[k] == 0.5
        for k in (
            "accuracy",
            "sensitivity",
            "specificity",
            "f1",
            "precision",
            "false_positive_rate",
        )
    )
    assert result["median_delay_ms"] == 60
    assert result["p95_latency_ms"] == pytest.approx(3.85)
    assert research.summary([], [])["sensitivity"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", "../unsafe.mp4"),
        ("filename", "movie.mkv"),
        ("onset_ms", "nan"),
        ("end_ms", "-1"),
        ("distance_m", "inf"),
        ("ground_truth", "unlabelled"),
    ],
)
def test_rejects_unsafe_trial_fields(field, value):
    item = {"filename": "a.mp4", "ground_truth": "fall"}
    item[field] = value
    with pytest.raises(research.InvalidTrial):
        research.metadata(item)


@pytest.mark.parametrize("outcome", ["cancelled", "failed"])
def test_upload_buffer_released_on_interruption(app, monkeypatch, tmp_path, outcome):
    buffers = []

    def interrupt(clip, cfg, row, frames, cancelled, budget):
        buffers.append(clip)
        assert clip.read() == b"private-clip"
        if outcome == "cancelled":
            cancelled.set()
            raise research.Cancelled()
        raise RuntimeError("Detector failure")

    monkeypatch.setattr("kneeguard.research_web.process_video", interrupt)
    client = researcher(app)
    item = dict(filename="example.mp4", ground_truth="non-fall")
    batch = client.post("/research/batch", json={"clips": [item]}).json
    base = "/research/" + batch["batch_id"]
    trial = client.post(base + "/trial/0", data=b"private-clip").json
    assert trial["status"] == outcome
    assert "predicted_label" not in trial
    assert buffers[0].closed and not list(tmp_path.rglob("*.mp4"))
    assert b"private-clip" not in client.get(base + "/download/trial_results.csv").data


def test_first_alert_delay_and_group_counts():
    rows, frames = [], []
    for index, onset in enumerate((50, 120, None)):
        row = dict(trial_id=str(index), ground_truth="fall", onset_ms=onset, activity="walking")
        sample = [
            dict(
                trial_id=str(index),
                timestamp_ms=pts,
                confirmed_now=alert,
                score=0.8,
                latency_ms=2,
                pose_available=True,
            )
            for pts, alert in [(100, True), (200, False), (300, True)]
        ]
        research.classify(row, sample, 400, 2)
        rows.append(row)
        frames.extend(sample)
    assert [r["delay_ms"] for r in rows] == [50, None, None]
    assert all(r["alerts"] == 2 and r["classification"] == "TP" for r in rows)
    assert list(research.breakdown(rows, frames))[1]["completed"] == 3
    assert research.summary(rows, frames)["specificity"] is None


@pytest.mark.parametrize("ext", ["mp4", "mov", "avi", "webm"])
def test_container_decode_with_real_pose_if_installed(monkeypatch, ext):
    monkeypatch.setenv("USE_YOLO", "false")
    cfg = load_config(ROOT)
    if not Path(cfg["pose"]["model_path"]).is_file():
        pytest.skip("Run the model download script for the integration check")
    row = dict(
        trial_id="decode",
        **research.metadata(dict(filename="test." + ext, ground_truth="non-fall")),
    )
    frames = []
    with io.BytesIO(clip(ext)) as stream:
        research.process_video(stream, cfg, row, frames, Event(), 100)
    assert row["frame_count"] == 4
    assert frames[0]["timestamp_ms"] == 0
    assert all(isinstance(f["latency_ms"], float) for f in frames)
    assert set(frames[0]) == set(research.FRAME)
