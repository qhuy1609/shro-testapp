"""Synthetic differential, privacy and accounting checks for study mode."""

import csv
import io
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from test_research import app, clip, researcher

from kneeguard.models import Landmark, PoseResult
from kneeguard.study import Clip, Native, prediction
from kneeguard.study_report import report
from kneeguard.study_config import MODES
from kneeguard.temporal import DEFAULTS, Temporal, pose_features

ROOT = Path(__file__).resolve().parents[1]
BASE = "/research/comparison"


def body(progress: float = 0) -> dict:
    return dict(valid=True, angle=85*progress, aspect=0.4+1.4*progress,
                height=100-65*progress, hip=50+35*progress, head=10+70*progress, reason="")


def simulate(samples: list) -> list:
    rule = Temporal(DEFAULTS)
    return [rule.update(t, obs) for t, obs in samples]


def timeline(values: list) -> list:
    return [(i/10, body(x)) for i, x in enumerate(values)]


def test_paths_and_transient() -> None:
    for values in ([0]*35, [1]*40, [0]*10+[1]*5+[0]*24):
        assert not any(r["confirmed_now"] for r in simulate(timeline(values)))
    for duration, path in [(3, "rapid"), (30, "slow")]:
        frames = simulate(timeline([0]*10+list(np.linspace(0, 1, duration))+[1]*40))
        assert [r["path"] for r in frames if r["confirmed_now"]] == [path]
    upright = [body() for _ in range(12)]
    for angle, ratio, loss, drop in [(0, .4, 0, 0), (6, .55, .3, .2),
                                      (76, .70, .38, .05), (8, .65, .42, .34)]:
        posture = dict(body(), angle=angle, aspect=ratio, height=100*(1-loss), hip=50+100*drop)
        samples = upright+[posture]*25+upright
        assert not any(r["confirmed_now"] for r in simulate(list(enumerate_seconds(samples))))


def enumerate_seconds(samples: list):
    for i, obs in enumerate(samples):
        yield i/10, obs


def test_irregular_tracking_and_recovery() -> None:
    frames = timeline([0]*10+[1]*4)
    frames += [(1.4, dict(valid=False, reason="missing")), (2.5, body(1)), (2.57, body(1))]
    out = simulate(frames)
    assert out[-3]["state"] == "tracking_unavailable"
    assert "hip_velocity" not in out[-2]
    assert not any(r["confirmed_now"] for r in out)
    episode = [0]*12+[1]*24+[0]*24
    out = simulate(timeline(episode*2+[0]*100+episode))
    assert any(r["state"] == "recovery" for r in out)
    assert sum(r["confirmed_now"] for r in out) == 2
    assert sum(r["confirmed_now"] for r in simulate(timeline(episode))) == 1


def test_mask_only() -> None:
    rule = Native(DEFAULTS)
    blank = np.zeros((160, 220), np.uint8)
    assert not rule.step(blank, 0)["valid"]
    square = blank.copy()
    square[50:90, 50:90] = 1
    assert rule.step(square, .1)["angle"] is None
    upright = blank.copy()
    upright[10:130, 80:110] = 1
    prone = blank.copy()
    prone[105:140, 50:185] = 1
    outputs = [rule.step(mask, .2+i/10) for i, mask in enumerate([upright]*12+[prone]*30)]
    assert outputs[-1]["centroid"] > outputs[0]["centroid"]
    assert sum(r["confirmed_now"] for r in outputs) == 1


def test_javascript_pose_parity() -> None:
    if not shutil.which("node"):
        pytest.skip("Install Node for browser parity")
    upright = {0: (.5, .1), 11: (.4, .3), 12: (.6, .3), 23: (.45, .55), 24: (.55, .55),
               27: (.45, .9), 28: (.55, .9)}
    horizontal = {0: (.05, .85), 11: (.2, .8), 12: (.2, .9), 23: (.5, .8), 24: (.5, .9),
                  27: (.95, .78), 28: (.95, .92)}
    records = []
    sequence = [upright]*12+[horizontal]*20+[{}]*8+[horizontal]*10+[upright]*25
    for index, points in enumerate(sequence):
        landmarks = {k: Landmark(x, y) for k, (x, y) in points.items()}
        if index == 5:
            landmarks.pop(0)
        if index == 8:
            landmarks[11] = Landmark(.4, .3, visibility=.1)
        records.append([index*.1+(index%3)*.003, landmarks])
    expected = simulate([(t, pose_features(PoseResult(p), 640, 360, DEFAULTS)) for t, p in records])
    assert any(item["confirmed_now"] for item in expected)
    script = """
      import {poseFeatures, PoseTemporal} from './static/temporal.mjs';
      import {readFileSync} from 'node:fs';
      const [cfg, records] = JSON.parse(readFileSync(0, 'utf8'));
      const detector = new PoseTemporal(cfg);
      console.log(JSON.stringify(records.map(([t, pts]) =>
        detector.update(t, poseFeatures(pts, 640, 360, cfg)))));
    """
    inputs = [[t, [vars(p[i]) if i in p else None for i in range(33)]] for t, p in records]
    output = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT,
                            input=json.dumps([DEFAULTS, inputs]), text=True, capture_output=True, check=True)
    for a, b in zip(expected, json.loads(output.stdout), strict=True):
        assert a.keys() == b.keys()
        for key, value in a.items():
            assert b[key] == (pytest.approx(value, abs=1e-8) if isinstance(value, float) else value)


def wait(client) -> dict:
    for _ in range(600):
        data = client.get(BASE+"/status").get_json()
        if not data["busy"]:
            assert not data["error"], data["error"]
            return data
        time.sleep(.05)
    pytest.fail("Comparison did not finish")


def test_study_workflow(app, monkeypatch) -> None:
    import kneeguard.study as study
    from kneeguard.config import load_config

    if not Path(load_config(ROOT)["pose"]["model_path"]).is_file():
        pytest.skip("Download the pose model for this integration check")
    original = study.Clip.__init__

    def local_config(self, modes, settings, cfg) -> None:
        original(self, modes, settings, load_config(ROOT))

    monkeypatch.setattr(study.Clip, "__init__", local_config)
    client = researcher(app)
    assert app.test_client().get(BASE+"?study=1").status_code == 403
    page = client.get(BASE+"?study=1")
    assert b'data-mode="rq2"' in page.data
    assert b"mask-v1" not in page.data and b"baseline-v1" not in page.data
    clips = [dict(filename="a.mp4", ground_truth="fall", participant_id="P1", onset_ms="100"),
             dict(filename="b.mp4", ground_truth="non-fall", participant_id="P2")]
    body = dict(consent=True, role="development", mode="study", modes=list(MODES), clips=clips)
    started = client.post(BASE+"/new", json=body)
    assert started.status_code == 200, started.data
    path = BASE+"/"+started.json["id"]
    for i, data in enumerate((clip(), b"broken")):
        assert client.post(path+"/clip/"+str(i), data=data).status_code == 202
        status = wait(client)
    assert status["phase"] == "complete"
    valid, failed = status["predictions"][:5], status["predictions"][5:]
    assert all(r.get("classification") == "FN" for r in valid), [r["error"] for r in valid]
    assert all(r["status"] == "failed" for r in failed)
    assert valid[-1]["pose_ms"] is None
    assert status["summary"][0]["completion"] == 0.5
    assert all(p["alert_outcome"] == "no_alert" for p in valid)
    assert all(p["tracking_status"] == "absent" for p in valid)
    assert all(p["failure_stage"] == "input" for p in failed)
    assert not any(p.get("prediction") for p in failed)
    assert app.test_client().get(path+"/download/comparison.zip").status_code == 403
    with zipfile.ZipFile(io.BytesIO(client.get(path+"/download/comparison.zip").data)) as bundle:
        settings = json.loads(bundle.read("experiment_config.json"))
        frames = list(csv.DictReader(io.StringIO(bundle.read("comparison_frame_metrics.csv").decode())))
        assert len(frames) == 20
        assert all("confirmed_now" in frame for frame in frames)
        assert all(row["state"] and row["score"] in ("", "0", "0.0") for row in frames)
        assert "frame_index" not in {row["frame_index"] for row in frames}
        assert {r["experiment_id"] for r in frames} == {settings["experiment_id"]}
        assert {r["frame_index"] for r in frames} == {"0", "1", "2", "3"}
        clocks = [[f["timestamp_ms"] for f in frames if f["configuration"] == name] for name in MODES]
        assert all(times == clocks[0] for times in clocks)
        assert len(clocks[0]) == 4
        assert len(list(csv.DictReader(io.StringIO(bundle.read("comparison_results.csv").decode())))) == 10
    with zipfile.ZipFile(io.BytesIO(client.get(path+"/download/plots.zip").data)) as bundle:
        assert "differences.svg" in bundle.namelist()
    client.post(path+"/delete")
    payload = dict(body, role="evaluation", lock=settings["lock"], unseen=True)
    assert client.post(BASE+"/new", json=payload).status_code == 400
    payload["clips"] = [dict(clips[0], participant_id="P3")]
    assert client.post(BASE+"/new", json=dict(payload, thresholds={"pose-v2": {"gate": .3}})).status_code == 400
    response = client.post(BASE+"/new", json=payload)
    assert response.status_code == 200, response.data
    path = BASE+"/"+response.json["id"]
    client.post(path+"/clip/0", data=clip())
    assert "overlap" in wait(client)["rows"][0]["error"]


def test_paired_mask_never_uses_source_pose(monkeypatch) -> None:
    from contextlib import ExitStack

    import kneeguard.study as study
    from kneeguard.config import load_config

    source = np.full((80, 100, 3), 64, np.uint8)
    masks = np.zeros(source.shape[:2], np.float32)
    masks[10:40, 20:50] = .8
    expected = np.repeat((masks > .5)[..., None], 3, axis=2).astype(np.uint8) * 255
    seen = []

    class Segment:
        def __init__(self, cfg: dict) -> None:
            pass

        def probabilities(self, frame: np.ndarray, t: float) -> np.ndarray | None:
            assert frame is source
            return masks if t == 0 else None

        def close(self) -> None:
            pass

    class Pose:
        mode = "tasks"

        def __init__(self, cfg: dict) -> None:
            pass

        def process(self, frame: np.ndarray, t: float) -> PoseResult:
            seen.append(frame.copy())
            return PoseResult(landmarks={11: Landmark(.4, .4)})

        def close(self) -> None:
            pass

    monkeypatch.setattr(study, "MediaPipePoseEstimator", Pose)
    monkeypatch.setattr(study, "PersonSegmenter", Segment)
    settings = dict(experiment_id="test", rq2=True, thresholds={"pose-v2": DEFAULTS})
    paired = Clip(["rgb-pose", "silhouette-pose"], settings, load_config(ROOT))
    with ExitStack() as scope:
        paired.open(scope)
        for t in (0, .1):
            paired.process(source, t, {"empty_masks": 0})
    assert not paired.errors
    assert set(paired.estimators) == {"rgb", "silhouette"}
    assert len(seen) == 4
    assert np.array_equal(seen[0], source) and np.array_equal(seen[2], source)
    assert np.array_equal(seen[1], expected)
    assert not seen[3].any()
    assert not paired.frames["silhouette-pose"][-1]["pose_available"]


def test_independent_representation_inputs(monkeypatch) -> None:
    from contextlib import ExitStack

    import kneeguard.study as study
    from kneeguard.config import load_config

    models = []

    class Spy:
        mode = "tasks"

        def __init__(self, cfg) -> None:
            models.append(self)
            self.images = []

        def process(self, image, timestamp) -> PoseResult:
            self.images.append((timestamp, image.copy()))
            mask = np.zeros(image.shape[:2], np.float32)
            mask[5:95, 50:66] = 1
            if self is models[-3]:
                return PoseResult(landmarks={11: Landmark(.4, .4)}, segmentation_mask=mask)
            return PoseResult(segmentation_mask=mask)

        def close(self) -> None:
            pass

    monkeypatch.setattr(study, "MediaPipePoseEstimator", Spy)
    modes = ["rgb-pose", "silhouette-pose", "native"]
    settings = dict(experiment_id="test", thresholds={"pose-v2": DEFAULTS, "mask-v1": DEFAULTS})
    for _ in range(2):
        trial = Clip(modes, settings, load_config(ROOT))
        with ExitStack() as stack:
            trial.open(stack)
            for t in [0, .07, .19]:
                trial.process(np.full((100, 120, 3), 43, np.uint8), t, {"empty_masks": 0})
        assert len(trial.frames["native"]) == 3
        assert trial.frames["native"][0]["change"] is None
        assert not trial.errors
        assert trial.frames["rgb-pose"][0]["pose_available"]
        assert not any(f["pose_available"] for f in trial.frames["silhouette-pose"])
        assert trial.rules["rgb-pose"] is not trial.rules["silhouette-pose"]
        assert trial.rules["rgb-pose"].cfg is trial.rules["silhouette-pose"].cfg
    assert len(models) == 6
    for index, model in enumerate(models):
        assert [t for t, image in model.images] == [0, .07, .19]
        for _, image in model.images:
            if index % 3 == 1:
                assert set(np.unique(image)) == {0, 255}
                assert np.all(image[5:95, 50:66] == 255)
            else:
                assert np.all(image == 43)


def test_paired_metrics_complete_only() -> None:
    trials = []
    modes = ["rgb-pose", "silhouette-pose"]
    for i in range(12):
        for mode in modes:
            row = dict(error="", video_id=str(i), participant_id=str(i), recording_id="", activity="sitting",
                       frames=1, duration_ms=1000, onset_ms=100 if i % 2 else None,
                       ground_truth="fall" if i % 2 else "non-fall")
            frame = dict(confirmed_now=bool(i % 2) and mode == modes[0], timestamp_ms=300,
                         score=0.8, valid=True, pose_available=True, mask_available=True, reason="",
                         segmentation_ms=1, pose_ms=2, feature_ms=3, decision_ms=4)
            trials.append(prediction(row, mode, [frame], "decoder failure" if i == 0 and mode == modes[1] else ""))
    summary = report(trials, modes)
    assert summary[0]["balanced_accuracy"] == 1
    assert summary[0]["median_delay_ms"] == 200
    comparison = summary[-1]
    assert comparison["paired"] == 11 and comparison["excluded"] == 1
    assert comparison["reference_only"] == 6
    assert comparison["difference_pp"] == pytest.approx(600/11)
    assert comparison["interval_low_pp"] is not None


def test_thresholds_and_clocks() -> None:
    from kneeguard.research import InvalidTrial
    from kneeguard.study_config import thresholds

    for bad in ({"smoothing": 0}, {"angle": [30, 30]}, {"weights": [1, 1, 1, 1]},
                {"gate": float("nan")}, {"arm": -1}, {"unrecognized": 1}):
        with pytest.raises(InvalidTrial):
            thresholds(bad)
    rule = Temporal(DEFAULTS)
    rule.update(0, body())
    rule.update(.1, dict(valid=False, reason="missing"))
    with pytest.raises(ValueError):
        rule.update(.1, body())


def test_rearm_after_tracking_gap() -> None:
    episode = timeline([0]*12 + [1]*25)
    episode += [(4.5, body(1)), (4.6, dict(valid=False, reason="missing"))]
    episode += [(t + 4.7, value) for t, value in timeline([0]*120+[1]*24)]
    rows = simulate(episode)
    assert rows[37]["state"] == "confirmed_fall"
    assert sum(r["confirmed_now"] for r in rows) == 2
    assert any(r["state"] == "recovery" for r in rows[39:])


def test_signed_attempt_history_and_roles() -> None:
    from kneeguard.config import load_config
    from kneeguard.research import InvalidTrial
    from kneeguard.study_config import prepare_study, lock_settings, study_signer

    config = load_config(ROOT)
    config["person_detector"]["use_yolo"] = False
    config["pose"]["model_path"] = str(ROOT / "missing-test-model")
    sample = dict(filename="source.mp4", participant_id="P1", recording_id="R1", ground_truth="fall")
    params = dict(role="development", clips=[sample], modes=["rgb-pose", "silhouette-pose"],
                  thresholds={"pose-v2": {"gate": .66}})
    signer = study_signer("fixture")
    for i in (1, 2):
        rows, settings = prepare_study(params, config, "fixture")
        rows[0]["sha256"] = "fixture"
        settings["experiment_id"] = str(i)
        params["lock"] = lock_settings(settings, rows, [dict(failed=1)], signer)
    test = dict(params, role="evaluation", thresholds={}, unseen=True,
                clips=[dict(sample, participant_id="P9", recording_id="R9")])
    rows, locked = prepare_study(test, config, "fixture")
    assert locked["thresholds"]["pose-v2"]["gate"] == .66
    assert len(locked["development"]["attempts"]) == 2
    for invalid in (dict(test, lock="broken"), dict(test, unseen=False),
                    dict(test, modes=["native"]), dict(test, clips=[dict(sample, participant_id="P9")])):
        with pytest.raises(InvalidTrial):
            prepare_study(invalid, config, "fixture")


def test_ambiguous_deliberate_descent_and_short_exercise() -> None:
    # A matching descent can be intentional. Ground truth may only affect accounting.
    values = [0]*13+list(np.linspace(0, 1, 25))+[1]*28
    outputs = simulate(timeline(values))
    confirmation = next(r for r in outputs if r["confirmed_now"])
    assert "intent" in confirmation["reason"]
    assert "slow" == confirmation["path"]
    exercise = [0]*12 + ([1]*3 + [0]*12)*5
    assert not any(r["confirmed_now"] for r in simulate(timeline(exercise)))



def test_pixel_geometry_and_partial_visibility() -> None:
    visible = {
        11: Landmark(.25, .25), 12: Landmark(.35, .25),
        23: Landmark(.45, .65), 24: Landmark(.55, .65),
        27: Landmark(.55, .9),
    }
    features = pose_features(PoseResult(visible), 800, 400, DEFAULTS)
    assert features["angle"] == pytest.approx(45)
    assert features["head"] is None
    assert features["hip"] == pytest.approx(260)
    visible[11] = Landmark(.25, .25, visibility=.15)
    assert not pose_features(PoseResult(visible), 800, 400, DEFAULTS)["valid"]


def test_timing_uses_post_onset_alert() -> None:
    row = dict(video_id="test", ground_truth="fall", onset_ms=100, error="")
    frame = dict(confirmed_now=True, score=.72, valid=True, pose_available=True, reason="",
                 segmentation_ms=None, pose_ms=2, feature_ms=1, decision_ms=1)
    frames = [dict(frame, timestamp_ms=t) for t in [25, 240]]
    output = prediction(row, "rgb-pose", frames, "")
    assert output["early_alert"] and output["delay_ms"] == 140
    assert output["first_alert_ms"] == 25 and output["alerts"] == 2
    assert output["review_intent"]


def test_rq2_workflow(app, monkeypatch) -> None:
    import kneeguard.study as study
    from kneeguard.config import load_config

    cfg = load_config(ROOT)
    if not Path(cfg["pose"]["model_path"]).exists():
        pytest.skip("Download the local pose asset for this check")
    original = study.Clip.__init__

    def local_config(self, modes, settings, cfg) -> None:
        original(self, modes, settings, load_config(ROOT))

    monkeypatch.setattr(study.Clip, "__init__", local_config)
    client = researcher(app)
    clips = [dict(filename="a.mp4", ground_truth="fall"), dict(filename="b.mp4", ground_truth="non-fall")]
    payload = dict(mode="rq2", consent=True, clips=clips)
    assert client.post(BASE+"/new", json=dict(payload, modes=["native"])).status_code == 400
    first = client.post(BASE+"/new", json=payload)
    assert first.status_code == 200, first.data
    path = BASE+"/"+first.json["id"]
    for index, sample in enumerate((clip(), b"invalid")):
        assert client.post(path+"/clip/"+str(index), data=sample).status_code == 202
        data = wait(client)
    assert data["rq2"]
    assert "device" not in data and "measurements" not in data
    assert "device_performance.csv" not in data["exports"]
    assert len(data["predictions"]) == 2
    assert data["predictions"][0]["rgb_classification"] == "FN"
    assert data["predictions"][0]["silhouette_classification"] == "FN"
    assert data["summary"][-1]["paired"] == 1
    assert data["summary"][0]["FN"] == data["summary"][1]["FN"] == 1
    assert data["summary"][0]["technical_failure_rate"] == .5
    assert not data["predictions"][1]["paired"]
    assert data["summary"][-1]["relative_drop_percent"] is None
    assert data["summary"][-1]["excluded_fraction"] == .5
    archive = client.get(path+"/download/rq2_comparison.zip")
    with zipfile.ZipFile(io.BytesIO(archive.data)) as bundle:
        config = json.loads(bundle.read("rq2_experiment_config.json"))
        assert list(config["thresholds"]) == ["pose-v2"]
        assert len(list(csv.DictReader(io.StringIO(bundle.read("rq2_comparison_results.csv").decode())))) == 2
        assert len(list(csv.DictReader(io.StringIO(bundle.read("rq2_frame_metrics.csv").decode())))) == 8
        assert "rq2_performance.svg" in bundle.namelist()
        assert len([n for n in bundle.namelist() if "confusion" in n]) == 2



@pytest.mark.parametrize("rgb,silhouette,pp,loss", [
    (8, 7, 10, 12.5), (5, 6, -10, -20), (0, 5, -50, None), (10, 9, 10, 10),
])
def test_rq2_drop_denominators(rgb, silhouette, pp, loss) -> None:
    from kneeguard.study_report import rq2_report

    predictions = []
    modes = ["rgb-pose", "silhouette-pose"]
    for i in range(10):
        for mode, count in zip(modes, (rgb, silhouette)):
            row = dict(video_id=str(i), participant_id=str(i), recording_id="", activity="",
                       frames=1, duration_ms=1000, onset_ms=None, error="", ground_truth="fall")
            frame = dict(confirmed_now=i < count, timestamp_ms=300, score=.8, valid=True,
                         pose_available=True, mask_available=True, reason="", segmentation_ms=1,
                         pose_ms=2, feature_ms=3, decision_ms=4)
            predictions.append(prediction(row, mode, [frame], ""))
    summaries, pairs = rq2_report(predictions, modes)
    paired = summaries[-1]
    assert paired["absolute_drop_pp"] == pp
    if rgb == 8:
        assert paired["relative_ci_high_percent"] is not None
    if not rgb:
        assert paired["relative_ci_high_percent"] is None
    duplicated = [dict(item, participant_id="same") for item in predictions]
    clustered = rq2_report(duplicated, modes)[0][-1]
    assert clustered["groups"] == 1
    assert clustered["relative_ci_high_percent"] is None
    assert paired["relative_drop_percent"] == loss
    assert paired["observed_below_10"] == (None if loss is None else loss < 10)
    assert sum(row["disagreement"] for row in pairs) == abs(rgb-silhouette)
    assert summaries[0]["FN"] == 10-rgb and summaries[1]["FN"] == 10-silhouette
