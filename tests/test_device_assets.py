import json
import shutil
import subprocess
from pathlib import Path

import pytest

from kneeguard.config import load_config
from kneeguard.webapp import create_app


def test_device_assets_require_login_and_only_serve_detector_files(tmp_path: Path):
    app = create_app(tmp_path)
    client = app.test_client()
    model = tmp_path / "models" / "pose_landmarker_lite.task"
    model.parent.mkdir(exist_ok=True)
    model.write_bytes(b"test model")
    segmenter = model.with_name("selfie_segmenter.tflite")
    segmenter.write_bytes(b"foreground")
    runtime = tmp_path / "node_modules" / "@mediapipe" / "tasks-vision"
    (runtime / "wasm").mkdir(parents=True)
    assets = {
        "vision_bundle.mjs": "text/javascript",
        "wasm/vision_wasm_module_internal.js": "text/javascript",
        "wasm/vision_wasm_module_internal.wasm": "application/wasm",
    }
    for name in assets:
        (runtime / name).write_bytes(b"test runtime")
    for name in ["pose.task", "person.tflite", *assets]:
        assert client.get("/device-assets/" + name).status_code == 302
    with client.session_transaction() as session:
        session["username"] = "test"
    with client.get("/device-assets/person.tflite") as response:
        assert response.data == b"foreground"
    segmenter.unlink()
    assert client.get("/device-assets/person.tflite").status_code == 503
    with client.get("/device-assets/pose.task") as response:
        assert response.data == b"test model"
    for name, mime in assets.items():
        with client.get("/device-assets/" + name) as response:
            assert response.mimetype == mime
            assert response.data == b"test runtime"
    assert client.get("/device-assets/../instance/kneeguard.db").status_code == 404
    assert client.get("/device-assets/package.json").status_code == 404
    model.unlink()
    assert client.get("/device-assets/pose.task").status_code == 503


def test_dashboard_only_uses_the_browser_camera(tmp_path: Path):
    app = create_app(tmp_path)
    app.template_folder = str(Path(__file__).resolve().parents[1] / "templates")
    client = app.test_client()
    assert client.get("/").status_code == 302
    with client.session_transaction() as session:
        session["username"] = "test"
    page = client.get("/")
    assert page.status_code == 200
    assert b'id="facing"' in page.data
    assert b'value="silhouette" selected>Silhouette' in page.data
    assert b'value="rgb">RGB' in page.data
    assert b'<video' not in page.data
    assert b'/device-assets/person.tflite' in page.data
    assert b'baseline-v1' not in page.data and b'mask-v1' not in page.data
    assert b'id="source"' not in page.data
    assert b"/video-feed" not in page.data
    for path in ("/api/start-camera", "/api/stop", "/api/upload"):
        assert client.post(path).status_code == 404
    for path in ("/video-feed", "/api/status", "/api/events"):
        assert client.get(path).status_code == 404


def test_restrict_rgb_preview(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text("privacy:\n  allow_rgb_preview: false\n")
    app = create_app(tmp_path)
    app.template_folder = str(Path(__file__).resolve().parents[1] / "templates")
    client = app.test_client()
    with client.session_transaction() as session:
        session["username"] = "test"
    page = client.get("/")
    assert b'value="silhouette" selected' in page.data
    assert b'value="rgb"' not in page.data
    assert b'"allowRGB": false' in page.data


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required")
def test_live_pose_inputs_alerts_and_switches() -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run(["node", "tests/live_pose.mjs"], input=json.dumps(load_config(root)["pose_v2"]),
                   cwd=root, text=True, check=True, timeout=20)
