from pathlib import Path

from shro_testapp.webapp import create_app


def test_device_assets_require_login_and_only_serve_detector_files(tmp_path: Path):
    app = create_app(tmp_path)
    client = app.test_client()
    model = tmp_path / "models" / "pose_landmarker_lite.task"
    model.parent.mkdir(exist_ok=True)
    model.write_bytes(b"test model")
    runtime = tmp_path / "node_modules" / "@mediapipe" / "tasks-vision"
    (runtime / "wasm").mkdir(parents=True)
    assets = {
        "vision_bundle.mjs": "text/javascript",
        "wasm/vision_wasm_module_internal.js": "text/javascript",
        "wasm/vision_wasm_module_internal.wasm": "application/wasm",
    }
    for name in assets:
        (runtime / name).write_bytes(b"test runtime")
    for name in ["pose.task", *assets]:
        assert client.get("/device-assets/" + name).status_code == 302
    with client.session_transaction() as session:
        session["username"] = "test"
    with client.get("/device-assets/pose.task") as response:
        assert response.data == b"test model"
    for name, mime in assets.items():
        with client.get("/device-assets/" + name) as response:
            assert response.mimetype == mime
            assert response.data == b"test runtime"
    assert client.get("/device-assets/../instance/shro_testapp.db").status_code == 404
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
    assert b'id="source"' not in page.data
    assert b"/video-feed" not in page.data
    for path in ("/api/start-camera", "/api/stop", "/api/upload"):
        assert client.post(path).status_code == 404
    for path in ("/video-feed", "/api/status", "/api/events"):
        assert client.get(path).status_code == 404
