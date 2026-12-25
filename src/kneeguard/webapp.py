from __future__ import annotations

import logging
import os
import secrets
from functools import wraps
from pathlib import Path
from typing import Callable

from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from .config import load_config
from .pose import person_mask_path
from .research_web import install_research
from .storage import LocalStore

logger = logging.getLogger(__name__)


def create_app(root: Path) -> Flask:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(root)
    instance = root / "instance"
    app = Flask(
        __name__,
        template_folder=str(root / "templates"),
        static_folder=str(root / "static"),
    )
    app.secret_key = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "").lower() in ("1", "true", "yes"),
    )
    app.config["MAX_CONTENT_LENGTH"] = int(cfg["app"]["max_upload_mb"]) * 1024 * 1024

    store = LocalStore(instance / "kneeguard.db")

    reserved, researcher_login, forget_batch = install_research(app, cfg)

    def login_required(view: Callable):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if "username" not in session:
                return redirect(url_for("login"))
            return view(*args, **kwargs)

        return wrapped

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            if reserved and username.strip().lower() == reserved:
                flash("Choose another username.", "error")
                return render_template("register.html")
            if store.create_user(username, password):
                flash("Account created. You can log in now.", "success")
                return redirect(url_for("login"))
            flash("Use a unique username and a password of at least 8 characters.", "error")
        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            if researcher_login(username, password):
                return redirect(url_for("research"))
            if username.strip().lower() != reserved and store.authenticate(username, password):
                forget_batch()
                session.clear()
                session["username"] = username.strip().lower()
                return redirect(url_for("dashboard"))
            flash("Invalid username or password.", "error")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        forget_batch()
        session.clear()
        return redirect(url_for("login"))

    @app.route("/")
    @login_required
    def dashboard():
        if session.get("researcher"):
            return redirect(url_for("research"))
        return render_template(
            "dashboard.html",
            username=session["username"],
            device_settings={
                "allowRGB": cfg["privacy"]["allow_rgb_preview"] is True,
                "pose": {key: value for key, value in cfg["pose"].items() if key != "model_path"},
                "processing": cfg["processing"],
                "rules": cfg["pose_v2"],
                "segmenter": url_for("device_asset", name="person.tflite"),
                "model": url_for("device_asset", name="pose.task"),
                "runtime": url_for("device_asset", name="vision_bundle.mjs"),
            },
        )

    @app.get("/device-assets/<path:name>")
    @login_required
    def device_asset(name: str):
        mime_types = {
            "mediabunny.min.mjs": "text/javascript",
            "pose.task": "application/octet-stream",
            "person.tflite": "application/octet-stream",
            "vision_bundle.mjs": "text/javascript",
            "wasm/vision_wasm_module_internal.js": "text/javascript",
            "wasm/vision_wasm_module_internal.wasm": "application/wasm",
        }
        if name not in mime_types:
            return "Unknown device asset", 404
        if name == "mediabunny.min.mjs":
            path = root / "node_modules" / "mediabunny" / "dist" / "bundles" / name
        elif name == "pose.task":
            path = Path(cfg["pose"]["model_path"])
        elif name == "person.tflite":
            path = person_mask_path(cfg["pose"])
        else:
            path = root / "node_modules" / "@mediapipe" / "tasks-vision" / name
        if not path.is_file():
            logger.warning("Missing device detector asset %s. See README for setup.", name)
            return "Device detector unavailable", 503
        return send_file(path, mimetype=mime_types[name])

    return app
