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

    return app
