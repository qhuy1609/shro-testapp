"""Single-process, session-scoped access control for the local prototype."""

import hmac
import io
import json
import os
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from threading import Event, Lock

from flask import abort, jsonify, render_template, request, send_file, session
from werkzeug.exceptions import RequestEntityTooLarge

LIFETIME = 4 * 3600


def install_research(app, cfg):
    username = os.getenv("RESEARCH_USERNAME", "").strip().lower()
    password = os.getenv("RESEARCH_PASSWORD", "").encode()
    sessions = {}
    lock = Lock()

    def login(name, supplied):
        if not username or name.strip().lower() != username or not password:
            return False
        if not hmac.compare_digest(password, supplied.encode()):
            return False
        forget()
        session.clear()
        owner = secrets.token_hex(32)
        with lock:
            now = time.time()
            for key in list(sessions):
                if sessions[key] <= now:
                    del sessions[key]
            sessions[owner] = now + LIFETIME
        session.update(username=username, researcher=True, owner=owner, csrf=secrets.token_hex(32))
        return True

    def forget():
        with lock:
            sessions.pop(session.get("owner"), None)

    def protected(view):
        @wraps(view)
        def guard(*args, **kwargs):
            if not username or session.get("username") != username or not session.get("researcher"):
                abort(403)
            if sessions.get(session.get("owner"), 0) <= time.time():
                forget()
                session.clear()
                abort(403)
            if request.method != "GET" and not secrets.compare_digest(
                session.get("csrf", "").encode(),
                request.headers.get("X-Research-Token", "").encode(),
            ):
                abort(403)
            return view(*args, **kwargs)

        return guard

    @app.after_request
    def private(response):
        if request.path.startswith("/research"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; media-src blob:; frame-ancestors 'none'; form-action 'self'"
            )
        return response

    @app.get("/research")
    @protected
    def research():
        return render_template("research.html")

    return username, login, forget
