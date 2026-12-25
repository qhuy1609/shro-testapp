"""Single-process, session-scoped batch runner for the local prototype."""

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

from .research import (
    MAX_FRAMES,
    PIPELINE,
    Cancelled,
    InvalidTrial,
    breakdown,
    configuration,
    export,
    metadata,
    process_video,
)

LIFETIME = 4 * 3600
MAX_CLIPS = 100


@dataclass
class Batch:
    owner: str
    settings: dict
    clips: list
    rows: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    cancelled: Event = field(default_factory=Event)
    busy: bool = False

    @property
    def finished(self):
        return self.cancelled.is_set() or len(self.rows) == len(self.clips)

    @property
    def metrics(self):
        return list(breakdown(self.rows, self.frames))


def install_research(app, cfg):
    username = os.getenv("RESEARCH_USERNAME", "").strip().lower()
    password = os.getenv("RESEARCH_PASSWORD", "").encode()
    sessions = {}
    lock = Lock()
    batch = None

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
        nonlocal batch
        clear_comparison(session.get("owner"))
        with lock:
            sessions.pop(session.get("owner"), None)
            if batch and batch.owner == session.get("owner"):
                batch.cancelled.set()
                if not batch.busy:
                    batch = None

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

    def owned(batch_id):
        if not batch or batch.owner != session["owner"] or batch.settings["batch_id"] != batch_id:
            abort(404)
        return batch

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
        return render_template(
            "research.html", limit=app.config["MAX_CONTENT_LENGTH"], max_clips=MAX_CLIPS
        )

    @app.post("/research/batch")
    @protected
    def begin():
        nonlocal batch
        if not request.content_length or request.content_length > 512 * 1024:
            abort(413)
        body = request.get_json()
        clips = body.get("clips") if isinstance(body, dict) else None
        if not isinstance(clips, list) or not 1 <= len(clips) <= MAX_CLIPS:
            return jsonify(error="Invalid batch size."), 400
        experiment = body.get("experiment", "")
        if not isinstance(experiment, str) or len(experiment) > 120:
            return jsonify(error="Use a short experiment name."), 400
        with lock:
            in_use = (
                batch
                and batch.owner != session["owner"]
                and sessions.get(batch.owner, 0) > time.time()
            )
            if batch and (batch.busy or in_use):
                return jsonify(
                    error="Research workspace is in use. Finish and log out of the other session first."
                ), 409
            try:
                settings = configuration(cfg)
            except OSError:
                return jsonify(error="Model files are inaccessible. Check model paths and permissions."), 503
            settings.update(
                batch_id=secrets.token_hex(12),
                experiment=experiment,
                started_utc=datetime.now(timezone.utc).isoformat(),
                selected_clips=len(clips),
            )
            batch = Batch(session["owner"], settings, clips)
        return jsonify(settings)

    @app.post("/research/<batch_id>/trial/<int:index>")
    @protected
    def trial(batch_id, index):
        with lock:
            job = owned(batch_id)
            if job.busy or job.finished or index != len(job.rows):
                abort(409)
            job.busy = True
        row = dict(
            trial_id=f"{batch_id}-{index + 1:03}",
            pipeline=PIPELINE,
            configuration=json.dumps(job.settings, ensure_ascii=False),
            status="failed",
        )
        frames = []
        try:
            item = job.clips[index]
            if isinstance(item, dict):
                row.update(
                    {
                        k: v[:240]
                        for k, v in item.items()
                        if k in ("filename", "ground_truth", "participant_id", "activity")
                        and isinstance(v, str)
                    }
                )
            row.update(metadata(item))
            if job.cancelled.is_set():
                raise Cancelled()
            if (
                not request.content_length
                or request.content_length > app.config["MAX_CONTENT_LENGTH"]
            ):
                raise InvalidTrial("Missing video or upload exceeds the configured limit.")
            # Raw request body avoids multipart spooling. No RGB file is written to disk.
            with io.BytesIO() as clip:
                while chunk := request.stream.read(1024 * 1024):
                    if job.cancelled.is_set():
                        raise Cancelled()
                    clip.write(chunk)
                clip.seek(0)
                process_video(clip, cfg, row, frames, job.cancelled, MAX_FRAMES - len(job.frames))
        except Cancelled:
            row.update(status="cancelled", error="Cancelled")
        except InvalidTrial as exc:
            row.update(error=str(exc))
        except RequestEntityTooLarge:
            row.update(error="Upload exceeds the configured limit.")
        except Exception as exc:
            row.update(
                error=f"{type(exc).__name__}: decoding or detection failed. Check clip and models."
            )
        finally:
            if row["status"] != "completed":
                row["frame_count"] = len(frames)
            with lock:
                job.frames.extend(frames)
                job.rows.append(row)
                job.busy = False
                if job.owner not in sessions:
                    job.frames.clear()
                    job.rows.clear()
                    job.clips.clear()
        return jsonify(row)

    @app.post("/research/<batch_id>/cancel")
    @protected
    def cancel(batch_id):
        with lock:
            job = owned(batch_id)
            if not job.finished:
                job.cancelled.set()
        return jsonify(cancelled=job.cancelled.is_set())

    @app.get("/research/<batch_id>/results")
    @protected
    def results(batch_id):
        job = owned(batch_id)
        if job.busy or not job.finished:
            abort(409)
        return jsonify(trials=job.rows, metrics=job.metrics, cancelled=job.cancelled.is_set())

    @app.get("/research/<batch_id>/download/<name>")
    @protected
    def download(batch_id, name):
        job = owned(batch_id)
        if name not in (
            "trial_results.csv",
            "frame_metrics.csv",
            "summary_metrics.csv",
            "results.zip",
        ):
            abort(404)
        if job.busy or not job.finished:
            abort(409)
        return send_file(
            io.BytesIO(export(job, name)),
            download_name=name,
            as_attachment=True,
            mimetype="application/zip" if name.endswith(".zip") else "text/csv",
        )

    from .comparison_web import install_comparison

    clear_comparison = install_comparison(app, cfg, protected, sessions, lambda: batch)
    return username, login, forget
