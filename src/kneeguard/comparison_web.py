"""Research-only routes. One session-owned experiment, one background worker at a time."""

import hashlib
import io
import json
import platform
import secrets
import time
import zipfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Event, Lock, RLock, Thread, Timer

import cv2
from flask import abort, redirect, url_for, jsonify, render_template, request, send_file, session

from . import __version__
from .comparison_data import (
    COLUMNS,
    LIMIT,
    annotations,
    partition,
    prepare,
    validate_pair,
)
from .comparison_metrics import MIN_GROUPS, REPEATS
from .research import Cancelled, InvalidTrial, csv_bytes

# A discarded worker may still be inside a native call. Serialize detector and
# PyTorch work through that final cleanup, even across a rapid logout/new run.
COMPUTE = Lock()

FILES = {
    "comparison_predictions.csv": "predictions",
    "comparison_summary.csv": "summary",
    "training_history.csv": "history",
    "dataset_manifest.csv": "rows",
}
ARCHIVE = "comparison.zip"
CONFIG = "experiment_config.json"


def options(data):
    if not isinstance(data, dict):
        raise InvalidTrial("Set training parameters.")
    try:
        values = {k: int(str(data[k])) for k in ("epochs", "batch", "size", "frames", "split_seed")}
        values["lr"] = float(data["lr"])
        values["seeds"] = [int(k.strip()) for k in str(data["seeds"]).split(",")]
        values["device"] = data["device"]
    except (ValueError, KeyError, TypeError, OverflowError):
        raise InvalidTrial("Check the training parameters and comma-separated seeds.") from None
    seeds = values["seeds"]
    if not (
        1 <= len(set(seeds)) == len(seeds) <= 5
        and all(0 <= seed < 2**31 for seed in [*seeds, values["split_seed"]])
        and 1 <= values["epochs"] <= 100
        and 1 <= values["batch"] <= 8
        and values["size"] in (32, 64, 96, 112)
        and 4 <= values["frames"] <= 32
        and 0 < values["lr"] <= 0.01
        and values["device"] in ("auto", "cpu", "cuda", "mps")
    ):
        raise InvalidTrial("Check training limits. Use 1–5 distinct non-negative 31-bit seeds.")
    return values


class Experiment:
    automated = False

    def __init__(self, owner, rows, opts, cfg, expiry):
        self.owner = owner
        self.lock = RLock()
        self.cancel = Event()
        self.busy = self.deleted = False
        self.options = opts
        self.rows = rows
        self.timer = None
        self.history = []
        self.predictions = []
        self.summary = []
        self.checkpoints = {}
        self.pairs = {}
        self.phase = "upload"
        self.message = "Ready to generate pairs"
        self.error = ""
        self.started = self.done = 0
        self.total = len(rows)
        self.expiry = expiry
        self.settings = dict(experiment_id=secrets.token_hex(12))
        if opts is None:
            return
        pose = dict(cfg["pose"])
        path = Path(pose["model_path"])
        if not path.is_file():
            raise InvalidTrial("Download the configured pose model before starting.")
        pose["model_path"] = path.name
        pose["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        code = hashlib.sha256()
        for filename in (
            "comparison_data",
            "comparison_train",
            "comparison_metrics",
            "comparison_web",
            "pose",
        ):
            code.update(Path(__file__).with_name(filename + ".py").read_bytes())
        root = Path(__file__).resolve().parents[2]
        for script in ("prepare_silhouettes", "train_tiny3d", "evaluate_predictions"):
            code.update((root / "research" / (script + ".py")).read_bytes())
        self.settings = dict(
            consent_attested=True,
            review_attested=False,
            reproducibility="PyTorch deterministic algorithms; same-seed paired initialization and epoch shuffles",
            assignment="manifest" if opts.get("manual") else "seeded",
            opencv=cv2.__version__,
            comparison_source_sha256=code.hexdigest(),
            experiment_id=self.settings["experiment_id"],
            application_version=__version__,
            created_utc=datetime.now(timezone.utc).isoformat(),
            architecture="Tiny3DFallNet(3)",
            architecture_version=hashlib.sha256(
                (Path(__file__).resolve().parents[2] / "research" / "tiny3d.py").read_bytes()
            ).hexdigest(),
            hardware=platform.platform(),
            processor=platform.processor(),
            python=platform.python_version(),
            mediapipe=version("mediapipe"),
            numpy=version("numpy"),
            av=version("av"),
            preprocessing=dict(
                pose=pose,
                binary="mask >= threshold; black missing; white foreground",
                resize="square; RGB linear, mask nearest",
                channels=3,
                scale="0..1",
                sample="linspace first to last decoded index, floor; identical PTS",
                mask_quality="empty or foreground outside [1%,90%] before resizing",
            ),
            optimizer="AdamW",
            weight_decay=0.0001,
            objective="cross entropy",
            augmentation="none",
            stopping="fixed budget, earliest minimum validation loss",
            threshold_selection="validation balanced accuracy, nearest .5 then higher",
            split="linked participant/recording groups; manifest or seeded target 60/20/20",
            training=opts,
            class_mapping={"0": "non-fall", "1": "fall"},
            input_order="B,C,T,H,W; uint8 converted to float32",
            latency_unit="milliseconds per clip",
            mask_quality_policy="Keep all including empty and low-quality masks",
            stopping_policy="Fixed epochs with earliest minimum validation loss",
            train_shuffle="Python Random(training_seed * 10000 + epoch), filenames sorted case-insensitively",
            selection={},
            segmentation_policy="Keep all pairs including missing masks",
            target="relative accuracy loss <10%; first listed seed primary, other seeds replications",
            intervals=dict(
                method="paired test-group percentile bootstrap on accuracy, 95%",
                repeats=REPEATS,
                minimum_groups=MIN_GROUPS,
            ),
            inference="one clip, synchronized forward + softmax, transfer in excluded, alternating order",
            retention="Memory only. Session end, delete or restart. Inputs freed after evaluation.",
        )

    def check(self):
        if self.cancel.is_set() or time.time() >= self.expiry:
            raise Cancelled()

    def advance(self):
        with self.lock:
            self.done += 1

    def snapshot(self):
        with self.lock:
            eta = None
            if self.busy and self.phase == "training" and self.done > self.offset:
                eta = round(
                    (time.monotonic() - self.started)
                    * (self.total - self.done)
                    / (self.done - self.offset)
                )
            return dict(
                id=self.settings["experiment_id"],
                phase=self.phase,
                busy=self.busy,
                done=self.done,
                total=self.total,
                eta=eta,
                message=self.message,
                error=self.error,
                rows=self.rows,
                history=self.history.copy(),
                predictions=self.predictions,
                summary=self.summary,
                checkpoints=list(self.checkpoints),
                options=self.options,
                grouping_warning=self.options is not None and any(not r["participant_id"] for r in self.rows),
            )

    def release(self):
        self.pairs.clear()
        self.checkpoints.clear()
        self.rows.clear()
        self.predictions.clear()
        self.summary.clear()
        self.history.clear()

    def start(self, task, *args):
        self.cancel.clear()
        self.check()
        self.busy = True
        self.error = ""
        self.offset = self.done
        self.started = time.monotonic()

        def work():
            try:
                with COMPUTE:
                    self.check()
                    task(*args)
            except Cancelled:
                self.message = "Cancelled. Resume from the last completed epoch or prepared clip."
            except (InvalidTrial, PackageNotFoundError) as exc:
                self.error = str(exc)
            except Exception as exc:
                if "out of memory" in str(exc).lower():
                    self.error = "Out of memory. Start a smaller run or choose CPU."
                elif "deterministic" in str(exc).lower():
                    self.error = (
                        "Deterministic operation unavailable on this backend. Restart on CPU."
                    )
                else:
                    self.error = f"{type(exc).__name__}: {str(exc)[:240]}"
            finally:
                for argument in args:
                    if isinstance(argument, io.BytesIO):
                        argument.close()
                with self.lock:
                    self.busy = False
                    if self.deleted:
                        self.release()

        try:
            Thread(target=work, daemon=True, name="paired-experiment").start()
        except RuntimeError:
            self.busy = False
            raise

    def convert(self, stream, row, cfg):
        with stream:
            key = row["video_id"]

            def progress(n):
                self.message = f"Segmenting {key} · frame {n}"

            progress(0)
            remaining = LIMIT - sum(p["bytes"] for p in self.pairs.values())
            pair = prepare(stream, row, cfg, self.options, self.cancel, remaining, progress)
            self.check()
            validate_pair(pair, self.pairs)
            with self.lock:
                self.pairs[key] = pair
                row.update(pair["measurements"])
                self.advance()
                self.message = f"{key} paired"
                if self.done == len(self.rows):
                    self.phase = "review"
                    self.message = "Verify partitions and mask quality before training."

    def archive(self, name):
        def content(key):
            if key == CONFIG:
                return json.dumps(self.settings, indent=2, ensure_ascii=False).encode()
            items = getattr(self, FILES[key])
            flat = [
                {k: json.dumps(v) if isinstance(v, list) else v for k, v in item.items()}
                for item in items
            ]
            return csv_bytes(flat[0].keys(), flat)

        if name != ARCHIVE:
            return content(name)
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as bundle:
            for key in (*FILES, CONFIG):
                bundle.writestr(key, content(key))
        return output.getvalue()


def install_comparison(app, cfg, protected, sessions, current_batch):
    lock = RLock()
    workspace = None

    def clear(owner):
        nonlocal workspace
        with lock:
            if workspace and workspace.owner == owner:
                job = workspace
                with job.lock:
                    if job.timer:
                        job.timer.cancel()
                    job.deleted = True
                    job.cancel.set()
                    if not job.busy:
                        job.release()
                workspace = None

    def owned(key):
        if (
            not workspace
            or workspace.owner != session["owner"]
            or workspace.settings["experiment_id"] != key
        ):
            abort(404)
        return workspace

    @app.get("/research/comparison")
    @protected
    def comparison():
        from .temporal import DEFAULTS

        return render_template(
            "comparison.html", defaults=cfg.get("pose_v2", DEFAULTS), limit=app.config["MAX_CONTENT_LENGTH"],
            runtime=url_for("device_asset", name="vision_bundle.mjs"),
            model=url_for("device_asset", name="pose.task"),
            segmenter=url_for("device_asset", name="person.tflite"),
            decoder=url_for("device_asset", name="mediabunny.min.mjs"),
        )

    @app.get("/research/comparison/advanced")
    @protected
    def advanced_training():
        return redirect(url_for("comparison"))

    @app.get("/research/comparison/status")
    @protected
    def paired_status():
        with lock:
            if not workspace or workspace.owner != session["owner"]:
                return jsonify(None)
            return jsonify(workspace.snapshot())

    @app.get("/research/comparison/labels")
    @protected
    def paired_labels():
        batch = current_batch()
        if not batch or batch.owner != session["owner"] or batch.busy:
            return jsonify([])
        fields = (*COLUMNS, "onset_ms", "end_ms")
        return jsonify([{key: row.get(key) for key in fields} for row in batch.rows])

    @app.post("/research/comparison/new")
    @protected
    def new_comparison():
        nonlocal workspace
        if not request.content_length or request.content_length > 2 * 1024 * 1024:
            abort(413)
        body = request.get_json()
        if not isinstance(body, dict) or body.get("consent") is not True:
            return jsonify(error="Confirm research consent."), 400
        try:
            # Older training clients sent options before the mode selector existed.
            mode = body.get("mode", "advanced" if "options" in body else "rq2")
            if not isinstance(mode, str) or mode not in ("detector", "advanced", "study", "rq2"):
                raise InvalidTrial("Unknown comparison mode.")
            if mode not in ("study", "rq2") and request.content_length > 512 * 1024:
                abort(413)
            if mode in ("study", "rq2"):
                from .study import Study
                from .study_config import prepare_study, study_signer

                rows, settings = prepare_study(dict(body, mode=mode), cfg, app.secret_key)
                opts = settings
                experiment = Study
            elif mode == "detector":
                from .detector_comparison import DetectorExperiment, testing_rows

                opts = None
                rows = testing_rows(body.get("clips"))
                experiment = DetectorExperiment
            else:
                version("torch")
                opts = options(body.get("options"))
                rows = annotations(body.get("clips"))
                opts["manual"] = any(row["split"] for row in rows)
                partition(rows, opts["split_seed"])
                experiment = Experiment
            with lock:
                if workspace:
                    return jsonify(
                        error="An experiment already exists. Delete it or log out first."
                    ), 409
                owner = session["owner"]
                job = experiment(owner, rows, opts, cfg, sessions[owner])
                if mode in ("study", "rq2"):
                    job.settings.update(settings)
                    job.signer = study_signer(app.secret_key)
                workspace = job
                timer = Timer(max(0, job.expiry - time.time()), clear, args=(owner,))
                job.timer = timer
                timer.daemon = True
                timer.start()
                return jsonify(job.snapshot())
        except OSError:
            return jsonify(
                error="Model or source file unavailable. Check the project installation."
            ), 400
        except PackageNotFoundError:
            return jsonify(error="Install PyTorch in the project environment first."), 400
        except InvalidTrial as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/research/comparison/<key>/clip/<int:index>")
    @protected
    def paired_upload(key, index):
        with lock:
            job = owned(key)
            if job.busy or job.phase != "upload" or index != job.done:
                abort(409)
            local = job.settings.get("rq2", False) and "device" in job.settings
            if local and not request.is_json:
                abort(415)
            if local and request.content_length and request.content_length > 16 * 1024**2:
                abort(413)
            if (
                not request.content_length
                or request.content_length > app.config["MAX_CONTENT_LENGTH"]
            ):
                abort(413)
            # The upload can block on a slow link. Do not hold the workspace lock
            # across request reads: logout, deletion and cancellation must stay responsive.
            job.busy = True
            job.cancel.clear()
            job.error = ""
            job.message = "Receiving " + job.rows[index]["video_id"]
        stream = io.BytesIO()
        try:
            while chunk := request.stream.read(1024 * 1024):
                job.check()
                stream.write(chunk)
            stream.seek(0)
            with lock:
                job.check()
                job.start(job.collect if local else job.convert, stream, job.rows[index], cfg)
                stream = None  # ownership transferred to the conversion thread
        except Cancelled:
            return jsonify(cancelled=True)
        finally:
            if stream is not None:
                stream.close()
                with job.lock:
                    job.busy = False
                    if job.deleted:
                        job.release()
        return jsonify(accepted=True), 202

    @app.post("/research/comparison/<key>/<action>")
    @protected
    def paired_action(key, action):
        with lock:
            job = owned(key)
            if action == "delete":
                clear(job.owner)
                return jsonify(deleted=True)
            if action == "cancel":
                if job.busy:
                    job.cancel.set()
                return jsonify(cancelled=True)
            if job.options is None:
                if job.automated:
                    abort(409)
                if action != "compare" or job.busy or job.phase not in ("review", "comparing"):
                    abort(409)
                if job.phase == "review":
                    job.phase = "comparing"
                    job.done = 0
                job.start(job.evaluate, cfg)
                return jsonify(accepted=True), 202
            if action != "train" or job.busy or job.phase not in ("review", "training"):
                abort(409)
            if job.phase == "review":
                review = request.get_json()
                if not isinstance(review, dict) or review.get("reviewed") is not True:
                    abort(400)
                job.settings["review_attested"] = True
                job.phase = "training"
                job.done = 0
                tests = sum(r["split"] == "test" for r in job.rows)
                job.total = len(job.options["seeds"]) * (2 * job.options["epochs"] + tests)
            else:
                job.done = len(job.history)

            def run():
                from .comparison_train import train

                train(job)

            job.start(run)
            return jsonify(accepted=True), 202

    @app.get("/research/comparison/<key>/download/<name>")
    @protected
    def paired_download(key, name):
        with lock:
            job = owned(key)
            with job.lock:
                if job.options is None:
                    # Keep the original archive keys for existing API clients.
                    aliases = {key.removeprefix("rq2_"): key for key in job.exports}
                    archive_name = aliases.get(name, name)
                    if job.phase != "complete" or archive_name not in job.exports:
                        abort(404)
                    data = job.archive(archive_name)
                elif name.endswith(".pt") and name[:-3] in job.checkpoints:
                    data = job.checkpoints[name[:-3]]
                elif name in (*FILES, CONFIG, ARCHIVE) and job.phase == "complete":
                    data = job.archive(name)
                else:
                    abort(404)
        return send_file(
            io.BytesIO(data),
            as_attachment=True,
            download_name=name,
            mimetype=(
                "text/csv" if name.endswith(".csv") else
                "application/json" if name.endswith(".json") else
                "application/zip" if name.endswith(".zip") else "application/octet-stream"
            ),
        )

    return clear
