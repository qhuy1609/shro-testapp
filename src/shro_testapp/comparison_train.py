"""Matched runs. Imported by the background worker only."""

import copy
import io
import os
import random
import time
import zlib

import numpy as np
import torch
from torch import nn

from research.train_tiny3d import Tiny3DFallNet, clip_array, optimizer_for

from .comparison_metrics import MODES, summarize, threshold
from .research import InvalidTrial


def device_for(requested):
    available = ["cpu"]
    if torch.cuda.is_available():
        available.insert(0, "cuda")
    if torch.backends.mps.is_available():
        available.insert(0, "mps")
    if requested == "auto":
        return available[0]
    if requested not in available:
        raise InvalidTrial("Selected accelerator unavailable. Select CPU or Auto.")
    return requested


def inputs(pair, mode, size):
    # The mask loader cannot use any RGB, coordinates or landmarks.
    if mode == "rgb":
        frames = pair["rgb"]
    else:
        masks = []
        for i in pair["measurements"]["sampled_indices"]:
            bits = np.frombuffer(zlib.decompress(pair["masks"][i]), dtype=np.uint8)
            masks.append(np.unpackbits(bits, count=size * size).reshape(size, size))
        frames = np.repeat(np.stack(masks)[..., None], 3, axis=-1) * 255
    return torch.from_numpy(clip_array(frames))


def run_epoch(model, subset, job, mode, optimizer=None):
    model.train(optimizer is not None)
    scores, labels = [], []
    loss_total = 0.0
    for start in range(0, len(subset), job.options["batch"]):
        job.check()
        rows = subset[start : start + job.options["batch"]]
        x = torch.stack([inputs(job.pairs[r["video_id"]], mode, job.options["size"]) for r in rows])
        y = [int(r["ground_truth"] == "fall") for r in rows]
        target = torch.tensor(y, device=job.device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x.to(job.device))
            loss = nn.functional.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise InvalidTrial("Nonfinite loss. Check learning rate and restart.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        loss_total += loss.item() * len(rows)
        scores.extend(logits.detach().softmax(1)[:, 1].cpu().tolist())
        labels.extend(y)
    accuracy = float(np.mean((np.asarray(scores) >= 0.5) == labels))
    return loss_total / len(labels), accuracy, labels, scores


def fit(job, seed, mode):
    opts = job.options
    torch.manual_seed(seed)
    model = Tiny3DFallNet(input_channels=3).to(job.device)
    optimizer = optimizer_for(model, opts["lr"])
    key = f"{seed}-{mode}"
    checkpoint = job.checkpoints.get(key)
    best = None
    first = 1
    if checkpoint:
        state = torch.load(io.BytesIO(checkpoint), map_location=job.device, weights_only=True)
        if state["epoch"] == opts["epochs"]:
            return
        first = state["epoch"] + 1
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best = state["best"]
    train = [r for r in job.rows if r["split"] == "train"]
    validation = [r for r in job.rows if r["split"] == "validation"]
    for epoch in range(first, opts["epochs"] + 1):
        job.check()
        job.message = f"Training {mode} · seed {seed} · epoch {epoch}/{opts['epochs']}"
        shuffled = train.copy()
        random.Random(seed * 10000 + epoch).shuffle(shuffled)
        loss, accuracy, _, _ = run_epoch(model, shuffled, job, mode, optimizer)
        val_loss, val_accuracy, labels, scores = run_epoch(model, validation, job, mode)
        if best is None or val_loss < best["loss"]:
            best = dict(
                model=copy.deepcopy(model.state_dict()),
                epoch=epoch,
                loss=val_loss,
                threshold=threshold(labels, scores),
            )
        record = dict(
            training_seed=seed,
            representation=mode,
            epoch=epoch,
            training_loss=loss,
            validation_loss=val_loss,
            training_accuracy=accuracy,
            validation_accuracy=val_accuracy,
        )
        output = io.BytesIO()
        torch.save(
            dict(
                epoch=epoch,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                best=best,
                seed=seed,
                representation=mode,
                options=opts,
                experiment_id=job.settings["experiment_id"],
            ),
            output,
        )
        with job.lock:
            job.checkpoints[key] = output.getvalue()
            job.settings["selection"][key] = {k: v for k, v in best.items() if k != "model"}
            job.history.append(record)
            job.advance()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    if device == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def evaluate(job, seed):
    models = {}
    for mode in MODES:
        state = torch.load(
            io.BytesIO(job.checkpoints[f"{seed}-{mode}"]), map_location="cpu", weights_only=True
        )
        model = Tiny3DFallNet(input_channels=3)
        model.load_state_dict(state["best"]["model"])
        models[mode] = (model.to(job.device).eval(), state["best"]["threshold"])
        # Warm both independent classifiers without observing any held-out clip.
        warmup = torch.zeros(
            (1, 3, job.options["frames"], job.options["size"], job.options["size"]),
            device=job.device,
        )
        models[mode][0](warmup)
        sync(job.device)
    rows = []
    for i, row in enumerate(r for r in job.rows if r["split"] == "test"):
        job.check()
        job.message = f"Paired test · seed {seed} · {row['video_id']}"
        pair = job.pairs[row["video_id"]]
        truth = int(row["ground_truth"] == "fall")
        result = dict(**row, truth=truth, training_seed=seed)
        for mode in MODES[:: (-1 if i % 2 else 1)]:
            model, cutoff = models[mode]
            x = inputs(pair, mode, job.options["size"]).unsqueeze(0).to(job.device)
            sync(job.device)
            start = time.perf_counter()
            probability = model(x).softmax(1)[0, 1].item()
            sync(job.device)
            latency = (time.perf_counter() - start) * 1000
            if not np.isfinite(probability):
                raise InvalidTrial("Undefined test probability; no comparisons released.")
            predicted = int(probability >= cutoff)
            result[mode + "_probability"] = probability
            result[mode + "_threshold"] = cutoff
            result[mode + "_prediction"] = predicted
            result[mode + "_correct"] = predicted == truth
            result[mode + "_latency_ms"] = latency
        result["disagreement"] = result["rgb_correct"] != result["silhouette_correct"]
        rows.append(result)
        job.advance()
    return rows


def _train(job):
    job.message = "Loading PyTorch"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    job.device = device_for(job.options["device"])
    torch.use_deterministic_algorithms(True)
    if job.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    job.settings.update(
        deterministic_algorithms=True,
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        cudnn=torch.backends.cudnn.version(),
        torch=str(torch.__version__),
        device=job.device,
        cpu_threads=torch.get_num_threads(),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if job.device == "cuda" else None,
        parameters=sum(p.numel() for p in Tiny3DFallNet().parameters()),
    )
    for seed in job.options["seeds"]:
        for mode in MODES:
            job.check()
            fit(job, seed, mode)
    # No test-set feedback is returned until every model and threshold is frozen.
    predictions, summaries = [], []
    for seed in job.options["seeds"]:
        rows = evaluate(job, seed)
        predictions.extend(rows)
        summaries.extend(summarize(rows, seed))
    job.check()
    with job.lock:
        job.predictions, job.summary = predictions, summaries
        job.pairs.clear()
        job.phase = "complete"
        job.message = "Evaluation complete. Paired inputs released."


def train(job):
    """Keep experiment-specific Torch settings out of other prototype workflows."""
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=None if torch.cuda.is_available() else []):
            _train(job)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
