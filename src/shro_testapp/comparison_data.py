"""Paired, memory-only stimuli for the researcher comparison."""

import hashlib
import random
import zlib
from pathlib import Path

import av
import cv2
import numpy as np

from .pose import MediaPipePoseEstimator
from .research import META, Cancelled, InvalidTrial, metadata, video_format

PARTITIONS = ("train", "validation", "test")
LIMIT = 512 * 1024**2
COLUMNS = ("filename", "ground_truth", *META, "source_dataset", "recording_id", "split")


def annotations(items):
    if not isinstance(items, list) or not 6 <= len(items) <= 100:
        raise InvalidTrial("Use 6–100 clips, with both classes in each partition.")
    names = set()
    rows = []
    for item in items:
        if not isinstance(item, dict) or any(
            k not in COLUMNS or not isinstance(v, str) or len(v) > 240 for k, v in item.items()
        ):
            raise InvalidTrial("Use the comparison template and short metadata values.")
        row = metadata({k: v for k, v in item.items() if k in ("filename", "ground_truth", *META)})
        for key in ("source_dataset", "recording_id", "split"):
            row[key] = item.get(key, "").strip()
        if not row["source_dataset"] or not (row["participant_id"] or row["recording_id"]):
            raise InvalidTrial(
                "Supply a source dataset and participant or original recording group for every clip."
            )
        key = row["filename"].casefold()
        if key in names:
            raise InvalidTrial("Duplicate filename. Use one unique name per RGB clip.")
        names.add(key)
        rows.append(row)
    rows.sort(key=lambda r: r["filename"].casefold())
    for index, row in enumerate(rows):
        row["video_id"] = f"V{index + 1:04d}"
    return rows


def partition(rows, seed=315):
    # Connected components keep participants and overlapping recording groups together,
    # including when different participants occur in the same recording.
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in ("participant_id", "recording_id"):
            value = row[key].casefold()
            if value:
                parents[root(i)] = root(seen.setdefault((key, value), i))
    groups = sorted({root(i) for i in range(len(rows))})
    if len(groups) < 3:
        raise InvalidTrial("Need at least three independent groups.")
    ids = [groups.index(root(i)) for i in range(len(rows))]
    counts = np.zeros((len(groups), 2), dtype=int)
    for g, row in zip(ids, rows):
        counts[g, int(row["ground_truth"] == "fall")] += 1
    if (np.count_nonzero(counts, axis=0) < 3).any():
        raise InvalidTrial("Each class needs at least three independent groups.")
    if any(r["split"] for r in rows):
        assignment = {}
        for g, row in zip(ids, rows):
            split = row["split"].lower()
            if split not in PARTITIONS or assignment.setdefault(g, split) != split:
                raise InvalidTrial(
                    "Assign train, validation or test to every clip. A linked group cannot cross partitions."
                )
        best = [assignment[g] for g in range(len(groups))]
    else:
        rng = random.Random(seed)
        best = None
        cost = float("inf")
        order = list(range(len(groups)))
        # Search only labels and group membership, never model predictions.
        for iteration in range(3000):
            rng.shuffle(order)
            n = max(1, round(len(groups) * (0.20 if iteration % 2 else 0.30)))
            parts = [order[2 * n :], order[:n], order[n : 2 * n]]
            totals = np.array([counts[part].sum(axis=0) for part in parts])
            if not totals.all():
                continue
            distance = np.square(
                totals / counts.sum(axis=0) - np.array([[0.6], [0.2], [0.2]])
            ).sum()
            if distance < cost:
                cost = distance
                best = [None] * len(groups)
                for split, part in zip(PARTITIONS, parts):
                    for g in part:
                        best[g] = split
        if not best:
            raise InvalidTrial(
                "No balanced group split found. Provide explicit splits or more groups."
            )
    for split in PARTITIONS:
        if len({r["ground_truth"] for g, r in zip(ids, rows) if best[g] == split}) != 2:
            raise InvalidTrial(f"Both classes required in {split}.")
    for row, group in zip(rows, ids):
        row.update(split=best[group], independent_group=f"G{group + 1:03}")


def decode(data, name):
    fmt = video_format(data, name)
    with av.open(data, format=fmt, options={"protocol_whitelist": "pipe"}) as container:
        if not container.streams.video:
            raise InvalidTrial("No video stream.")
        stream = container.streams.video[0]
        if not 0 < stream.width * stream.height <= 4096 * 2160:
            raise InvalidTrial("Use clips up to 4K.")
        index = -1
        for index, frame in enumerate(container.decode(stream)):
            if index >= 5400 or frame.width * frame.height > 4096 * 2160:
                raise InvalidTrial("Limit is 5,400 frames per clip and 4K resolution.")
            if frame.pts is None or frame.is_corrupt or not frame.time_base:
                raise InvalidTrial("Corrupt frame or missing presentation timestamp.")
            yield frame
        if fmt == "mov" and stream.frames and index + 1 < stream.frames:
            raise InvalidTrial("Container advertises more frames than were decoded.")


def prepare(data, row, cfg, options, stop, budget, report):
    from research.prepare_silhouettes import binary_mask
    from research.train_tiny3d import sample_indices

    size, length = options["size"], options["frames"]
    original = hashlib.sha256()
    while chunk := data.read(1024 * 1024):
        if stop.is_set():
            raise Cancelled()
        original.update(chunk)
    data.seek(0)
    times = []
    masks = []
    signatures = set()
    signature = hashlib.sha256()
    failed = poor = 0
    used = length * size * size * 4
    if not Path(cfg["pose"]["model_path"]).is_file():
        raise InvalidTrial("Download the configured pose model first.")
    estimator = MediaPipePoseEstimator(cfg["pose"])
    try:
        if estimator.mode != "tasks":
            raise InvalidTrial("Requires MediaPipe Tasks VIDEO mode.")
        for frame in decode(data, row["filename"]):
            if stop.is_set():
                raise Cancelled()
            pts = frame.pts * frame.time_base
            if not times:
                origin = pts
                frame_shape = (frame.height, frame.width)
            if (frame.height, frame.width) != frame_shape:
                raise InvalidTrial("Frame dimensions changed within the clip.")
            ms = round((pts - origin) * 1000)
            if times and ms <= times[-1]:
                raise InvalidTrial("Timestamps must increase at millisecond precision.")
            times.append(ms)
            image = frame.to_ndarray(format="bgr24")
            # Detect identical decoded clips and shared non-trivial frames even after remuxing.
            thumb = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
            fingerprint = hashlib.sha256(thumb.tobytes()).digest()
            signature.update(fingerprint)
            if thumb.std() > 6:
                signatures.add(fingerprint)
            result = estimator.process(image, ms / 1000)
            mask = binary_mask(result, image.shape[:2], cfg["pose"]["segmentation_threshold"])
            fraction = cv2.countNonZero(mask) / mask.size
            if not fraction:
                failed += 1
            elif fraction < 0.01 or fraction > 0.90:
                poor += 1
            scaled = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
            packed = zlib.compress(np.packbits(scaled).tobytes())
            masks.append(packed)
            used += len(packed) + 256
            if used > budget:
                raise InvalidTrial("Memory limit reached. Use fewer clips or smaller inputs.")
            if len(times) % 10 == 0:
                report(len(times))
        if not times:
            raise InvalidTrial("Empty clip.")
        duration = (
            float((pts - origin + frame.duration * frame.time_base) * 1000)
            if frame.duration
            else None
        )
    finally:
        estimator.close()
    # Re-decode this same upload for exactly the RGB indices used by the mask stream.
    data.seek(0)
    indices = sample_indices(len(times), length)
    rgb = []
    i = -1
    for i, frame in enumerate(decode(data, row["filename"])):
        if stop.is_set():
            raise Cancelled()
        if i >= len(times) or round((frame.pts * frame.time_base - origin) * 1000) != times[i]:
            raise InvalidTrial("Presentation timestamps changed between passes.")
        if len(rgb) < length and i == indices[len(rgb)]:
            resized = cv2.resize(frame.to_ndarray(format="rgb24"), (size, size))
            while len(rgb) < length and indices[len(rgb)] == i:
                rgb.append(resized)
    if len(rgb) != length or i + 1 != len(times):
        raise InvalidTrial("Representation length mismatch.")
    metadata = dict(
        source_sha256=original.hexdigest(),
        source_width=frame_shape[1],
        source_height=frame_shape[0],
        timeline_sha256=hashlib.sha256(np.asarray(times, dtype="<i8").tobytes()).hexdigest(),
        frame_count=len(times),
        duration_ms=duration,
        last_pts_ms=times[-1],
        sampled_indices=indices.tolist(),
        sampled_ms=[times[j] for j in indices],
        missing_masks=failed,
        low_quality_masks=poor,
        decoded_sha256=signature.hexdigest(),
        mask_sha256=hashlib.sha256(b"".join(masks)).hexdigest(),
    )
    return dict(
        rgb=np.stack(rgb),
        masks=masks,
        times=times,
        signatures=signatures,
        measurements=metadata,
        bytes=used,
    )


def validate_pair(pair, existing):
    for other in existing.values():
        if pair["measurements"]["decoded_sha256"] == other["measurements"]["decoded_sha256"]:
            raise InvalidTrial("Duplicate decoded clip. Remove duplicates and restart.")
        if pair["signatures"] & other["signatures"]:
            raise InvalidTrial("Shared decoded frame. Review overlapping recordings and restart.")
