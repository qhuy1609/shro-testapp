from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Union

import cv2
import numpy as np

from .models import DetectorState
from .pipeline import FallDetectionPipeline

logger = logging.getLogger(__name__)


class VideoWorker:
    def __init__(
        self,
        config: dict,
        event_callback: Callable[[dict, np.ndarray], None],
    ):
        self.config = config
        self.event_callback = event_callback
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._latest_jpeg: Optional[bytes] = None
        self._status = {
            "running": False,
            "source": None,
            "state": DetectorState.NO_POSE.value,
            "score": 0.0,
            "message": "Idle",
            "fps": 0.0,
            "latency_ms": 0.0,
        }
        self._delete_after: Optional[Path] = None

    def start(self, source: Union[int, str], delete_after: Optional[Path] = None) -> None:
        self.stop()
        self._stop.clear()
        self._delete_after = delete_after
        self._thread = threading.Thread(
            target=self._run,
            args=(source,),
            daemon=True,
            name="shro-testapp-video-worker",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._thread = None
        self._cleanup_temp_file()

    def _cleanup_temp_file(self) -> None:
        path = self._delete_after
        self._delete_after = None
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except Exception:
                logger.exception("Could not delete temporary upload %s", path)

    def _set_status(self, **updates) -> None:
        with self._lock:
            self._status.update(updates)

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def _run(self, source: Union[int, str]) -> None:
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            self._set_status(running=False, message=f"Could not open source: {source}")
            self._cleanup_temp_file()
            return

        pipeline = None
        try:
            pipeline = FallDetectionPipeline(self.config)
            self._set_status(running=True, source=str(source), message="Processing locally")
            max_fps = max(1.0, float(self.config["processing"].get("max_fps", 15)))
            min_interval = 1.0 / max_fps
            last_frame_time = 0.0
            fps_clock = time.perf_counter()
            fps_frames = 0
            measured_fps = 0.0

            while not self._stop.is_set():
                ok, raw_frame = capture.read()
                if not ok:
                    break

                now = time.perf_counter()
                sleep_for = min_interval - (now - last_frame_time)
                if sleep_for > 0:
                    time.sleep(sleep_for)
                last_frame_time = time.perf_counter()

                processed = pipeline.process(raw_frame)
                # Remove the only application-level reference to the raw frame now.
                del raw_frame

                ok, encoded = cv2.imencode(
                    ".jpg",
                    processed.image,
                    [cv2.IMWRITE_JPEG_QUALITY, int(self.config["app"].get("output_jpeg_quality", 82))],
                )
                if ok:
                    with self._lock:
                        self._latest_jpeg = encoded.tobytes()

                if processed.event_payload:
                    self.event_callback(processed.event_payload, processed.image.copy())

                fps_frames += 1
                elapsed = time.perf_counter() - fps_clock
                if elapsed >= 1.0:
                    measured_fps = fps_frames / elapsed
                    fps_frames = 0
                    fps_clock = time.perf_counter()

                self._set_status(
                    running=True,
                    state=processed.decision.state.value,
                    score=round(processed.decision.score, 3),
                    message=processed.decision.reason,
                    fps=round(measured_fps, 1),
                    latency_ms=round(processed.inference_ms, 1),
                )
        except Exception as exc:
            logger.exception("Video processing failed")
            self._set_status(running=False, message=f"Processing error: {exc}")
        finally:
            capture.release()
            if pipeline is not None:
                pipeline.close()
            self._set_status(running=False, source=None)
            self._cleanup_temp_file()
