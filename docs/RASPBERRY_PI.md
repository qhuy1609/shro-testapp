# Raspberry Pi deployment notes

Recommended starting configuration for Raspberry Pi 4:

- 64-bit Raspberry Pi OS.
- Python 3.10 or 3.11 where compatible wheels are available.
- 640×360 or 640×480 camera frames.
- `model_complexity: 0`.
- 10–15 FPS processing target.
- YOLO disabled initially.
- Active cooling for sustained benchmarks.

The proposal's claim that a Raspberry Pi 4 can support real-time inference is a hypothesis, not a fact until measured. MediaPipe wheel availability and performance vary by OS/Python architecture. If installation is difficult, use a supported 64-bit image, a container with matching wheels, or export a pose model to TensorFlow Lite/ONNX as a separate engineering phase.

For unattended use, replace the Flask development server with a local production WSGI server, create a systemd service, set a fixed camera device rule, add a watchdog, and provide a local buzzer or physical call button.
