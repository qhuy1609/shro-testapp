## What is included

- Camera capture, MediaPipe pose estimation, silhouette rendering and fall detection in the current browser.
- Flask registration, login and local delivery of the detector assets.
- In-memory alerts for the last ten confirmed falls in the current tab.
- Unit tests for geometry and the temporal state machine.

## Why the detector does not use a single “180-degree angle” rule

Two points alone do not define an internal body angle. A torso can instead be represented as a vector from the hip centre to the shoulder centre, then compared with the vertical axis. Upright posture is near 0 degrees from vertical; a horizontal torso is near 90 degrees. A single threshold also produces false alarms during lying down, stretching, picking up objects, or camera rotation. shro testapp therefore combines posture, body shape, vertical movement, floor-level position, and time persistence.

## Quick start

Install Node.js with npm for the browser runtime. Recommended: Python 3.10 or 3.11. However, newer versions of Python will work.

### Windows

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\download_mediapipe_model.py
npm ci
python app.py
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/download_mediapipe_model.py
npm ci
python app.py
```

Open `http://127.0.0.1:5000`, register a local account, and start the camera.

## Camera and privacy

On a computer, open the local address above. On a phone, sign in at your existing HTTPS address. Loopback on the phone points to the phone itself. Flask serves the dashboard, runtime, model and detector settings after login.

Choose the rear or front camera on your device, tap **Start camera**, and allow access. Keep the tab visible and the screen awake. Leaving the tab pauses monitoring. Tap **Start camera** to resume.

Frames, landmarks, scores and alerts stay in browser memory. Reloading or logging out clears the alert list. Flask stores local accounts in SQLite. The dashboard uses the browser detector exclusively, including when the camera is unavailable or permission is denied.

## Required MediaPipe model

Current MediaPipe releases keep the Pose Landmarker model separate from the Python package. Download the official Lite bundle once during setup:

```bash
python scripts/download_mediapipe_model.py
```

After that, normal camera processing is local and does not need an internet connection.

- `recovery_seconds`: stable safe posture needed before reset.
- `cooldown_seconds`: suppresses duplicate alerts from the same fall.

Thresholds are initial engineering values, not validated clinical cut-offs. Tune them against the proposed HDB simulation dataset and report confidence intervals, not only one accuracy number.

## Research workflow

The proposal targets:

- sensitivity of at least 85%;
pytest -q
```

## Known limitations

- MediaPipe Pose is primarily a single-person pipeline in this configuration.
- Occlusion, blankets, poor lighting, unusual camera angles, walking aids, and slow collapses can reduce accuracy.
- A person intentionally lying on the floor may look like a fall after motion history is lost.
- Camera movement invalidates fixed thresholds and should trigger recalibration.
