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

