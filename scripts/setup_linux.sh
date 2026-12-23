#!/usr/bin/env bash
set -euo pipefail
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
[[ -f models/pose_landmarker_lite.task ]] || python scripts/download_mediapipe_model.py
[[ -f .env ]] || cp .env.example .env
python app.py
