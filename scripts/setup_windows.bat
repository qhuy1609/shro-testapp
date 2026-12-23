@echo off
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist models\pose_landmarker_lite.task python scripts\download_mediapipe_model.py
if not exist .env copy .env.example .env
python app.py
