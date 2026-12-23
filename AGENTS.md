# Repository Guidelines

## Project Structure

`app.py` starts Flask using `create_app` in `src/shro_testapp/webapp.py`. The Python package also contains detection logic, storage, alerts, and research tools. Edit Jinja templates in `templates/` and browser JavaScript and CSS in `static/`. The live dashboard runs detection in the browser.

Keep `static/fall-logic.mjs` aligned with the Python reference in `src/shro_testapp/geometry.py` and `state_machine.py`. Update both implementations when changing observation or decision rules.

Use `tests/` for automated checks, `scripts/` for setup and simulations, and `research/` for experiments. See `docs/DATASET_FORMAT.md` for dataset conventions.

## Local Setup and Development

Use Python 3.10 or 3.11 and Node.js with npm. Run these commands from the repository root in PowerShell.

1. `py -3.11 -m venv .venv` creates a virtual environment.
2. `.\.venv\Scripts\Activate.ps1` activates it for the current session.
3. `python -m pip install -r requirements.txt pytest` installs the app and test runner.
4. `npm ci` installs the locked MediaPipe browser runtime.
5. `python scripts/download_mediapipe_model.py` downloads the pose model into `models/`.
6. `python app.py` serves the dashboard at `http://127.0.0.1:5000`.

## Coding Style and Naming

Use four spaces for Python and two for JavaScript. Use `snake_case` for Python functions and modules, `PascalCase` for classes, and `camelCase` for JavaScript variables. Add type hints to Python function signatures. Follow surrounding formatting. The project specifies no formatter or lint command.

## Testing

Run `python -m pytest -q` before submitting. Pytest adds `src/` to the import path and discovers `tests/test_*.py`. Name test functions `test_*` and use synthetic fixtures. No coverage threshold is configured.

For detector changes, run `python -m pytest -q tests/test_device_logic.py` with Node.js on your PATH. Verify that the parity test passes, since pytest skips it when Node.js is unavailable.

## Commits and Pull Requests

Git history is unavailable in this workspace. Use short, imperative subjects such as `Fix cooldown handling after recovery`. Describe the behavior change, link relevant issues, and list test results. Include redacted screenshots for UI changes.

## Privacy and Configuration

Keep live frames, landmarks, scores, and alerts in browser memory. Exclude `.env`, local databases, model weights, and participant recordings from commits and pull requests.
