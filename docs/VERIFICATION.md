# Verification performed before packaging

- `pytest -q`: 6 tests passed.
- `python -m compileall`: all Python files compiled successfully.
- Flask test-client smoke test: registration, login, dashboard, and status API passed.
- MediaPipe 0.10.35 API surface was checked for the Tasks classes used by the wrapper.
- Missing-model behaviour was tested and returns a clear command to run the model downloader.

A live-camera end-to-end test was not possible inside the packaging environment because the official Pose Landmarker model bundle could not be fetched into the sandbox. The ZIP therefore includes an explicit downloader that retrieves it directly from Google's published model URL during setup. The model is deliberately not auto-downloaded when the application starts.
