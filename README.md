# shro testapp

## What is included

- Camera capture, MediaPipe pose estimation, silhouette rendering and fall detection in the current browser.
- Flask registration, login and local delivery of the detector assets.
- In-memory alerts for the last ten confirmed falls in the current tab.
- Researcher-only batch accuracy testing and paired RGB versus silhouette evaluation.
- Unit tests for geometry and the temporal state machine.

## How fall detection works

The browser, Fall Detection Accuracy Testing and RQ2 use **pose-v2**. MediaPipe estimates shoulders, hips and visible facial landmarks. The rules use body-scaled descent, inclination in pixel coordinates, height change and posture over time. Rapid and gradual transitions have separate evidence windows. The detector needs an upright reference and usable tracking. A confirmed event produces one alert, followed by recovery and cooldown. The live display shows the privacy mask.

## Quick start

Install Node.js with npm for the browser runtime. We recommend Python 3.10 or 3.11, but newer versions will work.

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

Open `http://127.0.0.1:5000`, register a local account and start the camera.

## Camera and privacy

On a computer, open the local address above. On a phone, sign in at your existing HTTPS address, because a loopback address on the phone points to the phone itself. After you log in, Flask serves the dashboard, runtime, model and detector settings.

Choose the rear or front camera, tap **Start camera** and allow access. Keep the tab visible and the screen awake. Leaving the tab pauses monitoring, and you can tap **Start camera** to resume.

**Silhouette** is the default. The browser segments the person and sends the binary preview to the pose tracker. **RGB** uses the original colour input for both tracking and display. Set `privacy.allow_rgb_preview: false` in `config.yaml` to restrict the dashboard to silhouettes. Each input change resets tracking and alerts. Stand upright to establish a new reference.

Frames, landmarks, scores and alerts stay in browser memory. Reloading or logging out clears the alert list. Flask stores local accounts in SQLite. The dashboard only ever uses the browser detector, even when the camera is unavailable or permission is denied.

## Required MediaPipe model

The dashboard and paired video comparison use Pose Landmarker Lite and a separate human segmenter. Existing installations can add the segmenter with `python scripts/download_mediapipe_model.py --segmenter-only`. Download both local assets during setup:

```bash
python scripts/download_mediapipe_model.py
```

After that, normal camera processing is local and needs no internet connection.

## Research testing mode

Choose **Fall Detection Accuracy Testing** for labelled clips and environmental breakdowns by lighting, camera angle, distance and condition. Use **RGB vs. Silhouette Comparison** for the matched representation test.

**Privacy boundary.** Live monitoring runs on the signed-in user's device. Research testing sends selected RGB videos to the Flask computer by default. Use a trusted machine, consented clips, coded filenames and coded participant IDs.

For browser measurements, run `npm ci` and select **Collect device performance metrics** in the comparison form. Use localhost or HTTPS, a current browser with WebCodecs and OffscreenCanvas, and a supported video codec. Keep the same device and browser foregrounded throughout the batch. Videos stay local. Flask receives annotations, file hashes, device metadata, numeric frame results and timings.

The browser runs both Pose v2 inputs sequentially and reverses their order on each repetition. The first pair supplies the accuracy results. Each timed pass starts after model setup and a blank warm-up. Effective FPS equals processed frames divided by elapsed seconds, including decoding and silhouette generation when applicable. This measures unpaced processing throughput. Live camera performance requires separate testing. The paired results CSV pools elapsed time and frame counts per recording and input. `device_performance.csv` contains one row per measured pass.

The app processes one bounded request in RAM and closes it on success, cancellation or failure. It never writes uploaded videos, decoded images or masks to the experiment outputs. The files you selected in your browser remain yours. A reverse proxy may buffer uploads separately.

### Configure access and start

After Quick start, update the Python environment. In PowerShell, from the project directory:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:RESEARCH_USERNAME = Read-Host "Research username"
$env:RESEARCH_PASSWORD = [System.Net.NetworkCredential]::new("", (Read-Host "Research password" -AsSecureString)).Password
.\.venv\Scripts\python.exe app.py
```

Choose a unique username and a strong password. You can instead set both variables in the local, Git-ignored `.env`. Restart after changing credentials, model files or configuration.

If either credential is missing, research login is disabled. The research username is reserved, and public registration only grants ordinary access. Sign in at `/login` to go straight to `/research`. Research requests require a valid four-hour session and batch ownership, and writes also require a CSRF token. Log out when you're done.

Use one threaded Flask process. If you already have a private HTTPS deployment, set `SESSION_COOKIE_SECURE=true` there.

### Run a batch

1. Select or drop up to 100 uniquely named MP4, MOV, AVI or WEBM clips. Aim for 8-12 seconds each; clips under 8 seconds get a warning. The default limits are 250 MiB per clip (`app.max_upload_mb`), 4K resolution, 18,000 frames per clip and 100,000 frames per batch. Higher-resolution, unsupported and undecodable inputs can fail. Split large batches before you start.
2. Set the batch ground truth, activity, participant code, lighting, camera angle, distance in metres and other conditions. Apply the filled fields, then edit individual clips. For falls, you can enter onset and end in milliseconds relative to the first video frame. Leave unknown times empty.
3. You can instead import a UTF-8 CSV after selecting clips, using the [header template](static/manifest.csv). Include a header row, exact unique filenames and `fall` or `non-fall` labels, and quote fields that contain commas. Only the columns you include are applied. Check the individual assignments after importing.
4. Name the experiment and start. The browser queues the files and sends one at a time, so keep the page open. Cancel signals the active job and stops the queue at a decode boundary. Check failures and warnings, then use the error filter to review false positives and false negatives.
5. Download the measurements before you refresh, start another batch, log out or restart Flask. Flask holds one batch in memory for its owner. Clips that never started because of cancellation have no measurements.

Offline work uses the Python detector on the Flask computer. Don't assume its results match those of the JavaScript browser detector.

### Interpret the downloads

- **`trial_results.csv`** joins to the frame data by `trial_id`. Each submitted clip gets its labels, metadata, annotations, warning or error, timing, scores and configuration. A clip is positive if it has at least one new confirmed fall; repeated frames of the same confirmed state don't count as more alerts. A clip with no pose can still finish with a negative prediction, so check tracking success. Failed or cancelled trials have no prediction or confusion-matrix cell. Use the trial status to exclude their partial frame rows.
- **`frame_metrics.csv`** contains zero-based frame indices, relative presentation times, model observations, state, score, confirmation and processing latency. Angles are in degrees from vertical, aspect is width/height, normalized hip Y increases downward and pose-v2 velocity is in upright body heights per second. Missing geometry and first-sample velocity are blank. Pose availability means landmarks were found. Confidence is the detector's estimate of landmark visibility. The production score can be zero when no pose is available.
- **`summary_metrics.csv`** gives overall and per-condition counts and rates. A group needs at least two completed trials with the same nonempty value. Accuracy, recall, specificity, precision, F1 and false-positive rate use completed clips. Rates are fractions. Undefined denominators and unavailable measurements are blank. Treat small groups as descriptive only.
- **`results.zip`** contains the three UTF-8 CSVs and `configuration.json`, which records the experiment ID, software versions, model filenames and hashes, scoring weights, active thresholds and processing settings. Keep the archive with the exact source revision and hardware details. No paper results are bundled.

**Processing and timing.** Each clip gets a new Python detector, including MediaPipe video tracking, optional person detection, hip history and the temporal classifier. PyAV decodes every frame in presentation order. The detector uses relative video seconds and MediaPipe uses rounded milliseconds. A trial is invalid if millisecond timestamps are missing, duplicated or non-increasing. Wall-clock time and nominal FPS are never substituted. Clip duration uses the last frame's duration or the stream duration when available. The live FPS cap and frame skipping are disabled offline.

Detection delay is the time of first confirmation minus the annotated onset, for a detected fall with a valid onset. It is left empty if the first confirmation comes before onset, onset is missing or the fall is missed. End is an annotation and doesn't cut off scoring. The delay count is the sample size behind the median.

Frame latency covers BGR conversion, preprocessing, pose, segmentation, decision and privacy rendering on the processing computer. It excludes decoding, upload and model initialization. Processing FPS includes decoding and frame measurements after initialization. Summary latency pools the frames of completed trials and reports the median and 95th percentile. These are offline measurements, not live alert delivery times.

To run the tests, install pytest in the virtual environment and run `python -m pytest -q`. The tests use generated fixtures only to verify software behavior.

## RGB vs. Silhouette Comparison (RQ2)

**RQ2: Does silhouette-only input cause significant accuracy loss vs. full RGB?**

**Hypothesis: <10% drop in accuracy.** Use relative accuracy loss as the primary metric.

1. Install the standard app requirements and the local MediaPipe pose asset as described above. Run one Flask process with the researcher credentials configured. Keep a consistent private `SECRET_KEY` for development locks across restarts. Disable optional YOLO for matched full-frame processing.
2. Sign in as a researcher. Select **RGB vs. Silhouette Comparison (RQ2)** on the [testing page](http://127.0.0.1:5000/research). The direct link is [/research/comparison](http://127.0.0.1:5000/research/comparison).
3. For calibration select **Development**. Use clips grouped by participant or original recording. Edit the single shared pose-v2 settings only on this dataset. Import the last development config on subsequent attempts to retain history. Save the archive for every attempt. For previously reviewed footage or uncertain provenance use **Exploratory**.
4. Upload each approved original RGB recording once. Check inferred filename labels, match the current accuracy batch, or import [the CSV template](static/study_manifest.csv) by exact filename. Use `source__participant__recording__fall__activity__lighting__angle__distance__condition.mp4` and `non-fall` for negatives. Correct metadata in the table. Code all IDs. Give every view or excerpt from one take a common recording ID. For falls, optionally label onset and end in milliseconds from the first frame.
5. Confirm consent and click **Run paired comparison**. Keep the tab open until all files finish. Review tracking, missing masks, disagreements and technical failures. Save the results before deleting the workspace or logging out.
6. For **Locked evaluation**, import the selected development `rq2_experiment_config.json`. Supply previously unseen clips with disjoint groups and attest to their provenance. The signed lock checks the processing environment, shared settings and overlap. Exclude recoded duplicates during manual review. Freeze the protocol before evaluation and keep evaluation footage out of calibration. Use exploratory reporting if no unused footage exists.

Each recording is decoded once. Every decoded frame uses its relative presentation time and full-frame geometry, downscaled proportionally to the configured target width when needed. Both branches start fresh MediaPipe VIDEO trackers and pose-v2 state machines per clip. Full RGB uses colour frames. A separate segmentation pass thresholds the original into a foreground mask. Silhouette-only pose receives 0 or 255 replicated across three channels. An empty mask produces a black frame and unavailable tracking. The app discards RGB, masks and landmarks after processing. Coded metadata and numeric results remain in session memory.

A clip is positive when at least one fall is confirmed. A completed fall with no alert counts as a false negative even if every pose is missing. Report accuracy and both confusion matrices over recordings completed by both inputs. Report technical failures over all submitted clips for each representation. Tracking availability is the fraction of frames with usable geometry. Annotated latency is the time from onset to the first confirmation at or after onset. Stage timings use wall-clock milliseconds.

Let A and B be the paired RGB and silhouette accuracies as proportions. Absolute drop is 100 × (A − B) percentage points. Relative drop is 100 × (A − B) / A percent. Negative values favour silhouettes. Zero RGB accuracy leaves relative loss undefined. Compare the unrounded relative loss with the strict 10% boundary. The point estimate alone cannot establish the hypothesis.

The paired cluster bootstrap resamples linked participants and recordings together 2,000 times. The descriptive 95% interval requires at least ten identifiable independent groups, varying resampled losses and positive RGB accuracy in every draw. A locked evaluation interval entirely below 10% supports the hypothesis. An interval entirely at or above 10% supports a larger loss. Crossing the boundary or missing an interval leaves the evidence inconclusive.

Download **rq2_comparison.zip** for the full package. It contains:

- `rq2_comparison_results.csv` with a paired row per submitted recording, including failures.
- `rq2_comparison_summary.csv` with both matrices, performance, exclusions, paired differences and uncertainty.
- `rq2_frame_metrics.csv` with relative timestamps, tracking, features, states and stage timings.
- `rq2_experiment_config.json` with the shared detector settings, versions, model hashes, resolution, sampling and dataset provenance.
- SVG confusion matrices and a paired performance chart. These are also available in `plots.zip`.

## Configuration

The shared `pose_v2` settings govern browser and Python detection. The [feature guide](docs/DETECTOR_STUDY.md) describes the evidence ramps, timing and initial thresholds. Legacy fall logic remains available for compatibility with historical analyses. Existing results retain their original settings.

## Research workflow

The proposal targets:

- sensitivity of at least 85%;
- a false alarm rate below 20%;
- less than 10% relative accuracy loss for silhouette-only input compared with RGB;
- end-to-end latency below two seconds on an affordable edge device.

See the [research protocol](docs/RESEARCH_PROTOCOL.md) for grouping, labelling and paired evaluation.

## Project layout

```text
app.py                         Flask entry point
config.yaml                    detector and privacy settings
src/kneeguard/                 application package
research/                      dataset, training, evaluation, benchmarking
scripts/                       setup and simulation utilities
tests/                         unit tests
docs/                          architecture, threat model, Pi deployment
instance/                      local SQLite database at runtime
models/                        local pose model
```

## Testing

Install the project requirements first. The detector comparison test uses Node.js.

```bash
pip install pytest numpy
pytest -q
```

## Known limitations

- In this configuration, MediaPipe Pose is mainly a single-person pipeline.
- Occlusion, blankets, poor lighting, unusual camera angles, walking aids and slow collapses can reduce accuracy.
- Someone lying on the floor on purpose may look like a fall once motion history is lost.
- Moving the camera invalidates the fixed thresholds and should trigger recalibration.
- Alerts appear only in the active browser tab.
- Authentication is suitable for a local prototype, not for exposure to the internet.

## License

The original code in this repository is MIT licensed. Third-party libraries and model files keep their own licences.
