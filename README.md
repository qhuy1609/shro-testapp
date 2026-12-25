# kneeGUARD

## What is included

- Camera capture, MediaPipe pose estimation, silhouette rendering and fall detection in the current browser.
- Flask registration, login and local delivery of the detector assets.
- In-memory alerts for the last ten confirmed falls in the current tab.
- Research scripts for dataset conversion, RGB-vs-silhouette model training, evaluation, and latency benchmarking.
- Unit tests for geometry and the temporal state machine.

## Why the detector does not use a single “180-degree angle” rule

Two points alone do not define an internal body angle. A torso can instead be represented as a vector from the hip centre to the shoulder centre, then compared with the vertical axis. Upright posture is near 0 degrees from vertical; a horizontal torso is near 90 degrees. A single threshold also produces false alarms during lying down, stretching, picking up objects, or camera rotation. kneeGUARD therefore combines posture, body shape, vertical movement, floor-level position, and time persistence.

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

## Research testing mode

**Privacy boundary.** Live monitoring still runs on the signed-in user's device. Research mode explicitly transfers selected RGB videos to the computer running Flask. Use a trusted machine, consented clips, coded filenames and coded participant IDs. For local-only testing, use the browser on the Flask computer at `http://127.0.0.1:5000`. No cloud inference or external broker is required. The app processes one bounded request in RAM, closes it on success, cancellation or failure, and never writes the uploaded videos, decoded images or masks to the experiment outputs. Browser-selected files remain yours. Reverse proxies may buffer uploads separately.

### Configure access and start

After Quick start, update the Python environment. In PowerShell in the project directory:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:RESEARCH_USERNAME = Read-Host "Research username"
$env:RESEARCH_PASSWORD = [System.Net.NetworkCredential]::new("", (Read-Host "Research password" -AsSecureString)).Password
.\.venv\Scripts\python.exe app.py
```

Choose a unique username and a strong password. Alternatively set both variables in the local, Git-ignored `.env`. Restart after changing credentials, model files or configuration. With either credential missing, research login is disabled. The username is reserved. Sign in at `/login` to reach `/research` directly. Public registration grants only ordinary access. Research requests require a valid four-hour session, batch ownership and a CSRF token for writes. Log out when done. Use one threaded Flask process. If using an existing private HTTPS deployment, set `SESSION_COOKIE_SECURE=true` there.

### Run a batch

1. Select or drop up to 100 uniquely named MP4, MOV, AVI or WEBM clips. Aim for 8-12 seconds. Clips under 8 seconds get a warning. The default limit is 250 MiB per clip (`app.max_upload_mb`), 4K, 18,000 frames per clip and 100,000 frames per batch. Higher-resolution, unsupported and undecodable inputs can fail. Split large batches before starting.
2. Set the batch ground truth, activity, participant code, lighting, camera angle, distance in metres and other conditions. Apply filled fields, then edit individual clips. For falls, optionally enter onset and end in milliseconds relative to the first video frame. Missing times should stay empty.
3. Alternatively import a UTF-8 CSV after selecting clips. Download the [header template](static/manifest.csv). Use exact unique filenames, a header row and `fall` or `non-fall` labels. Quote fields with commas. Only included columns are applied. Check individual assignments after importing.
4. Name the experiment and start. The browser queues the files, sending one at a time. Keep the page open. Cancel signals the active job and stops the queue at a decode boundary. Inspect failures and warnings, then use the error filter to review false positives and false negatives.
5. Download the measurements before refreshing, starting another batch, logging out or restarting Flask. One batch is held in memory for its owner. Clips never started after cancellation have no measurements. Offline work uses the Python detector on the Flask computer. Its results cannot be assumed equivalent to those of the JavaScript browser detector.

### Interpret the downloads

- **`trial_results.csv`** joins to frame data by `trial_id`. Each submitted clip gets its labels, metadata, annotations, warning/error, timing, scores and configuration. At least one new confirmed fall makes a clip positive. Repeated frames of the same confirmed state do not count as additional alerts. A clip with no pose can still finish with a negative prediction, so inspect tracking success. Failed or cancelled trials have no prediction or confusion-matrix cell. Exclude their partial frame rows using trial status.
- **`frame_metrics.csv`** contains zero-based frame indices and relative presentation times, model observations, state, score, confirmation and processing latency. Angles are degrees from vertical, aspect is width/height, normalized hip Y increases downward, and velocity is image heights per second. Missing geometry and first-sample velocity are blank. Pose availability means landmarks were found. Confidence is the detector's landmark visibility estimate. The production score can be zero when pose is unavailable.
- **`summary_metrics.csv`** gives overall and per-condition counts and rates. Groups require at least two completed trials with the same nonempty value. Accuracy, recall, specificity, precision, F1 and false-positive rate use completed clips. Rates are fractions. Undefined denominators and unavailable measurements are blank. Interpret small groups descriptively.
- **`results.zip`** contains the three UTF-8 CSVs and `configuration.json` with the experiment ID, software versions, model filenames and hashes, scoring weights, active thresholds and processing settings. Preserve the archive with the exact source revision and hardware details. No paper results are bundled.

Each clip creates a new Python detector, including MediaPipe video tracking, optional person detection, hip history and the temporal classifier. PyAV decodes all frames in presentation order. The detector uses relative video seconds and MediaPipe uses rounded milliseconds. Missing or duplicate/non-increasing millisecond timestamps invalidate a trial. No wall-clock or nominal-FPS substitution is used. Clip duration uses the last frame's duration or stream duration when available. The configured live FPS cap and frame skipping are disabled offline.

Detection delay is first confirmation minus annotated onset for a detected fall with valid onset. An earlier first confirmation, missing onset or missed fall leaves delay empty. End is an annotation, not a scoring cutoff. The delay count is the median's sample size. Frame latency measures BGR conversion, preprocessing, pose, segmentation, decision and privacy rendering on the processing computer. It excludes decoding, upload and model initialization. Processing FPS includes decoding and frame measurements after initialization. Summary latency pools completed trials' frames and reports the median and 95th percentile. These are offline measurements, not live alert delivery times.

Run `python -m pytest -q` in the virtual environment with pytest installed. Tests use generated fixtures solely to verify software behavior.

## RGB vs. Silhouette Comparison

Open **RGB vs. Silhouette Comparison** as a researcher. The default existing-detector input representation comparison needs only the standard app dependencies and pose model. Choose testing videos and match labels from Research testing, import a CSV with `filename,ground_truth`, or choose fall/non-fall manually. Click **Generate silhouettes**, check empty masks, then **Run comparison**. Download `detector_pairs.csv` and `detector_metrics.csv`.

Each original frame supplies a timestamp and a thresholded foreground mask. Missing masks produce black frames. Each input gets a fresh Python fall detection pipeline with identical settings. A confirmed alert anywhere makes the clip positive. Completed clips with no pose remain scored. Only complete pairs contribute to confusion matrices, accuracy, RGB minus silhouette percentage points and frame-weighted pose rates. Failures remain in the paired CSV. Original uploads and lossless masks share a 512 MiB memory budget. Delete the experiment before switching modes.

### Advanced Model Training

This researcher-only workflow at [the comparison dashboard](http://127.0.0.1:5000/research/comparison/advanced) tests the RQ2 input-representation hypothesis. It trains two new binary clip classifiers. Their evaluation is separate from the live browser detector, the pose-based batch trials, the robustness analyses and the device latency script. No previous results are converted or overwritten.

### Run on the local Flask computer

1. Complete Quick start, including the configured MediaPipe Tasks model. Update the existing virtual environment from the project root. This workflow uses PyAV, MediaPipe and PyTorch. The additional optional research tools are listed in `requirements-research.txt`.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt "torch>=2.6"
   .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__,torch.cuda.is_available())"
   ```

   On macOS/Linux replace the executable with `.venv/bin/python`. A CPU build is enough. Install the appropriate PyTorch build for CUDA or Apple MPS if supported. Use CPU if deterministic kernels are unavailable on your accelerator. Start one threaded Flask process from the repository root. The background workspace uses process memory.
2. Set `RESEARCH_USERNAME` and `RESEARCH_PASSWORD` as described above, restart Flask, sign in and open **RGB vs. Silhouette Comparison** from the testing page, then **Advanced Model Training**. Use a trusted computer and HTTPS for any network transfer.
3. Select the original RGB files together or drag them onto the page. An earlier testing batch in the same session can supply names and labels via **Match testing labels**. The browser needs you to select the originals again because testing retains no videos. Use the [comparison CSV template](static/comparison_manifest.csv) with exact, unique filenames, or edit the table. CSV header:

   ```csv
   filename,ground_truth,participant_id,source_dataset,recording_id,activity,lighting,camera_angle,distance_m,condition,split
   ```

   Alternatively encode the source, participant, original recording, label, activity, lighting, angle, distance and condition in that order, separated by double underscores before the extension. Use `fall` or `non-fall`. Verify imported values before continuing. Each row needs a source and at least one participant or recording ID. Keep identifiers consistent across datasets. Use a common recording ID for overlapping segments, re-encodes or multiple views of one take. Supply only original RGB, never pre-generated variants. With recording IDs alone, report the study as recording-disjoint; participant independence is unknown.
4. Freeze the protocol before observing test results. Choose one to five unique seeds separated by commas, a separate split seed, epochs, batch size, learning rate, number of frames, image size and compute backend. The first seed is primary. Smaller inputs and a single seed are useful for pipeline checks on CPU. Pre-specify multiple seeds where possible. Confirm authorization and click **Generate silhouette pairs**. Files are queued individually and segmentation runs in a background thread. Do not start other training processes in this Flask instance.
5. Inspect the common train, validation and test membership and every clip's failure counts. The automatic split targets 60/20/20 by clip count per class, using whole connected components of participant and recording IDs. A fixed split requires `train`, `validation` or `test` for every row. Each partition must contain both labels. Each class therefore needs at least three independent groups; six clips is only a software minimum. The system rejects duplicate filenames, duplicate decoded sequences and shared nontrivial downsampled frames. Such checks can reject repeated title frames and cannot reliably detect transformed overlaps. Audit provenance manually. Never split by frame or by representation.
6. Confirm the review and click **Train both models and evaluate**. Inspect measured training and validation loss and accuracy by epoch. Progress estimates are approximate. Cancel stops at worker checks. Resume uses the most recent complete epoch and its optimizer state; an interrupted epoch restarts. Prepared clips survive a pause, and remaining clips can be reselected by name. Reload the comparison page within the same session to reuse a completed run. Download individual `.pt` checkpoints while the workspace exists. They contain the latest state plus the validation-selected best weights and threshold. The web interface never loads arbitrary external checkpoints.
7. Review the results by seed, inspect disagreements and export before deleting or logging out. The first run is primary. Treat later seeds as replications on the same dataset. Never select a seed or adjust a threshold using test outcomes. For iterations after viewing results, reserve an independent new test cohort.

### Matched design

- The RGB baseline requires explicit approval to process original footage on the Flask computer. Conversion uses the existing MediaPipe segmentation pipeline in Tasks VIDEO mode, reset per clip. A binary mask has white foreground and black background. Each decoded frame has one bit-packed, lossless mask with the same presentation timestamp, including empty black masks. Foreground below 1% or above 90% is flagged for review. The mask classifier receives only the thresholded mask replicated across three channels. No pose coordinates or RGB textures are its inputs. Missing masks remain in the analysis. Decode, timestamp or pairing failures stop preparation for correction rather than dropping a case.
- Both loaders use the same evenly spaced decoded-frame indices from first to last (floor, repeating short inputs), verified against identical presentation timestamps. This is index-uniform sampling even if frame spacing varies. RGB uses linear square resizing, the mask uses nearest-neighbour, and both are scaled to [0,1]. Original timings are preserved internally; no lossy mask video is written. Record mask failure rates as a possible explanation for differences.
- The workflow shares model, sampling, preprocessing, optimizer and evaluation helpers with the existing research scripts. Matched three-channel Tiny3D instances start independently from the same seed, see identical epoch permutations and use AdamW, cross-entropy, no augmentation and equal budgets. Select the earliest minimum validation loss, then maximize validation balanced accuracy with ties nearest 0.5 and then the higher threshold. Both models and all seeds finish selection before any held-out predictions are exposed. Determinism across different hardware or library builds is not guaranteed.
- One prediction per held-out video per seed. The positive class is fall. Latency is one synchronized, warmed forward pass plus softmax per clip, alternating order. It excludes I/O, segmentation, preprocessing and input transfer. It cannot estimate live system latency. Mask generation has its own computational and privacy costs.
- The predeclared descriptive target uses relative accuracy loss, `100 * (RGB - silhouette) / RGB`, strictly below 10%. Also report the signed percentage-point drop, `100 * (RGB - silhouette)`. Negative drops are improvements. A zero RGB baseline leaves relative loss undefined. Lower is better for false-positive rate and latency. Undefined denominators and single-class ROC-AUC stay empty. Results by activity with small samples require caution.
- Accuracy intervals use 2,000 paired cluster resamples of held-out independent groups, 95% percentile limits, and at least ten groups. Both models use each identical resample. Constant resamples lack informative intervals. The relative interval is also withheld if any resample has zero RGB accuracy. Seeds do not multiply the participant count. Neither a point estimate under the target nor a small observed difference proves statistical equivalence or non-inferiority. A confirmatory claim requires a prospectively justified margin, power analysis and suitable paired inference.

The observed target applies to accuracy only. The signed reduction in percentage points and the relative percentage reduction have different units. A positive rate loss means a numerically smaller value for the silhouette classifier; a fall in false-positive rate is desirable. The archive also omits the relative interval when a bootstrap draw has no correct RGB predictions. Consider whether the same participants recur under different codes. The software cannot certify dataset independence from pixels alone.

### Downloads, retention and verification

- `comparison_predictions.csv`: paired video identifiers, labels, seed, probabilities, predictions (1 = fall), correctness and per-model milliseconds on the same test clips.
- `comparison_summary.csv`: overall and per-activity metrics, confusion counts, signed RGB minus silhouette differences, absolute magnitudes, percentage-point and relative losses, and descriptive accuracy intervals where defined.
- `training_history.csv`: seed, representation, epoch, training and validation losses and accuracies. Epoch accuracy uses 0.5 for monitoring.
- `dataset_manifest.csv`: original coded filenames, groups, annotations, environmental fields, shared partitions, sampled indices and times, quality counts and hashes.
- `experiment_config.json`: architecture, installed versions, model and code fingerprints, settings, accelerator, seeds, sampling, validation choices and thresholds. The ZIP contains these five files. Keep the source revision with the archive. Previously exported workbooks are not merged with this run.

Use only approved, coded data. Live camera privacy guarantees do not cover this research upload. Neither input stream is made public or written to an application dataset folder. The source upload closes after each pairing attempt. Only sampled RGB inputs and compressed binary clips are cached in RAM for training and in-session resume. Successful evaluation releases the paired inputs. The workspace, including results and checkpoints, is discarded by **Delete experiment**, logout, four-hour session expiry or process exit. Deletion signals an active worker to release its references at the next safe boundary. A paused run retains its cache until deletion or expiry. No restart recovery or checkpoint import is provided. Silhouettes can still reveal gait or body shape. Protect downloaded weights and metadata as research data. Operating-system paging, browser originals, reverse-proxy buffering and exported files are outside application deletion. Use approved storage and a single trusted process.

Limits: 100 clips, configured per-upload size, 4K, 5,400 frames per clip, approximately 512 MiB of paired input cache, plus decoder, upload and training memory. Check that consent covers both identifiable RGB processing and learned models. Full experiments may exceed laptop resources or session lifetime. Never substitute software fixtures for study measurements.

To use a downloaded checkpoint offline, work only with your own trusted files. Instantiate the archived three-channel architecture from the same revision, load `state["best"]["model"]` from `torch.load(path, map_location="cpu", weights_only=True)`, call `eval()`, and apply `state["best"]["threshold"]` to the class-1 softmax. The checkpoint also records the last epoch, model and optimizer. A weight file is sensitive and cannot reconstruct the session's original dataset or archive by itself.

Run `python -m pytest -q tests/test_comparison.py` with pytest and PyTorch installed. These are software checks only. No study data, trained weights or fabricated paper results are included.

## Configuration

Most settings are in `config.yaml` and can be overridden by `.env`. Useful thresholds:

- `candidate_score`: score required to enter a possible-fall state.
- `confirm_seconds`: how long evidence must persist before confirmation.
- `recovery_seconds`: stable safe posture needed before reset.
- `cooldown_seconds`: suppresses duplicate alerts from the same fall.

Thresholds are initial engineering values, not validated clinical cut-offs. Tune them against the proposed HDB simulation dataset and report confidence intervals, not only one accuracy number.

## Research workflow

The proposal targets:

- sensitivity of at least 85%;
- false alarm rate below 20%;
- less than 10% performance drop for silhouette-only input versus RGB;
- end-to-end latency below two seconds on an affordable edge device.

See `research/README.md` and `docs/RESEARCH_PROTOCOL.md`. The included training script uses the same compact 3D CNN architecture for both RGB and silhouette clips so the input representation-not model capacity-is the main comparison.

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

- MediaPipe Pose is primarily a single-person pipeline in this configuration.
- Occlusion, blankets, poor lighting, unusual camera angles, walking aids, and slow collapses can reduce accuracy.
- A person intentionally lying on the floor may look like a fall after motion history is lost.
- Camera movement invalidates fixed thresholds and should trigger recalibration.
- Alerts appear only in the active browser tab.
- Authentication is suitable for a local prototype, not internet exposure.

## License

MIT for the original code in this repository. Third-party libraries and model files keep their own licences.
