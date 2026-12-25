# kneeGUARD

## What is included

- Camera capture, MediaPipe pose estimation, silhouette rendering and fall detection in the current browser.
- Flask registration, login and local delivery of the detector assets.
- In-memory alerts for the last ten confirmed falls in the current tab.
- Research scripts for dataset conversion, RGB-vs-silhouette model training, evaluation and latency benchmarking.
- Unit tests for geometry and the temporal state machine.

## Why the detector does not use a single "180-degree angle" rule

You can't get an internal body angle from two points. kneeGUARD can instead treat the torso as a vector from the hip centre to the shoulder centre and compare it with the vertical axis. An upright torso is near 0 degrees from vertical, and a horizontal one is near 90 degrees.

A single threshold on that angle would also raise false alarms when someone lies down, stretches or picks something up, or when the camera is rotated. So kneeGUARD combines posture, body shape, vertical movement, floor-level position and how long these persist.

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

Frames, landmarks, scores and alerts stay in browser memory. Reloading or logging out clears the alert list. Flask stores local accounts in SQLite. The dashboard only ever uses the browser detector, even when the camera is unavailable or permission is denied.

## Required MediaPipe model

Current MediaPipe releases ship the Pose Landmarker model separately from the Python package. Download the official Lite bundle once during setup:

```bash
python scripts/download_mediapipe_model.py
```

After that, normal camera processing is local and needs no internet connection.

## Research testing mode

For matched RGB pose, silhouette pose and mask-only rules, open the [versioned detector study](docs/DETECTOR_STUDY.md). It covers setup, grouped threshold calibration, held-out evaluation, timing and paired exports.

**Privacy boundary.** Live monitoring still runs on the signed-in user's device, but research mode sends the RGB videos you select to the computer running Flask. Use a trusted machine, consented clips, coded filenames and coded participant IDs. For local-only testing, use the browser on the Flask computer at `http://127.0.0.1:5000`. You don't need cloud inference or an external broker.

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
- **`frame_metrics.csv`** contains zero-based frame indices, relative presentation times, model observations, state, score, confirmation and processing latency. Angles are in degrees from vertical, aspect is width/height, normalized hip Y increases downward and velocity is in image heights per second. Missing geometry and first-sample velocity are blank. Pose availability means landmarks were found. Confidence is the detector's estimate of landmark visibility. The production score can be zero when no pose is available.
- **`summary_metrics.csv`** gives overall and per-condition counts and rates. A group needs at least two completed trials with the same nonempty value. Accuracy, recall, specificity, precision, F1 and false-positive rate use completed clips. Rates are fractions. Undefined denominators and unavailable measurements are blank. Treat small groups as descriptive only.
- **`results.zip`** contains the three UTF-8 CSVs and `configuration.json`, which records the experiment ID, software versions, model filenames and hashes, scoring weights, active thresholds and processing settings. Keep the archive with the exact source revision and hardware details. No paper results are bundled.

**Processing and timing.** Each clip gets a new Python detector, including MediaPipe video tracking, optional person detection, hip history and the temporal classifier. PyAV decodes every frame in presentation order. The detector uses relative video seconds and MediaPipe uses rounded milliseconds. A trial is invalid if millisecond timestamps are missing, duplicated or non-increasing. Wall-clock time and nominal FPS are never substituted. Clip duration uses the last frame's duration or the stream duration when available. The live FPS cap and frame skipping are disabled offline.

Detection delay is the time of first confirmation minus the annotated onset, for a detected fall with a valid onset. It is left empty if the first confirmation comes before onset, onset is missing or the fall is missed. End is an annotation and doesn't cut off scoring. The delay count is the sample size behind the median.

Frame latency covers BGR conversion, preprocessing, pose, segmentation, decision and privacy rendering on the processing computer. It excludes decoding, upload and model initialization. Processing FPS includes decoding and frame measurements after initialization. Summary latency pools the frames of completed trials and reports the median and 95th percentile. These are offline measurements, not live alert delivery times.

To run the tests, install pytest in the virtual environment and run `python -m pytest -q`. The tests use generated fixtures only to verify software behavior.

## RGB vs. Silhouette Comparison

Sign in as a researcher and open **RGB vs. Silhouette Comparison**. By default it compares the two input representations with the existing detector, which needs only the standard app dependencies and pose model.

1. Take testing videos and match labels from Research testing, import a CSV with `filename,ground_truth`, or choose fall or non-fall by hand.
2. Click **Generate silhouettes** and check for empty masks.
3. Click **Run comparison**.
4. Download `detector_pairs.csv` and `detector_metrics.csv`.

Each original frame supplies a timestamp and a thresholded foreground mask, and a missing mask becomes a black frame. Each input gets a fresh Python fall detection pipeline with identical settings. A confirmed alert anywhere makes the clip positive, and completed clips with no pose are still scored. Only complete pairs count toward confusion matrices, accuracy, RGB minus silhouette percentage points and frame-weighted pose rates. Failures stay in the paired CSV. Original uploads and lossless masks share a 512 MiB memory budget. Delete the experiment before switching modes.

### Advanced Model Training

This researcher-only workflow, at [the comparison dashboard](http://127.0.0.1:5000/research/comparison/advanced), tests the RQ2 input-representation hypothesis by training two new binary clip classifiers. Their evaluation is separate from the live browser detector, the pose-based batch trials, the robustness analyses and the device latency script. It doesn't convert or overwrite earlier results.

### Run on the local Flask computer

1. Complete Quick start, including the configured MediaPipe Tasks model, then update the virtual environment from the project root. This workflow uses PyAV, MediaPipe and PyTorch. Additional optional research tools are listed in `requirements-research.txt`.

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt "torch>=2.6"
   .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__,torch.cuda.is_available())"
   ```

   On macOS/Linux, use `.venv/bin/python` instead. A CPU build is enough. If your hardware supports CUDA or Apple MPS, install the matching PyTorch build, and fall back to CPU if deterministic kernels are unavailable on your accelerator. Start one threaded Flask process from the repository root. The background workspace uses process memory.
2. Set `RESEARCH_USERNAME` and `RESEARCH_PASSWORD` as described above, restart Flask and sign in. From the testing page, open **RGB vs. Silhouette Comparison**, then **Advanced Model Training**. Use a trusted computer, and HTTPS for any network transfer.
3. Select the original RGB files together or drag them onto the page. An earlier testing batch from the same session can supply names and labels through **Match testing labels**. You still need to select the originals again, because testing keeps no videos. Use the [comparison CSV template](static/comparison_manifest.csv) with exact, unique filenames, or edit the table. The CSV header is:

   ```csv
   filename,ground_truth,participant_id,source_dataset,recording_id,activity,lighting,camera_angle,distance_m,condition,split
   ```

   You can also encode these in the filename, in this order, separated by double underscores before the extension: source, participant, original recording, label, activity, lighting, angle, distance and condition. Use `fall` or `non-fall`, and check imported values before continuing. Each row needs a source and at least one participant or recording ID. Keep identifiers consistent across datasets. Give overlapping segments, re-encodes and multiple views of one take a common recording ID. Supply only original RGB, never pre-generated variants. If you only have recording IDs, report the study as recording-disjoint, since participant independence is unknown.
4. Freeze the protocol before you see any test results. Choose one to five unique seeds separated by commas, a separate split seed, epochs, batch size, learning rate, number of frames, image size and compute backend. The first seed is primary. Smaller inputs and a single seed are useful for checking the pipeline on CPU, but specify multiple seeds in advance where you can. Confirm authorization and click **Generate silhouette pairs**. Files are queued one at a time and segmentation runs in a background thread. Don't start other training processes in this Flask instance.
5. Check the common train, validation and test membership and every clip's failure counts. The automatic split targets 60/20/20 by clip count per class, using whole connected components of participant and recording IDs. A fixed split requires `train`, `validation` or `test` on every row. Each partition must contain both labels, so each class needs at least three independent groups. Six clips is only the software minimum.

   The system rejects duplicate filenames, duplicate decoded sequences and shared nontrivial downsampled frames. These checks can reject repeated title frames and can't reliably detect transformed overlaps, so audit provenance by hand. Never split by frame or by representation.
6. Confirm the review and click **Train both models and evaluate**. You can follow training and validation loss and accuracy by epoch; progress estimates are approximate. Cancel stops at worker checks. Resume starts from the most recent complete epoch and its optimizer state, so an interrupted epoch restarts. Prepared clips survive a pause, and you can reselect the remaining clips by name. Reload the comparison page within the same session to reuse a completed run.

   While the workspace exists, you can download individual `.pt` checkpoints. Each holds the latest state plus the best weights and threshold chosen on validation. The web interface never loads arbitrary external checkpoints.
7. Review results by seed, inspect disagreements and export before you delete or log out. The first run is primary. Treat later seeds as replications on the same dataset. Never pick a seed or adjust a threshold based on test outcomes. If you keep iterating after seeing results, reserve a new, independent test cohort.

### Matched design

- **Inputs and masks.** The RGB baseline requires explicit approval to process original footage on the Flask computer. Conversion uses the existing MediaPipe segmentation pipeline in Tasks VIDEO mode, reset for each clip. A binary mask has white foreground on a black background. Each decoded frame gets one bit-packed, lossless mask with the same presentation timestamp, including empty black masks. Foreground below 1% or above 90% is flagged for review. The mask classifier receives only the thresholded mask, replicated across three channels, with no pose coordinates or RGB textures. Missing masks stay in the analysis. Decode, timestamp and pairing failures stop preparation so you can correct them; no case is dropped.
- **Sampling.** Both loaders use the same evenly spaced decoded-frame indices from first to last (floor, repeating short inputs), checked against identical presentation timestamps. Sampling is uniform by index, even if frame spacing varies. RGB uses linear square resizing and the mask uses nearest-neighbour, and both are scaled to [0,1]. Original timings are preserved internally, and no lossy mask video is written. Record mask failure rates, which may help explain differences.
- **Training and selection.** The workflow shares model, sampling, preprocessing, optimizer and evaluation helpers with the existing research scripts. Matched three-channel Tiny3D instances start independently from the same seed, see identical epoch permutations and use AdamW, cross-entropy, no augmentation and equal budgets. Selection takes the earliest minimum validation loss, then maximizes validation balanced accuracy, with ties going to the threshold nearest 0.5 and then to the higher one. Both models and all seeds finish selection before any held-out predictions are exposed. Determinism across different hardware or library builds is not guaranteed.
- **Prediction and latency.** There is one prediction per held-out video per seed, and the positive class is fall. Latency is one synchronized, warmed forward pass plus softmax per clip, alternating the order. It excludes I/O, segmentation, preprocessing and input transfer, so it can't estimate live system latency. Mask generation has its own computational and privacy costs.
- **Target.** The predeclared descriptive target is a relative accuracy loss, `100 * (RGB - silhouette) / RGB`, strictly below 10%. Also report the signed percentage-point drop, `100 * (RGB - silhouette)`; a negative drop is an improvement. A zero RGB baseline leaves relative loss undefined. For false-positive rate and latency, lower is better. Undefined denominators and single-class ROC-AUC stay empty. Be cautious with per-activity results from small samples.
- **Intervals.** Accuracy intervals use 2,000 paired cluster resamples of held-out independent groups, 95% percentile limits and at least ten groups. Both models use each identical resample. Constant resamples give no informative interval. The relative interval is also withheld, including from the archive, if any resample has zero RGB accuracy. Extra seeds don't increase the participant count.

Neither a point estimate under the target nor a small observed difference proves statistical equivalence or non-inferiority. A confirmatory claim needs a prospectively justified margin, a power analysis and suitable paired inference.

The observed target applies to accuracy only. The reduction in percentage points and the relative percentage reduction are in different units. A positive rate loss means the silhouette classifier's value is numerically smaller, which is what you want for false-positive rate. Consider whether the same participants appear under different codes. The software can't certify dataset independence from pixels alone.

### Downloads, retention and verification

- `comparison_predictions.csv`: paired video identifiers, labels, seed, probabilities, predictions (1 = fall), correctness and per-model milliseconds on the same test clips.
- `comparison_summary.csv`: overall and per-activity metrics, confusion counts, signed RGB minus silhouette differences, absolute magnitudes, percentage-point and relative losses, and descriptive accuracy intervals where defined.
- `training_history.csv`: seed, representation, epoch, and training and validation losses and accuracies. Epoch accuracy uses a 0.5 threshold for monitoring.
- `dataset_manifest.csv`: original coded filenames, groups, annotations, environmental fields, shared partitions, sampled indices and times, quality counts and hashes.
- `experiment_config.json`: architecture, installed versions, model and code fingerprints, settings, accelerator, seeds, sampling, validation choices and thresholds.

The ZIP contains these five files. Keep the source revision with the archive. Previously exported workbooks aren't merged with this run.

**Retention.** Use only approved, coded data. The privacy guarantees for the live camera don't cover this research upload. Neither input stream is made public or written to an application dataset folder. The source upload closes after each pairing attempt. Only sampled RGB inputs and compressed binary clips are cached in RAM, for training and for resuming within the session. A successful evaluation releases the paired inputs.

The workspace, including results and checkpoints, is discarded by **Delete experiment**, logout, four-hour session expiry or process exit. Deletion signals an active worker to release its references at the next safe boundary. A paused run keeps its cache until deletion or expiry. There is no restart recovery or checkpoint import.

Silhouettes can still reveal gait or body shape. Protect downloaded weights and metadata as research data. The application can't delete operating-system paging, browser originals, reverse-proxy buffers or exported files. Use approved storage and a single trusted process.

**Limits.** 100 clips, the configured per-upload size, 4K, 5,400 frames per clip and about 512 MiB of paired input cache, plus decoder, upload and training memory. Check that consent covers both processing identifiable RGB footage and the learned models. Full experiments may exceed a laptop's resources or the session lifetime. Never substitute software fixtures for study measurements.

**Using a checkpoint offline.** Only work with your own trusted files. Instantiate the archived three-channel architecture from the same revision, load `state["best"]["model"]` from `torch.load(path, map_location="cpu", weights_only=True)`, call `eval()` and apply `state["best"]["threshold"]` to the class-1 softmax. The checkpoint also records the last epoch, model and optimizer. A weight file is sensitive, and on its own it can't reconstruct the session's original dataset or archive.

To run the software checks, install pytest and PyTorch and run `python -m pytest -q tests/test_comparison.py`. No study data, trained weights or fabricated paper results are included.

## Configuration

Most settings are in `config.yaml` and can be overridden by `.env`. Useful thresholds:

- `candidate_score`: the score needed to enter a possible-fall state.
- `confirm_seconds`: how long evidence must persist before confirmation.
- `recovery_seconds`: how long a stable safe posture must last before reset.
- `cooldown_seconds`: suppresses duplicate alerts from the same fall.

These thresholds are initial engineering values, not validated clinical cut-offs. Tune them against the proposed HDB simulation dataset, and report confidence intervals as well as accuracy.

## Research workflow

The proposal targets:

- sensitivity of at least 85%;
- a false alarm rate below 20%;
- less than 10% performance drop for silhouette-only input compared with RGB;
- end-to-end latency below two seconds on an affordable edge device.

See `research/README.md` and `docs/RESEARCH_PROTOCOL.md`. The included training script uses the same compact 3D CNN architecture for RGB and silhouette clips, so that the comparison is about input representation and not model capacity.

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