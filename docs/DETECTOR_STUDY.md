# Versioned detector comparison

This researcher experiment supports the existing reliability, input representation and latency questions in the [research protocol](RESEARCH_PROTOCOL.md). The setting is simulated Singapore HDB flats. No data, fitted model, clinical operating point or study outcome is bundled. The defaults are engineering hypotheses. The trigger score measures weighted evidence and has no probability interpretation.

## Running a comparison on Windows

1. Follow the [project setup](../README.md) from the repository root. Install the standard requirements, Node and the local MediaPipe pose asset. Use the same source checkout, model, configuration and environment for development and evaluation. Disable optional YOLO to keep the full image in every arm. No training dependencies are needed for this comparison.
2. Set the researcher credentials as described in the README. Run `python app.py`. Open the [local comparison](http://127.0.0.1:5000/research/comparison?study=1) after signing in, or choose **Versioned detector comparison** in Research testing. Complete calibration and evaluation on the same Flask process, or set a stable private `SECRET_KEY` before starting the study.
3. Select the modes and role. Drop the original coded RGB files once. Match an earlier Testing Mode batch, import the [CSV header](../static/study_manifest.csv) or verify the parsed filename fields. The first four filename fields are dataset, participant, original recording and ground truth, separated by double underscores. Remaining fields follow the on-screen example. CSV and manual edits take precedence over inferred labels. Use `fall` and `non-fall`. Optional onset and end annotations use relative milliseconds. Give all camera views and derivatives of a take the same recording ID.
4. Check consent and labels. Click **Run selected detectors**. Keep this tab open during the sequential uploads. Cancellation discards a partially processed clip. Resume by selecting the remaining files with their exact names. A new selection reprocesses the interrupted clip from frame zero.
5. Inspect disagreements, errors, availability and activity counts. Download **comparison.zip** and **plots.zip** before deleting the workspace or logging out. The clips, coded annotations, hashes and measurements are sensitive. Use a trusted local computer and approved storage. A remote browser sends the originals to the Flask host. Session results expire and are lost on restart.

![Researcher setup with no participant files or measurements.](testing-mode.png)

## Grouping and threshold selection

- **Exploratory** is the default. Use this for reused data, uncertain history or incomplete provenance. If all available footage informed development, report exploratory results.
- **Development** accepts numeric JSON edits to the two rule sets. The pose settings apply to both input representations. Supply consistent participant or recording IDs. Group all views and linked recordings together. Predeclare a comparison criterion and inspect sensitivity, nuisance alerts, tracking and delays by activity. Keep the archive for every attempt, including failures.
- For the next development run, import the previous development `experiment_config.json` before editing. This extends its signed history of thresholds, clip hashes, groups, errors and summaries. Each run gets a separate ID. The application keeps its workspace in memory. Separate histories, prior work outside the application and re-encoded recordings require a manual provenance audit.
- **Locked evaluation** requires the selected development config and an unseen-data attestation. The server verifies the signed settings, source and runtime fingerprint, detector selection, common complete grouping field and non-overlap of declared IDs. It excludes identical file hashes before inference. A modified lock, cross-group overlap, or threshold edit blocks the run. Re-encoded footage can evade byte matching. Freeze the split and settings before inspecting evaluation outcomes. Avoid using the same final set for subsequent tuning.

The lock covers imported attempts. The app cannot detect unreported earlier footage use or calibration histories a researcher chooses to omit. Uploading previously seen participants under different IDs can also defeat the split. Retain the full archive chain and use a separate provenance register. When the history is incomplete, report the comparison as exploratory.

## Inputs and detector versions

| Configuration | Observation | Rule |
| --- | --- | --- |
| `rgb-baseline` | Original colour input | `baseline-v1` |
| `silhouette-baseline` | Pose inferred on a binary image | `baseline-v1` |
| `rgb-pose` | Original colour input | `pose-v2` |
| `silhouette-pose` | Pose inferred on a binary image | `pose-v2` |
| `native` | Binary mask and relative timestamp only | `mask-v1` |

For the primary representation comparison pair RGB and silhouette with the **same** version. Native detection changes the feature extractor and rule, so it addresses a different comparison. The live worker, original testing batch and existing two-mode workflow continue using their original rules. The original comparison keeps its own preprocessing and export contract. The optional training study is separate.

PyAV decodes every frame once. For frame i use t = PTS(i) × time_base(i) minus the first presentation time in seconds. Reject changing dimensions, corrupt frames and non-increasing timestamps at rounded millisecond precision. Preserve aspect ratio and downsize only above the configured target width. The relative clock drives the detector. Processing speed never determines confirmation duration.

Each clip starts fresh RGB, segmentation and silhouette VIDEO trackers as required. Within one representation two versions can consume the same pose. RGB and silhouette inference share neither observations nor decisions. A separate MediaPipe pass on RGB supplies the binary foreground using the configured segmentation threshold. Preserve the full frame. Convert foreground to white and background to black for silhouette pose. Missing masks produce black frames and unavailable observations. Native detection receives only a two-dimensional mask and a timestamp. Its upstream mask availability still depends on RGB MediaPipe. Segmentation can fail on atypical poses, clutter, occlusion and lighting conditions. Full-frame single-person tracking assumes a fixed camera.

## Geometry and time

All experimental geometry uses image pixels, x rightwards and y downwards. Monitor one person. Discard out-of-frame points and points below the visibility threshold. Use the midpoint of each shoulder and hip pair. A missing core point invalidates the sample. The head ordinate is the median visible facial y. Missing head evidence falls back to hips. Record the minimum core and facial visibility separately.

- With shoulder centre S and hip centre H, torso inclination from vertical is atan2(|Sx − Hx|, |Sy − Hy|) in degrees. A reliable-landmark box gives aspect W/H and height H in pixels. A degenerate torso or very short box is unavailable. The legacy detector retains its original normalized-coordinate angle and image-height velocity.
- Smooth valid measurements with alpha = 1 − exp(−Δt / smoothing). Use only past observations. Establish a reference after 0.50 s upright. Maintain the median body height B and median positions over a two-second upright window. Freeze those references during the transition. An initially prone subject has no armed reference.
- Signed drop is (y − median upright y)/B. Velocity is (y − previous y)/(B × Δt). Angle rate is the angle difference divided by Δt. Height loss is 1 − H/B. Hip and head contribute 75% and 25% of motion by default. Downward speed uses the peak since leaving the reference. Long gaps clear scale and velocity history. Invalid observations interrupt persistence and recovery. A confirmed episode stays latched until observed recovery.
- Mask area fraction is foreground count divided by frame area. Reject empty, tiny, oversized and short foreground. For binary moments, centroid is (m10/m00, m01/m00). The principal-axis tilt from vertical is half atan2(|2μ11|, μ02 − μ20). Orientation quality equals hypot(μ20 − μ02, 2μ11)/(μ20 + μ02). Low anisotropy leaves angle unavailable. Other features can still contribute. Change equals one minus the intersection-over-union of successive full-frame masks. This measure includes translation. The native rule uses centroid motion and requires shape change.

### Starting values

The settings editors expose all experimental thresholds independently for pose and native detection. The archive records effective settings including the baseline configuration. Each pair [lo, hi] contributes clamp((x − lo)/(hi − lo), 0, 1). An unavailable component contributes zero. The gate uses the weighted sum and requires inclination evidence or both widening and height loss.

| Quantity | Initial value and units |
| --- | --- |
| Visibility, minimum apparent height | 0.55, 0.08 of frame height |
| Mask foreground range, orientation quality, shape change | 0.01–0.90, 0.18, 0.10 |
| Smoothing, maximum gap, reference, arming | 0.10, 0.30, 2.0, 0.50 s |
| Upright maximum tilt and aspect | 30°, 0.75 |
| Angle, aspect, loss and drop ramps | [40°, 75°], [0.75, 1.35], [0.20, 0.55], [0.10, 0.35] |
| Weights in that order, gate | [0.35, 0.20, 0.20, 0.25], 0.60 |
| Rapid drop, downward speed, transition window, hold | 0.20 B, 0.60 B/s, 1.25 s, 0.75 s |
| Slow drop, transition window, hold | 0.30 B, 4.0 s, 1.50 s |
| Upright recovery and alert cooldown | 1.50 s, 12.0 s |

A qualifying transition opens a possible fall. Sustained abnormal posture confirms once. Recovery requires continuous upright observations. The slow route accepts gradual motion. Review possible fall, confirmed fall, recovery and tracking-unavailable intervals alongside normal frames. A sudden gap can hide an entire transition. A collapse directly toward the camera may produce little tilt or height loss. Cropping and missing extremities distort scale. A deliberately rapid lie-down or floor exercise can satisfy the same evidence. Retain the alert and intent-review flag in those cases.

Use separate activity labels for walking, sitting, bending, kneeling, squatting, lying down deliberately, exercising and briefly going horizontal. Review both false positives and false negatives against onset, signal quality and trajectory plots. Repeat across camera heights, directions, lighting and occlusion. Preserve unsuccessful trials and report small groups explicitly.

### Settings and units

Copy the configuration from the development editors. Pair limits are inclusive at saturation and linearly interpolated in between. All time controls use seconds. Values are validated before accepting footage.

- `visibility` filters landmarks. `min_height` filters implausibly short boxes. `head_weight` controls head contribution to both drop and peak speed. Use the median reference in pixels for the centroid or hip and head. Torso visibility uses the least visible of the four core landmarks.
- `mask_min` and `mask_max` bound foreground fraction. `anisotropy` sets minimum eigenvalue contrast. `shape_change` gates native motion through the maximum observed 1 − IoU since upright.
- `smoothing` is the exponential time constant. `gap` bounds the valid observation interval. `reference` is the sliding upright history length. `arm` sets minimum continuous upright time. `upright_angle` and `upright_ratio` limit upright geometry.
- `angle`, `aspect`, `loss` and `drop` define the ramps in degrees, width/height, relative height loss and reference heights. `weights` sum to one. `gate` sets minimum evidence.
- `fast_drop`, `speed`, `fast_window` and `fast_hold` control the rapid path. `slow_drop`, `slow_window` and `slow_hold` configure a speed-independent alternative. `recover` requires sustained upright posture, and `cooldown` limits repeat confirmations.
- Baseline fields retain legacy units. Experimental positions use pixels. Drops use reference heights. Velocity is positive downwards in reference heights per second. Angle rate uses degrees per second. Segmentation timing includes the mask-generating MediaPipe call and thresholding. Pose timing includes any simultaneous internal mask output. Equivalent work shared between modes appears in each affected row.

## Reading the downloads

- `comparison_results.csv` has one clip/configuration row. Any confirmation makes the clip positive. A completed fall clip with zero tracking and no alert is an FN. A failed file or failed detector has a blank prediction. Partial measurements from failed attempts remain auditable. Early alerts are flagged. Delay uses the first confirmation at or after annotated onset. Unannotated or missed events have blank delay.
- `comparison_frame_metrics.csv` joins on experiment ID, clip ID and configuration. Inspect the relative timestamp, geometric observations, availability, component scores, evidence path, prior/current states and alert edge. Missing features are blank. Timing in milliseconds separates segmentation including its RGB inference, representation pose, features and decisions. Add the relevant stages once for an individual pipeline. Shared computation makes summed batch costs misleading. Wall time excludes alert persistence from the definition of compute cost.
- `comparison_summary.csv` gives clip TP, FN, FP, TN, accuracy, sensitivity, specificity, precision, F1, false positive rate and balanced accuracy. Blank rates indicate undefined denominators. Completion counts technical failures in its denominator. Availability is frame-weighted on completed clips. False alerts/hour uses all alerts on non-fall footage divided by non-fall exposure. Duration uses the final PTS plus the last observed interval. A single frame contributes zero time.
- Pair rows use common completed clips only. Report exclusions, both-correct, both-wrong and both discordant counts. For reference A and comparator B the signed accuracy difference is 100(A − B) percentage points and relative reduction is 100(A − B)/A percent when A > 0. Descriptive 95% intervals resample connected participant/recording groups in pairs using 2,000 draws and seed 315. Incomplete groups, fewer than ten groups or constant resamples limit interpretation.
- `experiment_config.json` records the dataset role, coded metadata, selected versions, calibration history, weights, thresholds, source and model hashes, software environment, sampling and segmentation. Use the same installation and model to replay an experiment. `plots.zip` provides SVG confusion matrices, paired differences and per-clip trajectories of available features and scores. A blank interval means no usable measurement. No RGB frames, masks or landmark arrays are exported.

## Methodological sources

These papers motivate the rule design. The equations, gates and weights above are project-specific. Published performance does not establish performance on this dataset.

- [Beddiar et al., 2022](https://doi.org/10.1016/j.jvcir.2021.103407) motivates anatomical reference points and changes in body geometry.
- [Iazzi et al., 2020](https://doi.org/10.1007/s41095-020-0183-7) motivates combining orientation and aspect with motion evidence.
- [Rougier et al., 2011](https://doi.org/10.1109/TCSVT.2011.2129370) motivates temporal silhouette deformation. This study uses binary overlap and principal axes.
- [Inturi et al., 2023](https://doi.org/10.3390/s23146283) motivates joint geometry, segment inclination and scale-aware measurements.
- [Alam et al., 2026](https://doi.org/10.3390/info17100976) motivates interpreting movement, height change and orientation together with activity confounds.

## Verification

Run `python -m pytest -q` with Node on PATH and the local pose model installed. Check the browser parity and real-container tests executed. Synthetic tests establish software behaviour. Estimating accuracy and assessing the original research questions require consented, labelled footage and a declared evaluation protocol.
