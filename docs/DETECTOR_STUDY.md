# Pose-v2 feature reference

Live monitoring, Fall Detection Accuracy Testing and RGB vs. Silhouette Comparison use pose-v2. Follow the [RQ2 procedure](../README.md#rgb-vs-silhouette-comparison-rq2) for grouped calibration and evaluation. Historical archives identify their own detector and processing conditions.

![Researcher comparison with a synthetic blank clip for interface verification only](rq2.png)

## Geometry and time

All experimental geometry uses image pixels, x rightwards and y downwards. Monitor one person. Discard out-of-frame points and points below the visibility threshold. Use the midpoint of each shoulder and hip pair. A missing core point invalidates the sample. The head ordinate is the median visible facial y. Missing head evidence falls back to hips. Record the minimum core and facial visibility separately.

- With shoulder centre S and hip centre H, torso inclination from vertical is atan2(|Sx − Hx|, |Sy − Hy|) in degrees. A reliable-landmark box gives aspect W/H and height H in pixels. A degenerate torso or very short box is unavailable. The legacy detector retains its original normalized-coordinate angle and image-height velocity.
- Smooth valid measurements with alpha = 1 − exp(−Δt / smoothing). Use only past observations. Establish a reference after 0.50 s upright. Maintain the median body height B and median positions over a two-second upright window. Freeze those references during the transition. An initially prone subject has no armed reference.
- Signed drop is (y − median upright y)/B. Velocity is (y − previous y)/(B × Δt). Angle rate is the angle difference divided by Δt. Height loss is 1 − H/B. Hip and head contribute 75% and 25% of motion by default. Downward speed uses the peak since leaving the reference. Long gaps clear scale and velocity history. Invalid observations interrupt persistence and recovery. A confirmed episode stays latched until observed recovery.

### Starting values

The evidence ramps saturate at zero and one. The score has no probability interpretation. Initial values are engineering assumptions.

| Quantity | Initial value and units |
| --- | --- |
| Visibility, minimum apparent height | 0.55, 0.08 of frame height |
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
- `smoothing` is the exponential time constant. `gap` bounds the valid observation interval. `reference` is the sliding upright history length. `arm` sets minimum continuous upright time. `upright_angle` and `upright_ratio` limit upright geometry.
- `angle`, `aspect`, `loss` and `drop` define the ramps in degrees, width/height, relative height loss and reference heights. `weights` sum to one. `gate` sets minimum evidence.
- `fast_drop`, `speed`, `fast_window` and `fast_hold` control the rapid path. `slow_drop`, `slow_window` and `slow_hold` configure a speed-independent alternative. `recover` requires sustained upright posture, and `cooldown` limits repeat confirmations.
- Baseline fields retain legacy units. Experimental positions use pixels. Drops use reference heights. Velocity is positive downwards in reference heights per second. Angle rate uses degrees per second. Segmentation timing includes the mask-generating MediaPipe call and thresholding. Pose timing includes any simultaneous internal mask output. Equivalent work shared between modes appears in each affected row.

## Measurements

The onset clock follows presentation timestamps. A non-fall with an alert counts as an FP. A fall without confirmation counts as an FN on completed recordings. Inspect coverage and segmentation quality alongside every comparison. Report ambiguous voluntary descents separately during error review.

## Methodological sources

These papers motivate the rule design. The equations, gates and weights above are project-specific. Published performance does not establish performance on this dataset.

- [Beddiar et al., 2022](https://doi.org/10.1016/j.jvcir.2021.103407) motivates anatomical reference points and changes in body geometry.
- [Iazzi et al., 2020](https://doi.org/10.1007/s41095-020-0183-7) motivates combining orientation and aspect with motion evidence.
- [Rougier et al., 2011](https://doi.org/10.1109/TCSVT.2011.2129370) motivates temporal silhouette deformation. This study uses binary overlap and principal axes.
- [Inturi et al., 2023](https://doi.org/10.3390/s23146283) motivates joint geometry, segment inclination and scale-aware measurements.
- [Alam et al., 2026](https://doi.org/10.3390/info17100976) motivates interpreting movement, height change and orientation together with activity confounds.

## Verification

Run `python -m pytest -q` with Node on PATH and the local pose model installed. Check the browser parity and real-container tests executed. Synthetic tests establish software behaviour. Estimating accuracy and assessing the original research questions require consented, labelled footage and a declared evaluation protocol.
