# Evaluation protocol

## RQ1: Detection reliability in a simulated HDB environment

Recruit an ethically approved and sufficiently diverse participant sample. Split data by participant, not by clip; otherwise near-duplicate clips from the same person can leak into train and test sets.

Include:

- forward, backward, and sideways simulated falls;
- slow collapses and recovery attempts;
- normal activities of daily living;
- intentional lying down;
- occlusion, low light, backlight, clutter, walking frames, and multiple clothing types;
- at least two camera heights and viewing angles.

Primary metrics: event-level sensitivity, false alarms per hour, false-alarm rate, precision, specificity, F1, and time-to-alert. A per-frame accuracy score is misleading because most frames are non-falls.

## RQ2: Silhouette versus RGB

Use the same participants, split, clips, preprocessing resolution, model architecture, random seeds, epoch budget, and threshold-selection procedure. Select operating thresholds on validation data only. Lock them before test evaluation.

Report the absolute difference and uncertainty, not simply whether the drop is below 10% in one run. Repeat training across seeds.

## RQ3: Edge latency

Measure capture-to-decision latency on the actual Raspberry Pi configuration. Report median, p95, p99, dropped-frame rate, CPU utilisation, temperature, throttling state, RAM, resolution, and whether YOLO is enabled.

“Sub-two-second latency” is a generous end-to-end requirement; however, the temporal confirmation window is intentionally part of latency. Distinguish compute latency from confirmation latency.

## Annotation

Two annotators should independently label fall start, ground contact, fall end, and activity class. Resolve disagreements and report inter-rater agreement. Keep a predefined policy for ambiguous events.

## Safety

Do not ask older or medically vulnerable participants to perform falls. Use trained young adult actors, crash mats, supervision, and an approved risk assessment. Supplement with public datasets only where licences and consent conditions permit.
