# shro testapp

# Research workflow

This folder supports the proposal's three research questions. It does not ship a trained model or a dataset because fall footage involves safety, consent, and privacy concerns.

## Dataset layout

Create consented clips with one event label per clip:

```text
research/datasets/hdb_falls/
  train/
    fall/*.mp4
    non_fall/*.mp4
  val/
    fall/*.mp4
    non_fall/*.mp4
  test/
    fall/*.mp4
    non_fall/*.mp4
```

Include difficult non-fall activities: sitting quickly, kneeling, prayer, exercise, tying shoes, picking up objects, lying on a sofa or floor intentionally, camera occlusion, walking aids, and partial exits from frame. A dataset containing mostly staged clean falls will make the system look better than it is.

## 1. Create silhouette clips

```bash
python research/prepare_silhouettes.py \
  --input research/datasets/hdb_falls \
  --output research/datasets/hdb_falls_silhouette
```

The converter writes only black-and-white silhouette clips to the output. It does not delete the source dataset; the research team remains responsible for consent, encrypted storage, access restrictions, and the source retention schedule.

## 2. Train matched RGB and silhouette models

```bash
pip install -r requirements-research.txt
python research/train_tiny3d.py --data research/datasets/hdb_falls --mode rgb --run rgb_baseline
python research/train_tiny3d.py --data research/datasets/hdb_falls_silhouette --mode silhouette --run silhouette_model
```

The same Tiny3D architecture, clip length, split, optimiser, and augmentation budget should be used in both runs. Otherwise the RQ2 comparison is confounded.

## 3. Evaluate

```bash
python research/evaluate_predictions.py --csv predictions.csv
```

Report sensitivity/recall, specificity, precision, F1, false-alarm rate, and confusion matrix. Also report 95% bootstrap confidence intervals and results by scenario, lighting, camera angle, mobility aid, participant, and occlusion.

## 4. Benchmark edge latency

```bash
python research/benchmark_latency.py --source 0 --seconds 60
```

Measure capture-to-decision latency, not just neural-network inference. Report median, p95, p99, thermal state, CPU load, frame resolution, and power mode on the Raspberry Pi.
