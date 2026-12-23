# Dataset and prediction formats

## Clip dataset

```text
split/class/video_file
```

Classes are `fall` and `non_fall`. Keep subject IDs and scenario metadata in a separate CSV:

```csv
clip_id,subject_id,split,label,scenario,lighting,camera_angle,mobility_aid,occlusion
clip001,S01,test,fall,sideways_fall,day,high,false,none
```

## Prediction CSV

`research/evaluate_predictions.py` requires:

```csv
y_true,y_pred
1,1
0,1
```

For serious analysis, add `subject_id`, `clip_id`, probability, threshold, event onset, and latency columns.
