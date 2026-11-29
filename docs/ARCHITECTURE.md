# Architecture

## Data flow

```text
RGB camera frame (RAM only)
        |
        +--> optional local YOLO person ROI
        |
        +--> MediaPipe Pose + segmentation
                 |
                 +--> 33 pose landmarks
                 +--> binary body mask
                 |
                 +--> posture/motion features
                         |
                         +--> temporal state machine
                         +--> local event metadata
                         +--> optional MQTT event
                 |
                 +--> silhouette-only browser frame

RGB frame reference is discarded after each iteration.
```

## Fall evidence

1. **Torso angle from vertical**: the vector from hip centre to shoulder centre.
2. **Body aspect ratio**: width divided by height of the silhouette or landmark box.
3. **Hip position**: a low hip centre is consistent with floor-level posture.
4. **Downward velocity**: rapid positive image-y motion provides dynamic evidence.
5. **Persistence**: evidence must remain above threshold across continuous frames.
6. **Cooldown/recovery**: one event should not generate dozens of duplicate alerts.

The state machine is deliberately inspectable. A later learned temporal classifier can replace or augment it, but its evaluation must include difficult non-fall actions.

## Privacy boundary

Raw RGB is visible only inside the local process. The web client receives a JPEG generated from a black canvas, segmentation mask, landmarks, and text. By default, the database stores only timestamps and numerical event metadata. Optional snapshots are silhouettes, not RGB.

Strict mode disables uploads because a video file upload necessarily creates a raw digital object, even if deleted later. This distinction should remain explicit in the research paper.
