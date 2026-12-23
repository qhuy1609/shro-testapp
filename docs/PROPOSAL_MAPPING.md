# Proposal-to-implementation mapping

| Proposal requirement | Prototype implementation | Evidence / script |
|---|---|---|
| Passive RGB-camera monitoring | OpenCV camera worker | `src/shro_testapp/worker.py` |
| Local on-device processing | All inference occurs inside the local Python process | `src/shro_testapp/pipeline.py` |
| Silhouette retained instead of identifiable RGB | MediaPipe segmentation is rendered onto a blank canvas | `src/shro_testapp/privacy.py` |
| Raw image immediately discarded | The worker deletes each raw-frame reference after processing; no raw output route exists | `src/shro_testapp/worker.py` |
| Fully offline operation | Camera, pose logic, local SQLite events, and dashboard work without MQTT | `config.yaml`, `src/shro_testapp/storage.py` |
| Optional caretaker alert | MQTT publisher can send metadata when explicitly enabled | `src/shro_testapp/alerts.py` |
| Avoid single-frame false alarms | Temporal confirmation, recovery, and cooldown states | `src/shro_testapp/state_machine.py` |
| RQ1 reliability target | Event-level evaluation protocol and metrics | `docs/RESEARCH_PROTOCOL.md`, `research/evaluate_predictions.py` |
| RQ2 silhouette-vs-RGB comparison | Matched Tiny3D model and controlled input modes | `research/train_tiny3d.py` |
| RQ3 Raspberry Pi latency | End-to-end benchmark script and deployment notes | `research/benchmark_latency.py`, `docs/RASPBERRY_PI.md` |

## Deliberate differences from the tutorial summary

The prototype does not classify a fall from an unexplained angle “reaching 180 degrees.” A shoulder centre and hip centre define a torso vector, not a three-point joint angle. The code measures the torso vector against image vertical and combines it with silhouette aspect ratio, hip height, downward velocity, and persistence.

YOLO is optional rather than mandatory. Running YOLO and MediaPipe together can be expensive on a Raspberry Pi 4, and automatic model downloads undermine an offline-first deployment. The default path uses MediaPipe alone; YOLO can be preinstalled for cluttered scenes and desktop testing.

Video upload is disabled in strict mode. An uploaded RGB file is raw footage on disk, even when it is temporary. Demo upload mode is therefore labelled honestly and must be explicitly enabled.
