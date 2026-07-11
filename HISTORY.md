# kneeGUARD development history

The original Git history was lost. This branch was reconstructed retrospectively from the surviving source and the estimated development timeline. Its commits use the author identity configured at reconstruction and the actual time each commit was created. The dates in the table describe estimated feature development only. Intermediate versions are editorial reconstructions.

## Surviving evidence

- Local branches `master`, `test` share tip `9f16d1cea9d1`. Their root `fd27d69125d6` contains 77 files and 7,147 added lines. Steps 1 to 35 reproduce this snapshot plus HISTORY.md. Step 36 reconstructs the subsequent comparison change.
- Local branches `recovery/reflog-5eda82e` and `recovery/reflog-3799c65` retain the three recovered commits. The two file layout edits share a tree. The later alternative tip and the surviving mainline tip also share a tree. Original commit objects retain both identities, timestamps and messages.
- File modification times fall on two dates, July 12 and December 24. They do not establish the dates of individual features. All five surviving commits have December 24, 2026 timestamps.

## Estimated development timeline

Dates are estimates for 2026. Read commits in parent order. The final row reflects the separate comparison change recorded in Git.

| Step | Estimate | Commit subject |
| ---: | :--- | :--- |
| 1 | Jul 12 | initial setup |
| 2 | Jul 12 | configure python deps and project structure |
| 3 | Jul 18 | implement body landmark geometry utils |
| 4 | Jul 26 | integrate mediapipe pose estimation |
| 5 | Aug 3 | implement person detection interface |
| 6 | Aug 11 | generate privacy-preserving silhouettes |
| 7 | Aug 19 | implement frame preprocessing pipeline |
| 8 | Aug 27 | handle missing and low confidence landmarks |
| 9 | Sep 4 | implement posture-based fall scoring |
| 10 | Sep 13 | incorporate hip displacement and body velocity |
| 11 | Sep 21 | implement temporal fall detection state machine |
| 12 | Sep 29 | add geometry and state machine tests |
| 13 | Oct 5 | flask app setup |
| 14 | Oct 11 | implement user registration and auth |
| 15 | Oct 19 | integrate sqlite storage |
| 16 | Oct 26 | build live monitoring dashboard and alert ui |
| 17 | Nov 4 | implement browser camera capture |
| 18 | Nov 12 | integrate client-side mediapipe processing |
| 19 | Nov 17 | move pose estimation to web worker |
| 20 | Nov 24 | implement client-side fall detection logic |
| 21 | Nov 30 | update architecture and privacy docs |
| 22 | Dec 4 | improve fall confirmation and false positive handling |
| 23 | Dec 8 | expand browser detection and config tests |
| 24 | Dec 12 | introduce restricted research testing mode |
| 25 | Dec 15 | implement offline vid processing pipeline |
| 26 | Dec 17 | add batch video uploads and ground truth labels |
| 27 | Dec 19 | collect experiment conditions and participant metadata |
| 28 | Dec 20 | calculate frame metrics and detection latency |
| 29 | Dec 21 | add confusion matrix and perf metrics |
| 30 | Dec 22 | add csv and zip exports |
| 31 | Dec 23 | implement rgb and silhouette dataset prep |
| 32 | Dec 23 | integrate tiny3d training and eval |
| 33 | Dec 24 | implement matched rgb vs silhouette comparison |
| 34 | Dec 24 | expand research and comparison test coverage |
| 35 | Dec 24 | update experiment workflow and reproducibility docs |
| 36 | Dec 24 | add existing-detector rgb vs silhouette comparison |

## Dependency decisions

- The database-backed account methods accompany the authentication routes. Event tables, queries and retention follow in the storage step.
- The browser camera, pose processing and worker stages use sections of the surviving browser modules. No pre-worker browser implementation survived.
- Per-frame collection precedes clip summaries and grouped metrics.
- The supplied training milestone uses the compact 3D network in the source. The default comparison uses two independent passes of the existing detector.

The final source matches the preserved master snapshot except for this file. Local credentials, databases, dependencies, caches, model binaries and private footage are outside the reconstructed history.
