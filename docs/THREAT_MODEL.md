# Privacy and security threat model

## Assets

- Live camera frames.
- Silhouette stream.
- Fall-event metadata and timestamps.
- User credentials.
- MQTT alert messages.

## Main threats

- Accidental raw-frame logging or saving.
- Browser exposure of RGB frames.
- Temporary-upload files surviving a crash.
- Weak local credentials.
- Unencrypted MQTT interception or topic guessing.
- Internet exposure of the Flask development server.
- Re-identification from silhouettes, room layout, timestamps, or movement patterns.

## Controls in the prototype

- No raw frame is returned from the processing pipeline.
- Browser output is rendered on an empty canvas from a binary mask.
- Raw upload mode is off by default.
- Temporary uploads use unpredictable filenames and are deleted in worker cleanup.
- Passwords are salted and hashed with Werkzeug.
- MQTT is optional and local processing does not depend on it.
- Event retention is configurable.

## Residual risks

A silhouette is less identifying than RGB, but it is not automatically anonymous. Body shape, gait, mobility aids, room geometry, and timing can still identify a resident. Also, process memory, swap, crash dumps, OS-level camera access, and malicious local administrators are outside the application's protection boundary.

Do not call the prototype “PDPA compliant” without a deployment-specific legal and security assessment.
