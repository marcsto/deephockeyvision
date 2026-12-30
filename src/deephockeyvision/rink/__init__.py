"""Stage 2: camera / rink registration.

Label factory and (later) RinkPoseNet for learning rink registration from
high-confidence, temporally aligned Stage 1 clips.

Canonical runtime world frame is inches, top-left origin (matches Stage 1
``alignment.temporal.config`` and the tracking data).
"""
