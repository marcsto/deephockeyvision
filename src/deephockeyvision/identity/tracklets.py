"""Offline tracklet building over person detections (the identity stage's tracker call).

Moved verbatim from ``deephockeyvision.identity.label_factory`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

from deephockeyvision.identity.tracker import OfflineTracker, TrackerConfig, Tracklet


TARGET_FPS = 30.0


# Measured on the 5090 at imgsz 1280: 48 performs the same as 16 (~8 s per
# 1.4k frames either way) — kept at 48 since larger batches are never slower
# here and reduce per-call overhead on long segments.
_YOLO_BATCH = 48


def track_detections(rows: list[dict], tracker_cfg: TrackerConfig) -> list[Tracklet]:
    tracker = OfflineTracker(tracker_cfg)
    for row in rows:
        tracker.update(row["frame_index"], row["video_time_sec"], row["detections"])
    return tracker.finish()
