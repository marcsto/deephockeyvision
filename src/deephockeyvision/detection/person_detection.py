"""Detection schema helpers.

The first temporal-alignment implementation consumes model-neutral detection
JSON. Actual detector execution is intentionally separate so a modern detector
can be chosen and validated without changing the scorer.
"""

from __future__ import annotations

from deephockeyvision.alignment.temporal.data_models import read_json, write_json


def validate_detection_payload(payload: dict) -> list[str]:
    errors = []
    for key in ("clip_id", "fps", "width", "height", "frames"):
        if key not in payload:
            errors.append(f"Missing required field: {key}")
    for frame_index, frame in enumerate(payload.get("frames", [])):
        if "video_time_sec" not in frame:
            errors.append(f"Frame {frame_index} missing video_time_sec")
        for det_index, detection in enumerate(frame.get("detections", [])):
            bbox = detection.get("bbox_xyxy")
            if not isinstance(bbox, list) or len(bbox) != 4:
                errors.append(f"Frame {frame_index} detection {det_index} has invalid bbox_xyxy")
    return errors
