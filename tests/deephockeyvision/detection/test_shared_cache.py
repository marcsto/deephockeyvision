import json

import cv2
import numpy as np
import pytest

from deephockeyvision.detection import shared_cache as sc
from deephockeyvision.detection.person_detector import DEFAULT_PERSON_MODEL


def video(tmp_path):
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30., (32, 24))
    assert writer.isOpened()
    for i in range(12):
        writer.write(np.full((24, 32, 3), i * 10, np.uint8))
    writer.release()
    return path


class CountingDetector:
    def __init__(self):
        self.frames = 0

    def predict_people(self, frames):
        self.frames += len(frames)
        return [[{"bbox": [2., 3., 12., 20.], "conf": .9}] for _ in frames]


def test_union_infers_each_frame_once_and_missing_rows_fail_closed(tmp_path):
    source = video(tmp_path)
    detector = CountingDetector()
    dest = tmp_path / "boxes.json"
    sc.ensure_cache(dest, source, DEFAULT_PERSON_MODEL, [0, 4, 8], device="cpu", detector=detector)
    payload = sc.ensure_cache(dest, source, DEFAULT_PERSON_MODEL, [0, 2, 4, 6, 8, 10], device="cpu", detector=detector)
    assert detector.frames == payload["inferred_frames"] == 6
    sc.ensure_cache(dest, source, DEFAULT_PERSON_MODEL, [0, 4, 8], device="cpu", detector=detector)
    assert detector.frames == 6
    assert sc.rows_for(payload, [4], width=64, height=48)[0]["detections"][0]["bbox"] == [4., 6., 24., 40.]
    with pytest.raises(ValueError, match="missing.*exact frames"):
        sc.rows_for(payload, [1])


def test_corrupt_changed_model_and_changed_video_cannot_be_reused(tmp_path):
    source = video(tmp_path)
    dest = tmp_path / "boxes.json"
    sc.ensure_cache(dest, source, DEFAULT_PERSON_MODEL, [0, 2], device="cpu", detector=CountingDetector())
    with pytest.raises(ValueError, match="stale"):
        sc.read_cache(dest, source, "different-detector.pt")
    payload = json.loads(dest.read_text())
    payload["frames"][0]["detections"][0]["bbox"][0] += 1
    dest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="invalid"):
        sc.read_cache(dest, source, DEFAULT_PERSON_MODEL)
    sc.ensure_cache(dest, source, DEFAULT_PERSON_MODEL, [0, 2], device="cpu", detector=CountingDetector())
    source.touch()
    with pytest.raises(ValueError, match="stale"):
        sc.read_cache(dest, source, DEFAULT_PERSON_MODEL)


def test_window_grids_preserve_phase_and_boundaries():
    assert sc.frame_grid([.1, .3], 60., 4) == [8, 12, 16]
    assert sc.frame_grid([.1, .3], 60., 4, phase=6) == [6, 10, 14, 18]
    assert sc.frame_grid([0., 2.], 60., 2, count=5) == [0, 2, 4]


def test_adjacent_segment_overlap_and_game_identity_never_redetect(tmp_path):
    from deephockeyvision.identity.game_pipeline import _detect_segment, Segment
    source = video(tmp_path)
    detector = CountingDetector()
    first = sc.ensure_cache(tmp_path / "first.json", source, DEFAULT_PERSON_MODEL, [0, 2, 4, 6],
                            device="cpu", detector=detector)
    second = sc.ensure_cache(tmp_path / "second.json", source, DEFAULT_PERSON_MODEL, [4, 6, 8, 10],
                             device="cpu", detector=detector, previous_cache=first)
    assert detector.frames == 6  # overlapping segment padding is also reused
    assert second["inferred_frames"] == 2
    cap = cv2.VideoCapture(str(source))
    # All frames of this 30fps clip are used; exercise cached full-game decode.
    cache = sc.ensure_cache(tmp_path / "all.json", source, DEFAULT_PERSON_MODEL, list(range(12)),
                            device="cpu", detector=detector)
    class NoDetector:
        def predict(self, **kw):
            raise AssertionError("identity re-detected cached frames")
    try:
        segment = Segment(index=0, period=1, video_start_sec=0., video_end_sec=11/30., rows=[])
        rows = _detect_segment(cap, segment, 30., NoDetector(), "cpu",
                               cached_rows={r["frame_index"]: r for r in cache["frames"]})
    finally:
        cap.release()
    assert len(rows) == 12 and all("thumb" in r for r in rows)
