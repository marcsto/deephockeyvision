import json
import numpy as np

from deephockeyvision.puck import prior_inferred_pass as subject


def test_prior_report_cannot_fill_explicit_nonbroadcast_frame(tmp_path, monkeypatch):
    cid = "2024020001_1"
    camera = tmp_path / "camera"
    tracks = tmp_path / "tracks"
    candidates = tmp_path / "candidates"
    for path in (camera, tracks, candidates):
        path.mkdir()
    (camera / f"{cid}.json").write_text(json.dumps({"stride": 1, "source_fps": 10,
        "frames": [{"frame_index": i, "video_time_sec": i / 10,
                    "camera_trust": "non_broadcast" if i == 2 else "broadcast"}
                   for i in range(4)]}))
    (tracks / f"{cid}.json").write_text(json.dumps({"frames": [
        {"fi": 0, "x": 100, "y": 200}]}))
    (candidates / f"{cid}.json").write_text(json.dumps({"frames": [
        {"fi": i, "t": i / 10, "candidates": [{"x_in": 100, "y_in": 200, "score": 0.9}]}
        for i in range(4)]}))
    import cv2
    from deephockeyvision.alignment.temporal import clock_window
    monkeypatch.setattr(clock_window, "load_clock_window", lambda *a, **k: None)

    class Cap:
        def get(self, _key): return 10.0
        def release(self): pass
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: Cap())

    class Selector:
        def predict_proba(self, X): return np.tile([0., 1.], (len(X), 1))
    class Modes:
        def modes_for_clip(self, *a, **k): return {}
    result = subject.process_clip(cid, season_start=2024, base_directory=str(tmp_path),
        batch_dir=camera, tracks_dir=tracks, candidates_dir=candidates,
        selector=Selector(), tau=0.1, mode_computer=Modes())
    assert result is not None
    assert {r["fi"] for r in result["frames"]} == {1, 3}
