"""Resume equivalence + provenance (review item 1): the cross-segment ReID
gallery must survive a resume, and summary.json must reflect ALL segment files
on disk, not just the segments processed in the current run."""

import json

import numpy as np

from deephockeyvision.identity.game_pipeline import _load_gallery, _save_gallery, _summarize_game


def _write_seg(seg_dir, index, span, timings, tracklets):
    rec = {"video_span_sec": list(span), "timings_sec": timings, "tracklets": tracklets}
    (seg_dir / f"seg_{index:04d}.json").write_text(json.dumps(rec), encoding="utf-8")


def _tracklet(player_id, real_frames, interp_frames=0):
    frames = [[i, 0.0, 0.0, 10.0, 20.0, 0] for i in range(real_frames)]
    frames += [[real_frames + i, 0.0, 0.0, 10.0, 20.0, 1] for i in range(interp_frames)]
    return {"player_id": player_id, "frames": frames}


def test_gallery_roundtrip_atomic(tmp_path):
    path = tmp_path / "gallery.npz"
    gallery = {8: np.arange(4, dtype=np.float32), 12: np.array([0.1, 0.2, 0.3], dtype=np.float32)}
    _save_gallery(path, gallery)
    assert not (tmp_path / "gallery.npz.tmp").exists()  # temp cleaned up
    loaded = _load_gallery(path)
    assert set(loaded) == {8, 12} and all(isinstance(k, int) for k in loaded)
    assert np.array_equal(loaded[8], gallery[8]) and np.array_equal(loaded[12], gallery[12])


def test_gallery_empty_roundtrips(tmp_path):
    path = tmp_path / "gallery.npz"
    _save_gallery(path, {})
    assert _load_gallery(path) == {}


def test_load_gallery_missing_file(tmp_path):
    assert _load_gallery(tmp_path / "nope.npz") == {}


def test_summarize_aggregates_all_segments_on_disk(tmp_path):
    seg_dir = tmp_path / "segments"
    seg_dir.mkdir()
    # Two segments; player 8 appears in both (3 + 2 real frames; 1 interp ignored).
    _write_seg(seg_dir, 0, (600.0, 640.0), {"detect": 10.0, "track": 1.0},
               [_tracklet(8, 3, interp_frames=1), _tracklet(None, 5)])
    _write_seg(seg_dir, 1, (660.0, 690.0), {"detect": 5.0},
               [_tracklet(8, 2), _tracklet(12, 5)])

    stats = _summarize_game(seg_dir, names={8: "Smith", 12: "Jones"})

    assert stats["segments"] == 2  # the bug: a --limit-segments run reported 2 of 67
    assert stats["players_identified"] == 2
    assert stats["player_frames"] == {"Smith": 5, "Jones": 5}  # interp frame not counted
    assert stats["stage_totals_sec"] == {"detect": 15.0, "track": 1.0}
    assert stats["covered_min"] == 1.2  # (40 + 30) / 60


def test_summarize_unknown_pid_falls_back_to_str(tmp_path):
    seg_dir = tmp_path / "segments"
    seg_dir.mkdir()
    _write_seg(seg_dir, 0, (0.0, 10.0), {}, [_tracklet(99, 4)])
    stats = _summarize_game(seg_dir, names={})  # roster missing this id
    assert stats["player_frames"] == {"99": 4}
