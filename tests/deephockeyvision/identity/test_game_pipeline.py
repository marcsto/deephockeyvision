import sqlite3

import numpy as np
import pytest

from deephockeyvision.identity.game_pipeline import (
    SegmentClock,
    _frame_thumb,
    _is_static,
    _offcam_shot,
    load_segments,
    split_shots,
)
from deephockeyvision.identity.tracker import TrackFrame, Tracklet


def _row(fi, frame_bgr, boxes=()):
    return {
        "frame_index": fi,
        "video_time_sec": fi / 60.0,
        "detections": [{"bbox": list(b), "conf": 0.9} for b in boxes],
        "thumb": _frame_thumb(frame_bgr),
    }


def test_split_shots_on_cut():
    rng = np.random.default_rng(0)
    # Slowly-drifting bright scene, then a hard cut to a dark scene.
    ice = [np.clip(rng.normal(225, 4, (180, 320, 3)), 0, 255).astype(np.uint8) for _ in range(6)]
    dark = [np.clip(rng.normal(40, 4, (180, 320, 3)), 0, 255).astype(np.uint8) for _ in range(6)]
    rows = [_row(i, f) for i, f in enumerate(ice + dark)]
    spans = split_shots(rows)
    assert spans == [(0, 6), (6, 12)]


def test_offcam_shot_by_box_height():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    standard = [_row(i, frame, [(100, 100, 160, 230), (400, 300, 470, 420)]) for i in range(5)]
    glass = [_row(i, frame, [(100, 100, 400, 480), (700, 200, 1000, 620)]) for i in range(5)]
    assert not _offcam_shot(standard)
    assert _offcam_shot(glass)


def test_is_static_separates_cameras_from_players():
    def tracklet_with_motion(drift):
        t = Tracklet(0)
        for i in range(120):
            x = 500 + drift * np.sin(i / 10)
            t.frames.append(TrackFrame(i, i / 30, (x, 300, x + 60, 390), 0.9))
        return t

    assert _is_static(tracklet_with_motion(2.0))  # rink-side camera: ~2 px sway
    assert not _is_static(tracklet_with_motion(40.0))  # goalie-level motion


@pytest.fixture
def game_db(tmp_path):
    path = tmp_path / "game_data.db"
    con = sqlite3.connect(path)
    con.execute("create table clock_sync (videoTimestamp int, period int, secondsFromStart int)")
    rows = []
    # Segment A: P1, video 600..640 running clock (game 3..43).
    rows += [(600 + i, 1, 3 + i) for i in range(41)]
    # Stoppage: clock frozen for 20 video seconds (game stays 43).
    rows += [(641 + i, 1, 43) for i in range(20)]
    # Segment B: P1, running again (game 44..74).
    rows += [(661 + i, 1, 44 + i) for i in range(31)]
    # Period break, then Segment C: P2 (game 1200..1230 -> elapsed-in-period 0..30).
    rows += [(2000 + i, 2, 1200 + i) for i in range(31)]
    # A short blip that must be dropped (< min_segment_sec).
    rows += [(3000, 3, 2400), (3001, 3, 2401), (3002, 3, 2402)]
    con.executemany("insert into clock_sync values (?,?,?)", rows)
    con.commit()
    con.close()
    return path


def test_load_segments_splits_on_stoppage_and_period(game_db):
    segments = load_segments(game_db, pad_sec=0.0)
    spans = [(s.period, round(s.video_start_sec), round(s.video_end_sec)) for s in segments]
    # Segment B picks up the LAST frozen row (660): the (660 -> 661) pair
    # advances in both video and game time, and its sync mapping is valid.
    assert spans == [(1, 600, 640), (1, 660, 691), (2, 2000, 2030)]


def test_short_goal_segment_appends_without_renumbering_or_repeating(game_db):
    with sqlite3.connect(game_db) as con:
        for start in (2700, 2730):
            con.executemany("insert into clock_sync values (?,?,?)",
                            [(start + i, 2, 1750 + i) for i in range(5)])
        con.executemany("insert into clock_sync values (?,?,?)",
                        [(2800 + i, 2, 1790 + i) for i in range(8)])
    old = load_segments(game_db)
    new = load_segments(game_db, goal_times={2: [1754, 1797], 3: [2402]})
    assert new[:-1] == old
    assert (new[-1].index, new[-1].video_start_sec, new[-1].rows[-1][2]) == (len(old), 2699.0, 1754.0)


def test_segment_clock_maps_to_elapsed_in_period(game_db):
    segments = load_segments(game_db, pad_sec=0.0)
    clock_a = SegmentClock(segments[0])
    assert clock_a.period == 1
    assert clock_a.elapsed_at(600.0) == pytest.approx(3.0)
    assert clock_a.elapsed_at(620.5) == pytest.approx(23.5)
    clock_c = SegmentClock(segments[2])
    assert clock_c.period == 2
    assert clock_c.elapsed_at(2010.0) == pytest.approx(10.0)  # 1210 - 1200


def test_load_segments_coalesces_single_tick_beat_repeats(tmp_path):
    # Continuous 25 s live play with 1 Hz OCR beat repeats at t=109->110 (both
    # reading 9 s, then t=111 jumping to 11 s) and t=119->120 (both 19 s, then
    # t=121 jumping to 21 s) must remain ONE continuous segment, while a real
    # stoppage (frozen clock for 3+ s) still splits cleanly.
    db = tmp_path / "beat.db"
    con = sqlite3.connect(str(db))
    con.execute("create table clock_sync (videoTimestamp real, period int, secondsFromStart real)")
    rows = []
    for i in range(26):
        g = float(i)
        if i in (10, 20):
            g = float(i - 1)  # beat repeat: g[9]=9, g[10]=9, g[11]=11
        rows.append((100.0 + i, 1, g))
    # Real stoppage after t=125: frozen at 25 s for 5 s, then resumes at 26..35
    rows += [(126.0 + k, 1, 25.0) for k in range(5)]
    rows += [(131.0 + k, 1, 26.0 + k) for k in range(10)]
    con.executemany("insert into clock_sync values (?,?,?)", rows)
    con.commit()
    con.close()

    segs = load_segments(db, pad_sec=0.0)
    spans = [(s.period, round(s.video_start_sec), round(s.video_end_sec)) for s in segs]
    assert spans == [(1, 100, 125), (1, 130, 140)]
    # SegmentClock linearly interpolates the beat-repeat second accurately (10.0, not 9.0)
    clk = SegmentClock(segs[0])
    assert clk.elapsed_at(110.0) == pytest.approx(10.0)
    assert clk.elapsed_at(120.0) == pytest.approx(20.0)


class _FakeCap:
    """Minimal cv2.VideoCapture stand-in: frame i is filled with the value i."""

    def __init__(self, n):
        self.n, self.i = n, 0

    def set(self, prop, value):
        self.i = int(value)

    def grab(self):
        self.i += 1
        return self.i <= self.n

    def read(self):
        if self.i >= self.n:
            return False, None
        frame = np.full((108, 192, 3), self.i, dtype=np.uint8)
        self.i += 1
        return True, frame


def test_collect_segment_crops_do_not_pin_frames():
    from deephockeyvision.identity.game_pipeline import _collect_segment_crops

    t = Tracklet(7)
    for i in range(12):
        t.frames.append(TrackFrame(i, i / 30, (10, 10, 40, 60), 0.9))
    crops = _collect_segment_crops(_FakeCap(12), [t])[7]
    assert [fi for fi, _ in crops] == [0, 3, 6, 9]
    for fi, crop in crops:
        assert crop.shape == (50, 30, 3) and int(crop[0, 0, 0]) == fi
        # an owned array, not a view that keeps the full frame alive
        assert crop.base is None and crop.flags.owndata


def test_offcam_shot_normalizes_by_frame_height():
    from deephockeyvision.identity.game_pipeline import _offcam_shot

    # Near-side 1080p main-broadcast players (~185 px median, ~25% at 290 px) stay broadcast.
    broadcast_1080p = [
        {
            "frame_height": 1080,
            "detections": [{"bbox": (0, 0, 80, h)} for h in ([180] * 7 + [295] * 3)],
        }
        for _ in range(2)
    ]
    assert _offcam_shot(broadcast_1080p) is False

    # True glass-cam / ice-level cut at 1080p (>34% of frame height on >=20% of boxes) is offcam.
    glass_1080p = [
        {
            "frame_height": 1080,
            "detections": [{"bbox": (0, 0, 120, h)} for h in ([200] * 6 + [450] * 4)],
        }
        for _ in range(2)
    ]
    assert _offcam_shot(glass_1080p) is True

    # Legacy rows without frame_height preserve pixel fallback.
    legacy_glass = [{"detections": [{"bbox": (0, 0, 90, 310)} for _ in range(12)]}]
    assert _offcam_shot(legacy_glass) is True
