"""Unit tests for:
1. Windows UNC & special-character read-only SQLite URI handling in
   ``production_game_run._sqlite_readonly_uri`` / ``check_clock_db``;
2. 1-frame-accurate ``camera_trust`` change-point boundary refinement in
   ``smooth_clips._refine_trust_split_boundaries`` (SHA-pinned
   ``camera_trust.py`` untouched);
3. Smooth unoccluded interior A->B->A team-flicker absorption in
   ``tracker._split_team_chimeras`` and ``game_tracks.split_nonplayer_chimeras``;
4. Image-space box overlap requirement in ``tracker._remove_duplicate_tracks``.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path, PureWindowsPath

import pytest

from deephockeyvision.tracking import camera_trust, game_tracks, production_game_run as pgr, smooth_clips
from deephockeyvision.tracking.camera_smooth import CameraSmoothP1Config, smooth_cameras_p1
from deephockeyvision.tracking.tracker import (
    RinkTrack,
    TrackFrameObs,
    TrackerConfig,
    _remove_duplicate_tracks,
    _split_team_chimeras,
)


# ---------------------------------------------------------------------------
# 1. UNC-safe read-only SQLite URIs
# ---------------------------------------------------------------------------


def _make_valid_clock_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path))) as con:
        con.execute("CREATE TABLE clock_sync (videoTimestamp REAL, period INTEGER, clock TEXT)")
        rows = [(float(i), p, "10:00") for p in (1, 2, 3) for i in range(400)]
        con.executemany("INSERT INTO clock_sync VALUES (?, ?, ?)", rows)
        con.commit()


def test_sqlite_readonly_uri_local_and_special_chars(tmp_path: Path) -> None:
    for rel in ("simple.db", "dir with spaces/game #1 %20 test.db"):
        db = tmp_path / rel
        _make_valid_clock_db(db)
        uri = pgr._sqlite_readonly_uri(db)
        assert uri.startswith("file:///")
        assert uri.endswith("?mode=ro")
        if "#" in rel:
            assert "%23" in uri
        if " " in rel:
            assert "%20" in uri
        ok, note = pgr.check_clock_db(db)
        assert ok, note
        assert "1200 rows" in note
        # Read-only open must not leave WAL/SHM sidecars behind
        assert not db.with_name(db.name + "-wal").exists()
        assert not db.with_name(db.name + "-shm").exists()


def test_sqlite_readonly_uri_windows_unc_formats_rfc8089() -> None:
    class _FakePath:
        def __init__(self, text: str) -> None:
            self._text = text

        def resolve(self):
            return self

        def __str__(self) -> str:
            return self._text

    unc = _FakePath(r"\\FILESERVER-01\share\recordings\dir #1\game_data.db")
    uri = pgr._sqlite_readonly_uri(unc)  # type: ignore[arg-type]
    assert uri == "file:////FILESERVER-01/share/recordings/dir%20%231/game_data.db?mode=ro"

    # SQLite URI parser must accept the authority (no "invalid uri authority")
    with pytest.raises(sqlite3.OperationalError) as exc_info:
        sqlite3.connect(uri, uri=True)
    assert "invalid uri authority" not in str(exc_info.value).lower()

    # Forward-slash UNC, extended-length UNC, and extended-length local paths
    assert pgr._sqlite_readonly_uri(_FakePath("//HOST/share/a?b=1/game_data.db")) == (  # type: ignore[arg-type]
        "file:////HOST/share/a%3Fb%3D1/game_data.db?mode=ro"
    )
    assert pgr._sqlite_readonly_uri(_FakePath(r"\\?\UNC\FILESERVER-01\share\game_data.db")) == (  # type: ignore[arg-type]
        "file:////FILESERVER-01/share/game_data.db?mode=ro"
    )
    drive = "X:"
    assert pgr._sqlite_readonly_uri(_FakePath(f"\\\\?\\{drive}\\data\\dir #2\\game_data.db")) == (  # type: ignore[arg-type]
        f"file:///{drive}/data/dir%20%232/game_data.db?mode=ro"
    )


# ---------------------------------------------------------------------------
# 2. Stage-2 camera_trust split-boundary refinement (smooth_clips.py)
# ---------------------------------------------------------------------------


def _synthetic_camera_payload(n_frames: int = 45) -> dict:
    frames = []
    for i in range(n_frames):
        frames.append(
            {
                "frame_index": 1000 + i * 4,
                "video_time_sec": round(i / 15.0, 4),
                "passed_gate": False,
                "num_features": 4,
                "solve_mode": "chunk",
                "camera": {
                    "center_inches": [1200.0, 1950.0, -550.0],
                    "target_xy_inches": [1200.0 + i * 2.0, 510.0],
                    "roll_deg": 0.0,
                    "fov_deg": 32.0,
                    "chamfer_median_px": 2.0,
                    "prior_deviation_px": 10.0,
                },
                "players": [],
            }
        )
    return {"frame_size": [1280, 720], "stride": 4, "source_fps": 60.0, "frames": frames}


def test_refine_trust_split_boundaries_fixes_prec_cutaway_overshoot_and_leak() -> None:
    raw = _synthetic_camera_payload(45)
    cfg = CameraSmoothP1Config()
    res = smooth_cameras_p1(raw, cfg)
    sm = res.reproject_payload(raw)

    # Case A: true broadcast covers indices 0..25 (cov=0.90), cutaway starts at 26 (cov=0.05).
    # Simulate camera_trust DENSIFY_STEP=3 midpoint overshooting to cut at 25 (so idx=25 is
    # wrongly swept into non_broadcast, exactly like 2026020500_seg0016 f116051).
    cov_a = {i: (0.90 if i <= 25 else 0.05) for i in range(45)}
    runs_a = [
        {"lo": 0, "hi": 24, "f_lo": raw["frames"][0]["frame_index"], "f_hi": raw["frames"][24]["frame_index"],
         "n": 25, "sid": 0, "raw_pass": 0.0, "model_covered": 0.90, "flagged": False, "absorbed": False, "split": True},
        {"lo": 25, "hi": 44, "f_lo": raw["frames"][25]["frame_index"], "f_hi": raw["frames"][44]["frame_index"],
         "n": 20, "sid": 0, "raw_pass": 0.0, "model_covered": 0.05, "flagged": True, "absorbed": False, "split": True},
    ]
    base_sm, base_runs = camera_trust.refine_smoothed(
        raw, sm, score_frame=lambda i: cov_a[i], smooth_kwargs={"config": cfg}, reuse_runs=runs_a
    )
    assert base_sm["frames"][25]["camera_trust"] == "non_broadcast"

    ref_sm, ref_runs = smooth_clips._refine_trust_split_boundaries(
        raw, base_sm, base_runs, score_frame=lambda i: cov_a[i], smooth_kwargs={"config": cfg}
    )
    assert ref_sm["frames"][25]["camera_trust"] == "broadcast"
    assert ref_sm["frames"][25]["passed_gate"] is True
    assert ref_sm["frames"][26]["camera_trust"] == "non_broadcast"
    assert ref_sm["frames"][26]["passed_gate"] is False
    assert camera_trust.trust_payload_valid(ref_sm)
    assert ref_runs[0]["f_hi"] == raw["frames"][25]["frame_index"]
    assert ref_runs[1]["f_lo"] == raw["frames"][26]["frame_index"]

    # Case B: symmetric 1-frame cutaway leak (cut actually started at idx=24, but midpoint put it at 25).
    cov_b = {i: (0.90 if i <= 23 else 0.05) for i in range(45)}
    ref_sm_b, ref_runs_b = smooth_clips._refine_trust_split_boundaries(
        raw, base_sm, base_runs, score_frame=lambda i: cov_b[i], smooth_kwargs={"config": cfg}
    )
    assert ref_sm_b["frames"][23]["camera_trust"] == "broadcast"
    assert ref_sm_b["frames"][24]["camera_trust"] == "non_broadcast"
    assert ref_sm_b["frames"][24]["passed_gate"] is False
    assert camera_trust.trust_payload_valid(ref_sm_b)
    assert ref_runs_b[0]["f_hi"] == raw["frames"][23]["frame_index"]
    assert ref_runs_b[1]["f_lo"] == raw["frames"][24]["frame_index"]


def test_refine_trust_boundaries_env_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOCKEYVISION_REFINE_TRUST_BOUNDARIES", "0")
    assert smooth_clips._refine_trust_boundaries_enabled() is False
    monkeypatch.setenv("HOCKEYVISION_REFINE_TRUST_BOUNDARIES", "1")
    assert smooth_clips._refine_trust_boundaries_enabled() is True


# ---------------------------------------------------------------------------
# 3. Smooth unoccluded interior A->B->A team-flicker absorption
# ---------------------------------------------------------------------------


def _make_linear_track(
    tid: int,
    teams: list[str],
    *,
    x0: float = 1800.0,
    y0: float = 600.0,
    dx_per_step: float = 10.0,
    u0: float = 440.0,
    du_per_step: float = 6.0,
    fi0: int = 1000,
    step_fi: int = 4,
    dt: float = 4.0 / 60.0,
    jump_at: int | None = None,
) -> RinkTrack:
    obs = []
    for k, tm in enumerate(teams):
        jx = 45.0 if (jump_at is not None and k >= jump_at) else 0.0
        ju = 80.0 if (jump_at is not None and k >= jump_at) else 0.0
        u = u0 + k * du_per_step + ju
        obs.append(
            TrackFrameObs(
                frame_index=fi0 + k * step_fi,
                video_time_sec=k * dt,
                x=x0 + k * dx_per_step + jx,
                y=y0,
                sigma_in=5.0,
                bbox=(u, 400.0, u + 50.0, 475.0),
                u=u + 25.0,
                v=475.0,
                conf=0.9,
                team=tm,
                team_conf=0.80,
            )
        )
    return RinkTrack(tid, obs)


def test_split_team_chimeras_absorbs_smooth_unoccluded_aba_flicker(monkeypatch: pytest.MonkeyPatch) -> None:
    # Walker #26 pattern: away (12f) -> noisy home (10f) -> away (12f), smooth unoccluded motion,
    # with another skater gliding 48 in away with near-zero bbox IoU.
    teams = ["away"] * 12 + ["home"] * 10 + ["away"] * 12
    walker = _make_linear_track(1, teams, x0=1800.0, y0=600.0, u0=440.0)
    neighbor = _make_linear_track(2, ["home"] * 34, x0=1752.0, y0=600.0, u0=392.0)

    next_id = iter(range(10, 50)).__next__
    cfg_on = TrackerConfig(smooth_split_dup_guard=True).resolve()
    out_on = _split_team_chimeras([walker, neighbor], cfg_on, next_id)
    assert len(out_on) == 2
    assert len(out_on[0].real_obs) == 34  # unbroken single track!

    # Rollback (=False or env=0) restores legacy 3-way split
    monkeypatch.setenv("HOCKEYVISION_SMOOTH_SPLIT_DUP_GUARD", "0")
    cfg_off = TrackerConfig().resolve()
    out_off = _split_team_chimeras([walker, neighbor], cfg_off, iter(range(10, 50)).__next__)
    assert len(out_off) == 4  # walker split into 3 pieces + neighbor


def test_split_team_chimeras_still_splits_crossing_or_discontinuous_aba() -> None:
    teams = ["away"] * 12 + ["home"] * 10 + ["away"] * 12
    cfg_on = TrackerConfig(smooth_split_dup_guard=True).resolve()

    # Case 1: crossing rival overlaps boundary (dist=15 in, high IoU) -> MUST split!
    walker = _make_linear_track(1, teams, x0=1800.0, y0=600.0, u0=440.0)
    crosser = _make_linear_track(2, ["home"] * 34, x0=1812.0, y0=600.0, u0=450.0)
    out_cross = _split_team_chimeras([walker, crosser], cfg_on, iter(range(10, 50)).__next__)
    assert len(out_cross) == 4

    # Case 2: spatial jump at entry boundary -> MUST split!
    jumper = _make_linear_track(1, teams, jump_at=12)
    out_jump = _split_team_chimeras([jumper], cfg_on, iter(range(10, 50)).__next__)
    assert len(out_jump) == 3

    # Case 3: genuine 2-run A->B crossing -> MUST split!
    two_run = _make_linear_track(1, ["away"] * 12 + ["home"] * 12)
    out_ab = _split_team_chimeras([two_run], cfg_on, iter(range(10, 50)).__next__)
    assert len(out_ab) == 2


def test_game_tracks_split_nonplayer_chimeras_absorbs_smooth_aba(monkeypatch: pytest.MonkeyPatch) -> None:
    teams = ["away"] * 12 + ["home"] * 10 + ["away"] * 12
    frames = []
    tr_frames = []
    for k, tm in enumerate(teams):
        fi = 1000 + k * 4
        vt = k * (4.0 / 60.0)
        u = 440.0 + k * 6.0
        x = 1800.0 + k * 10.0
        frames.append(
            {
                "frame_index": fi,
                "video_time_sec": vt,
                "passed_gate": True,
                "players": [
                    {
                        "track_id": 1,
                        "clf": tm,
                        "team": tm,
                        "team_conf": 0.8,
                        "x_in": x,
                        "y_in": 600.0,
                        "bbox": [u, 400.0, u + 50.0, 475.0],
                    }
                ],
            }
        )
        tr_frames.append({"frame_index": fi, "video_time_sec": vt, "x_in": x, "y_in": 600.0, "interpolated": False})

    payload = {
        "frames": frames,
        "tracks": [{"track_id": 1, "start_frame": 1000, "end_frame": 1000 + 33 * 4, "team": "away", "frames": tr_frames}],
        "n_tracks": 1,
    }
    monkeypatch.setenv("HOCKEYVISION_SMOOTH_SPLIT_DUP_GUARD", "1")
    cuts_on = game_tracks.split_nonplayer_chimeras(payload)
    assert cuts_on == 0
    assert len(payload["tracks"]) == 1

    monkeypatch.setenv("HOCKEYVISION_SMOOTH_SPLIT_DUP_GUARD", "0")
    cuts_off = game_tracks.split_nonplayer_chimeras(payload)
    assert cuts_off == 2
    assert len(payload["tracks"]) == 3


# ---------------------------------------------------------------------------
# 4. Image-space box overlap requirement in _remove_duplicate_tracks
# ---------------------------------------------------------------------------


def test_remove_duplicate_tracks_keeps_disjoint_nearby_skaters_and_drops_true_dups() -> None:
    cfg_on = TrackerConfig(smooth_split_dup_guard=True).resolve()
    cfg_off = TrackerConfig(smooth_split_dup_guard=False).resolve()

    # Two physically separate skaters 35 in apart with disjoint bboxes (IoU=0, IoA=0)
    long_skater = _make_linear_track(1, ["home"] * 40, x0=1800.0, y0=600.0, u0=400.0)
    side_by_side = _make_linear_track(2, ["home"] * 12, x0=1835.0, y0=600.0, u0=465.0)

    kept_on = _remove_duplicate_tracks([long_skater, side_by_side], cfg_on)
    assert {t.track_id for t in kept_on} == {1, 2}

    # Rollback drops the side-by-side skater based on distance alone
    kept_off = _remove_duplicate_tracks([long_skater, side_by_side], cfg_off)
    assert {t.track_id for t in kept_off} == {1}

    # True overlapping duplicate box (dist=10 in, IoU > 0.4) -> STILL dropped!
    overlap_dup = _make_linear_track(3, ["home"] * 12, x0=1810.0, y0=600.0, u0=410.0)
    kept_ov = _remove_duplicate_tracks([long_skater, overlap_dup], cfg_on)
    assert {t.track_id for t in kept_ov} == {1}

    # True nested/partial duplicate box (small box inside big box, low IoU ~0.13, high IoA_min=1.0) -> STILL dropped!
    nested_obs = [
        TrackFrameObs(
            frame_index=1000 + k * 4,
            video_time_sec=k * (4.0 / 60.0),
            x=1805.0 + k * 10.0,
            y=600.0,
            sigma_in=5.0,
            bbox=(415.0 + k * 6.0, 410.0, 435.0 + k * 6.0, 435.0),
            u=425.0 + k * 6.0,
            v=435.0,
            conf=0.7,
            team="home",
            team_conf=0.8,
        )
        for k in range(12)
    ]
    nested_dup = RinkTrack(4, nested_obs)
    kept_nested = _remove_duplicate_tracks([long_skater, nested_dup], cfg_on)
    assert {t.track_id for t in kept_nested} == {1}
