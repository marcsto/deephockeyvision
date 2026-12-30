"""Unit tests for Stage-3 nested partial-body tracked-box suppression and
coast-gap high-confidence identity-chimera splitting (Cycle 6 Part 1)."""

from __future__ import annotations

import copy
import numpy as np
import pytest

from deephockeyvision.tracking.build_tracks import prune_untracked_frame_players
from deephockeyvision.tracking.game_tracks import split_identity_chimeras
from deephockeyvision.tracking.tracker import (
    DEFAULT_NESTED_BOX_GUARD,
    RinkTrack,
    TrackFrameObs,
    TrackerConfig,
    _remove_nested_partial_tracks,
    _scrub_interior_nested_bursts,
    is_nested_partial_box,
    nested_box_guard_enabled,
)


def _obs(
    fi: int,
    x: float,
    y: float,
    bbox: tuple[float, float, float, float],
    *,
    team: str = "home",
    team_conf: float = 0.95,
    conf: float = 0.80,
    interpolated: bool = False,
) -> TrackFrameObs:
    return TrackFrameObs(
        frame_index=fi,
        video_time_sec=fi / 60.0,
        x=float("nan") if interpolated else x,
        y=float("nan") if interpolated else y,
        sigma_in=15.0,
        bbox=bbox,
        u=0.5 * (bbox[0] + bbox[2]),
        v=bbox[3],
        conf=conf,
        team=team,
        team_conf=team_conf,
        interpolated=interpolated,
    )


def test_nested_box_guard_toggle_and_env_rollback(monkeypatch):
    monkeypatch.delenv("HOCKEYVISION_NESTED_BOX_GUARD", raising=False)
    assert nested_box_guard_enabled() is bool(DEFAULT_NESTED_BOX_GUARD)
    assert nested_box_guard_enabled(True) is True
    assert nested_box_guard_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_NESTED_BOX_GUARD", "1")
    assert nested_box_guard_enabled() is True
    assert TrackerConfig().resolve().nested_box_guard is True

    monkeypatch.setenv("HOCKEYVISION_NESTED_BOX_GUARD", "0")
    assert nested_box_guard_enabled() is False
    assert TrackerConfig().resolve().nested_box_guard is False
    # Explicit override wins over env
    assert TrackerConfig(nested_box_guard=True).resolve().nested_box_guard is True


def test_is_nested_partial_box_geometry():
    # Exact 2025021121 seg00 f108616 Chatfield upper-body partial duplicate vs full body
    full_box = (452.5, 468.4, 492.1, 538.5)
    upper_dup = (455.2, 450.6, 497.8, 495.0)
    assert is_nested_partial_box(upper_dup, full_box) is True

    # Strict inner containment
    inner_dup = (458.0, 472.0, 488.0, 515.0)
    assert is_nested_partial_box(inner_dup, full_box) is True

    # Two adjacent non-overlapping skaters
    neighbor = (510.0, 468.0, 550.0, 538.0)
    assert is_nested_partial_box(neighbor, full_box) is False

    # Same-size slightly shifted box (area_ratio > 0.75)
    same_size = (460.0, 468.4, 499.6, 538.5)
    assert is_nested_partial_box(same_size, full_box) is False


def test_remove_nested_partial_tracks_drops_shadow_preserves_crossings():
    cfg = TrackerConfig(nested_box_guard=True).resolve()
    full_box = (452.5, 468.4, 492.1, 538.5)
    upper_dup = (455.2, 450.6, 497.8, 495.0)

    # Long home full-body track (40 real frames)
    host = RinkTrack(
        1,
        [_obs(100 + 4 * k, 1254.0, 559.0, full_box, team="home") for k in range(40)],
    )
    # Short nested upper-body shadow track (4 real frames, projected >100 in away!)
    shadow = RinkTrack(
        2,
        [_obs(120 + 4 * k, 1266.0, 453.0, upper_dup, team="home") for k in range(4)],
    )
    # Real front-to-back crossing same-team skater (30 real frames, only 4 nested while passing behind)
    crosser_obs = []
    for k in range(30):
        fi = 100 + 4 * k
        if 5 <= k <= 8:
            crosser_obs.append(_obs(fi, 1260.0, 460.0, upper_dup, team="home"))
        else:
            crosser_obs.append(_obs(fi, 1100.0 + 10.0 * k, 460.0, (300.0 + 10.0 * k, 450.0, 342.0 + 10.0 * k, 520.0), team="home"))
    crosser = RinkTrack(3, crosser_obs)

    # Opposing-team short track overlapping visually (never suppressed as same-player duplicate)
    opp_track = RinkTrack(
        4,
        [_obs(120 + 4 * k, 1266.0, 453.0, upper_dup, team="away") for k in range(4)],
    )

    kept = _remove_nested_partial_tracks([host, shadow, crosser, opp_track], cfg)
    kept_ids = {t.track_id for t in kept}
    assert kept_ids == {1, 3, 4}, f"Expected shadow track 2 dropped and 1,3,4 preserved; got {kept_ids}"


def test_scrub_interior_nested_bursts_only_scrubs_deviant_excursions():
    cfg = TrackerConfig(nested_box_guard=True).resolve()
    full_box = (500.0, 300.0, 550.0, 410.0)
    nested_box = (505.0, 295.0, 542.0, 355.0)
    host = RinkTrack(1, [_obs(100 + 4 * k, 300.0, 500.0, full_box, team="home") for k in range(15)])

    # Track 2 skates smoothly along y=600, then jumps 120 in onto nested_box for 2 frames, then returns
    obs_jumper = []
    for k in range(15):
        fi = 100 + 4 * k
        if k in (6, 7):
            obs_jumper.append(_obs(fi, 300.0, 440.0, nested_box, team="home"))
        else:
            obs_jumper.append(_obs(fi, 420.0 + 5.0 * k, 600.0, (620.0 + 4.0 * k, 310.0, 670.0 + 4.0 * k, 410.0), team="home"))
    jumper = RinkTrack(2, obs_jumper)

    # Track 3 smoothly passes behind host along a straight line (0 deviation -> preserved)
    obs_smooth = []
    for k in range(15):
        fi = 100 + 4 * k
        x = 240.0 + 10.0 * k
        y = 440.0
        bb = nested_box if k in (6, 7) else (440.0 + 10.0 * k, 295.0, 477.0 + 10.0 * k, 355.0)
        obs_smooth.append(_obs(fi, x, y, bb, team="home"))
    smooth = RinkTrack(3, obs_smooth)

    _scrub_interior_nested_bursts([host, jumper, smooth], cfg)
    assert jumper.obs[6].interpolated is True and jumper.obs[7].interpolated is True
    assert smooth.obs[6].interpolated is False and smooth.obs[7].interpolated is False


def test_prune_untracked_upper_body_duplicate_respects_toggle(monkeypatch):
    full_box = [452.5, 468.4, 492.1, 538.5]
    upper_dup = [455.2, 450.6, 497.8, 495.0]
    base_payload = {
        "frames": [
            {
                "frame_index": 100,
                "players": [
                    {"track_id": 1, "bbox": full_box, "x_in": 1254.0, "y_in": 559.0, "team": "home"},
                    {"track_id": None, "bbox": upper_dup, "x_in": 1266.0, "y_in": 453.0, "team": "home"},
                ],
            },
            {
                "frame_index": 104,
                "players": [
                    {"track_id": 1, "bbox": full_box, "x_in": 1254.0, "y_in": 559.0, "team": "home"},
                    {"track_id": None, "bbox": upper_dup, "x_in": 1266.0, "y_in": 453.0, "team": "away"},
                ],
            },
        ]
    }
    # OFF: IoA=0.55 < contained_ioa=0.70, so both untracked upper-body boxes survive
    monkeypatch.setenv("HOCKEYVISION_NESTED_BOX_GUARD", "0")
    p_off = copy.deepcopy(base_payload)
    prune_untracked_frame_players(p_off)
    assert len(p_off["frames"][0]["players"]) == 2
    assert len(p_off["frames"][1]["players"]) == 2

    # ON: same-team upper-body duplicate is pruned; opposing-team box survives
    monkeypatch.setenv("HOCKEYVISION_NESTED_BOX_GUARD", "1")
    p_on = copy.deepcopy(base_payload)
    prune_untracked_frame_players(p_on)
    assert [(p.get("track_id"), p.get("team")) for p in p_on["frames"][0]["players"]] == [(1, "home")]
    assert [(p.get("track_id"), p.get("team")) for p in p_on["frames"][1]["players"]] == [
        (1, "home"),
        (None, "away"),
    ]


def test_coast_gap_high_conf_identity_chimera_split(monkeypatch):
    # Reproduces 2025021271 seg29: 16 frames of player A -> 24-frame coast gap
    # (5 interpolated ticks) -> 5 frames of player B at conf=0.989.
    def _make_payload_and_seg(*, with_coast: bool, minor_conf: float):
        box = [600.0, 270.0, 645.0, 370.0]
        tr_frames = []
        frame_rows = []
        # Run A: f=100..160 (16 ticks, stride 4)
        for k in range(16):
            fi = 100 + 4 * k
            tr_frames.append({"frame_index": fi, "x_in": 200.0, "y_in": 450.0, "interpolated": False})
            frame_rows.append({"frame_index": fi, "players": [{"track_id": 10, "bbox": box, "x_in": 200.0, "y_in": 450.0, "team": "home", "clf": "home"}]})
        # Gap f=164..180 (5 ticks)
        for k in range(5):
            fi = 164 + 4 * k
            tr_frames.append({"frame_index": fi, "x_in": 180.0, "y_in": 430.0, "interpolated": with_coast})
            if not with_coast:
                frame_rows.append({"frame_index": fi, "players": [{"track_id": 10, "bbox": box, "x_in": 180.0, "y_in": 430.0, "team": "home", "clf": "home"}]})
            else:
                frame_rows.append({"frame_index": fi, "players": []})
        # Run B: f=184..200 (5 ticks, stride 4)
        for k in range(5):
            fi = 184 + 4 * k
            tr_frames.append({"frame_index": fi, "x_in": 150.0, "y_in": 390.0, "interpolated": False})
            frame_rows.append({"frame_index": fi, "players": [{"track_id": 10, "bbox": box, "x_in": 150.0, "y_in": 390.0, "team": "home", "clf": "home"}]})

        tracks_payload = {
            "source_fps": 60.0,
            "frame_size": [1280, 720],
            "tracks": [{"track_id": 10, "team": "home", "clf": {"pred": "home", "probs": [0.95, 0.03, 0.01, 0.01]}, "frames": tr_frames}],
            "frames": frame_rows,
        }
        id_box = [b * 1.5 for b in box]  # 1920px identity space
        identity_seg = {
            "identity_frame_width": 1920.0,
            "tracklets": [
                {
                    "tracklet_id": 1,
                    "status": "player",
                    "player_id": 8483686,
                    "name": "Engstrom",
                    "sweater": 42,
                    "team_side": "home",
                    "confidence": 0.995,
                    "frames": [[100 + 4 * k, *id_box] for k in range(16)],
                },
                {
                    "tracklet_id": 2,
                    "status": "player",
                    "player_id": 8480813,
                    "name": "Veleno",
                    "sweater": 90,
                    "team_side": "home",
                    "confidence": minor_conf,
                    "frames": [[184 + 4 * k, *id_box] for k in range(5)],
                },
            ],
        }
        return tracks_payload, identity_seg

    # OFF: 5 < ID_SPLIT_MIN_RUN (12), so no cut
    tp_off, seg_off = _make_payload_and_seg(with_coast=True, minor_conf=0.989)
    assert split_identity_chimeras(tp_off, seg_off, 1920.0, coast_gap_split=False) == 0
    assert len(tp_off["tracks"]) == 1

    # ON with coast gap + high conf: splits cleanly into 2 tracks at f=184!
    tp_on, seg_on = _make_payload_and_seg(with_coast=True, minor_conf=0.989)
    assert split_identity_chimeras(tp_on, seg_on, 1920.0, coast_gap_split=True) == 1
    assert len(tp_on["tracks"]) == 2
    spans = sorted((t["frames"][0]["frame_index"], t["frames"][-1]["frame_index"]) for t in tp_on["tracks"])
    assert spans[0][1] < 184 and spans[1][0] == 184

    # ON without coast gap (smooth continuous track): does NOT split!
    tp_noc, seg_noc = _make_payload_and_seg(with_coast=False, minor_conf=0.989)
    assert split_identity_chimeras(tp_noc, seg_noc, 1920.0, coast_gap_split=True) == 0

    # ON with low minor confidence (0.60 < 0.85): does NOT split!
    tp_low, seg_low = _make_payload_and_seg(with_coast=True, minor_conf=0.60)
    assert split_identity_chimeras(tp_low, seg_low, 1920.0, coast_gap_split=True) == 0
