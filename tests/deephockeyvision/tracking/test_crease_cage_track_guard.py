"""Unit tests for Stage-3 crease-crossing, goal-cage stretch/giant-box, and continuity guards."""
from __future__ import annotations

import copy
import json

import numpy as np

from deephockeyvision.tracking.build_tracks import build_clip_tracks, prune_untracked_frame_players
from deephockeyvision.tracking.camera_geometry import CameraParams, apply_homography_points
from deephockeyvision.tracking.game_tracks import DEFAULT_JOIN, split_identity_chimeras
from deephockeyvision.tracking.tracker import (
    DEFAULT_CREASE_CAGE_TRACK_GUARD,
    TrackerConfig,
    crease_cage_track_guard_enabled,
    is_giant_goal_cage_box,
)


def _right_end_cam() -> dict:
    return {
        "center_inches": [1200.0, 1750.0, -620.0],
        "target_xy_inches": [2100.0, 510.0],
        "roll_deg": 0.0,
        "fov_deg": 32.0,
    }


def _left_end_cam() -> dict:
    return {
        "center_inches": [1200.0, 1750.0, -620.0],
        "target_xy_inches": [300.0, 510.0],
        "roll_deg": 0.0,
        "fov_deg": 32.0,
    }


def _box_for_xy(
    cam: CameraParams,
    x_in: float,
    y_in: float,
    w_px: float = 55.0,
    h_px: float = 90.0,
    width: int = 1280,
    height: int = 720,
):
    H = cam.rink_to_image(width, height)
    u, v = apply_homography_points(H, np.array([[x_in, y_in]]))[0]
    x1, y1, x2, y2 = float(u - w_px / 2.0), float(v - h_px), float(u + w_px / 2.0), float(v)
    return [x1, y1, x2, y2], float(u), float(v)


def _det(
    cam: CameraParams,
    x_in: float,
    y_in: float,
    team: str,
    team_conf: float = 0.92,
    conf: float = 0.85,
    w_px: float = 55.0,
    h_px: float = 90.0,
):
    bbox, u, v = _box_for_xy(cam, x_in, y_in, w_px=w_px, h_px=h_px)
    return {
        "bbox": bbox,
        "u": u,
        "v": v,
        "x_in": x_in,
        "y_in": y_in,
        "conf": conf,
        "team": team,
        "team_conf": team_conf,
        "clf": team,
        "on_rink": True,
    }


def test_crease_cage_guard_default_and_env_resolution(monkeypatch):
    monkeypatch.delenv("HOCKEYVISION_CREASE_CAGE_TRACK_GUARD", raising=False)
    assert DEFAULT_CREASE_CAGE_TRACK_GUARD is True
    assert crease_cage_track_guard_enabled() is True
    assert TrackerConfig().resolve().crease_cage_track_guard is True

    monkeypatch.setenv("HOCKEYVISION_CREASE_CAGE_TRACK_GUARD", "1")
    assert crease_cage_track_guard_enabled() is True
    assert TrackerConfig().resolve().crease_cage_track_guard is True
    assert TrackerConfig(crease_cage_track_guard=False).resolve().crease_cage_track_guard is False

    monkeypatch.setenv("HOCKEYVISION_CREASE_CAGE_TRACK_GUARD", "0")
    assert crease_cage_track_guard_enabled() is False
    assert TrackerConfig().resolve().crease_cage_track_guard is False
    assert TrackerConfig(crease_cage_track_guard=True).resolve().crease_cage_track_guard is True


def test_giant_goal_cage_box_rejected_before_dedup_and_preserves_crease_goalie():
    cam_rec = _right_end_cam()
    cam = CameraParams.from_record(cam_rec)

    # Real standing goalie inside the crease (x=2215, 53 in in front of goal line) must NOT be flagged.
    g_box, _, _ = _box_for_xy(cam, 2215.0, 510.0, w_px=65.0, h_px=105.0)
    assert not is_giant_goal_cage_box(g_box, 2215.0, 510.0, cam, 1280, 720, frame_median_h=90.0)

    # Narrow single-player vertical stretch behind the net (e.g. w=48 px, h=110 px) must NOT be deleted
    # pre-dedup so the tracker's downward stretch clamp can keep the behind-net goalie track continuous.
    narrow_stretch, _, _ = _box_for_xy(cam, 2265.0, 548.0, w_px=48.0, h_px=110.0)
    assert not is_giant_goal_cage_box(narrow_stretch, 2265.0, 548.0, cam, 1280, 720, frame_median_h=74.0)

    # Giant box on the goal-cage line (x=2265, y=548) implying >=95 in height AND >=48 in width MUST be flagged.
    giant_box, _, _ = _box_for_xy(cam, 2265.0, 548.0, w_px=90.0, h_px=155.0)
    assert is_giant_goal_cage_box(giant_box, 2265.0, 548.0, cam, 1280, 720, frame_median_h=90.0)

    # Build a synthetic sequence where on frame k=5 a giant cage box wraps a real behind-net skater
    # (area ratio >= 2.5x). With guard ON, giant box is dropped BEFORE dedup so behind-net skater survives!
    frames = []
    for k in range(10):
        fi = k * 4
        t = fi / 60.0
        players = [
            _det(cam, 2000.0, 350.0, "home", conf=0.88, h_px=90.0),
            _det(cam, 2050.0, 680.0, "away", conf=0.88, h_px=90.0),
            _det(cam, 2230.0, 510.0, "home", conf=0.84, h_px=85.0),  # goalie
        ]
        # Behind-net skater moving gently behind x=2268
        sk_x = 2360.0 - k * 2.0
        sk_y = 435.0
        sk_det = _det(cam, sk_x, sk_y, "home", conf=0.62, w_px=48.0, h_px=72.0)
        players.append(sk_det)
        if k == 5:
            # Giant goal-cage box covering skater's head down to goal-line foot (2265, 548)
            _, u_gc, v_gc = _box_for_xy(cam, 2265.0, 548.0, w_px=92.0, h_px=158.0)
            gx1 = min(sk_det["bbox"][0] - 8.0, u_gc - 46.0)
            gy1 = min(sk_det["bbox"][1] - 2.0, v_gc - 158.0)
            gx2 = max(sk_det["bbox"][2] + 25.0, u_gc + 46.0)
            gy2 = v_gc
            players.append(
                {
                    "bbox": [gx1, gy1, gx2, gy2],
                    "u": 0.5 * (gx1 + gx2),
                    "v": gy2,
                    "x_in": 2265.0,
                    "y_in": 548.0,
                    "conf": 0.55,
                    "team": "home",
                    "team_conf": 0.72,
                    "clf": "home",
                    "on_rink": True,
                }
            )
        frames.append({"frame_index": fi, "video_time_sec": t, "passed_gate": True, "camera": cam_rec, "players": players})

    payload = {"frame_size": [1280, 720], "source_fps": 60.0, "frames": frames}
    cand = build_clip_tracks(payload, TrackerConfig(profile="continuity", crease_cage_track_guard=True))
    f20 = next(f for f in cand["frames"] if f["frame_index"] == 20)
    # No giant h>=140 box survived (neither tracked nor untracked), and behind-net skater stayed tracked!
    assert all((p["bbox"][3] - p["bbox"][1]) < 130.0 for p in f20["players"])
    behind = [p for p in f20["players"] if p["x_in"] > 2320.0]
    assert len(behind) == 1 and behind[0].get("track_id") is not None


def test_untracked_giant_cage_box_pruned_when_guard_enabled():
    cam_rec = _right_end_cam()
    cam = CameraParams.from_record(cam_rec)
    giant_box, u_gc, v_gc = _box_for_xy(cam, 2265.0, 548.0, w_px=90.0, h_px=155.0)
    payload = {
        "frame_size": [1280, 720],
        "frames": [
            {
                "frame_index": 0,
                "camera": cam_rec,
                "players": [
                    {**_det(cam, 2000.0, 350.0, "home", h_px=88.0), "track_id": 1},
                    {**_det(cam, 2050.0, 680.0, "away", h_px=88.0), "track_id": 2},
                    {**_det(cam, 2225.0, 510.0, "home", h_px=85.0), "track_id": 3},
                    {
                        "bbox": giant_box,
                        "u": u_gc,
                        "v": v_gc,
                        "x_in": 2265.0,
                        "y_in": 548.0,
                        "conf": 0.65,
                        "team": "home",
                        "clf": "home",
                    },
                ],
            }
        ],
    }
    p_off = copy.deepcopy(payload)
    st_off = prune_untracked_frame_players(p_off, crease_cage_guard=False)
    assert st_off["removed_giant_cage"] == 0
    assert len(p_off["frames"][0]["players"]) == 4

    p_on = copy.deepcopy(payload)
    st_on = prune_untracked_frame_players(p_on, crease_cage_guard=True)
    assert st_on["removed_giant_cage"] == 1
    assert len(p_on["frames"][0]["players"]) == 3

    # Empty/malformed camera dict must not raise when guard is enabled.
    p_empty_cam = copy.deepcopy(payload)
    p_empty_cam["frames"][0]["camera"] = {}
    st_empty = prune_untracked_frame_players(p_empty_cam, crease_cage_guard=True)
    assert st_empty["removed_giant_cage"] == 0
    assert len(p_empty_cam["frames"][0]["players"]) == 4


def test_goal_cage_downward_stretch_clamped_but_standing_up_preserved():
    cam_rec = _right_end_cam()
    cam = CameraParams.from_record(cam_rec)
    # Build two separate sequences:
    # (1) Downward stretch behind net: y_top stays fixed while y_bot plunges +38 px across goal line
    #     (with modest box height so it is NOT filtered as a 10-ft giant cage box, testing the clamp path).
    frames_stretch = []
    b_ref, _, _ = _box_for_xy(cam, 2345.0, 445.0, w_px=45.0, h_px=54.0)
    for k in range(10):
        fi = k * 4
        t = fi / 60.0
        players = [
            _det(cam, 2000.0, 350.0, "home", h_px=88.0),
            _det(cam, 2050.0, 680.0, "away", h_px=88.0),
        ]
        if k == 6:
            # Stretch y_bot downward by +28 px (h: 54 -> 82 px, ratio 1.52x, y_top fixed)
            # with realistic playerxy uncertainty sigma_px=22 so Pass-1 associates the stretched box
            sb = [b_ref[0], b_ref[1] + 1.0, b_ref[2], b_ref[3] + 28.0]
            u_s, v_s = 0.5 * (sb[0] + sb[2]), sb[3]
            xy_s = apply_homography_points(cam.image_to_rink(1280, 720), np.array([[u_s, v_s]]))[0]
            players.append(
                {
                    "bbox": sb,
                    "u": u_s,
                    "v": v_s,
                    "u_model": u_s,
                    "v_model": v_s,
                    "x_in": float(xy_s[0]),
                    "y_in": float(xy_s[1]),
                    "sigma_px": 22.0,
                    "conf": 0.62,
                    "team": "home",
                    "team_conf": 0.90,
                    "clf": "home",
                    "on_rink": True,
                }
            )
        else:
            players.append(_det(cam, 2345.0, 445.0, "home", conf=0.65, w_px=45.0, h_px=54.0))
        frames_stretch.append({"frame_index": fi, "video_time_sec": t, "passed_gate": True, "camera": cam_rec, "players": players})

    res_off = build_clip_tracks(
        {"frame_size": [1280, 720], "source_fps": 60.0, "frames": frames_stretch},
        TrackerConfig(profile="continuity", crease_cage_track_guard=False),
    )
    res_on = build_clip_tracks(
        {"frame_size": [1280, 720], "source_fps": 60.0, "frames": frames_stretch},
        TrackerConfig(profile="continuity", crease_cage_track_guard=True),
    )
    f24_off = next(f for f in res_off["frames"] if f["frame_index"] == 24)
    f24_on = next(f for f in res_on["frames"] if f["frame_index"] == 24)
    g_off = next(p for p in f24_off["players"] if p["team"] == "home" and p["x_in"] > 2200.0)
    g_on = next(p for p in f24_on["players"] if p["team"] == "home" and p["x_in"] > 2200.0)
    # OFF: stretched box attached to track and jumped across goal line; ON: clamped back behind goal line!
    assert g_off.get("track_id") is not None and g_off["x_in"] < 2300.0
    assert g_on.get("track_id") is not None and g_on["x_in"] > 2330.0
    assert (g_on["bbox"][3] - g_on["bbox"][1]) < 60.0
    assert g_on["u_model"] == g_on["u"] and g_on["v_model"] == g_on["v"]

    # (2) Goalie standing UP from butterfly in crease: y_top moves UP by -35 px while y_bot stays fixed -> MUST NOT clamp!
    frames_stand = []
    for k in range(10):
        fi = k * 4
        t = fi / 60.0
        h_g = 56.0 if k < 5 else 92.0  # stands up: v stays fixed, y1 moves UP by 36 px
        players = [
            _det(cam, 2000.0, 350.0, "home", h_px=88.0),
            _det(cam, 2050.0, 680.0, "away", h_px=88.0),
            _det(cam, 2220.0, 510.0, "home", conf=0.84, w_px=52.0, h_px=h_g),
        ]
        frames_stand.append({"frame_index": fi, "video_time_sec": t, "passed_gate": True, "camera": cam_rec, "players": players})
    res_stand = build_clip_tracks(
        {"frame_size": [1280, 720], "source_fps": 60.0, "frames": frames_stand},
        TrackerConfig(profile="continuity", crease_cage_track_guard=True),
    )
    f24_st = next(f for f in res_stand["frames"] if f["frame_index"] == 24)
    g_st = max(f24_st["players"], key=lambda p: p["x_in"])
    assert abs((g_st["bbox"][3] - g_st["bbox"][1]) - 92.0) < 2.0


def test_crease_crossing_skater_does_not_steal_coasting_goalie_box():
    """Reproduces the 2026020515 seg32 Talbot/Gudbranson separation geometry:
    a same-team skater skating across a stationary crease goalie merges for 2 frames
    then separates. With guard ON, goalie keeps the crease box and skater keeps the moving box."""
    cam_rec = _left_end_cam()
    cam = CameraParams.from_record(cam_rec)
    frames = []
    for k in range(16):
        fi = k * 4
        t = fi / 60.0
        players = [
            _det(cam, 450.0, 300.0, "home", h_px=95.0),
            _det(cam, 480.0, 750.0, "away", h_px=95.0),
        ]
        # Moving same-team defenseman skating across crease from (310, 530) -> (180, 660)
        sx = 310.0 - k * 8.5
        sy = 530.0 + k * 8.5
        if k in (7, 8):
            # Merged box covering both goalie and skater
            gb, _, _ = _box_for_xy(cam, 215.0, 560.0, w_px=65.0, h_px=82.0)
            sb, u_s, v_s = _box_for_xy(cam, sx, sy, w_px=58.0, h_px=112.0)
            mb = [min(gb[0], sb[0]), min(gb[1], sb[1]), max(gb[2], sb[2]), max(gb[3], sb[3])]
            players.append(
                {
                    "bbox": mb,
                    "u": u_s,
                    "v": v_s,
                    "x_in": sx,
                    "y_in": sy,
                    "conf": 0.78,
                    "team": "home",
                    "team_conf": 0.94,
                    "clf": "home",
                    "on_rink": True,
                }
            )
        else:
            players.append(_det(cam, 215.0, 560.0, "home", conf=0.80, w_px=65.0, h_px=82.0))
            players.append(_det(cam, sx, sy, "home", conf=0.80, w_px=58.0, h_px=112.0))
        frames.append({"frame_index": fi, "video_time_sec": t, "passed_gate": True, "camera": cam_rec, "players": players})

    payload = {"frame_size": [1280, 720], "source_fps": 60.0, "frames": frames}
    res_on = build_clip_tracks(payload, TrackerConfig(profile="continuity", crease_cage_track_guard=True))
    # Goalie track before k=7 and after k=8 must be the SAME track_id (zero swap, zero rebirth)
    f16 = next(f for f in res_on["frames"] if f["frame_index"] == 16)
    f44 = next(f for f in res_on["frames"] if f["frame_index"] == 44)
    g_before = min(f16["players"], key=lambda p: np.hypot(p["x_in"] - 215.0, p["y_in"] - 560.0))
    g_after = min(f44["players"], key=lambda p: np.hypot(p["x_in"] - 215.0, p["y_in"] - 560.0))
    assert g_before["track_id"] == g_after["track_id"]


def test_split_identity_chimeras_camera_gap_and_earliest_bridged_switch():
    """Reproduces 2025030315 seg13 Anderson->Guhle: a camera-gap stitch (no interp rows)
    followed by a 10-vote (<12) Guhle run, a 5-vote Hall bridge, and a 20-vote Guhle run
    must cut at the FIRST Guhle frame (f200), not after the bridge (f300)."""
    # Track spans f0..f100 (Anderson, 25 frames), camera gap f100->f200, then f200..f400 (Guhle)
    fis = list(range(0, 100, 4)) + list(range(200, 400, 4))
    box = [200.0, 300.0, 260.0, 400.0]
    tr_frames = [{"frame_index": fi, "video_time_sec": fi / 60.0, "x_in": 500.0, "y_in": 500.0, "interpolated": False} for fi in fis]
    pl_frames = [
        {"frame_index": fi, "video_time_sec": fi / 60.0, "players": [{"track_id": 1, "bbox": box, "clf": "away"}]}
        for fi in fis
    ]
    payload = {
        "frame_size": [1280, 720],
        "source_fps": 60.0,
        "frames": pl_frames,
        "tracks": [{"track_id": 1, "team": "away", "start_frame": 0, "end_frame": 396, "frames": tr_frames, "clf": {"pred": "away", "probs": [0.0, 1.0, 0.0, 0.0]}}],
    }
    scale = 1920.0 / 1280.0
    id_box = [v * scale for v in box]
    id_seg = {
        "identity_frame_width": 1920.0,
        "tracklets": [
            {
                "status": "player",
                "player_id": 17,
                "sweater": 17,
                "name": "Anderson",
                "team_side": "away",
                "confidence": 0.99,
                "frames": [[fi, *id_box, False] for fi in range(0, 100, 4)],
            },
            {
                "status": "player",
                "player_id": 21,
                "sweater": 21,
                "name": "Guhle",
                "team_side": "away",
                "confidence": 0.96,
                "frames": [[fi, *id_box, False] for fi in range(200, 240, 4)],  # 10 votes (< 12)
            },
            {
                "status": "player",
                "player_id": 71,
                "sweater": 71,
                "name": "Hall",
                "team_side": "home",
                "confidence": 0.95,
                "frames": [[fi, *id_box, False] for fi in range(252, 272, 4)],  # 5 bridge votes
            },
            {
                "status": "player",
                "player_id": 21,
                "sweater": 21,
                "name": "Guhle",
                "team_side": "away",
                "confidence": 0.99,
                "frames": [[fi, *id_box, False] for fi in range(300, 396, 4)],  # 24 votes (>= 12)
            },
        ],
    }

    p_off = copy.deepcopy(payload)
    split_identity_chimeras(p_off, id_seg, identity_width=1920.0, split_bridged=True, crease_cage_guard=False)
    starts_off = sorted(t["start_frame"] for t in p_off["tracks"])
    assert starts_off == [0, 300]  # Legacy cuts late at f300!

    p_on = copy.deepcopy(payload)
    split_identity_chimeras(p_on, id_seg, identity_width=1920.0, split_bridged=True, crease_cage_guard=True)
    starts_on = sorted(t["start_frame"] for t in p_on["tracks"])
    assert starts_on == [0, 200]  # Guard cuts right at f200 (the true camera-gap switch)!


def test_bit_exact_rollback_parity(monkeypatch):
    cam_rec = _right_end_cam()
    cam = CameraParams.from_record(cam_rec)
    frames = []
    for k in range(10):
        fi = k * 4
        players = [
            _det(cam, 2000.0 + k * 4.0, 350.0, "home", h_px=88.0),
            _det(cam, 2050.0 - k * 3.0, 680.0, "away", h_px=88.0),
            _det(cam, 2225.0, 510.0, "home", h_px=82.0),
        ]
        frames.append({"frame_index": fi, "video_time_sec": fi / 60.0, "passed_gate": True, "camera": cam_rec, "players": players})
    payload = {"frame_size": [1280, 720], "source_fps": 60.0, "frames": frames}

    monkeypatch.delenv("HOCKEYVISION_CREASE_CAGE_TRACK_GUARD", raising=False)
    r_default = build_clip_tracks(copy.deepcopy(payload), TrackerConfig(profile="continuity"))
    monkeypatch.setenv("HOCKEYVISION_CREASE_CAGE_TRACK_GUARD", "1")
    r_env_on = build_clip_tracks(copy.deepcopy(payload), TrackerConfig(profile="continuity"))
    monkeypatch.setenv("HOCKEYVISION_CREASE_CAGE_TRACK_GUARD", "0")
    r_env_off = build_clip_tracks(copy.deepcopy(payload), TrackerConfig(profile="continuity"))
    monkeypatch.setenv("HOCKEYVISION_CREASE_CAGE_TRACK_GUARD", "1")
    r_explicit_off = build_clip_tracks(copy.deepcopy(payload), TrackerConfig(profile="continuity", crease_cage_track_guard=False))

    s_def = json.dumps(r_default, sort_keys=True)
    assert json.dumps(r_env_on, sort_keys=True) == s_def
    s_off = json.dumps(r_env_off, sort_keys=True)
    assert json.dumps(r_explicit_off, sort_keys=True) == s_off
    assert s_def == s_off
