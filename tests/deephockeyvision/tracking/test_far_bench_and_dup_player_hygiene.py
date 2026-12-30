"""Unit and invariant tests for Stage-3 tracking & identity hygiene:
1. Far-bench out-of-rink (y < -18 in) containment guard (bkl-20261213-221837-03b6).
2. Per-frame duplicate_player elimination: same_tid 1-to-1 linking, goalie-pull
   same-crease P1b coalescing, and residual same-player_id overlap resolution.
"""

from __future__ import annotations

import copy
import numpy as np

from deephockeyvision.tracking.build_tracks import (
    DEFAULT_DUP_PLAYER_GUARD,
    build_clip_tracks,
    dup_player_guard_enabled,
)
from deephockeyvision.tracking.camera_geometry import CameraParams, apply_homography_points
from deephockeyvision.tracking.continuity import (
    ContinuityConfig,
    apply_continuity,
    coalesce_and_resmooth,
    resolve_residual_duplicate_players,
)
from deephockeyvision.tracking.identity_graph_apply import synchronize_detection_track_ids
from deephockeyvision.tracking.tracker import (
    DEFAULT_FAR_BENCH_GUARD,
    RinkTrack,
    RinkTracker,
    TrackerConfig,
    TrackFrameObs,
    _contain_far_bench_tracks,
    far_bench_guard_enabled,
    track_payload,
)


def _make_cam() -> tuple[CameraParams, dict, int, int]:
    """Synthetic broadcast camera seeing center ice and the far bench corridor."""
    cam = CameraParams(
        center=(1200.0, 2100.0, 650.0),
        target=(1200.0, 510.0),
        roll_deg=0.0,
        fov_deg=35.0,
    )
    cam_rec = {
        "center_inches": list(cam.center),
        "target_xy_inches": list(cam.target),
        "roll_deg": cam.roll_deg,
        "fov_deg": cam.fov_deg,
    }
    return cam, cam_rec, 1280, 720


def _proj_player(
    h_r2i: np.ndarray,
    x_raw: float,
    y_raw: float,
    *,
    x_model: float | None = None,
    y_model: float | None = None,
    conf: float = 0.85,
    team: str = "away",
    box_w: float = 36.0,
    box_h: float = 70.0,
) -> dict:
    uv_raw = apply_homography_points(h_r2i, np.array([[x_raw, y_raw]]))[0]
    u, v = float(uv_raw[0]), float(uv_raw[1])
    if x_model is not None and y_model is not None:
        uv_m = apply_homography_points(h_r2i, np.array([[x_model, y_model]]))[0]
        u_m, v_m = float(uv_m[0]), float(uv_m[1])
    else:
        u_m, v_m = u, v
    return {
        "bbox": [round(u - box_w / 2.0, 1), round(v - box_h, 1), round(u + box_w / 2.0, 1), round(v, 1)],
        "u": round(u, 2),
        "v": round(v, 2),
        "u_model": round(u_m, 2),
        "v_model": round(v_m, 2),
        "x_in": round(x_raw, 1),
        "y_in": round(y_raw, 1),
        "conf": conf,
        "team": team,
        "team_conf": 0.9,
        "clf": team,
    }


def _audit_duplicates(payload: dict) -> tuple[int, int]:
    """Match fleet/quality.py::audit_products duplicate_player & orphan_track counts."""
    tracks = {t["track_id"]: t for t in payload.get("tracks", [])}
    dups = 0
    orphans = 0
    for fr in payload.get("frames", []):
        seen = set()
        for p in fr.get("players", []):
            tid = p.get("track_id")
            if tid is None:
                continue
            if tid not in tracks:
                orphans += 1
                continue
            pid = (tracks[tid].get("identity") or {}).get("player_id")
            if pid and pid in seen:
                dups += 1
            seen.add(pid)
    return dups, orphans


# --------------------------------------------------------------------------- #
# Problem 1: Far-bench out-of-rink (y < -18 in) containment
# --------------------------------------------------------------------------- #


def test_far_bench_guard_blocks_bench_door_and_v_model_extrapolation_while_preserving_on_ice():
    """Reproduces the 2025021014 seg0042 tid=214/195 specimen:
    - Bench player sitting behind far dasher boards (x=1120, y_raw=-35..-55)
      whose playerxy model extrapolates feet onto y_model=+25 in -> MUST NOT
      spawn or survive when far_bench_guard=True.
    - Direct out-of-rink bench box (x=1274, y_raw=-26, y_model=-26) -> MUST NOT
      associate or spawn.
    - Legitimate on-ice far-boards skater (y in [-10, +10]) -> MUST be preserved!
    """
    cam, cam_rec, w, h = _make_cam()
    h_r2i = cam.rink_to_image(w, h)
    frames = []
    for k in range(15):
        fi = 1000 + k * 4
        players = [
            # Bench-door player: raw bbox behind far boards, playerxy projects onto ice
            _proj_player(h_r2i, 1120.0, -35.0 - k, x_model=1120.0, y_model=25.0, team="away"),
            # Direct deep far-bench player (both raw and model < -18)
            _proj_player(h_r2i, 1274.0, -28.0, x_model=1274.0, y_model=-28.0, team="home"),
            # Legitimate on-ice skater tight along far boards (y oscillates -10..+8)
            _proj_player(h_r2i, 950.0 + k * 6.0, -10.0 + (k % 5) * 4.5, team="home"),
        ]
        frames.append(
            {
                "frame_index": fi,
                "video_time_sec": round(fi / 60.0, 4),
                "passed_gate": True,
                "camera": cam_rec,
                "players": players,
            }
        )
    payload = {"frame_size": [w, h], "source_fps": 60.0, "frames": frames}

    # Legacy (far_bench_guard=False): bench-door v_model hallucination spawns a track!
    legacy_tracks = track_payload(payload, TrackerConfig(profile="continuity", far_bench_guard=False))
    assert len(legacy_tracks) == 2  # on-ice skater + bench-door v_model track (direct -28 can't spawn since -sm=-12)

    # Candidate (far_bench_guard=True): ONLY the legitimate on-ice far-boards skater survives!
    guarded_tracks = track_payload(payload, TrackerConfig(profile="continuity", far_bench_guard=True))
    assert len(guarded_tracks) == 1
    tr = guarded_tracks[0]
    assert len(tr.real_obs) == 15
    assert all(o.y >= -12.0 for o in tr.real_obs)
    assert tr.real_obs[0].x < 1000.0 and tr.real_obs[-1].x > 1020.0


def test_far_bench_guard_blocks_cross_bench_jump_and_exits_behind_far_boards():
    """A skater skating into the far bench door must exit instead of grabbing a
    bench player at y=-30 in or jumping 150 in to the other bench."""
    cam, cam_rec, w, h = _make_cam()
    h_r2i = cam.rink_to_image(w, h)
    frames = []
    for k in range(16):
        fi = 2000 + k * 4
        if k < 6:
            # Skater glides toward far bench door
            players = [_proj_player(h_r2i, 1000.0, 35.0 - k * 8.0, team="away")]
        else:
            # Skater off ice; only bench players at y=-30 in remain (150 in apart)
            bx = 1010.0 if k < 10 else 1160.0
            players = [_proj_player(h_r2i, bx, -30.0, x_model=bx, y_model=-24.0, team="away")]
        frames.append(
            {
                "frame_index": fi,
                "video_time_sec": round(fi / 60.0, 4),
                "passed_gate": True,
                "camera": cam_rec,
                "players": players,
            }
        )
    payload = {"frame_size": [w, h], "source_fps": 60.0, "frames": frames}

    legacy = track_payload(payload, TrackerConfig(profile="continuity", far_bench_guard=False))
    assert any(o.y < -18.0 for tr in legacy for o in tr.real_obs)

    guarded = track_payload(payload, TrackerConfig(profile="continuity", far_bench_guard=True))
    assert len(guarded) == 1
    assert guarded[0].exited is True
    assert len(guarded[0].real_obs) == 6
    assert all(o.y >= -18.0 for o in guarded[0].real_obs)


def test_contain_far_bench_tracks_drops_predominantly_oob_and_preserves_brief_dip():
    """Predominantly behind-far-boards tracks are dropped, >=3-frame far-oob tails
    are trimmed, while a 2-frame leg-occlusion raw-y dip on an active skater is kept."""
    cfg = TrackerConfig(profile="continuity", far_bench_guard=True).resolve()

    def _mk(fi: int, x: float, y: float, y_raw: float) -> TrackFrameObs:
        return TrackFrameObs(
            frame_index=fi, video_time_sec=fi / 60.0, x=x, y=y, sigma_in=8.0,
            bbox=(100.0, 100.0, 130.0, 170.0), u=115.0, v=170.0, y_raw=y_raw,
        )

    # 1. Predominantly OOB (4/6 frames y_raw=-30, y_model=25) -> dropped
    bench_tr = RinkTrack(1, [_mk(10 + i * 4, 1750.0, 25.0, -30.0 if i < 4 else 5.0) for i in range(6)])
    # 2. On-ice skater with 3-frame behind-boards tail -> tail trimmed
    tail_tr = RinkTrack(2, [_mk(10 + i * 4, 550.0, 20.0, 20.0 if i < 6 else -35.0) for i in range(9)])
    # 3. On-ice skater with brief 2-frame occluded raw-y dip -> preserved intact
    dip_tr = RinkTrack(3, [_mk(10 + i * 4, 550.0, 30.0, -40.0 if i in (2, 3) else 30.0) for i in range(8)])

    kept = _contain_far_bench_tracks([bench_tr, tail_tr, dip_tr], cfg)
    assert [t.track_id for t in kept] == [2, 3]
    assert len(kept[0].real_obs) == 6
    assert kept[0].exited is True
    assert len(kept[1].real_obs) == 8


# --------------------------------------------------------------------------- #
# Problem 2: Duplicate-player elimination (same_tid + goalie P1b + residual)
# --------------------------------------------------------------------------- #


def test_build_clip_tracks_eliminates_same_tid_identical_bbox_duplicates(monkeypatch):
    """Reproduces 2025021233 seg0014 f=134112: RT-DETR emits two identical rounded
    bboxes on one frame. With HOCKEYVISION_DUP_PLAYER_GUARD=1, only the higher-conf
    box gets track_id and the duplicate is pruned."""
    cam, cam_rec, w, h = _make_cam()
    h_r2i = cam.rink_to_image(w, h)
    frames = []
    for k in range(8):
        fi = 500 + k * 4
        p1 = _proj_player(h_r2i, 1200.0 + k * 8.0, 500.0, conf=0.906, team="home")
        players = [p1]
        if k == 4:
            # Exact duplicate rounded bbox with slightly lower conf
            p_dup = copy.deepcopy(p1)
            p_dup["conf"] = 0.904
            players.append(p_dup)
        frames.append(
            {
                "frame_index": fi,
                "video_time_sec": round(fi / 60.0, 4),
                "passed_gate": True,
                "camera": cam_rec,
                "players": players,
            }
        )
    payload = {"frame_size": [w, h], "source_fps": 60.0, "frames": frames}

    # Rollback OFF -> reproduces legacy duplicate same_tid bug on k==4
    monkeypatch.setenv("HOCKEYVISION_DUP_PLAYER_GUARD", "0")
    out_off = build_clip_tracks(payload, TrackerConfig(profile="continuity", far_bench_guard=False))
    f4_tids_off = [p.get("track_id") for p in out_off["frames"][4]["players"] if p.get("track_id") is not None]
    assert len(f4_tids_off) == 2 and f4_tids_off[0] == f4_tids_off[1]

    # Guard ON -> 1-to-1 per-frame track_id, duplicate box pruned, higher-conf kept
    monkeypatch.setenv("HOCKEYVISION_DUP_PLAYER_GUARD", "1")
    out_on = build_clip_tracks(payload, TrackerConfig(profile="continuity", far_bench_guard=False))
    f4_players_on = out_on["frames"][4]["players"]
    assert len(f4_players_on) == 1
    assert f4_players_on[0]["track_id"] is not None
    assert f4_players_on[0]["conf"] == 0.906


def test_p1b_merges_same_crease_goalie_pull_tracks_while_blocking_mid_ice_skater(monkeypatch):
    """Reproduces 2025021233 seg0027 Dobes #75 & 2025021014 seg0032 Woll #60:
    two overlapping same-crease goalie tracks where one skates out to x=1350
    for a delayed-penalty pull must merge in P1b, while a mid-ice skater track
    must still be blocked."""
    grid_fis = list(range(100, 300, 4))
    frames = [{"frame_index": fi, "video_time_sec": round(fi / 60.0, 4), "players": []} for fi in grid_fis]

    def _row(fi: int, x: float, y: float) -> dict:
        return {
            "frame_index": fi,
            "video_time_sec": round(fi / 60.0, 4),
            "x_in": x,
            "y_in": y,
            "vx_in_s": 0.0,
            "vy_in_s": 0.0,
            "speed_in_s": 0.0,
            "pos_std_in": 6.0,
            "interpolated": False,
        }

    # Track 244: Dobes in left crease [100..148]
    tr_short = {
        "track_id": 244,
        "team": "home",
        "start_frame": 100,
        "end_frame": 148,
        "identity": {"player_id": 8482487, "name": "Dobes", "is_goalie": True, "join_frames": 12, "assign_confidence": 0.99},
        "frames": [_row(fi, 152.0, 502.0) for fi in range(100, 152, 4)],
    }
    # Track 77: Dobes in left crease [120..220] then skates to bench x=1350 [224..280]
    tr_pull_frames = [_row(fi, 148.0, 492.0) for fi in range(120, 224, 4)]
    for idx, fi in enumerate(range(224, 284, 4)):
        tr_pull_frames.append(_row(fi, 148.0 + (idx + 1) * 80.0, 492.0 - (idx + 1) * 28.0))
    tr_pull = {
        "track_id": 77,
        "team": "home",
        "start_frame": 120,
        "end_frame": 280,
        "identity": {"player_id": 8482487, "name": "Dobes", "is_goalie": True, "join_frames": 35, "assign_confidence": 0.99},
        "frames": tr_pull_frames,
    }
    payload = {"source_fps": 60.0, "frames": frames, "tracks": [tr_short, tr_pull], "n_tracks": 2}
    cfg = ContinuityConfig(enabled=True, p1b_enabled=True, stitch_enabled=False)

    # Guard OFF -> legacy blocks merge because max(xs_b) > 900
    monkeypatch.setenv("HOCKEYVISION_DUP_PLAYER_GUARD", "0")
    p_off = copy.deepcopy(payload)
    st_off = coalesce_and_resmooth(p_off, cfg, goalie_ids=frozenset({"8482487"}))
    assert st_off["merge_sets"] == 0
    assert len(p_off["tracks"]) == 2

    # Guard ON -> same-crease co-located goalie pull merges cleanly into 1 continuous track!
    monkeypatch.setenv("HOCKEYVISION_DUP_PLAYER_GUARD", "1")
    p_on = copy.deepcopy(payload)
    st_on = coalesce_and_resmooth(p_on, cfg, goalie_ids=frozenset({"8482487"}))
    assert st_on["merge_sets"] == 1
    assert len(p_on["tracks"]) == 1
    assert p_on["tracks"][0]["start_frame"] == 100
    assert p_on["tracks"][0]["end_frame"] == 280

    # Mid-ice skater (mx=1200) must STILL be blocked from merging with crease goalie
    tr_mid = {
        "track_id": 99,
        "team": "home",
        "start_frame": 120,
        "end_frame": 160,
        "identity": {"player_id": 8482487, "name": "Dobes", "is_goalie": True, "join_frames": 10, "assign_confidence": 0.99},
        "frames": [_row(fi, 1200.0, 500.0) for fi in range(120, 164, 4)],
    }
    p_mid = {"source_fps": 60.0, "frames": copy.deepcopy(frames), "tracks": [copy.deepcopy(tr_short), tr_mid], "n_tracks": 2}
    st_mid = coalesce_and_resmooth(p_mid, cfg, goalie_ids=frozenset({"8482487"}))
    assert st_mid["merge_sets"] == 0


def test_residual_duplicate_player_resolution_and_sync_enforces_zero_dups(monkeypatch):
    """When two distinct non-mergeable tracks still overlap on boundary frames with
    the same player_id (or duplicate track_id boxes exist), apply_continuity with
    HOCKEYVISION_DUP_PLAYER_GUARD=1 trims the weaker overlap and leaves 0 dupes & 0 orphans."""
    fis = list(range(100, 180, 4))
    frames = []
    for fi in fis:
        pls = []
        if 100 <= fi <= 140:
            pls.append({"track_id": 10, "bbox": [100.0, 100.0, 140.0, 180.0], "x_in": 500.0, "y_in": 500.0, "conf": 0.9})
        if 132 <= fi <= 176:
            pls.append({"track_id": 20, "bbox": [300.0, 100.0, 340.0, 180.0], "x_in": 700.0, "y_in": 500.0, "conf": 0.85})
            if fi == 160:
                # Inject a same_tid duplicate box on track 20
                pls.append({"track_id": 20, "bbox": [300.0, 100.0, 340.0, 180.0], "x_in": 700.0, "y_in": 500.0, "conf": 0.80})
        frames.append({"frame_index": fi, "video_time_sec": round(fi / 60.0, 4), "players": pls})

    tr10 = {
        "track_id": 10, "team": "home", "start_frame": 100, "end_frame": 140,
        "identity": {"player_id": 42, "name": "Skater", "join_frames": 10, "assign_confidence": 0.99},
        "frames": [{"frame_index": fi, "video_time_sec": round(fi / 60.0, 4), "x_in": 500.0, "y_in": 500.0, "pos_std_in": 6.0, "interpolated": False} for fi in range(100, 144, 4)],
    }
    tr20 = {
        "track_id": 20, "team": "home", "start_frame": 132, "end_frame": 176,
        "identity": {"player_id": 42, "name": "Skater", "join_frames": 6, "assign_confidence": 0.95},
        "frames": [{"frame_index": fi, "video_time_sec": round(fi / 60.0, 4), "x_in": 700.0, "y_in": 500.0, "pos_std_in": 6.0, "interpolated": False} for fi in range(132, 180, 4)],
    }
    payload = {"source_fps": 60.0, "frames": frames, "tracks": [tr10, tr20], "n_tracks": 2}
    dups_before, _ = _audit_duplicates(payload)
    assert dups_before == 4  # 3 overlap frames (132,136,140) + 1 same_tid dup (160)

    monkeypatch.setenv("HOCKEYVISION_DUP_PLAYER_GUARD", "1")
    cfg = ContinuityConfig(enabled=True, p1b_enabled=True, stitch_enabled=False)
    stats = apply_continuity(payload, cfg)
    assert stats["dup_player_guard"]["tracks_trimmed"] == 1
    assert stats["dup_player_guard"]["rows_trimmed"] == 3
    assert stats["dup_player_guard"]["dup_tid_cleared"] == 1
    dups_after, orphans_after = _audit_duplicates(payload)
    assert dups_after == 0
    assert orphans_after == 0
    # Track 20 retained all 9 non-overlapping frames [144..176]
    t20 = next(t for t in payload["tracks"] if t["track_id"] == 20)
    assert t20["start_frame"] == 144 and t20["end_frame"] == 176


def test_env_flag_resolution_and_rollback_defaults(monkeypatch):
    """Verify defaults and env var toggling for both hygiene guards."""
    monkeypatch.delenv("HOCKEYVISION_FAR_BENCH_GUARD", raising=False)
    monkeypatch.delenv("HOCKEYVISION_DUP_PLAYER_GUARD", raising=False)
    assert DEFAULT_FAR_BENCH_GUARD is True
    assert DEFAULT_DUP_PLAYER_GUARD is True
    assert far_bench_guard_enabled() is True
    assert dup_player_guard_enabled() is True

    monkeypatch.setenv("HOCKEYVISION_FAR_BENCH_GUARD", "1")
    monkeypatch.setenv("HOCKEYVISION_DUP_PLAYER_GUARD", "1")
    assert far_bench_guard_enabled() is True
    assert dup_player_guard_enabled() is True
    assert far_bench_guard_enabled(False) is False
    assert dup_player_guard_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_FAR_BENCH_GUARD", "0")
    monkeypatch.setenv("HOCKEYVISION_DUP_PLAYER_GUARD", "0")
    assert far_bench_guard_enabled() is False
    assert dup_player_guard_enabled() is False
