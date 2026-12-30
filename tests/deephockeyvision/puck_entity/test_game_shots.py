"""Unit tests for calibrated PBP-to-video shot alignment in puck_entity.game_shots."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deephockeyvision.puck_entity import game_shots as gs


def _make_synthetic_window(
    *,
    t0: float = 100.0,
    T: int = 120,
    K: int = 24,
    K_act: int = 6,
    track_meta: list[dict] | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vt = np.round(t0 + np.arange(T, dtype=np.float64) * 0.1, 3).astype(np.float32)
    xy = np.full((T, K, 2), 1200.0, dtype=np.float32)
    xy[:, :, 1] = 510.0
    pres = np.zeros((T, K), dtype=bool)
    pres[:, :K_act] = True
    team = np.full((K,), -1, dtype=np.int64)
    team[:3] = 0
    team[3:K_act] = 1
    is_g = np.zeros((K,), dtype=bool)
    is_g[2] = True
    is_g[5] = True
    if track_meta is None:
        track_meta = [
            {"player_id": "100", "is_identified": True, "name": "A. Shooter"},
            {"player_id": "200", "is_identified": True, "name": "B. Passer"},
            {"player_id": "900", "is_identified": True, "name": "G. Home"},
            {"player_id": "300", "is_identified": True, "name": "C. Def"},
            {"player_id": "301", "is_identified": True, "name": "D. Def"},
            {"player_id": "901", "is_identified": True, "name": "G. Away"},
        ]
    win = {
        "T": T,
        "K_act": K_act,
        "player_xy": xy,
        "player_present": pres,
        "player_team": team,
        "player_is_goalie": is_g,
        "non_broadcast": np.zeros((T,), dtype=bool),
        "video_times": vt,
        "raw_puck_xy": np.full((T, 2), np.nan, dtype=np.float32),
        "raw_puck_state": np.zeros((T,), dtype=np.int8),
        "track_meta": track_meta,
    }
    own = np.zeros((T, K + 1), dtype=np.float32)
    own[:, 0] = 0.95
    rel = np.zeros((T, K), dtype=np.float32)
    rec = np.zeros((T, K), dtype=np.float32)
    stick = np.zeros((T, K, 2), dtype=np.float32)
    return win, own, rel, rec, stick


def test_env_and_rollback_switch(monkeypatch) -> None:
    monkeypatch.delenv("HOCKEYVISION_CALIBRATED_SHOT_ALIGN", raising=False)
    assert gs.DEFAULT_CALIBRATED_SHOT_ALIGN is True
    assert gs.calibrated_shot_align_enabled() is True
    assert gs.calibrated_shot_align_enabled(True) is True
    assert gs.calibrated_shot_align_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_CALIBRATED_SHOT_ALIGN", "1")
    assert gs.calibrated_shot_align_enabled() is True
    assert gs.calibrated_shot_align_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_CALIBRATED_SHOT_ALIGN", "0")
    assert gs.calibrated_shot_align_enabled() is False
    assert gs.calibrated_shot_align_enabled(True) is True


def test_match_play_to_segment_midpoint_and_boundary_guard() -> None:
    # Standard Stage-1 padded segment: 1s pre-pad + 1s post-pad -> dv = dg + 2.0
    segs = [
        {"segment": 10, "period": 2, "video_span_sec": [500.0, 552.0], "game_sec_span": [1400.0, 1450.0]},
        {"segment": 11, "period": 2, "video_span_sec": [590.0, 642.0], "game_sec_span": [1449.0, 1499.0]},
    ]
    # Mid-segment shot: legacy is 1.0s early (520.0), calibrated is midpoint-exact (521.0)
    play_mid = {"period": 2, "game_sec": 1420.0}
    s_leg, t_leg = gs.match_play_to_segment(play_mid, segs, calibrated=False)
    s_cal, t_cal = gs.match_play_to_segment(play_mid, segs, calibrated=True)
    assert s_leg["segment"] == 10 and s_cal["segment"] == 10
    assert t_leg == pytest.approx(520.0)
    assert t_cal == pytest.approx(521.0)

    # End-of-segment stoppage shot at gsec=1450.0 where post-stoppage seg 11 starts at g0=1449.0:
    # calibrated start_guard=1.5s prefers ending seg 10 over faceoff seg 11.
    play_end = {"period": 2, "game_sec": 1450.0}
    s_end, t_end = gs.match_play_to_segment(play_end, segs, calibrated=True)
    assert s_end["segment"] == 10
    assert t_end == pytest.approx(551.0)


def test_shifted_clock_calibration_and_corrupted_clock_fallback() -> None:
    # Shifted game: +2.2s in P1/P3, +2.8s in P2 -> recovers both game & period offsets
    anchors = {
        1: [2.1, 2.2, 2.3, 2.0, 2.2, 2.1, 2.4, 2.2, 2.1, 2.3],
        2: [2.7, 2.8, 2.9, 2.8, 2.6, 2.9, 2.8, 2.7, 3.0, 2.8],
        3: [2.1, 2.2, 2.0, 2.3, 2.2, 2.1, 2.2, 2.3, 2.1, 2.0],
    }
    dg, pds, meta = gs._calibrate_game_shot_offsets(anchors)
    assert meta["fallback"] is False
    assert 1.95 < dg < 2.5
    assert pds[2] > pds[1] + 0.25
    assert 2.4 < pds[2] < 2.9

    # Corrupted / sparse dispersion (e.g. broken clock_sync) falls back safely to prior
    noisy = {1: [-3.8, 4.1, -2.5], 2: [3.9, -3.1, 0.2, 4.4]}
    dg_n, pds_n, meta_n = gs._calibrate_game_shot_offsets(noisy)
    assert meta_n["fallback"] is True
    assert dg_n == pytest.approx(gs._CAL_PRIOR_DELTA_S)
    assert pds_n == {}


def test_late_rebound_stint_rejection_when_window_widens() -> None:
    # t_v_cal = 106.0 -> window [102.8, 108.0]
    # True shot stint at 105.6..106.0 (dt=0.0s, near PBP XY),
    # stronger post-shot rebound stint at 107.4..107.8 (dt=+1.8s, further from PBP XY).
    win, own, rel, _rec, _stick = _make_synthetic_window(t0=100.0, T=100)
    # True shot stint: indices 56..60 (t=105.6..106.0)
    own[56:61, 1] = 0.85
    own[56:61, 0] = 0.05
    rel[60, 0] = 0.65
    win["player_xy"][56:61, 0] = [1900.0, 520.0]
    # Later rebound stint: indices 74..78 (t=107.4..107.8), even slightly higher owner prob
    own[74:79, 1] = 0.95
    own[74:79, 0] = 0.02
    rel[78, 0] = 0.70
    win["player_xy"][74:79, 0] = [2120.0, 620.0]

    sk, i_recv, i_shot, method = gs._localize_shooter_and_shot_frame(
        shooter_pid="100",
        shooter_team_int=0,
        pbp_xy_in=(1905.0, 515.0),
        t_v_est=104.0,
        t_v_cal=106.0,
        video_times=win["video_times"],
        owner_probs=own,
        release_probs=rel,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        track_meta=win["track_meta"],
        calibrated=True,
    )
    assert method == "exact_id"
    assert sk == 0
    assert i_shot == 60
    assert i_recv == 56


def test_split_track_id_slots_pooling() -> None:
    # Shooter "100" fragmented across slot 0 (present 30 frames early, no puck)
    # and slot 1 (present 15 frames around t_v_cal=106.0, holds & releases puck).
    track_meta = [
        {"player_id": "100", "is_identified": True, "name": "A. Shooter"},
        {"player_id": "100", "is_identified": True, "name": "A. Shooter"},
        {"player_id": "900", "is_identified": True, "name": "G. Home"},
        {"player_id": "300", "is_identified": True, "name": "C. Def"},
        {"player_id": "301", "is_identified": True, "name": "D. Def"},
        {"player_id": "901", "is_identified": True, "name": "G. Away"},
    ]
    win, own, rel, _rec, _stick = _make_synthetic_window(t0=100.0, T=100, track_meta=track_meta)
    win["player_present"][:, 0] = False
    win["player_present"][28:58, 0] = True   # 30 frames, no puck
    win["player_present"][:, 1] = False
    win["player_present"][55:70, 1] = True   # 15 frames, holds & shoots at 60
    own[57:61, 2] = 0.90  # slot 1 => owner_probs index 2
    own[57:61, 0] = 0.05
    rel[60, 1] = 0.72

    # Legacy picks slot 0 (more present frames) and misses the shot stint completely
    sk_leg, _, i_shot_leg, _ = gs._localize_shooter_and_shot_frame(
        shooter_pid="100",
        shooter_team_int=0,
        pbp_xy_in=(1900.0, 510.0),
        t_v_est=106.0,
        video_times=win["video_times"],
        owner_probs=own,
        release_probs=rel,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        track_meta=win["track_meta"],
        calibrated=False,
    )
    assert sk_leg == 0
    assert i_shot_leg != 60

    # Calibrated pools both id_slots and locks onto slot 1 at i_shot=60, i_recv=57
    sk_cal, i_recv_cal, i_shot_cal, method_cal = gs._localize_shooter_and_shot_frame(
        shooter_pid="100",
        shooter_team_int=0,
        pbp_xy_in=(1900.0, 510.0),
        t_v_est=106.0,
        t_v_cal=106.0,
        video_times=win["video_times"],
        owner_probs=own,
        release_probs=rel,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        track_meta=win["track_meta"],
        calibrated=True,
    )
    assert method_cal == "exact_id"
    assert sk_cal == 1
    assert i_shot_cal == 60
    assert i_recv_cal == 57
    assert bool(win["player_present"][i_recv_cal, sk_cal])
    assert bool(win["player_present"][i_shot_cal, sk_cal])


def test_cross_fragment_mid_carry_reception_uses_recv_slot() -> None:
    # Shooter "100" receives pass on slot 0 (frames 42..55), then tracker fragments
    # to slot 1 (frames 56..60) which releases the shot at frame 60.
    track_meta = [
        {"player_id": "100", "is_identified": True, "name": "A. Shooter"},
        {"player_id": "100", "is_identified": True, "name": "A. Shooter"},
        {"player_id": "900", "is_identified": True, "name": "G. Home"},
        {"player_id": "300", "is_identified": True, "name": "C. Def"},
        {"player_id": "301", "is_identified": True, "name": "D. Def"},
        {"player_id": "901", "is_identified": True, "name": "G. Away"},
    ]
    win, own, rel, _rec, _stick = _make_synthetic_window(t0=100.0, T=100, track_meta=track_meta)
    win["player_present"][:, 0] = False
    win["player_present"][30:56, 0] = True
    win["player_present"][:, 1] = False
    win["player_present"][56:70, 1] = True
    own[42:56, 1] = 0.80  # slot 0 carries 104.2..105.5
    own[42:56, 0] = 0.08
    own[56:61, 2] = 0.90  # slot 1 carries 105.6..106.0 and shoots at 106.0
    own[56:61, 0] = 0.05
    rel[60, 1] = 0.80

    shot_k, i_recv, i_shot, method, recv_k = gs._localize_shooter_and_shot_frame(
        shooter_pid="100",
        shooter_team_int=0,
        pbp_xy_in=(1900.0, 510.0),
        t_v_est=106.0,
        t_v_cal=106.0,
        video_times=win["video_times"],
        owner_probs=own,
        release_probs=rel,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        track_meta=win["track_meta"],
        calibrated=True,
        return_recv_slot=True,
    )
    assert method == "exact_id"
    assert shot_k == 1 and i_shot == 60
    assert recv_k == 0 and i_recv == 42
    assert bool(win["player_present"][i_recv, recv_k])
    assert bool(win["player_present"][i_shot, shot_k])


def test_single_pass_vs_standalone_parity_and_rollback(monkeypatch) -> None:
    class _FakeGame:
        def side_defended_by(self, period: int, side: str) -> str:
            return "left" if side == "home" else "right"

    def _build_session(calibrated: bool) -> gs.GameShotsSession:
        session = gs.GameShotsSession.__new__(gs.GameShotsSession)
        session.game_id = "2026020999"
        session.season_start = 2026
        session.calibrated_shot_align = calibrated
        session.shoots_map = {}
        session.name_map = {"100": "A. Shooter", "200": "B. Passer"}
        session.goalie_ids = frozenset({"900", "901"})
        session.game = _FakeGame()
        plays = []
        by_seg = {}
        for idx in range(8):
            pl = {
                "event_id": 100 + idx,
                "type": "shot-on-goal",
                "is_goal": False,
                "period": 1,
                "time_in_period": f"0{idx + 1}:00",
                "game_sec": float((idx + 1) * 60),
                "side": "home",
                "team": "MTL",
                "situation_code": "1551",
                "shot_sub_type": "wrist",
                "pbp_x_ft": 70.0,
                "pbp_y_ft": 5.0,
                "shooter_id": "100",
                "shooter_name": "A. Shooter",
                "pbp_assist1_id": None,
                "pbp_assist1_name": None,
            }
            plays.append(pl)
            seg = {"segment": idx, "period": 1, "video_span_sec": [100.0, 120.0], "game_sec_span": [50.0, 68.0]}
            by_seg[idx] = [(idx, pl, seg, 108.0)]
        session.shot_plays = plays
        session._rows = [None] * len(plays)
        session.by_segment = by_seg
        session.n_covered = 0
        session.n_with_pass = 0
        session.n_one_timer = 0
        session.n_royal_road = 0
        session.used_pre_shot_head = False
        session._pending_shots = []
        session._calibration_meta = None
        session._deferred_models = None
        session._deferred_device = None
        session._deferred_ctrl_heads = None
        session._deferred_pre_shot_heads = None
        return session

    def _fake_extract(**kw):
        vt = kw["video_times"]
        win, _, _, _, _ = _make_synthetic_window(t0=float(vt[0]), T=len(vt))
        win["video_times"] = vt
        return win

    def _fake_infer(models, win, dev, **kw):
        T = int(win["T"])
        vt = win["video_times"]
        own = np.zeros((T, 25), dtype=np.float32)
        own[:, 0] = 0.90
        rel = np.zeros((T, 24), dtype=np.float32)
        rec = np.zeros((T, 24), dtype=np.float32)
        stick = np.zeros((T, 24, 2), dtype=np.float32)
        # True shot consistently at t=110.4 (+2.4s past t_v_est=108.0!)
        for i, t in enumerate(vt):
            if 110.0 <= float(t) <= 110.45:
                own[i, 1] = 0.92
                own[i, 0] = 0.04
            if abs(float(t) - 110.4) <= 0.06:
                rel[i, 0] = 0.78
        out_list = [{"h": torch.zeros((1, T, 25, 192)), "owner_logits": torch.zeros((1, T, 25)), "release_logits": torch.zeros((1, T, 24))}]
        return own, rel, rec, stick, np.zeros((T, 2), dtype=np.float32), out_list

    def _fake_query_ptr(models, out_list, win, i_recv, shooter_k, dev, **kw):
        # Returns pass when anchored at the real reception onset (~110.0), none otherwise
        t_rec = float(win["video_times"][i_recv])
        if 109.7 <= t_rec <= 110.2:
            return {
                "pass_prob": 0.88,
                "has_pass": True,
                "passer_slot": 1,
                "t_release_i": max(0, i_recv - 4),
                "t_query_i": i_recv,
                "pointer_peak_prob": 0.75,
            }
        return {"pass_prob": 0.08, "has_pass": False}

    monkeypatch.setattr(gs, "extract_window_features", _fake_extract)
    monkeypatch.setattr(gs, "infer_window_ensemble", _fake_infer)
    monkeypatch.setattr(gs, "query_pointer_ensemble", _fake_query_ptr)

    # 1. Calibrated single-pass (per-segment callback order) vs standalone (reverse/sorted order)
    s_single = _build_session(calibrated=True)
    s_stand = _build_session(calibrated=True)
    for seg_id in range(8):
        tdoc = {"tracks": [], "solve_window_sec": [100.0, 120.0]}
        pdoc = {"frames": [], "window_sec": [100.0, 120.0]}
        s_single.score_segment(seg_id, tdoc=tdoc, pdoc=pdoc, cand_ts=[], cand_lists=[], maps=None, models=[], torch_device=torch.device("cpu"))
    for seg_id in reversed(range(8)):
        tdoc = {"tracks": [], "solve_window_sec": [100.0, 120.0]}
        pdoc = {"frames": [], "window_sec": [100.0, 120.0]}
        s_stand.score_segment(seg_id, tdoc=tdoc, pdoc=pdoc, cand_ts=[], cand_lists=[], maps=None, models=[], torch_device=torch.device("cpu"))

    p_single = s_single.finalize(visual=False, model_sha="deadbeef")
    p_stand = s_stand.finalize(visual=False, model_sha="deadbeef")
    p_single_again = s_single.finalize(visual=False, model_sha="deadbeef")  # idempotency check
    p_single.pop("created_utc")
    p_stand.pop("created_utc")
    p_single_again.pop("created_utc")
    assert p_single == p_stand == p_single_again
    assert p_single["summary"]["n_shots_covered"] == 8
    assert p_single["summary"]["n_with_pass"] == 8
    assert p_single["provenance"]["calibrated_shot_align"] is True
    assert p_single["provenance"]["shot_align_calibration"]["delta_game_s"] > 1.5
    for row in p_single["shots"]:
        assert row["t_shot_video"] == pytest.approx(110.4, abs=0.05)

    # 2. Rollback (calibrated=False): legacy +1.5s wall misses t=110.4 completely
    s_roll = _build_session(calibrated=False)
    for seg_id in range(8):
        s_roll.score_segment(
            seg_id,
            tdoc={"tracks": [], "solve_window_sec": [100.0, 120.0]},
            pdoc={"frames": [], "window_sec": [100.0, 120.0]},
            cand_ts=[], cand_lists=[], maps=None, models=[], torch_device=torch.device("cpu"),
        )
    p_roll = s_roll.finalize(visual=False, model_sha="deadbeef")
    assert "calibrated_shot_align" not in p_roll["provenance"]
    assert p_roll["summary"]["n_with_pass"] == 0
    for row in p_roll["shots"]:
        assert "t_v_cal" not in row
        assert row["t_shot_video"] <= 109.55


def test_goalie_crease_interp_env_switch(monkeypatch) -> None:
    monkeypatch.delenv("HOCKEYVISION_GOALIE_CREASE_INTERP", raising=False)
    assert gs.DEFAULT_GOALIE_CREASE_INTERP is True
    assert gs.goalie_crease_interp_enabled() is True
    assert gs.goalie_crease_interp_enabled(True) is True
    assert gs.goalie_crease_interp_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_GOALIE_CREASE_INTERP", "1")
    assert gs.goalie_crease_interp_enabled() is True
    assert gs.goalie_crease_interp_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_GOALIE_CREASE_INTERP", "0")
    assert gs.goalie_crease_interp_enabled() is False
    assert gs.goalie_crease_interp_enabled(True) is True


def test_defending_goalie_pulled_situation_codes() -> None:
    # digit 0 = away goalie, digit 3 = home goalie
    assert gs.defending_goalie_pulled("0651", "home") is True   # away pulled, home shoots -> EN
    assert gs.defending_goalie_pulled("0651", "away") is False  # home in net, away shoots -> not EN
    assert gs.defending_goalie_pulled("1560", "away") is True   # home pulled, away shoots -> EN
    assert gs.defending_goalie_pulled("1560", "home") is False  # away in net, home shoots -> not EN
    assert gs.defending_goalie_pulled("1551", "home") is False
    assert gs.defending_goalie_pulled("0101", "away") is False  # penalty shot by away vs home goalie
    assert gs.defending_goalie_pulled("1010", "home") is False  # penalty shot by home vs away goalie
    assert gs.defending_goalie_pulled(None, "home") is False
    assert gs.defending_goalie_pulled("bad", "home") is False


def test_crease_goalie_exact_interp_nearest_and_guards() -> None:
    # Home team (0) attacks RIGHT net (GOAL_LINE_RIGHT_IN = 2268, CENTER_Y_IN = 510).
    # Defending goalie is slot 5 (away team 1, is_goalie=True).
    win, _, _, _, _ = _make_synthetic_window(t0=100.0, T=40)
    win["player_xy"][:, 0] = [1980.0, 510.0]  # shooter directly in slot (24 ft out)
    win["player_xy"][:, 3] = [2232.0, 510.0]  # defending SKATER standing right in crease!
    win["player_xy"][:, 5] = [2220.0, 510.0]  # away goalie 4 ft out, dead center
    net_x = gs.GOAL_LINE_RIGHT_IN

    # 1. Exact frame
    ctx_exact = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        crease_interp=True,
    )
    assert ctx_exact["goalie_tracked"] is True
    assert ctx_exact["goalie_track_source"] == "exact"
    assert ctx_exact["goalie_interp_dt_s"] == 0.0
    assert ctx_exact["goalie_depth_ft"] == pytest.approx(4.0, abs=0.01)
    assert ctx_exact["goalie_lateral_off_ft"] == pytest.approx(0.0, abs=0.01)

    # 2. Empty-net refusal (even when goalie track is present!)
    ctx_en = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=True,
        crease_interp=True,
    )
    assert ctx_en["goalie_tracked"] is False
    assert ctx_en["goalie_track_source"] is None
    assert ctx_en["goalie_interp_dt_s"] is None

    # 3. Bracketed linear interpolation across 0.4 s gap (frames 18..22 missing; 17 & 23 present -> db=3, da=3)
    win["player_present"][18:23, 5] = False
    win["player_xy"][17, 5] = [2220.0, 486.0]  # y = 510 - 24 in (-2 ft)
    win["player_xy"][23, 5] = [2244.0, 534.0]  # y = 510 + 24 in (+2 ft)
    # Midpoint at frame 20 should be (2232, 510) -> depth = 3.0 ft, lat = 0.0 ft
    ctx_int = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        crease_interp=True,
    )
    assert ctx_int["goalie_tracked"] is True
    assert ctx_int["goalie_track_source"] == "interp"
    assert ctx_int["goalie_interp_dt_s"] == pytest.approx(0.3)
    assert ctx_int["goalie_depth_ft"] == pytest.approx(3.0, abs=0.01)
    assert ctx_int["goalie_lateral_off_ft"] == pytest.approx(0.0, abs=0.01)

    # 4. Non-broadcast boundary blocks both interpolation and nearest lookup across the cut
    win["non_broadcast"][19] = True  # cut between 17 and 20 -> blocks backward scan
    win["non_broadcast"][22] = True  # cut between 20 and 23 -> blocks forward scan
    ctx_nb = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        crease_interp=True,
    )
    assert ctx_nb["goalie_tracked"] is False
    assert ctx_nb["goalie_track_source"] is None
    win["non_broadcast"][:] = False

    # 5. Single-sided nearest within <= 0.3 s (frame 23 removed; frame 17 is 0.3 s before)
    win["player_present"][23:, 5] = False
    ctx_near = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        crease_interp=True,
    )
    assert ctx_near["goalie_tracked"] is True
    assert ctx_near["goalie_track_source"] == "nearest"
    assert ctx_near["goalie_interp_dt_s"] == pytest.approx(0.3)
    assert ctx_near["goalie_depth_ft"] == pytest.approx(4.0, abs=0.01)
    assert ctx_near["goalie_lateral_off_ft"] == pytest.approx(2.0, abs=0.01)

    # 6. Single-sided > 0.3 s rejected (move last present frame to 16 -> 0.4 s away);
    # defending skater in slot 3 standing in crease is NEVER admitted as goalie!
    win["player_present"][17, 5] = False
    ctx_far = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        crease_interp=True,
    )
    assert ctx_far["goalie_tracked"] is False
    assert ctx_far["goalie_track_source"] is None

    # 7. Corner misID goalie track outside physical crease zone (|y - 510| = 250 in > 120 in) rejected in recovery
    win["player_present"][19, 5] = True
    win["player_xy"][19, 5] = [2200.0, 760.0]
    ctx_corner = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        crease_interp=True,
    )
    assert ctx_corner["goalie_tracked"] is False

    # 8. Exact-frame mislabeled skater outside physical crease zone (depth=25 ft, |y - 510| = 250 in)
    # must NOT overwrite or block bounded crease-goalie interpolation.
    win["player_present"][:, 5] = False
    win["player_present"][19, 5] = True
    win["player_present"][21, 5] = True
    win["player_xy"][19, 5] = [2232.0, 510.0]  # real goalie in crease (depth=3 ft) at t-0.1s
    win["player_xy"][21, 5] = [2232.0, 510.0]  # real goalie in crease (depth=3 ft) at t+0.1s
    # Add a mislabeled defending goalie track standing in the faceoff circle across the window
    win["player_is_goalie"][3] = True
    win["player_present"][:, 3] = True
    win["player_xy"][:, 3] = [1968.0, 760.0]  # depth=25 ft, |y-510|=250 in (20.8 ft)
    ctx_exact_box = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        crease_interp=True,
    )
    assert ctx_exact_box["goalie_tracked"] is True
    assert ctx_exact_box["goalie_track_source"] == "interp"
    assert ctx_exact_box["goalie_depth_ft"] == pytest.approx(3.0, abs=0.01)
    assert ctx_exact_box["goalie_lateral_off_ft"] == pytest.approx(0.0, abs=0.01)

    # Without any crease goalie nearby, the circle mislabel is rejected cleanly (goalie_tracked=False).
    win["player_present"][19, 5] = False
    win["player_present"][21, 5] = False
    ctx_exact_reject = gs.defensive_context(
        t_i=20,
        shooter_xy=(1980.0, 510.0),
        shooter_team=0,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        crease_interp=True,
    )
    assert ctx_exact_reject["goalie_tracked"] is False

    # Rollback switch (exact_crease_box=False) restores legacy 500-in behavior.
    g_xy, g_src, _ = gs._resolve_crease_goalie_xy(
        t_i=20,
        opp_team=1,
        attacked_net_x=net_x,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        K_act=win["K_act"],
        non_broadcast=win["non_broadcast"],
        empty_net=False,
        exact_crease_box=False,
    )
    assert g_src == "exact" and g_xy == (1968.0, 760.0)


def test_goalie_slide_hold_fallback_tiers_and_rollback_parity(monkeypatch) -> None:
    class _FakeGame:
        def side_defended_by(self, period: int, side: str) -> str:
            return "left" if side == "home" else "right"

    def _run_case(*, crease_interp: bool, low_ev_fallback: bool) -> dict:
        session = gs.GameShotsSession.__new__(gs.GameShotsSession)
        session.game_id = "2026020998"
        session.season_start = 2026
        session.calibrated_shot_align = False
        session.goalie_crease_interp = crease_interp
        session.shoots_map = {}
        session.name_map = {"100": "A. Shooter", "200": "B. Passer"}
        session.goalie_ids = frozenset({"900", "901"})
        session.game = _FakeGame()
        pl = {
            "event_id": 501,
            "type": "shot-on-goal",
            "is_goal": False,
            "period": 1,
            "time_in_period": "05:00",
            "game_sec": 300.0,
            "side": "home",
            "team": "MTL",
            "situation_code": "1551",
            "shot_sub_type": "slap",
            "pbp_x_ft": 65.0,
            "pbp_y_ft": -15.0,
            "shooter_id": "100",
            "shooter_name": "A. Shooter",
            "pbp_assist1_id": None,
            "pbp_assist1_name": None,
        }
        seg = {"segment": 1, "period": 1, "video_span_sec": [100.0, 120.0], "game_sec_span": [290.0, 310.0]}
        session.shot_plays = [pl]
        session._rows = [None]
        session.by_segment = {1: [(0, pl, seg, 110.0)]}
        session.n_covered = 0
        session.n_with_pass = 0
        session.n_one_timer = 0
        session.n_royal_road = 0
        session.used_pre_shot_head = False
        session._pending_shots = []
        session._calibration_meta = None

        def _fake_extract(**kw):
            vt = kw["video_times"]
            win, _, _, _, _ = _make_synthetic_window(t0=float(vt[0]), T=len(vt))
            win["video_times"] = vt
            # Passer at right circle (y=690), shooter at left circle (y=330) -> Royal Road
            win["player_xy"][:, 1] = [1980.0, 690.0]
            win["player_xy"][:, 0] = [1980.0, 330.0]
            # Goalie slides from y=534 at pass release to y=498 at shot release (36 in = 3.0 ft)
            for i, t in enumerate(vt):
                if float(t) <= 109.65:
                    win["player_xy"][i, 5] = [2232.0, 534.0]
                else:
                    win["player_xy"][i, 5] = [2232.0, 498.0]
            # Drop goalie at exact shot frame t=110.0 (1-frame screen dropout!)
            i_drop = int(np.argmin(np.abs(vt - 110.0)))
            win["player_present"][i_drop, 5] = False
            return win

        def _fake_infer(models, win, dev, **kw):
            T = int(win["T"])
            vt = win["video_times"]
            own = np.zeros((T, 25), dtype=np.float32)
            own[:, 0] = 0.90
            rel = np.zeros((T, 24), dtype=np.float32)
            rec = np.zeros((T, 24), dtype=np.float32)
            stick = np.zeros((T, 24, 2), dtype=np.float32)
            i_sh = int(np.argmin(np.abs(vt - 110.0)))
            if low_ev_fallback:
                # Below active thresholds -> triggers i_recv == i_shot fallback (hold_time_s = 0.1)
                own[i_sh, 1] = 0.10
                rel[i_sh, 0] = 0.05
            else:
                # 4-frame carry (109.7..110.0) -> hold_time_s = 0.4 -> quick_release
                own[i_sh - 3 : i_sh + 1, 1] = 0.90
                own[i_sh - 3 : i_sh + 1, 0] = 0.05
                rel[i_sh, 0] = 0.75
            return own, rel, rec, stick, np.zeros((T, 2), dtype=np.float32), []

        def _fake_query_ptr(models, out_list, win, i_recv, shooter_k, dev, **kw):
            i_rel = max(0, i_recv - 4)
            return {
                "pass_prob": 0.91,
                "has_pass": True,
                "passer_slot": 1,
                "t_release_i": i_rel,
                "t_query_i": i_recv,
                "pointer_peak_prob": 0.82,
            }

        monkeypatch.setattr(gs, "extract_window_features", _fake_extract)
        monkeypatch.setattr(gs, "infer_window_ensemble", _fake_infer)
        monkeypatch.setattr(gs, "query_pointer_ensemble", _fake_query_ptr)

        session.score_segment(
            1,
            tdoc={"tracks": [], "solve_window_sec": [100.0, 120.0]},
            pdoc={"frames": [], "window_sec": [100.0, 120.0]},
            cand_ts=[], cand_lists=[], maps=None, models=[], torch_device=torch.device("cpu"),
        )
        return session.finalize(visual=False, model_sha="deadbeef")

    # 1. Rollback (crease_interp=False): exact legacy keys, goalie_tracked=False on 1-frame dropout
    p_off = _run_case(crease_interp=False, low_ev_fallback=False)
    row_off = p_off["shots"][0]
    assert "goalie_crease_interp" not in p_off["provenance"]
    assert row_off["goalie_tracked"] is False
    for k in ("goalie_track_source", "goalie_interp_dt_s", "hold_time_fallback", "release_speed_tier", "goalie_lateral_at_pass_ft", "goalie_slide_ft"):
        assert k not in row_off

    # 2. Candidate ON, 0.4s carry -> recovers 1-frame dropout via interp, computes 3.0 ft slide & quick_release
    p_on = _run_case(crease_interp=True, low_ev_fallback=False)
    row_on = p_on["shots"][0]
    assert p_on["provenance"]["goalie_crease_interp"] is True
    assert row_on["goalie_tracked"] is True
    assert row_on["goalie_track_source"] == "interp"
    assert row_on["goalie_interp_dt_s"] == pytest.approx(0.1)
    assert row_on["goalie_slide_ft"] == pytest.approx(3.0, abs=0.05)
    assert row_on["goalie_lateral_at_pass_ft"] is not None
    assert row_on["hold_time_s"] == pytest.approx(0.4)
    assert row_on["hold_time_fallback"] is False
    assert row_on["release_speed_tier"] == "quick_release"
    assert row_on["is_one_timer"] is True  # backward-compatible <= 0.6s preserved
    # Non-goalie fields strictly bit-identical to rollback
    for k in ("covered", "has_pre_shot_pass", "passer_id", "shot_xy_track_in", "nearest_def_ft", "hold_time_s", "is_one_timer"):
        assert row_on[k] == row_off[k]

    # 3. Candidate ON, empty-active fallback -> hold_time_fallback=True, release_speed_tier="one_timer"
    p_fb = _run_case(crease_interp=True, low_ev_fallback=True)
    row_fb = p_fb["shots"][0]
    assert row_fb["hold_time_s"] == pytest.approx(0.1)
    assert row_fb["hold_time_fallback"] is True
    assert row_fb["release_speed_tier"] == "one_timer"
    assert row_fb["goalie_tracked"] is True
    assert row_fb["goalie_track_source"] == "interp"


def test_shot_release_guard_env_switch(monkeypatch) -> None:
    monkeypatch.delenv("HOCKEYVISION_SHOT_RELEASE_GUARD", raising=False)
    assert gs.DEFAULT_SHOT_RELEASE_GUARD is True
    assert gs.shot_release_guard_enabled() is True
    assert gs.shot_release_guard_enabled(True) is True
    assert gs.shot_release_guard_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_SHOT_RELEASE_GUARD", "1")
    assert gs.shot_release_guard_enabled() is True
    assert gs.shot_release_guard_enabled(False) is False

    monkeypatch.setenv("HOCKEYVISION_SHOT_RELEASE_GUARD", "0")
    assert gs.shot_release_guard_enabled() is False
    assert gs.shot_release_guard_enabled(True) is True

    monkeypatch.setenv("HOCKEYVISION_SHOT_RELEASE_GUARD", "off")
    assert gs.shot_release_guard_enabled() is False


def test_spatial_stint_weight_suppresses_far_blueline_touch_while_preserving_jitter() -> None:
    # Flat-top inside <= 8 ft PBP jitter, high at 15 ft, strongly suppressed >= 50 ft
    assert gs._spatial_stint_weight(0.0) == pytest.approx(1.0)
    assert gs._spatial_stint_weight(8.0 * 12.0) == pytest.approx(1.0)
    assert gs._spatial_stint_weight(15.0 * 12.0) > 0.85
    assert gs._spatial_stint_weight(55.0 * 12.0) < 0.15

    # Synthetic shot: early blue-line carry 60 ft from PBP (stronger ev=1.35, dt=-1.0s)
    # vs real offensive-zone slot shot 6 ft from PBP (quick release ev=0.72, dt=0.0s).
    win, own, rel, _rec, _stick = _make_synthetic_window(t0=100.0, T=100)
    # Stint 0: indices 48..50 (t=104.8..105.0, dt=-1.0s, wt=1.0) at x=1260 (60 ft away from PBP x=1980)
    own[48:51, 1] = 0.90
    own[48:51, 0] = 0.04
    rel[50, 0] = 0.55
    win["player_xy"][48:51, 0] = [1260.0, 510.0]
    # Stint 1: indices 59..60 (t=105.9..106.0, dt=0.0s, wt=1.0) at x=1908 (6 ft from PBP x=1980)
    own[59:61, 1] = 0.42
    own[59:61, 0] = 0.40
    rel[60, 0] = 0.30
    win["player_xy"][59:61, 0] = [1908.0, 510.0]

    # Legacy flat 0.55 floor lets the 60 ft blue-line touch beat the real slot shot
    _, _, i_shot_leg, _ = gs._localize_shooter_and_shot_frame(
        shooter_pid="100",
        shooter_team_int=0,
        pbp_xy_in=(1980.0, 510.0),
        t_v_est=106.0,
        t_v_cal=106.0,
        video_times=win["video_times"],
        owner_probs=own,
        release_probs=rel,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        track_meta=win["track_meta"],
        calibrated=True,
        shot_release_guard=False,
    )
    assert i_shot_leg == 50

    # Guarded flat-top spatial prior cleanly selects the real slot shot at index 60
    sk_g, i_recv_g, i_shot_g, method_g = gs._localize_shooter_and_shot_frame(
        shooter_pid="100",
        shooter_team_int=0,
        pbp_xy_in=(1980.0, 510.0),
        t_v_est=106.0,
        t_v_cal=106.0,
        video_times=win["video_times"],
        owner_probs=own,
        release_probs=rel,
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        track_meta=win["track_meta"],
        calibrated=True,
        shot_release_guard=True,
    )
    assert method_g == "exact_id"
    assert sk_g == 0
    assert i_shot_g == 60
    assert i_recv_g == 59

    # Also verify team_spatial_fallback prefers slot shooter (slot 1, 5 ft from PBP)
    # over neutral-zone teammate (slot 0, 65 ft from PBP) even with stronger NZ touch.
    win2, own2, rel2, _, _ = _make_synthetic_window(t0=100.0, T=100)
    win2["player_xy"][:, 0] = [1200.0, 510.0]  # 65 ft from PBP (1980, 510)
    win2["player_xy"][:, 1] = [1920.0, 510.0]  # 5 ft from PBP (1980, 510)
    own2[58:61, 1] = 0.85
    rel2[60, 0] = 0.50
    own2[59:61, 2] = 0.35
    rel2[60, 1] = 0.25
    sk_fb, _, i_shot_fb, method_fb = gs._localize_shooter_and_shot_frame(
        shooter_pid="99999",  # unidentified -> triggers team_spatial_fallback
        shooter_team_int=0,
        pbp_xy_in=(1980.0, 510.0),
        t_v_est=106.0,
        t_v_cal=106.0,
        video_times=win2["video_times"],
        owner_probs=own2,
        release_probs=rel2,
        player_xy=win2["player_xy"],
        player_present=win2["player_present"],
        player_team=win2["player_team"],
        player_is_goalie=win2["player_is_goalie"],
        track_meta=win2["track_meta"],
        calibrated=True,
        shot_release_guard=True,
    )
    assert method_fb == "team_spatial_fallback"
    assert sk_fb == 1
    assert i_shot_fb == 60


def test_pre_shot_flight_plausibility_cap_and_stretch_pass() -> None:
    # Direct OZ & Royal Road passes <= 1.8s pass when speed is plausible
    assert gs._is_plausible_pre_shot_flight(flight_s=0.6, pass_dist_ft=45.0, in_oz=True, pass_prob=0.80) is True
    assert gs._is_plausible_pre_shot_flight(flight_s=1.8, pass_dist_ft=55.0, in_oz=True, pass_prob=0.75) is True
    # Implausible > 1.8s OZ / Royal Road links (e.g. 2026020106 P1 02:46 flight_s=3.4s) rejected
    assert gs._is_plausible_pre_shot_flight(flight_s=1.9, pass_dist_ft=60.0, in_oz=True, pass_prob=0.95) is False
    assert gs._is_plausible_pre_shot_flight(flight_s=3.4, pass_dist_ft=75.8, in_oz=True, pass_prob=0.71) is False
    # Slow loose-puck scrambles (>1.2s with speed < 22 ft/s) rejected
    assert gs._is_plausible_pre_shot_flight(flight_s=1.6, pass_dist_ft=18.0, in_oz=True, pass_prob=0.90) is False
    # Genuine cross-zone stretch/outlet pass (>= 75 ft, <= 3.0s, prob >= 0.50, speed >= 22 ft/s) allowed
    assert gs._is_plausible_pre_shot_flight(flight_s=2.8, pass_dist_ft=95.0, in_oz=False, pass_prob=0.95) is True
    # Low-confidence or > 3.0s or short cross-zone links rejected
    assert gs._is_plausible_pre_shot_flight(flight_s=2.5, pass_dist_ft=88.0, in_oz=False, pass_prob=0.35) is False
    assert gs._is_plausible_pre_shot_flight(flight_s=2.2, pass_dist_ft=65.0, in_oz=False, pass_prob=0.85) is False
    assert gs._is_plausible_pre_shot_flight(flight_s=3.1, pass_dist_ft=95.0, in_oz=False, pass_prob=0.95) is False


def test_pbp_err_ft_flight_cap_quick_release_and_rollback_parity(monkeypatch) -> None:
    class _FakeGame:
        def side_defended_by(self, period: int, side: str) -> str:
            return "left" if side == "home" else "right"

    def _run_suite(*, release_guard: bool) -> dict:
        session = gs.GameShotsSession.__new__(gs.GameShotsSession)
        session.game_id = "2026020997"
        session.season_start = 2026
        session.calibrated_shot_align = False
        session.goalie_crease_interp = True
        session.shot_release_guard = release_guard
        session.shoots_map = {}
        session.name_map = {"100": "A. Shooter", "200": "B. Passer"}
        session.goalie_ids = frozenset({"900", "901"})
        session.game = _FakeGame()

        # 5 plays:
        # 0: 0.2s one-timer Royal Road pass (flight=0.5s, valid) -> is_one_timer_strict=True, is_quick_release=False
        # 1: 0.4s quick-release pass (flight=0.6s, valid) -> is_one_timer=True, is_one_timer_strict=False, is_quick_release=True
        # 2: 0.8s settled pass with implausible 3.4s OZ Royal Road flight -> rejected when guard=True!
        # 3: Covered shot with missing PBP XY -> pbp_err_ft=None
        # 4: Uncovered shot (missing segment artifacts) -> pbp_err_ft=None when guard=True
        specs = [
            (101, 65.0, -15.0, 2, 5),   # hold=0.2s (2 frames), flight=0.5s
            (102, 62.0, -15.0, 4, 6),   # hold=0.4s (4 frames), flight=0.6s
            (103, 65.0, -15.0, 8, 34),  # hold=0.8s (8 frames), flight=3.4s OZ RR (bogus!)
            (104, None, None, 3, 5),    # missing PBP XY -> pbp_err_ft=None
            (105, 65.0, -15.0, 0, 0),   # uncovered
        ]
        plays = []
        by_seg = {}
        for idx, (eid, px, py, _, _) in enumerate(specs):
            pl = {
                "event_id": eid,
                "type": "shot-on-goal",
                "is_goal": False,
                "period": 1,
                "time_in_period": f"0{idx + 1}:00",
                "game_sec": float((idx + 1) * 60),
                "side": "home",
                "team": "MTL",
                "situation_code": "1551",
                "shot_sub_type": "wrist",
                "pbp_x_ft": px,
                "pbp_y_ft": py,
                "shooter_id": "100",
                "shooter_name": "A. Shooter",
                "pbp_assist1_id": None,
                "pbp_assist1_name": None,
            }
            plays.append(pl)
            if idx < 4:
                seg = {"segment": idx, "period": 1, "video_span_sec": [100.0, 120.0], "game_sec_span": [50.0, 70.0]}
                by_seg[idx] = [(idx, pl, seg, 110.0)]

        session.shot_plays = plays
        session._rows = [None] * len(plays)
        session.by_segment = by_seg
        session.n_covered = 0
        session.n_with_pass = 0
        session.n_one_timer = 0
        session.n_quick_release = 0
        session.n_royal_road = 0
        session.used_pre_shot_head = False
        session._pending_shots = []
        session._calibration_meta = None

        cur_spec = [specs[0]]

        def _fake_extract(**kw):
            vt = kw["video_times"]
            win, _, _, _, _ = _make_synthetic_window(t0=float(vt[0]), T=len(vt))
            win["video_times"] = vt
            # Shooter at (1980, 690) -> pbp_ft = (65.0, -15.0); passer at (1980, 330) -> (65.0, +15.0) => OZ Royal Road!
            win["player_xy"][:, 0] = [1980.0, 690.0]
            win["player_xy"][:, 1] = [1980.0, 330.0]
            win["player_xy"][:, 5] = [2232.0, 510.0]
            return win

        def _fake_infer(models, win, dev, **kw):
            T = int(win["T"])
            vt = win["video_times"]
            own = np.zeros((T, 25), dtype=np.float32)
            own[:, 0] = 0.90
            rel = np.zeros((T, 24), dtype=np.float32)
            rec = np.zeros((T, 24), dtype=np.float32)
            stick = np.zeros((T, 24, 2), dtype=np.float32)
            i_sh = int(np.argmin(np.abs(vt - 110.0)))
            n_hold = cur_spec[0][3]
            own[i_sh - n_hold + 1 : i_sh + 1, 1] = 0.90
            own[i_sh - n_hold + 1 : i_sh + 1, 0] = 0.05
            rel[i_sh, 0] = 0.78
            return own, rel, rec, stick, np.zeros((T, 2), dtype=np.float32), []

        def _fake_query_ptr(models, out_list, win, i_recv, shooter_k, dev, **kw):
            fl_steps = cur_spec[0][4]
            # For bogus pass (idx=2), also test t_query_i shift to prove rejected pass does NOT perturb i_recv
            tq = max(0, i_recv - 2) if fl_steps == 34 else i_recv
            return {
                "pass_prob": 0.85,
                "has_pass": True,
                "passer_slot": 1,
                "t_release_i": max(0, tq - fl_steps),
                "t_query_i": tq,
                "pointer_peak_prob": 0.80,
            }

        monkeypatch.setattr(gs, "extract_window_features", _fake_extract)
        monkeypatch.setattr(gs, "infer_window_ensemble", _fake_infer)
        monkeypatch.setattr(gs, "query_pointer_ensemble", _fake_query_ptr)

        for seg_id in range(4):
            cur_spec[0] = specs[seg_id]
            session.score_segment(
                seg_id,
                tdoc={"tracks": [], "solve_window_sec": [100.0, 120.0]},
                pdoc={"frames": [], "window_sec": [100.0, 120.0]},
                cand_ts=[], cand_lists=[], maps=None, models=[], torch_device=torch.device("cpu"),
            )
        return session.finalize(visual=False, model_sha="deadbeef")

    # 1. Candidate ON
    p_on = _run_suite(release_guard=True)
    assert p_on["provenance"]["shot_release_guard"] is True
    assert p_on["summary"]["n_shots_covered"] == 4
    assert p_on["summary"]["n_with_pass"] == 3      # 3.4s OZ RR pass rejected!
    assert p_on["summary"]["n_royal_road"] == 3
    assert p_on["summary"]["n_quick_release"] == 1
    r0, r1, r2, r3, r4 = p_on["shots"]
    # Shot 0: 0.2s one-timer, exact PBP match (65, -15) -> pbp_err_ft = 0.0
    assert r0["pbp_err_ft"] == pytest.approx(0.0, abs=1e-6)
    assert r0["is_one_timer"] is True
    assert r0["is_one_timer_strict"] is True
    assert r0["is_quick_release"] is False
    assert r0["release_speed_tier"] == "one_timer"
    # Shot 1: 0.4s quick release, PBP (62, -15) vs track (65, -15) -> pbp_err_ft = 3.0
    assert r1["pbp_err_ft"] == pytest.approx(3.0, abs=1e-6)
    assert r1["is_one_timer"] is True          # backward-compatible <= 0.6s preserved
    assert r1["is_one_timer_strict"] is False
    assert r1["is_quick_release"] is True
    assert r1["release_speed_tier"] == "quick_release"
    # Shot 2: 3.4s OZ Royal Road pass cleanly rejected & hold_time_s unperturbed (0.8s, not 1.0s)
    assert r2["has_pre_shot_pass"] is False
    assert r2["crosses_royal_road"] is False
    assert r2["flight_s"] is None
    assert r2["passer_id"] is None
    assert r2["is_one_timer"] is False
    assert r2["is_one_timer_strict"] is False
    assert r2["is_quick_release"] is False
    assert r2["release_speed_tier"] is None
    assert r2["hold_time_s"] == pytest.approx(0.8)
    # Shot 3 (missing PBP XY) & Shot 4 (uncovered) both emit pbp_err_ft=None
    assert r3["covered"] is True and r3["pbp_err_ft"] is None
    assert r4["covered"] is False and r4["pbp_err_ft"] is None

    # 2. Rollback OFF: zero new keys emitted anywhere, bogus 3.4s pass passes through (legacy behavior)
    p_off = _run_suite(release_guard=False)
    assert "shot_release_guard" not in p_off["provenance"]
    assert "n_quick_release" not in p_off["summary"]
    assert p_off["summary"]["n_with_pass"] == 4
    assert p_off["summary"]["n_royal_road"] == 4
    for row in p_off["shots"]:
        assert "pbp_err_ft" not in row
        assert "is_quick_release" not in row
        assert "is_one_timer_strict" not in row
