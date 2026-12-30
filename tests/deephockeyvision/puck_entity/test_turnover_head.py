"""Unit tests for the detached 30 Hz physics & goalie/crease-aware TurnoverRefiner module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from deephockeyvision.puck_entity.features import MAX_PLAYERS
from deephockeyvision.puck_entity.turnover_head import (
    DEFAULT_TO_HEAD_CFG,
    DEFAULT_TO_PROP_CFG,
    TO_EV_FEAT_DIM,
    TO_SEQ_FEAT_DIM,
    TO_SEQ_LEN,
    TurnoverHeadConfig,
    TurnoverProposalConfig,
    TurnoverRefiner,
    decode_candidates_with_scores,
    decode_window_turnovers_refined,
    extract_turnover_candidate_features,
    load_turnover_heads,
    nms_turnovers,
    pack_turnover_checkpoint,
    prepare_turnover_window_cache,
    propose_turnover_candidates,
)


def _synthetic_window(T: int = 80, K: int = MAX_PLAYERS, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pxy = np.zeros((T, K, 2), dtype=np.float32)
    pres = np.zeros((T, K), dtype=bool)
    for k in range(12):
        pres[:, k] = True
        pxy[:, k, 0] = rng.uniform(300.0, 2100.0)
        pxy[:, k, 1] = rng.uniform(120.0, 900.0)

    # Home skater (slot 0) shoots toward right net (2268, 510) at t=2.0..2.5s;
    # Away goalie (slot 11) stands in crease (2240, 510) and deflects rebound out.
    pxy[:, 0, 0] = 1850.0
    pxy[:, 0, 1] = 510.0
    pxy[:, 11, 0] = 2240.0
    pxy[:, 11, 1] = 510.0

    # Away skater (slot 6) strips Home skater (slot 1) at mid-ice around t=5.0s
    pxy[:, 1, 0] = 1200.0
    pxy[:, 1, 1] = 450.0
    pxy[:, 6, 0] = 1215.0
    pxy[:, 6, 1] = 455.0

    # Ref (slot 12, team == -1) standing right on top of the puck
    pres[:, 12] = True
    pxy[:, 12, 0] = 1200.0
    pxy[:, 12, 1] = 450.0

    pt = np.full((K,), -1, dtype=np.int32)
    pt[:6] = 0
    pt[6:12] = 1
    ig = np.zeros((K,), dtype=bool)
    ig[5] = True
    ig[11] = True
    nb = np.zeros((T,), dtype=bool)
    vt = np.arange(T, dtype=np.float32) * 0.1

    op = np.full((T, K + 1), 0.004, dtype=np.float32)
    op[:, 0] = 0.90
    # Event 1: shot into away goalie pads (t=1.5..2.0s slot 0 -> t=2.3..2.5s brief goalie slot 11)
    op[15:21, 1] = 0.85
    op[15:21, 0] = 0.05
    op[23:26, 12] = 0.70
    op[23:26, 0] = 0.15
    # Event 2: skater strip with low-mass brief away gain (t=4.4..5.0s slot 1 -> t=5.1..5.3s slot 6)
    op[44:51, 2] = 0.85
    op[44:51, 0] = 0.05
    op[51:54, 7] = 0.38
    op[51:54, 0] = 0.40
    # Ref has high raw prob at t=3.5s (must be ignored!)
    op[35:38, 13] = 0.95
    op[35:38, 0] = 0.01
    op /= op.sum(axis=-1, keepdims=True)

    cp = op.copy()
    tp = np.full((T,), 0.05, dtype=np.float32)
    tp[22] = 0.60
    tp[50] = 0.72

    rp = np.full((T, K), 0.02, dtype=np.float32)
    rp[20, 0] = 0.85
    rp[50, 1] = 0.80
    rcp = np.full((T, K), 0.02, dtype=np.float32)
    rcp[23, 11] = 0.50
    rcp[51, 6] = 0.75
    so = np.zeros((T, K, 2), dtype=np.float32)

    t30 = np.arange(0.0, T * 0.1, 1.0 / 30.0, dtype=np.float32)
    xy30 = np.full((len(t30), 2), np.array([1200.0, 450.0], dtype=np.float32))
    for i, tv in enumerate(t30):
        if tv <= 2.0:
            xy30[i] = (1850.0, 510.0)
        elif tv <= 2.3:
            u = (tv - 2.0) / 0.3
            xy30[i] = (1850.0 + u * 390.0, 510.0)  # fast shot INTO net (+1300 in/s)
        elif tv <= 2.7:
            u = (tv - 2.3) / 0.4
            xy30[i] = (2240.0 - u * 300.0, 510.0)  # rebound bouncing OUT (-750 in/s)
        else:
            xy30[i] = (1205.0, 452.0)
    em30 = np.ones((len(t30),), dtype=bool)
    p24_30 = np.full((len(t30),), 0.92, dtype=np.float32)
    dh30 = np.zeros((len(t30),), dtype=np.float32)
    pids = [str(8470000 + k) if k < 12 else "" for k in range(K)]
    team_of = {pids[k]: ("home" if k < 6 else "away") for k in range(12)}

    return {
        "T": T,
        "K_act": 13,
        "player_xy": pxy,
        "player_present": pres,
        "player_team": pt,
        "player_is_goalie": ig,
        "non_broadcast": nb,
        "video_times": vt,
        "player_ids": pids,
        "team_of": team_of,
        "own_probs": op,
        "ctrl_probs": cp,
        "to_probs": tp,
        "rel_probs": rp,
        "rec_probs": rcp,
        "stick_off": so,
        "traj3d_30hz": (t30, em30, xy30, p24_30, dh30),
    }


def test_propose_candidates_keeps_baseline_recovers_relaxed_and_excludes_refs() -> None:
    w = _synthetic_window()
    cache = prepare_turnover_window_cache(
        player_xy=w["player_xy"],
        player_present=w["player_present"],
        player_team=w["player_team"],
        player_is_goalie=w["player_is_goalie"],
        non_broadcast=w["non_broadcast"],
        video_times=w["video_times"],
        player_ids=w["player_ids"],
        k_act=w["K_act"],
        own_probs=w["own_probs"],
        rel_probs=w["rel_probs"],
        rec_probs=w["rec_probs"],
        stick_off=w["stick_off"],
        ctrl_probs=w["ctrl_probs"],
        to_probs=w["to_probs"],
        traj3d_30hz=w["traj3d_30hz"],
    )
    base_ev = [{
        "t_loss": 2.0,
        "from_player": w["player_ids"][0],
        "from_team": "home",
        "to_player": w["player_ids"][11],
        "to_team": "away",
        "path": "direct",
        "gap_s": 0.3,
        "contested_s": 0.0,
        "no_call_gap_s": 0.0,
    }]
    cands = propose_turnover_candidates(cache, baseline_events=base_ev, team_of=w["team_of"], cfg=DEFAULT_TO_PROP_CFG)
    # Must include the baseline event (tagged is_baseline=True) AND recover the relaxed strip around t=5.0s
    assert any(c["is_baseline"] and abs(c["t_loss"] - 2.0) <= 0.15 for c in cands)
    assert any((not c["is_baseline"]) and abs(c["t_loss"] - 5.0) <= 0.5 for c in cands)
    # Must never propose the ref track (slot 12, empty pid / team == -1)
    assert all(c["from_player"] != "slot:12" and c["to_player"] != "slot:12" for c in cands)

    # Tile keep window respected
    c_tile = propose_turnover_candidates(
        cache, baseline_events=base_ev, team_of=w["team_of"],
        cfg=DEFAULT_TO_PROP_CFG, keep_lo_local=30, keep_hi_local=70,
    )
    assert all(30 <= c["i_loss"] < 70 for c in c_tile)


def test_feature_extractor_goalie_rebound_signature_and_fallback() -> None:
    w = _synthetic_window()
    cache = prepare_turnover_window_cache(
        player_xy=w["player_xy"],
        player_present=w["player_present"],
        player_team=w["player_team"],
        player_is_goalie=w["player_is_goalie"],
        non_broadcast=w["non_broadcast"],
        video_times=w["video_times"],
        player_ids=w["player_ids"],
        k_act=w["K_act"],
        own_probs=w["own_probs"],
        rel_probs=w["rel_probs"],
        rec_probs=w["rec_probs"],
        stick_off=w["stick_off"],
        ctrl_probs=w["ctrl_probs"],
        to_probs=w["to_probs"],
        traj3d_30hz=w["traj3d_30hz"],
    )
    g_cand = {
        "t_loss": 2.0, "t_gain": 2.3, "i_loss": 20, "i_gain": 23,
        "from_player": w["player_ids"][0], "to_player": w["player_ids"][11],
        "from_team": "home", "to_team": "away", "gap_s": 0.3,
        "contested_s": 0.0, "no_call_gap_s": 0.0, "is_baseline": True, "src_bits": 1,
    }
    xs, xe, ig = extract_turnover_candidate_features(cache, g_cand)
    assert xs.shape == (TO_SEQ_LEN, TO_SEQ_FEAT_DIM)
    assert xe.shape == (TO_EV_FEAT_DIM,)
    assert np.isfinite(xs).all() and np.isfinite(xe).all()
    assert ig is True
    assert xe[33] == 1.0  # to_is_goalie
    assert xe[35] == 1.0  # any_goalie_near_puck_36in
    assert xe[42] > 0.5   # shot_toward_net_pre_gain > +600 in/s
    assert xe[43] < -0.3  # rebound_away_post_gain < -360 in/s

    # Fallback without traj3d_30hz stays finite
    cache_fb = prepare_turnover_window_cache(
        player_xy=w["player_xy"],
        player_present=w["player_present"],
        player_team=w["player_team"],
        player_is_goalie=w["player_is_goalie"],
        non_broadcast=w["non_broadcast"],
        video_times=w["video_times"],
        player_ids=w["player_ids"],
        k_act=w["K_act"],
        own_probs=w["own_probs"],
        rel_probs=w["rel_probs"],
        rec_probs=w["rec_probs"],
        stick_off=w["stick_off"],
        ctrl_probs=w["ctrl_probs"],
        to_probs=w["to_probs"],
        traj3d_30hz=None,
    )
    xs_fb, xe_fb, _ = extract_turnover_candidate_features(cache_fb, g_cand)
    assert np.isfinite(xs_fb).all() and np.isfinite(xe_fb).all()


def test_model_checkpoint_roundtrip_and_decode_pipeline(tmp_path: Path) -> None:
    cfg = DEFAULT_TO_HEAD_CFG
    mod = TurnoverRefiner(cfg)
    n_params = sum(p.numel() for p in mod.parameters())
    assert n_params <= 500_000

    # Also verify n_layers=0 Conv-only variant builds cleanly
    mod0 = TurnoverRefiner(TurnoverHeadConfig(n_layers=0, d_model=64))
    xs_dummy = torch.randn(4, TO_SEQ_LEN, TO_SEQ_FEAT_DIM)
    xs_dummy[:, :, -1] = 1.0
    xe_dummy = torch.randn(4, TO_EV_FEAT_DIM)
    out0 = mod0(xs_dummy, xe_dummy)
    assert out0["logit_to"].shape == (4,)
    assert out0["dt_offset"].abs().max().item() <= cfg.max_dt_s + 1e-5
    assert out0["path_logits"].shape == (4, 3)

    ckpt = tmp_path / "to_refiner_test.pt"
    pack_turnover_checkpoint(mod.state_dict(), cfg, ckpt, prop_cfg=DEFAULT_TO_PROP_CFG, meta={"test": True})
    assert ckpt.stat().st_size <= 1_000_000
    loaded = load_turnover_heads([ckpt], device="cpu")
    assert len(loaded) == 1

    # End-to-end decode with empty heads falls back to baseline events untouched
    w = _synthetic_window()
    base_ev = [{
        "t_loss": 2.0, "from_player": w["player_ids"][0], "from_team": "home",
        "to_player": w["player_ids"][11], "to_team": "away", "path": "direct",
        "gap_s": 0.3, "contested_s": 0.0, "no_call_gap_s": 0.0,
    }]
    fb = decode_window_turnovers_refined(
        [], w, own_probs=w["own_probs"], rel_probs=w["rel_probs"], rec_probs=w["rec_probs"],
        stick_off=w["stick_off"], video_times=w["video_times"], baseline_events=base_ev,
        team_of=w["team_of"], device=torch.device("cpu"),
    )
    assert fb == base_ev

    # End-to-end decode with loaded head returns valid _turnovers()-compatible schema
    ev_out = decode_window_turnovers_refined(
        loaded, w, own_probs=w["own_probs"], rel_probs=w["rel_probs"], rec_probs=w["rec_probs"],
        stick_off=w["stick_off"], video_times=w["video_times"], baseline_events=base_ev,
        team_of=w["team_of"], device=torch.device("cpu"),
        ctrl_probs=w["ctrl_probs"], to_probs=w["to_probs"], traj3d_30hz=w["traj3d_30hz"],
        head_cfg=TurnoverHeadConfig(tau_baseline=0.0, tau_relaxed=0.0, tau_goalie_base=0.0, tau_goalie_relaxed=0.0),
    )
    assert len(ev_out) >= 1
    for ev in ev_out:
        for req in ("t_loss", "from_player", "from_team", "to_player", "to_team", "path", "gap_s", "contested_s", "no_call_gap_s"):
            assert req in ev
        assert 0.0 <= float(ev["t_loss"]) <= float(w["video_times"][-1])


def test_nms_turnovers_deduplicates_same_direction() -> None:
    evs = [
        {"t_loss": 10.0, "from_team": "home", "to_team": "away", "to_refiner_prob": 0.80},
        {"t_loss": 10.5, "from_team": "home", "to_team": "away", "to_refiner_prob": 0.65},
        {"t_loss": 10.4, "from_team": "away", "to_team": "home", "to_refiner_prob": 0.70},
        {"t_loss": 12.0, "from_team": "home", "to_team": "away", "to_refiner_prob": 0.75},
    ]
    kept = nms_turnovers(evs, nms_tol_s=0.90)
    assert len(kept) == 3
    assert [e["t_loss"] for e in kept] == [10.0, 10.4, 12.0]


def test_dt_offset_never_shifts_into_non_broadcast_frame() -> None:
    ts = np.arange(0.0, 5.0, 0.1, dtype=np.float32)
    nb = np.zeros((len(ts),), dtype=bool)
    nb[22:30] = True  # non-broadcast cutaway starting at t=2.2s
    cands = [{
        "t_loss": 2.0, "t_gain": 2.1, "from_player": "p1", "from_team": "home",
        "to_player": "p2", "to_team": "away", "gap_s": 0.1, "is_baseline": True,
    }]
    # Large +0.5s dt_offset would land at 2.5s (inside cutaway) -> must stay at 2.0s!
    out = decode_candidates_with_scores(
        cands,
        np.asarray([0.90], dtype=np.float32),
        np.asarray([0.50], dtype=np.float32),
        np.asarray([[0.9, 0.05, 0.05]], dtype=np.float32),
        [False],
        cfg=TurnoverHeadConfig(use_dt_refine=True, tau_baseline=0.45),
        t_bounds=(0.0, 4.9),
        times=ts,
        non_broadcast=nb,
    )
    assert len(out) == 1
    assert out[0]["t_loss"] == 2.0


def test_preserve_observation_gap_across_tile_and_shift():
    from deephockeyvision.possession.event_evidence import partition_events

    events = decode_candidates_with_scores(
        [{"t_loss": 2.0, "t_gain": 2.5, "gap_s": 4., "no_call_gap_s": 3., "is_baseline": True}],
        np.array([.99]), np.array([.4]), np.array([[.9, .05, .05]]), [False],
        cfg=TurnoverHeadConfig(), t_bounds=(0., 2.5),
    )
    supported, unresolved = partition_events(events)
    assert not supported
    assert unresolved[0]["time_interval_sec"] == [2., 6.]


def test_locked_turnover_ensemble_matches_direct_decode():
    import pytest
    from deephockeyvision.model_registry import TURNOVER_FILES, models_dir
    from deephockeyvision.puck_entity.runtime import load_production_turnover_heads, refine_segment_turnovers

    if not all((models_dir() / rel).is_file() for rel in TURNOVER_FILES):
        pytest.skip("model weights not installed (run `deephockeyvision models --download`)")

    heads, sha = load_production_turnover_heads("cpu")
    assert len(heads) == 2 and len(sha) == 64
    w = _synthetic_window()
    w["raw_puck_xy"] = w["traj3d_30hz"][2][::3][:w["T"]]
    w["raw_puck_state"] = np.ones(w["T"], dtype=np.int8)
    tile = dict(win=w, op=w["own_probs"], rp=w["rel_probs"], cp=w["rec_probs"], so=w["stick_off"],
                vt=w["video_times"], ctrl_probs=w["ctrl_probs"], to_probs=w["to_probs"], fg_probs=None,
                w_lo=0, k_lo=0, k_hi=w["T"])
    base = [{"t_loss": 2., "from_player": w["player_ids"][0], "from_team": "home",
             "to_player": w["player_ids"][11], "to_team": "away", "gap_s": .3, "no_call_gap_s": 0.}]
    device = torch.device("cpu")
    actual = refine_segment_turnovers(heads, [tile], base, w["team_of"], w["traj3d_30hz"], device)
    expected = decode_window_turnovers_refined(
        heads, w, own_probs=w["own_probs"], rel_probs=w["rel_probs"], rec_probs=w["rec_probs"],
        stick_off=w["stick_off"], video_times=w["video_times"], baseline_events=base,
        team_of=w["team_of"], device=device, ctrl_probs=w["ctrl_probs"], to_probs=w["to_probs"],
        traj3d_30hz=w["traj3d_30hz"], prop_cfg=heads[0].proposal_cfg,
        puck_xy_10hz=w["raw_puck_xy"], puck_state_10hz=w["raw_puck_state"],
    )
    assert actual == expected
