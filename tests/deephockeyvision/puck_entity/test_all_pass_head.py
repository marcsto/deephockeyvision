"""Unit tests for the detached 30 Hz physics and control AllPassRefiner module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from deephockeyvision.puck_entity.all_pass_head import (
    ALL_PASS_CAND_FEAT_DIM,
    ALL_PASS_LOOKBACK,
    ALL_PASS_POST_FRAMES,
    ALL_PASS_TIME_FEAT_DIM,
    AllPassHeadConfig,
    AllPassProposalConfig,
    AllPassRefiner,
    build_allpass_tile_cache,
    decode_window_passes_refined,
    extract_allpass_proposal_features,
    infer_all_pass_heads_batch,
    load_all_pass_heads,
    pack_all_pass_checkpoint,
    propose_all_pass_candidates,
)
from deephockeyvision.puck_entity.all_passes import nms_passes
from deephockeyvision.puck_entity.features import MAX_PLAYERS
from deephockeyvision.puck_entity.model import PTR_LOOKBACK


def _synthetic_tile(T: int = 80, K: int = MAX_PLAYERS, seed: int = 11) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pxy = np.zeros((T, K, 2), dtype=np.float32)
    pres = np.zeros((T, K), dtype=bool)
    for k in range(12):
        pres[:, k] = True
        pxy[:, k, 0] = rng.uniform(200.0, 2200.0)
        pxy[:, k, 1] = rng.uniform(100.0, 920.0)
    # Passer (slot 1) -> receiver (slot 0) cross-ice OZ pass from t=4.8s to t=5.5s
    pxy[:, 1, 0] = 2000.0
    pxy[:, 1, 1] = 250.0
    pxy[:, 0, 0] = 2050.0
    pxy[:, 0, 1] = 750.0
    # Opposing goalie (slot 11) far away at net
    pxy[:, 11, 0] = 2260.0
    pxy[:, 11, 1] = 510.0
    # Ref / non-player track (slot 12, team == -1) standing right on top of receiver
    pres[:, 12] = True
    pxy[:, 12, 0] = 2050.0
    pxy[:, 12, 1] = 750.0

    pt = np.full((K,), -1, dtype=np.int64)
    pt[:6] = 0
    pt[6:12] = 1
    ig = np.zeros((K,), dtype=bool)
    ig[5] = True
    ig[11] = True
    nb = np.zeros((T,), dtype=bool)
    vt = np.arange(T, dtype=np.float32) * 0.1

    op = np.full((T, K + 1), 0.005, dtype=np.float32)
    op[:, 0] = 0.88
    op[38:49, 2] = 0.85
    op[38:49, 0] = 0.05
    op[55:65, 1] = 0.85
    op[55:65, 0] = 0.05
    op /= op.sum(axis=-1, keepdims=True)

    rp = np.full((T, K), 0.02, dtype=np.float32)
    rp[48, 1] = 0.90
    cp = np.full((T, K), 0.02, dtype=np.float32)
    cp[55, 0] = 0.85
    so = np.zeros((T, K, 2), dtype=np.float32)

    t30 = np.arange(0.0, T * 0.1, 1.0 / 30.0, dtype=np.float32)
    xy30 = np.zeros((len(t30), 2), dtype=np.float32)
    for i, tv in enumerate(t30):
        if tv <= 4.8:
            xy30[i] = (2000.0, 250.0)
        elif tv >= 5.5:
            xy30[i] = (2050.0, 750.0)
        else:
            u = (tv - 4.8) / 0.7
            xy30[i] = (2000.0 + u * 50.0, 250.0 + u * 500.0)
    em30 = np.ones((len(t30),), dtype=bool)
    p24_30 = np.full((len(t30),), 0.92, dtype=np.float32)
    dh30 = np.zeros((len(t30),), dtype=np.float32)
    pids = [str(8470000 + k) if k < 12 else "" for k in range(K)]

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
        "own_probs": op,
        "ctrl_probs": op.copy(),
        "to_probs": np.zeros((T,), dtype=np.float32),
        "rel_probs": rp,
        "rec_probs": cp,
        "stick_off": so,
        "traj3d_30hz": (t30, em30, xy30, p24_30, dh30),
    }


def test_propose_candidates_captures_one_touch_and_excludes_ref_and_goalie() -> None:
    w = _synthetic_tile()
    # Add a quick low-ownership one-touch reception for skater slot 2 at t=25
    w["rec_probs"][25, 2] = 0.40
    w["own_probs"][25, 3] = 0.15
    # Give ref (slot 12, team=-1) and goalie (slot 5) huge own/rec probabilities
    w["own_probs"][30:35, 13] = 0.95
    w["rec_probs"][30, 12] = 0.95
    w["own_probs"][15:20, 6] = 0.95
    w["rec_probs"][15, 5] = 0.95

    props = propose_all_pass_candidates(
        w["own_probs"],
        w["rec_probs"],
        w["player_present"],
        w["player_team"],
        w["player_is_goalie"],
        w["non_broadcast"],
        w["player_ids"],
        w["K_act"],
        ctrl_probs=w["ctrl_probs"],
        cfg=AllPassProposalConfig(),
    )
    slots = {s for _t, s, _b in props}
    assert 0 in slots  # main stint reception at t=55
    assert 2 in slots  # quick one-touch rec peak at t=25
    assert 12 not in slots  # ref/camera track excluded
    assert 5 not in slots   # goalie excluded


def test_extract_features_physics_and_duplicate_pid_self_masking() -> None:
    w = _synthetic_tile()
    # Duplicate player_id: make slot 3 share receiver slot 0's player_id
    w["player_ids"][3] = w["player_ids"][0]
    cache = build_allpass_tile_cache(
        player_xy=w["player_xy"],
        player_present=w["player_present"],
        player_team=w["player_team"],
        player_is_goalie=w["player_is_goalie"],
        non_broadcast=w["non_broadcast"],
        video_times=w["video_times"],
        own_probs=w["own_probs"],
        rel_probs=w["rel_probs"],
        rec_probs=w["rec_probs"],
        stick_off=w["stick_off"],
        player_ids=w["player_ids"],
        k_act=w["K_act"],
        ctrl_probs=w["ctrl_probs"],
        to_probs=w["to_probs"],
        traj3d_30hz=w["traj3d_30hz"],
    )
    qf = extract_allpass_proposal_features(cache, t_prop=55, rec_slot=0, src_bits=1)
    assert qf["x_time"].shape == (ALL_PASS_LOOKBACK + 1 + ALL_PASS_POST_FRAMES, ALL_PASS_TIME_FEAT_DIM)
    assert qf["x_cand"].shape == (ALL_PASS_LOOKBACK, MAX_PLAYERS, ALL_PASS_CAND_FEAT_DIM)
    assert qf["cand_valid"].shape == (ALL_PASS_LOOKBACK, MAX_PLAYERS)
    assert np.isfinite(qf["x_time"]).all()
    assert np.isfinite(qf["x_cand"]).all()

    # Duplicate receiver slot 3 AND ref slot 12 AND opposing team slots must be masked invalid
    assert not bool(qf["cand_valid"][:, 0].any())
    assert not bool(qf["cand_valid"][:, 3].any())
    assert not bool(qf["cand_valid"][:, 12].any())
    assert not bool(qf["cand_valid"][:, 6:12].any())
    assert bool(qf["cand_valid"][6, 1])  # dt=7 -> t_rel=48, passer=slot 1

    # Verify straight-line 30 Hz physics at dt_idx=6 (dt=7, t_rel=48 -> t_prop=55)
    f_pass = qf["x_cand"][6, 1]
    assert f_pass[34] < 0.15  # seg_start_d / 120 near 0
    assert f_pass[35] < 0.15  # seg_end_d / 120 near 0
    assert f_pass[36] > 0.98  # seg_cos ~ 1.0
    assert f_pass[37] > 0.95  # seg_vcos ~ 1.0
    assert f_pass[38] > 0.98  # seg_ratio ~ 1.0
    assert f_pass[39] > 0.90  # chord_vs_dist ~ 1.0
    assert f_pass[40] < 0.15  # rms_perp / 120 near 0
    assert f_pass[27] == 1.0  # crosses royal road
    assert f_pass[28] == 1.0  # is cross-ice
    # v2 30 Hz half-flight kink & coherence channels
    assert f_pass[60] > 0.95  # seg_vcos_first
    assert f_pass[61] > 0.95  # seg_vcos_second
    assert f_pass[62] > 0.95  # seg_vcos_min
    assert f_pass[63] > 0.95  # seg_dir_coherence
    assert f_pass[66] > 0.50  # pas_own_drop (passer released at t=48)
    assert f_pass[67] > 0.50  # rec_own_gain (receiver gained at t=55)
    assert f_pass[68] > 0.75  # mid_free_frac (puck free in flight)


def test_pack_load_roundtrip_and_batch_inference(tmp_path: Path) -> None:
    cfg = AllPassHeadConfig(pass_thresh=0.48, pass_thresh_rec_only=0.62, ptr_weight=0.20)
    m = AllPassRefiner(cfg)
    assert sum(p.numel() for p in m.parameters()) < 500_000
    ckpt = pack_all_pass_checkpoint(m.state_dict(), cfg, tmp_path / "all_pass_test.pt")
    assert ckpt.is_file()
    assert ckpt.stat().st_size < 1_000_000  # <= 1.0 MB fp16

    loaded = load_all_pass_heads([ckpt], device="cpu")
    assert len(loaded) == 1
    assert loaded[0].cfg.pass_thresh == pytest.approx(0.48)
    assert loaded[0].cfg.pass_thresh_rec_only == pytest.approx(0.62)

    w = _synthetic_tile()
    cache = build_allpass_tile_cache(
        player_xy=w["player_xy"],
        player_present=w["player_present"],
        player_team=w["player_team"],
        player_is_goalie=w["player_is_goalie"],
        non_broadcast=w["non_broadcast"],
        video_times=w["video_times"],
        own_probs=w["own_probs"],
        rel_probs=w["rel_probs"],
        rec_probs=w["rec_probs"],
        stick_off=w["stick_off"],
        player_ids=w["player_ids"],
        k_act=w["K_act"],
        traj3d_30hz=w["traj3d_30hz"],
    )
    qf = extract_allpass_proposal_features(cache, t_prop=55, rec_slot=0)
    sp, bp = infer_all_pass_heads_batch(
        loaded,
        qf["x_time"][None],
        qf["x_cand"][None],
        qf["cand_valid"][None],
        torch.device("cpu"),
    )
    assert sp.shape == (1, 1 + ALL_PASS_LOOKBACK * MAX_PLAYERS)
    assert bp.shape == (1,)
    assert np.isclose(sp.sum(axis=-1), 1.0, atol=1e-4).all()
    assert 0.0 <= float(bp[0]) <= 1.0


class _DummyBackbone:
    def score_pass_queries(self, out, xy_t, pm_t, tm_t, queries, blend_stage1=True):
        Q = queries.shape[0]
        K = xy_t.shape[2]
        logits = torch.full((Q, 1 + PTR_LOOKBACK * K), -10.0)
        valid = torch.zeros((Q, 1 + PTR_LOOKBACK * K), dtype=torch.bool)
        valid[:, 0] = True
        for qi in range(Q):
            # Point cleanly to passer slot 1 at dt=7 (dt_idx=6)
            idx = 1 + 6 * K + 1
            logits[qi, 0] = -4.0
            logits[qi, idx] = 4.0
            valid[qi, idx] = True
        return logits, valid


class _DummyRefiner(torch.nn.Module):
    def __init__(self, cfg: AllPassHeadConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, xt, xc, cv):
        B, W, K, _ = xc.shape
        slot_logits = torch.full((B, 1 + W * K), -10.0, device=xc.device)
        slot_logits[:, 0] = -4.0
        # Split passer mass across duplicate slots 1 and 2 at dt_idx=6
        slot_logits[:, 1 + 6 * K + 1] = 3.5
        slot_logits[:, 1 + 6 * K + 2] = 3.2
        pass_logit = torch.full((B,), 4.0, device=xc.device)
        return {"slot_logits": slot_logits, "pass_logit": pass_logit}


def test_decode_window_passes_refined_duplicate_marginalization_and_tile_nms() -> None:
    w = _synthetic_tile()
    # Give slot 2 same player_id as slot 1 (duplicate passer tracklets)
    w["player_ids"][2] = w["player_ids"][1]
    w["player_xy"][:, 2] = w["player_xy"][:, 1]

    cfg = AllPassHeadConfig(pass_thresh=0.40, ptr_weight=0.25)
    heads = [_DummyRefiner(cfg)]
    models = [_DummyBackbone()]
    outs = [{}]

    # Decode over overlapping tile slices and merge via nms_passes
    p_a = decode_window_passes_refined(
        models, outs, heads, w, w["own_probs"], w["rel_probs"], w["rec_probs"], w["stick_off"],
        w["video_times"], torch.device("cpu"),
        ctrl_probs=w["ctrl_probs"], to_probs=w["to_probs"], traj3d_30hz=w["traj3d_30hz"],
        head_cfg=cfg, keep_lo_local=0, keep_hi_local=60, global_frame_offset=0,
    )
    p_b = decode_window_passes_refined(
        models, outs, heads, w, w["own_probs"], w["rel_probs"], w["rec_probs"], w["stick_off"],
        w["video_times"], torch.device("cpu"),
        ctrl_probs=w["ctrl_probs"], to_probs=w["to_probs"], traj3d_30hz=w["traj3d_30hz"],
        head_cfg=cfg, keep_lo_local=50, keep_hi_local=80, global_frame_offset=0,
    )
    assert len(p_a) == 1
    assert len(p_b) == 1
    assert p_a[0]["passer_id"] == w["player_ids"][1]
    assert p_a[0]["receiver_id"] == w["player_ids"][0]
    assert p_a[0]["passer_mass"] > 0.90  # pooled across slots 1 and 2
    assert p_a[0]["crosses_royal_road"] is True

    merged = nms_passes(p_a + p_b, nms_tol_s=cfg.nms_tol_s, nms_same_recv_s=cfg.nms_same_recv_s)
    assert len(merged) == 1


def test_registered_production_all_pass_checkpoints_load_cleanly() -> None:
    from deephockeyvision.puck_entity.all_pass_head import DEFAULT_ALL_PASS_HEAD_CFG
    from deephockeyvision.puck_entity.runtime import (
        PRODUCTION_ALL_PASS_VERSION,
        load_production_all_pass_heads,
        production_all_pass_checkpoints,
        production_all_pass_sha256,
    )

    assert PRODUCTION_ALL_PASS_VERSION == "all_pass_v002"
    ckpts = production_all_pass_checkpoints()
    assert len(ckpts) == 2
    if not all(p.is_file() for p in ckpts):
        pytest.skip("model weights not installed (run `deephockeyvision models --download`)")
    for p in ckpts:
        assert p.stat().st_size < 1_000_000
    sha = production_all_pass_sha256()
    assert isinstance(sha, str) and len(sha) == 64

    heads = load_production_all_pass_heads("cpu")
    assert len(heads) == 2
    for hd in heads:
        assert hd.cfg == DEFAULT_ALL_PASS_HEAD_CFG
        for param in hd.parameters():
            assert torch.isfinite(param).all()


def test_game_possession_and_game_passes_wire_all_pass_v002_and_rollback(tmp_path, monkeypatch) -> None:
    import json
    from types import SimpleNamespace
    from deephockeyvision.metrics import game_passes as m_gp
    from deephockeyvision.possession import game_possession as gp
    from deephockeyvision.puck_entity import runtime as ep_runtime

    game_id = "2026020999"
    gdir = tmp_path / game_id
    for sub in ("tracks", "puck", "puck_candidates", "occupancy_inferred", "segments"):
        (gdir / sub).mkdir(parents=True)

    tracks = {
        "source_fps": 60.0,
        "solve_window_sec": [10.0, 11.0],
        "frames": [{"video_time_sec": 10.0}, {"video_time_sec": 11.0}],
        "tracks": [
            {
                "track_id": 1, "clf": {"pred": "home"},
                "identity": {"player_id": 10, "team_side": "home", "name": "Passer One", "sweater": 14},
                "frames": [{"video_time_sec": 10.0 + k * 0.1, "x_in": 1750.0, "y_in": 240.0} for k in range(11)],
            },
            {
                "track_id": 2, "clf": {"pred": "home"},
                "identity": {"player_id": 20, "team_side": "home", "name": "Receiver Two", "sweater": 13},
                "frames": [{"video_time_sec": 10.0 + k * 0.1, "x_in": 2050.0, "y_in": 620.0} for k in range(11)],
            },
        ],
    }
    puck = {
        "window_sec": [10.0, 11.0],
        "frames": [{"t": 10.0 + k * 0.1, "x": 1800.0, "y": 400.0, "state": "tracked"} for k in range(11)],
    }
    (gdir / "tracks" / f"{game_id}_seg0000.tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (gdir / "puck" / f"{game_id}_seg0000.puck.json").write_text(json.dumps(puck), encoding="utf-8")
    (gdir / "puck_candidates" / f"{game_id}_seg0000.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (gdir / "segments" / "seg_0000.json").write_text(json.dumps({
        "segment": 0, "period": 1, "game_clock_elapsed_span": [100.0, 101.0], "video_span_sec": [10.0, 11.0]
    }), encoding="utf-8")

    pbp = {
        "id": int(game_id), "gameType": 2,
        "homeTeam": {"id": 8, "abbrev": "MTL"}, "awayTeam": {"id": 6, "abbrev": "BOS"},
        "plays": [{"periodDescriptor": {"number": 1, "periodType": "REG"}, "homeTeamDefendingSide": "left",
                   "timeInPeriod": "00:00", "sortOrder": 1, "typeDescKey": "period-start", "situationCode": "1551"}],
    }
    monkeypatch.setattr(gp, "load_play_by_play", lambda *a, **k: pbp)
    monkeypatch.setattr(gp.GoalieCache, "get", lambda self, gid: frozenset())
    monkeypatch.setattr(m_gp, "load_play_by_play", lambda *a, **k: pbp)

    class _StubClock:
        def lookup(self, t: float):
            return (100.0 + t, 1)

    monkeypatch.setattr(m_gp, "build_game_clock", lambda *a, **k: _StubClock())

    stub_pass = {
        "passer_id": "10", "receiver_id": "20", "team": "home",
        "t_release": 10.2, "t_receive": 10.7, "flight_s": 0.5,
        "origin_player_xy": [1750.0, 240.0], "dest_player_xy": [2050.0, 620.0],
        "pass_prob": 0.88, "refiner_slot_prob": 0.84, "refiner_bin_prob": 0.90,
        "passer_mass": 0.86, "pointer_peak_prob": 0.41,
    }
    captured: list[dict[str, Any]] = []

    def _fake_infer(**kwargs):
        captured.append({"all_pass_heads": kwargs.get("all_pass_heads")})
        used_head = bool(kwargs.get("all_pass_heads"))
        T = len(kwargs["video_times"])
        return {
            "video_times": kwargs["video_times"],
            "owners": ["10"] * 5 + ["20"] * (T - 5),
            "owner_probs": np.full((T,), 0.85, dtype=np.float32),
            "ctrl_owners": ["10"] * 5 + ["20"] * (T - 5),
            "ctrl_owner_probs": np.full((T,), 0.85, dtype=np.float32),
            "ctrl_to_probs": np.zeros((T,), dtype=np.float32),
            "ctrl_head_applied": True,
            "puck_xy": np.full((T, 2), 1800.0, dtype=np.float32),
            "puck_conf": np.full((T,), 0.9, dtype=np.float32),
            "non_broadcast": np.zeros((T,), dtype=bool),
            "raw_puck_state": np.ones((T,), dtype=np.int8),
            "retracked_puck_state": np.ones((T,), dtype=np.int8),
            "retracked_puck": None,
            "airborne_3d_applied": False,
            "traj3d_applied": False,
            "all_pass_head_applied": used_head,
            "passes": [stub_pass],
        }

    dummy_model = SimpleNamespace(cfg=SimpleNamespace(grid_feedback=True))
    fake_heads = [SimpleNamespace(cfg=AllPassHeadConfig())]
    monkeypatch.setattr(ep_runtime, "load_production_models", lambda device, visual=True: ([dummy_model], torch.device("cpu")))
    monkeypatch.setattr(ep_runtime, "load_production_traj3d_models", lambda device: [])
    monkeypatch.setattr(ep_runtime, "load_production_airborne_models", lambda device: [])
    monkeypatch.setattr(ep_runtime, "load_production_ctrl_heads", lambda device: [])
    monkeypatch.setattr(ep_runtime, "load_production_turnover_heads", lambda device: ([], None))
    monkeypatch.setattr(ep_runtime, "load_production_all_pass_heads", lambda device: fake_heads)
    monkeypatch.setattr(ep_runtime, "production_all_pass_sha256", lambda: "sha_ap_test")
    monkeypatch.setattr(ep_runtime, "production_model_sha256", lambda visual=True: "sha_ep_test")
    monkeypatch.setattr(ep_runtime, "production_version", lambda visual=True: "entity_puck_p7_v001")
    monkeypatch.setattr(ep_runtime, "infer_segment_tiled", _fake_infer)

    # Mock visual video resolution + extractor so visual=True runs cleanly on synthetic data
    import deephockeyvision.puck_entity.visual as ep_vis
    import cv2

    class _DummyCap:
        def release(self):
            pass

    monkeypatch.setattr(ep_vis, "resolve_game_video", lambda *a, **k: tmp_path / "dummy.mp4")
    monkeypatch.setattr(ep_vis, "StreamingDinoV2Extractor", lambda dev: SimpleNamespace(extract_segment=lambda **k: None))
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: _DummyCap())

    # 1. Production default (all_pass_head=True)
    poss = gp.build_game_possession(
        game_id, 2026, tmp_path, game_dir=gdir,
        occupancy_dir=gdir / "occupancy_inferred",
        entity_puck=True, visual=True, device="cpu",
    )
    gp.write_game_possession(poss, gdir)
    assert captured[-1]["all_pass_heads"] is fake_heads
    assert poss["contract"] == "game_possession_v015"
    assert poss["entity_puck"]["all_pass_head"] is True
    assert poss["entity_puck"]["all_pass_head_version"] == "all_pass_v002"
    assert poss["entity_puck"]["all_pass_head_sha256"] == "sha_ap_test"

    seg_doc = json.loads((gdir / "entity_puck" / f"{game_id}_seg0000.json").read_text(encoding="utf-8"))
    assert seg_doc["contract"] == "entity_puck_segment_v003"
    assert seg_doc["provenance"]["all_pass_head"] is True
    assert seg_doc["provenance"]["pass_decoder"] == "all_pass_v002"

    pa = m_gp.build_game_passes(game_id, 2026, tmp_path, game_dir=gdir)
    assert pa["contract"] == "game_passes_v003"
    assert pa["provenance"]["decoder"] == "all_pass_v002"
    assert pa["provenance"]["all_pass_head"] is True
    assert pa["provenance"]["all_pass_head_version"] == "all_pass_v002"
    assert pa["provenance"]["refined_segments"] == 1
    assert pa["provenance"]["decoder_params"]["pass_thresh"] == pytest.approx(0.25)
    assert pa["provenance"]["decoder_params"]["pass_thresh_rec_only"] == pytest.approx(0.45)
    assert pa["passes"][0]["decoder"] == "all_pass_v002"
    assert pa["passes"][0]["refiner_slot_prob"] == pytest.approx(0.84)

    # 2. Explicit rollback (all_pass_head=False -> PassPointerHead)
    poss_rb = gp.build_game_possession(
        game_id, 2026, tmp_path, game_dir=gdir,
        occupancy_dir=gdir / "occupancy_inferred",
        entity_puck=True, visual=True, all_pass_head=False, device="cpu",
    )
    assert captured[-1]["all_pass_heads"] == []
    assert poss_rb["entity_puck"]["all_pass_head"] is False
    assert poss_rb["entity_puck"]["all_pass_head_version"] is None
    seg_rb = json.loads((gdir / "entity_puck" / f"{game_id}_seg0000.json").read_text(encoding="utf-8"))
    assert seg_rb["provenance"]["all_pass_head"] is False
    assert seg_rb["provenance"]["pass_decoder"] == "pointer"
