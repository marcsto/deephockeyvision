"""Unit tests for the detached shot-anchored PreShotPassRefiner module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from deephockeyvision.puck_entity.pre_shot_head import (
    CAND_FEAT_DIM,
    PRE_SHOT_LOOKBACK,
    TIME_FEAT_DIM,
    PreShotHeadConfig,
    PreShotPassRefiner,
    estimate_causal_onset,
    extract_preshot_query_features,
    infer_pre_shot_heads,
    load_pre_shot_heads,
    pack_pre_shot_checkpoint,
)


def _synthetic_window(T: int = 80, K: int = 24, D: int = 192, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    pxy = np.zeros((T, K, 2), dtype=np.float32)
    pres = np.zeros((T, K), dtype=bool)
    # 5 home skaters + 1 home goalie, 5 away skaters + 1 away goalie
    for k in range(12):
        pres[:, k] = True
        pxy[:, k, 0] = rng.uniform(200.0, 2200.0)
        pxy[:, k, 1] = rng.uniform(100.0, 920.0)
    # Place passer (slot 1) and shooter (slot 0) on a clean cross-ice pass in OZ
    pxy[:, 1, 0] = 2000.0
    pxy[:, 1, 1] = 250.0
    pxy[:, 0, 0] = 2050.0
    pxy[:, 0, 1] = 750.0
    # Place opposing goalie at right net
    pxy[:, 11, 0] = 2260.0
    pxy[:, 11, 1] = 510.0

    pt = np.full((K,), -1, dtype=np.int64)
    pt[:6] = 0
    pt[6:12] = 1
    ig = np.zeros((K,), dtype=bool)
    ig[5] = True
    ig[11] = True
    nb = np.zeros((T,), dtype=bool)
    vt = np.arange(T, dtype=np.float32) * 0.1

    op = np.full((T, K + 1), 0.01, dtype=np.float32)
    op[:, 0] = 0.88
    # Passer holds 40..48, shooter receives at 55 and shoots at 60
    op[40:49, 2] = 0.85
    op[40:49, 0] = 0.05
    op[55:61, 1] = 0.85
    op[55:61, 0] = 0.05
    op /= op.sum(axis=-1, keepdims=True)

    rp = np.full((T, K), 0.02, dtype=np.float32)
    rp[48, 1] = 0.90
    cp = np.full((T, K), 0.02, dtype=np.float32)
    cp[55, 0] = 0.90
    so = np.zeros((T, K, 2), dtype=np.float32)
    h = rng.standard_normal((T, K + 1, D)).astype(np.float32)

    # Smooth 30 Hz straight-line pass from (2000, 250) at t=4.8s to (2050, 750) at t=5.5s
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
    p24_30 = np.full((len(t30),), 0.90, dtype=np.float32)
    dh30 = np.zeros((len(t30),), dtype=np.float32)

    return {
        "player_xy": pxy,
        "player_present": pres,
        "player_team": pt,
        "player_is_goalie": ig,
        "non_broadcast": nb,
        "video_times": vt,
        "own_probs": op,
        "rel_probs": rp,
        "rec_probs": cp,
        "stick_off": so,
        "h_emb": h,
        "traj3d_30hz": (t30, em30, xy30, p24_30, dh30),
    }


def test_estimate_causal_onset_strictly_le_t_q() -> None:
    w = _synthetic_window()
    i_rec = estimate_causal_onset(
        w["own_probs"], w["player_present"], rec_slot=0, t_q=60, rec_probs=w["rec_probs"]
    )
    assert i_rec == 55
    assert i_rec <= 60


def test_extract_features_shapes_and_physics() -> None:
    w = _synthetic_window()
    qf = extract_preshot_query_features(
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
        h_emb=w["h_emb"],
        t_q=60,
        rec_slot=0,
        traj3d_30hz=w["traj3d_30hz"],
    )
    assert qf["x_time"].shape == (PRE_SHOT_LOOKBACK + 1, TIME_FEAT_DIM)
    assert qf["x_cand"].shape == (PRE_SHOT_LOOKBACK, 24, CAND_FEAT_DIM)
    assert qf["cand_valid"].shape == (PRE_SHOT_LOOKBACK, 24)
    assert int(qf["t_rec_est"]) == 55

    # Check the true release slot (t_rel=48 -> dt=12 -> dt_idx=11, k=1)
    assert bool(qf["cand_valid"][11, 1]) is True
    f = qf["x_cand"][11, 1]
    assert f[24] == pytest.approx(1.0)  # crosses royal road
    assert f[25] == pytest.approx(1.0)  # is cross ice
    assert f[33] > 0.95  # seg_cos ~ 1.0 (straight flight from passer to shooter)
    assert f[35] > 0.95  # seg_path_ratio ~ 1.0 (straight line)
    assert f[36] < 0.25  # tiny perpendicular deviation

    # Strictly causal: mutating frames strictly after t_q=60 must NOT change any feature
    w2 = _synthetic_window()
    w2["own_probs"][61:] = 0.0
    w2["player_xy"][61:] = 0.0
    t30, em30, xy30, p24, dh = w2["traj3d_30hz"]
    xy30_mod = xy30.copy()
    xy30_mod[t30 > 6.06] = 9999.0
    qf2 = extract_preshot_query_features(
        player_xy=w2["player_xy"],
        player_present=w2["player_present"],
        player_team=w2["player_team"],
        player_is_goalie=w2["player_is_goalie"],
        non_broadcast=w2["non_broadcast"],
        video_times=w2["video_times"],
        own_probs=w2["own_probs"],
        rel_probs=w2["rel_probs"],
        rec_probs=w2["rec_probs"],
        stick_off=w2["stick_off"],
        h_emb=w2["h_emb"],
        t_q=60,
        rec_slot=0,
        traj3d_30hz=(t30, em30, xy30_mod, p24, dh),
    )
    np.testing.assert_allclose(qf["x_time"], qf2["x_time"], atol=1e-6)
    np.testing.assert_allclose(qf["x_cand"], qf2["x_cand"], atol=1e-6)


def test_model_forward_pack_load_and_infer(tmp_path: Path) -> None:
    cfg = PreShotHeadConfig()
    m = PreShotPassRefiner(cfg).eval()
    n_params = sum(p.numel() for p in m.parameters())
    assert 150_000 <= n_params <= 500_000

    w = _synthetic_window()
    qf = extract_preshot_query_features(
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
        h_emb=w["h_emb"],
        t_q=60,
        rec_slot=0,
        traj3d_30hz=w["traj3d_30hz"],
    )

    dst = pack_pre_shot_checkpoint(m.state_dict(), cfg, tmp_path / "pre_shot_test.pt", meta={"seed": 101})
    assert dst.stat().st_size < 1_500_000  # < 1.5 MB fp16

    loaded = load_pre_shot_heads([dst], device="cpu")
    assert len(loaded) == 1
    out1 = infer_pre_shot_heads([m], qf, torch.device("cpu"), t_q=60, player_ids=[str(i) for i in range(24)])
    out2 = infer_pre_shot_heads(loaded, qf, torch.device("cpu"), t_q=60, player_ids=[str(i) for i in range(24)])
    assert abs(out1["pass_prob"] - out2["pass_prob"]) < 1e-2
    assert out1["passer_slot"] == out2["passer_slot"]
    assert 0 <= out1["t_release_i"] < 60


def test_registered_production_pre_shot_checkpoints_load_cleanly() -> None:
    from deephockeyvision.puck_entity.runtime import (
        PRODUCTION_PRE_SHOT_VERSION,
        load_production_pre_shot_heads,
        production_pre_shot_checkpoints,
        production_pre_shot_sha256,
    )

    assert PRODUCTION_PRE_SHOT_VERSION == "pre_shot_v001"
    ckpts = production_pre_shot_checkpoints()
    assert len(ckpts) == 2
    if not all(p.is_file() for p in ckpts):
        pytest.skip("model weights not installed (run `deephockeyvision models --download`)")
    sha = production_pre_shot_sha256()
    assert isinstance(sha, str) and len(sha) == 64
    heads = load_production_pre_shot_heads("cpu")
    assert len(heads) == 2
    for h in heads:
        assert all(torch.isfinite(p).all() for p in h.parameters())


def test_game_shots_session_live_wiring_and_v008_provenance(monkeypatch) -> None:
    from deephockeyvision.puck_entity import game_shots as gs

    session = gs.GameShotsSession.__new__(gs.GameShotsSession)
    session.game_id = "2026020999"
    session.season_start = 2026
    session.shoots_map = {}
    session.name_map = {"100": "A. Shooter", "200": "B. Passer"}
    session.goalie_ids = frozenset({"900"})
    play = {
        "event_id": 42,
        "type": "shot-on-goal",
        "is_goal": False,
        "period": 1,
        "time_in_period": "05:00",
        "game_sec": 300.0,
        "side": "home",
        "team": "MTL",
        "situation_code": "1551",
        "shot_sub_type": "wrist",
        "pbp_x_ft": 70.0,
        "pbp_y_ft": 10.0,
        "shooter_id": "100",
        "shooter_name": "A. Shooter",
        "pbp_assist1_id": None,
        "pbp_assist1_name": None,
    }
    session.shot_plays = [play]
    session._rows = [None]
    session.by_segment = {
        0: [(0, play, {"segment": 0, "period": 1, "video_span_sec": [0.0, 12.0], "game_sec_span": [290.0, 302.0]}, 6.0)]
    }
    session.n_covered = 0
    session.n_with_pass = 0
    session.n_one_timer = 0
    session.n_royal_road = 0
    session.used_pre_shot_head = False

    class _FakeGame:
        def side_defended_by(self, period: int, side: str) -> str:
            return "left" if side == "home" else "right"

    session.game = _FakeGame()

    w = _synthetic_window(T=80, K=24, D=192, seed=11)
    win = {
        "T": 80,
        "K_act": 12,
        "player_xy": w["player_xy"],
        "player_present": w["player_present"],
        "player_team": w["player_team"],
        "player_is_goalie": w["player_is_goalie"],
        "non_broadcast": w["non_broadcast"],
        "video_times": w["video_times"],
        "raw_puck_xy": np.full((80, 2), np.nan, dtype=np.float32),
        "raw_puck_state": np.zeros((80,), dtype=np.int8),
        "track_meta": [
            {"player_id": "100", "is_identified": True, "name": "A. Shooter"},
            {"player_id": "200", "is_identified": True, "name": "B. Passer"},
            *[{"player_id": str(300 + i), "is_identified": False, "name": None} for i in range(10)],
        ],
    }

    monkeypatch.setattr(gs, "extract_window_features", lambda **kw: win)
    monkeypatch.setattr(
        gs,
        "infer_window_ensemble",
        lambda models, win_in, dev, **kw: (
            w["own_probs"],
            w["rel_probs"],
            w["rec_probs"],
            w["stick_off"],
            np.zeros((80, 2), dtype=np.float32),
            [],
        ),
    )

    captured: dict = {}

    def _fake_query_pre_shot(models, out_list, win_in, i_anchor, shooter_k, dev, pre_shot_heads, **kw):
        captured["i_anchor"] = i_anchor
        captured["shooter_k"] = shooter_k
        captured["ctrl_heads"] = kw.get("ctrl_heads")
        captured["pre_shot_heads"] = pre_shot_heads
        captured["traj3d_30hz"] = kw.get("traj3d_30hz")
        captured["t_rec_est"] = kw.get("t_rec_est")
        return {
            "pass_prob": 0.87,
            "has_pass": True,
            "passer_slot": 1,
            "t_release_i": 48,
            "t_query_i": 55,
            "pointer_peak_prob": 0.72,
        }

    monkeypatch.setattr(gs, "query_pre_shot_ensemble", _fake_query_pre_shot)
    monkeypatch.setattr(gs, "production_pre_shot_sha256", lambda: "sha_preshot_test")
    monkeypatch.setattr(gs, "_traj3d_from_pdoc", lambda pdoc: (_ for _ in ()).throw(AssertionError("should use live traj3d")))

    fake_ctrl = [object()]
    fake_preshot = [object()]
    live_t30 = w["traj3d_30hz"]

    session.score_segment(
        0,
        tdoc={"tracks": [], "solve_window_sec": [0.0, 8.0]},
        pdoc={"frames": [], "window_sec": [0.0, 8.0]},
        cand_ts=[],
        cand_lists=[],
        maps=None,
        models=[],
        torch_device=torch.device("cpu"),
        ctrl_heads=fake_ctrl,
        pre_shot_heads=fake_preshot,
        traj3d_30hz=live_t30,
    )

    assert captured["traj3d_30hz"] is live_t30
    assert captured["ctrl_heads"] is fake_ctrl
    assert captured["pre_shot_heads"] is fake_preshot
    assert captured["i_anchor"] == captured["t_rec_est"] == 55
    assert captured["shooter_k"] == 0

    payload = session.finalize(visual=True, model_sha="abc123")
    assert payload["contract"] == "game_shots_v008"
    assert payload["provenance"]["pre_shot_head"] is True
    assert payload["provenance"]["pre_shot_head_version"] == "pre_shot_v001"
    assert isinstance(payload["provenance"]["pre_shot_head_sha256"], str)
    assert payload["summary"]["n_shots_covered"] == 1
    assert payload["summary"]["n_with_pass"] == 1
    assert payload["shots"][0]["passer_id"] == "200"
    assert payload["shots"][0]["crosses_royal_road"] is True

    rollback_payload = session.finalize(visual=True, model_sha="abc123", pre_shot_head=False)
    assert rollback_payload["provenance"]["pre_shot_head"] is False
    assert rollback_payload["provenance"]["pre_shot_head_version"] is None
    assert rollback_payload["provenance"]["pre_shot_head_sha256"] is None
