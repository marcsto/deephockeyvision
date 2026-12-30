"""Unit tests for neural all-play pass decoding and game_passes neural consumption."""
from __future__ import annotations

import numpy as np
import torch

from deephockeyvision.metrics.game_passes import _extract_neural_segment_passes
from deephockeyvision.metrics.zones import GamePeriods, PeriodInfo
from deephockeyvision.puck_entity.all_passes import (
    AllPassDecodeConfig,
    DEFAULT_ALL_PASS_CFG,
    decode_window_passes_pointer,
    nms_passes,
    propose_window_receptions,
)
from deephockeyvision.puck_entity.model import MAX_PLAYERS, PTR_LOOKBACK


class _StubPointerModel:
    """Minimal deterministic stub matching EntityPuckTransformer.score_pass_queries."""

    def __init__(self, target_map: dict[tuple[int, int], tuple[int, int, float]]) -> None:
        # (t_q, rec_slot) -> (dt_idx_0based, passer_slot, pass_prob)
        self.target_map = target_map

    def score_pass_queries(self, out, xy_t, pm_t, tm_t, queries, *, blend_stage1: bool = True):
        del out, xy_t, pm_t, tm_t, blend_stage1
        Q = int(queries.shape[0])
        D = 1 + PTR_LOOKBACK * MAX_PLAYERS
        logits = torch.full((Q, D), -20.0, dtype=torch.float32)
        valid = torch.zeros((Q, D), dtype=torch.bool)
        valid[:, 0] = True
        for qi in range(Q):
            tq = int(queries[qi, 1].item())
            rs = int(queries[qi, 2].item())
            if (tq, rs) in self.target_map:
                dt_idx, ps, prob = self.target_map[(tq, rs)]
                col = 1 + dt_idx * MAX_PLAYERS + ps
                logits[qi, 0] = 0.0
                logits[qi, col] = float(np.log(prob / max(1e-6, 1.0 - prob)))
                valid[qi, col] = True
            else:
                logits[qi, 0] = 5.0
        return logits, valid


def test_propose_receptions_pools_duplicate_pid_and_recovers_rec_peak():
    T, K = 20, 4
    own = np.zeros((T, MAX_PLAYERS + 1), dtype=np.float32)
    own[:, 0] = 0.9
    rec = np.zeros((T, MAX_PLAYERS), dtype=np.float32)
    pres = np.ones((T, MAX_PLAYERS), dtype=bool)
    is_g = np.zeros((MAX_PLAYERS,), dtype=bool)
    is_g[3] = True
    non_bc = np.zeros((T,), dtype=bool)
    pids = ["101", "101", "202", "999"] + [""] * (MAX_PLAYERS - 4)

    # Duplicate tracklets 0 and 1 share pid "101": each 0.30 -> pooled 0.60 > p_free(0.40) at t=5..7
    own[5:8, 0] = 0.40
    own[5:8, 1] = 0.30
    own[5:8, 2] = 0.30

    # Quick one-touch reception for pid "202" at t=12: own=0.25 (< 0.45), rec_prob=0.72 (>= 0.60)
    own[12, 0] = 0.75
    own[12, 3] = 0.25
    rec[12, 2] = 0.72

    # Goalie reception at t=15 should be skipped
    own[15:17, 0] = 0.10
    own[15:17, 4] = 0.90

    props = propose_window_receptions(own, rec, pres, is_g, non_bc, pids, K)
    assert any(t == 5 and pids[s] == "101" and src == "stint" for t, s, src in props)
    assert any(t == 12 and s == 2 and src == "rec" for t, s, src in props)
    assert not any(s == 3 for _t, s, _src in props)


def test_decode_masks_duplicate_pid_self_pass_and_respects_keep_range():
    T, K = 30, 3
    own = np.zeros((T, MAX_PLAYERS + 1), dtype=np.float32)
    own[:, 0] = 0.95
    rec = np.zeros((T, MAX_PLAYERS), dtype=np.float32)
    pres = np.zeros((T, MAX_PLAYERS), dtype=bool)
    pres[:, :K] = True
    team = np.full((MAX_PLAYERS,), -1, dtype=np.int8)
    team[:K] = 0
    is_g = np.zeros((MAX_PLAYERS,), dtype=bool)
    non_bc = np.zeros((T,), dtype=bool)
    pids = ["10", "10", "20"] + [""] * (MAX_PLAYERS - 3)
    pxy = np.zeros((T, MAX_PLAYERS, 2), dtype=np.float32)
    pxy[:, 0] = (1700.0, 300.0)
    pxy[:, 1] = (1705.0, 305.0)
    pxy[:, 2] = (1800.0, 720.0)  # crosses royal road in right OZ
    times = (np.arange(T, dtype=np.float32) * 0.1)

    # Stint 1: slot 1 ("10") at t=8 -> points to slot 0 ("10") at t=4 (SELF-PASS via split tracklet -> must be masked!)
    own[8:11, 0] = 0.2
    own[8:11, 2] = 0.8
    # Stint 2: slot 2 ("20") at t=20 -> points to slot 0 ("10") at t=14 (REAL royal-road pass!)
    own[20:24, 0] = 0.15
    own[20:24, 3] = 0.85

    win = {
        "T": T, "K_act": K, "player_ids": pids,
        "player_xy": pxy, "player_present": pres,
        "player_team": team, "player_is_goalie": is_g,
        "non_broadcast": non_bc,
    }
    stub = _StubPointerModel({
        (8, 1): (3, 0, 0.90),   # dt=4 frames -> t_rel=4, slot 0 (same pid "10")
        (20, 2): (5, 0, 0.88),  # dt=6 frames -> t_rel=14, slot 0 ("10")
    })

    passes_all = decode_window_passes_pointer(
        [stub], [{}], win, own, rec, times, torch.device("cpu"), cfg=DEFAULT_ALL_PASS_CFG
    )
    assert len(passes_all) == 1
    p = passes_all[0]
    assert p["passer_id"] == "10"
    assert p["receiver_id"] == "20"
    assert p["i_release"] == 14
    assert p["i_receive"] == 20
    assert p["crosses_royal_road"] is True
    assert p["is_cross_ice"] is True

    # Keep range excluding t=20 returns empty; keep range including t=20 offsets indices cleanly
    assert decode_window_passes_pointer(
        [stub], [{}], win, own, rec, times, torch.device("cpu"), keep_lo_local=0, keep_hi_local=15
    ) == []
    passes_off = decode_window_passes_pointer(
        [stub], [{}], win, own, rec, times, torch.device("cpu"),
        keep_lo_local=15, keep_hi_local=25, global_frame_offset=100,
    )
    assert len(passes_off) == 1
    assert passes_off[0]["i_release"] == 114
    assert passes_off[0]["i_receive"] == 120


def test_nms_passes_deduplicates_overlapping_and_keeps_distinct():
    ps = [
        {"team": "home", "receiver_id": "20", "t_release": 10.0, "t_receive": 10.6, "pass_prob": 0.85},
        {"team": "home", "receiver_id": "20", "t_release": 10.2, "t_receive": 10.7, "pass_prob": 0.70},
        {"team": "away", "receiver_id": "30", "t_release": 10.1, "t_receive": 10.6, "pass_prob": 0.75},
        {"team": "home", "receiver_id": "25", "t_release": 12.0, "t_receive": 12.7, "pass_prob": 0.80},
    ]
    kept = nms_passes(ps)
    assert len(kept) == 3
    assert [round(p["pass_prob"], 2) for p in kept] == [0.85, 0.75, 0.80]


def test_extract_neural_segment_passes_schema():
    class _StubClock:
        def lookup(self, t: float):
            return (120.0 + t, 1)

    game = GamePeriods(
        game_id="2026020999",
        game_type=2,
        home_abbrev="MTL",
        away_abbrev="BOS",
        periods={1: PeriodInfo(number=1, period_type="REG", length_sec=1200.0, start_sec=0.0, home_defending_side="left")},
    )
    tracks_doc = {
        "tracks": [
            {"track_id": 1, "team_side": "home", "identity": {"player_id": 8480018, "name": "Nick Suzuki", "sweater": 14, "team_side": "home", "is_goalie": False}, "frames": []},
            {"track_id": 2, "team_side": "home", "identity": {"player_id": 8481540, "name": "Cole Caufield", "sweater": 13, "team_side": "home", "is_goalie": False}, "frames": []},
        ]
    }
    ep_doc = {
        "passes": [
            {
                "passer_id": "8480018",
                "receiver_id": "8481540",
                "team": "home",
                "t_release": 10.0,
                "t_receive": 10.6,
                "flight_s": 0.6,
                "origin_player_xy": [1800.0, 260.0],
                "dest_player_xy": [2050.0, 620.0],
                "receiver_hold_s": 0.2,
                "is_one_timer_recv": True,
                "pass_prob": 0.91,
                "passer_mass": 0.87,
                "pointer_peak_prob": 0.42,
            }
        ]
    }
    rows = _extract_neural_segment_passes(3, ep_doc, tracks_doc, {}, _StubClock(), game, [(0.0, "1551")])
    assert len(rows) == 1
    r = rows[0]
    assert r["team"] == "MTL"
    assert r["passer"]["name"] == "Nick Suzuki"
    assert r["receiver"]["name"] == "Cole Caufield"
    assert r["is_oz_pass"] is True
    assert r["crosses_royal_road"] is True
    assert r["to_slot"] is True
    assert r["is_one_touch_recv"] is True
    assert r["decoder"] == "pointer"
    assert r["confidence"] == 0.91


def test_build_game_passes_defaults_neural_and_falls_back_on_legacy(tmp_path, monkeypatch):
    import json
    from deephockeyvision.metrics import game_passes as gp

    game_id = "2026020999"
    gdir = tmp_path / game_id
    (gdir / "entity_puck").mkdir(parents=True)
    (gdir / "tracks").mkdir(parents=True)
    (gdir / "metrics").mkdir(parents=True)

    pbp = {
        "id": int(game_id),
        "gameType": 2,
        "homeTeam": {"abbrev": "MTL"},
        "awayTeam": {"abbrev": "BOS"},
        "plays": [
            {
                "periodDescriptor": {"number": 1, "periodType": "REG"},
                "timeInPeriod": "00:00",
                "sortOrder": 1,
                "homeTeamDefendingSide": "left",
                "typeDescKey": "faceoff",
                "situationCode": "1551",
            }
        ],
    }

    class _StubClock:
        def lookup(self, t: float):
            return (120.0 + t, 1)

    monkeypatch.setattr(gp, "load_play_by_play", lambda *a, **k: pbp)
    monkeypatch.setattr(gp, "build_game_clock", lambda *a, **k: _StubClock())

    tracks_doc = {
        "tracks": [
            {
                "track_id": 1, "team_side": "home",
                "identity": {"player_id": 10, "name": "Passer One", "sweater": 14, "team_side": "home", "is_goalie": False},
                "frames": [{"t_sec": 1.0, "x": 1750.0, "y": 240.0}, {"t_sec": 1.1, "x": 1760.0, "y": 240.0}],
            },
            {
                "track_id": 2, "team_side": "home",
                "identity": {"player_id": 20, "name": "Receiver Two", "sweater": 13, "team_side": "home", "is_goalie": False},
                "frames": [{"t_sec": 1.6, "x": 2050.0, "y": 620.0}, {"t_sec": 1.7, "x": 2055.0, "y": 620.0}],
            },
        ]
    }
    (gdir / "tracks" / f"{game_id}_seg0000.tracks.json").write_text(json.dumps(tracks_doc), encoding="utf-8")
    (gdir / "metrics" / "game_possession.json").write_text(json.dumps({
        "contract": "game_possession_v015",
        "entity_puck": {"version": "entity_puck_p7_v001", "model_sha256": "abc123", "visual": True},
        "players": [
            {"entity_id": "p_10", "player_id": 10, "name": "Passer One", "sweater": 14, "team": "MTL", "team_side": "home"},
            {"entity_id": "p_20", "player_id": 20, "name": "Receiver Two", "sweater": 13, "team": "MTL", "team_side": "home"},
        ],
    }), encoding="utf-8")

    # Segment 0 with neural "passes" list (no heuristic frames -> only pointer finds pass)
    seg_neural = {
        "contract": "entity_puck_segment_v002",
        "segment": 0,
        "provenance": {"model_version": "entity_puck_p7_v001", "model_sha256": "abc123", "visual": True, "neural_passes": True, "pass_decoder": "pointer"},
        "frames": [],
        "passes": [
            {
                "passer_id": "10", "receiver_id": "20", "team": "home",
                "t_release": 1.1, "t_receive": 1.6, "flight_s": 0.5,
                "origin_player_xy": [1760.0, 240.0], "dest_player_xy": [2050.0, 620.0],
                "receiver_hold_s": 0.2, "is_one_timer_recv": True,
                "pass_prob": 0.88, "passer_mass": 0.85, "pointer_peak_prob": 0.44,
            }
        ],
    }
    (gdir / "entity_puck" / f"{game_id}_seg0000.json").write_text(json.dumps(seg_neural), encoding="utf-8")

    doc = gp.build_game_passes(game_id, 2026, tmp_path, game_dir=gdir)
    assert doc["contract"] == "game_passes_v003"
    assert doc["provenance"]["decoder"] == "pointer"
    assert doc["provenance"]["use_neural_passes"] is True
    assert doc["provenance"]["neural_segments"] == 1
    assert doc["provenance"]["heuristic_segments"] == 0
    assert doc["provenance"]["decoder_params"]["tau_pass"] == DEFAULT_ALL_PASS_CFG.tau_pass
    assert doc["summary"]["n_passes"] == 1
    assert doc["passes"][0]["decoder"] == "pointer"

    # Explicit rollback (use_neural_passes=False) uses heuristic path
    doc_rb = gp.build_game_passes(game_id, 2026, tmp_path, game_dir=gdir, use_neural_passes=False)
    assert doc_rb["contract"] == "game_passes_v003"
    assert doc_rb["provenance"]["decoder"] == "heuristic"
    assert doc_rb["provenance"]["use_neural_passes"] is False
    assert doc_rb["provenance"]["decoder_params"] is None
    assert doc_rb["summary"]["n_passes"] == 0

    # Legacy segment without "passes" key falls back cleanly to heuristic under default use_neural_passes=True
    seg_legacy = {
        "contract": "entity_puck_segment_v001",
        "segment": 0,
        "provenance": {"model_version": "entity_puck_p7_v001", "model_sha256": "abc123", "visual": True},
        "frames": [
            {"t": 1.0, "owner_id": "p_10", "owner_prob": 0.9, "non_broadcast": False, "x": 1750.0, "y": 240.0},
            {"t": 1.1, "owner_id": "p_10", "owner_prob": 0.9, "non_broadcast": False, "x": 1760.0, "y": 240.0},
            {"t": 1.6, "owner_id": "p_20", "owner_prob": 0.9, "non_broadcast": False, "x": 2050.0, "y": 620.0},
            {"t": 1.7, "owner_id": "p_20", "owner_prob": 0.9, "non_broadcast": False, "x": 2055.0, "y": 620.0},
        ],
    }
    (gdir / "entity_puck" / f"{game_id}_seg0000.json").write_text(json.dumps(seg_legacy), encoding="utf-8")
    doc_fb = gp.build_game_passes(game_id, 2026, tmp_path, game_dir=gdir)
    assert doc_fb["contract"] == "game_passes_v003"
    assert doc_fb["provenance"]["decoder"] == "heuristic"
    assert doc_fb["provenance"]["neural_segments"] == 0
    assert doc_fb["provenance"]["heuristic_segments"] == 1
    assert doc_fb["summary"]["n_passes"] == 1


def test_game_possession_persists_neural_passes_to_entity_puck_segment(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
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

    captured: dict[str, object] = {}
    stub_pass = {
        "passer_id": "10", "receiver_id": "20", "team": "home",
        "t_release": 10.2, "t_receive": 10.7, "flight_s": 0.5,
        "origin_player_xy": [1750.0, 240.0], "dest_player_xy": [2050.0, 620.0],
        "pass_prob": 0.90, "passer_mass": 0.85, "pointer_peak_prob": 0.45,
    }

    def _fake_infer(**kwargs):
        captured["decode_passes"] = kwargs.get("decode_passes")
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
            "passes": [stub_pass],
        }

    dummy_model = SimpleNamespace(cfg=SimpleNamespace(grid_feedback=True))
    monkeypatch.setattr(ep_runtime, "load_production_models", lambda device, visual=True: ([dummy_model], torch.device("cpu")))
    monkeypatch.setattr(ep_runtime, "load_production_traj3d_models", lambda device: [])
    monkeypatch.setattr(ep_runtime, "load_production_airborne_models", lambda device: [])
    monkeypatch.setattr(ep_runtime, "load_production_ctrl_heads", lambda device: [])
    monkeypatch.setattr(ep_runtime, "production_model_sha256", lambda visual=True: "sha_test")
    monkeypatch.setattr(ep_runtime, "production_version", lambda visual=True: "entity_puck_p7_v001")
    monkeypatch.setattr(ep_runtime, "infer_segment_tiled", _fake_infer)

    payload = gp.build_game_possession(
        game_id, 2026, tmp_path, game_dir=gdir,
        occupancy_dir=gdir / "occupancy_inferred",
        entity_puck=True, visual=False, device="cpu",
    )
    assert captured["decode_passes"] is True
    assert payload["contract"] == "game_possession_v015"
    assert payload["entity_puck"]["neural_passes"] is True
    assert payload["entity_puck"]["neural_pass_segments"] == 1

    seg_doc = json.loads((gdir / "entity_puck" / f"{game_id}_seg0000.json").read_text(encoding="utf-8"))
    assert seg_doc["contract"] == "entity_puck_segment_v003"
    assert seg_doc["provenance"]["neural_passes"] is True
    assert seg_doc["provenance"]["pass_decoder"] == "pointer"
    assert seg_doc["passes"] == [stub_pass]
