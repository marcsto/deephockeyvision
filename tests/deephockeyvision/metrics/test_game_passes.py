"""Unit tests for the full-game EntityPuck pass ledger (metrics.game_passes)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from deephockeyvision.metrics import game_passes as gp
from deephockeyvision.metrics.zones import GamePeriods


class _FakeClock:
    def lookup(self, t_v: float):
        return (100.0 + t_v, 1)


def _fake_game() -> GamePeriods:
    pbp = {
        "id": 2026020999,
        "homeTeam": {"abbrev": "MTL"},
        "awayTeam": {"abbrev": "BOS"},
        "plays": [
            {
                "periodDescriptor": {"number": 1, "periodType": "REG"},
                "timeInPeriod": "00:00",
                "homeTeamDefendingSide": "left",
                "typeDescKey": "faceoff",
            }
        ],
    }
    return GamePeriods.from_play_by_play(pbp)


def test_extract_segment_passes_geometry_zones_and_dedup():
    game = _fake_game()
    clock = _FakeClock()
    situations = [(0.0, "1551")]

    # Home defends LEFT, attacks RIGHT (blue lines at 900, 1500; goal line right at 2268)
    # 1) Breakout pass: p_10 (D-zone x=500, y=300) -> p_20 (N-zone x=1150, y=500)
    # 2) Self-pass duplicate tracklet: p_20 -> t_99 (same player_id=20) -> MUST BE IGNORED
    # 3) OZ Royal-Road + Slot pass: p_20 (x=1750, y=220) -> p_30 (x=2060, y=600)
    ep_doc = {
        "segment": 0,
        "frames": [
            {"t": 1.0, "owner_id": "p_10", "owner_prob": 0.90, "non_broadcast": False, "x": 500, "y": 300},
            {"t": 1.1, "owner_id": "p_10", "owner_prob": 0.88, "non_broadcast": False, "x": 510, "y": 300},
            {"t": 1.2, "owner_id": None, "owner_prob": 0.10, "non_broadcast": False, "x": 650, "y": 350},
            {"t": 1.3, "owner_id": None, "owner_prob": 0.10, "non_broadcast": False, "x": 800, "y": 400},
            {"t": 1.4, "owner_id": None, "owner_prob": 0.10, "non_broadcast": False, "x": 960, "y": 450},
            {"t": 1.5, "owner_id": None, "owner_prob": 0.10, "non_broadcast": False, "x": 1080, "y": 480},
            {"t": 1.6, "owner_id": "p_20", "owner_prob": 0.85, "non_broadcast": False, "x": 1150, "y": 500},
            {"t": 1.7, "owner_id": "p_20", "owner_prob": 0.82, "non_broadcast": False, "x": 1180, "y": 500},
            # Duplicate tracklet for same player_id 20
            {"t": 1.9, "owner_id": "t_99", "owner_prob": 0.80, "non_broadcast": False, "x": 1400, "y": 450},
            # Now OZ royal-road + slot pass from p_20 to p_30
            {"t": 3.0, "owner_id": "p_20", "owner_prob": 0.92, "non_broadcast": False, "x": 1750, "y": 220},
            {"t": 3.1, "owner_id": "p_20", "owner_prob": 0.90, "non_broadcast": False, "x": 1760, "y": 220},
            {"t": 3.2, "owner_id": None, "owner_prob": 0.05, "non_broadcast": False, "x": 1900, "y": 410},
            {"t": 3.3, "owner_id": None, "owner_prob": 0.05, "non_broadcast": False, "x": 2000, "y": 540},
            {"t": 3.4, "owner_id": "p_30", "owner_prob": 0.91, "non_broadcast": False, "x": 2060, "y": 600},
            {"t": 3.5, "owner_id": "p_30", "owner_prob": 0.89, "non_broadcast": False, "x": 2065, "y": 600},
        ],
    }
    tracks_doc = {
        "tracks": [
            {
                "track_id": 1,
                "team_side": "home",
                "identity": {"player_id": 10, "name": "Dman One", "sweater": 8},
                "frames": [{"t_sec": 1.0, "x": 500, "y": 300}, {"t_sec": 1.1, "x": 510, "y": 300}],
            },
            {
                "track_id": 2,
                "team_side": "home",
                "identity": {"player_id": 20, "name": "Center Two", "sweater": 14},
                "frames": [
                    {"t_sec": 1.6, "x": 1150, "y": 500},
                    {"t_sec": 1.7, "x": 1180, "y": 500},
                    {"t_sec": 3.0, "x": 1750, "y": 220},
                    {"t_sec": 3.1, "x": 1760, "y": 220},
                ],
            },
            {
                "track_id": 99,
                "team_side": "home",
                "identity": {"player_id": 20, "name": "Center Two", "sweater": 14},
                "frames": [{"t_sec": 1.9, "x": 1400, "y": 450}],
            },
            {
                "track_id": 3,
                "team_side": "home",
                "identity": {"player_id": 30, "name": "Winger Three", "sweater": 22},
                "frames": [{"t_sec": 3.4, "x": 2060, "y": 600}, {"t_sec": 3.5, "x": 2065, "y": 600}],
            },
        ]
    }
    poss_players = {
        "p_10": {"entity_id": "p_10", "player_id": 10, "name": "Dman One", "sweater": 8, "team": "MTL", "team_side": "home"},
        "p_20": {"entity_id": "p_20", "player_id": 20, "name": "Center Two", "sweater": 14, "team": "MTL", "team_side": "home"},
        "t_99": {"entity_id": "t_99", "player_id": 20, "name": "Center Two", "sweater": 14, "team": "MTL", "team_side": "home"},
        "p_30": {"entity_id": "p_30", "player_id": 30, "name": "Winger Three", "sweater": 22, "team": "MTL", "team_side": "home"},
    }

    passes = gp._extract_segment_passes(0, ep_doc, tracks_doc, poss_players, clock, game, situations)
    assert len(passes) == 2

    p0 = passes[0]
    assert p0["passer"]["player_id"] == 10
    assert p0["receiver"]["player_id"] == 20
    assert p0["origin_zone"] == "D" and p0["dest_zone"] == "N"
    assert p0["is_breakout"] is True
    assert p0["is_stretch_pass"] is True
    assert p0["strength_scope"] == "5v5"

    p1 = passes[1]
    assert p1["passer"]["player_id"] == 20
    assert p1["receiver"]["player_id"] == 30
    assert p1["origin_zone"] == "O" and p1["dest_zone"] == "O"
    assert p1["is_oz_pass"] is True
    assert p1["crosses_royal_road"] is True
    assert p1["is_cross_ice"] is True
    assert p1["to_slot"] is True
    assert p1["is_one_touch_recv"] is True

    players = gp._summarize_players(passes)
    by_pid = {r["player_id"]: r for r in players}
    assert by_pid[10]["breakout_passes"] == 1
    assert by_pid[20]["passes_received"] == 1 and by_pid[20]["royal_road_passes"] == 1 and by_pid[20]["slot_passes"] == 1
    assert by_pid[30]["slot_receptions"] == 1
