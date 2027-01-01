"""Game bundle builder: PBP normalization, clock inverse map, team totals."""

from __future__ import annotations

import json

from deephockeyvision.metrics.gamedata import GameClockIndex, VideoGameClock, game_clock_runs
from deephockeyvision.metrics.game_report import (
    add_on_ice_goals,
    build_bundle,
    build_roster,
    goal_rows,
    normalize_plays,
    parse_time_in_period,
    penalty_rows,
    shifts_on_ice,
    shot_distance_ft,
    situation_strength,
    team_totals,
)
from deephockeyvision.metrics.zones import GamePeriods


def _play(event_id, period, tip, kind, owner=None, sort=None, period_type="REG", **details):
    play = {
        "eventId": event_id, "sortOrder": sort or event_id,
        "periodDescriptor": {"number": period, "periodType": period_type},
        "timeInPeriod": tip, "situationCode": details.pop("situationCode", "1551"),
        "homeTeamDefendingSide": "right" if period % 2 else "left",
        "typeDescKey": kind,
    }
    if owner is not None or details:
        play["details"] = {"eventOwnerTeamId": owner, **details}
    return play


def _pbp():
    return {
        "id": 2025030315, "gameType": 3, "season": 20252026, "gameDate": "2026-05-29",
        "homeTeam": {"id": 12, "abbrev": "CAR", "score": 2, "sog": 3, "commonName": {"default": "Hurricanes"}},
        "awayTeam": {"id": 8, "abbrev": "MTL", "score": 1, "sog": 2, "commonName": {"default": "Canadiens"}},
        "rosterSpots": [
            {"teamId": 12, "playerId": 1, "firstName": {"default": "Taylor"}, "lastName": {"default": "Hall"}, "sweaterNumber": 71, "positionCode": "L"},
            {"teamId": 12, "playerId": 2, "firstName": {"default": "Jordan"}, "lastName": {"default": "Staal"}, "sweaterNumber": 11, "positionCode": "C"},
            {"teamId": 8, "playerId": 3, "firstName": {"default": "Nick"}, "lastName": {"default": "Suzuki"}, "sweaterNumber": 14, "positionCode": "C"},
            {"teamId": 8, "playerId": 4, "firstName": {"default": "Jakub"}, "lastName": {"default": "Dobes"}, "sweaterNumber": 75, "positionCode": "G"},
        ],
        "plays": [
            _play(1, 1, "00:00", "period-start"),
            _play(2, 1, "00:00", "faceoff", 8, winningPlayerId=3, losingPlayerId=2, xCoord=0, yCoord=0, zoneCode="N"),
            _play(3, 1, "01:00", "shot-on-goal", 12, shootingPlayerId=1, goalieInNetId=4, xCoord=-70, yCoord=10, zoneCode="O", shotType="wrist"),
            _play(4, 1, "02:00", "blocked-shot", 8, shootingPlayerId=3, blockingPlayerId=2, xCoord=80, yCoord=0, zoneCode="D"),
            _play(5, 1, "03:00", "penalty", 8, committedByPlayerId=3, drawnByPlayerId=1, typeCode="MIN", descKey="tripping", duration=2, situationCode="1451"),
            _play(6, 1, "04:00", "goal", 12, scoringPlayerId=1, assist1PlayerId=2, goalieInNetId=4, xCoord=-85, yCoord=2, zoneCode="O", shotType="snap", homeScore=1, awayScore=0, situationCode="1451"),
            _play(7, 1, "10:00", "missed-shot", 8, shootingPlayerId=3, reason="wide", xCoord=60, yCoord=5, zoneCode="O"),
            _play(8, 1, "20:00", "period-end"),
            _play(9, 2, "05:00", "goal", 8, scoringPlayerId=3, goalieInNetId=None, xCoord=80, yCoord=0, zoneCode="O", homeScore=1, awayScore=1),
            _play(10, 3, "19:00", "goal", 12, scoringPlayerId=2, xCoord=-89, yCoord=0, zoneCode="O", homeScore=2, awayScore=1, situationCode="0651"),
            _play(11, 3, "20:00", "game-end"),
        ],
    }


def _clock_rows():
    # period 1: video 100.. -> game 0..; clock frozen 120s at game 3 (penalty stoppage) -> faceoff drop at video 140
    rows = [(100 + i, 1, i) for i in range(0, 181)]  # 0..180 s
    rows += [(281 + i, 1, 180) for i in range(20)]   # frozen at 03:00 during the stoppage
    rows += [(301 + i, 1, 180 + i) for i in range(1, 1021)]
    rows += [(2000 + i, 2, 1200 + i) for i in range(0, 1201)]
    rows += [(4000 + i, 3, 2400 + i) for i in range(0, 1201)]
    return rows


def test_parse_time_and_strength():
    assert parse_time_in_period("09:17") == 557
    assert parse_time_in_period(None) is None
    assert situation_strength("1551", "home")["label"] == "EV"
    assert situation_strength("1451", "home")["label"] == "PP"
    assert situation_strength("1451", "away")["label"] == "SH"
    en = situation_strength("0651", "home")
    # 6-on-5 with the goalie pulled is even strength for both teams: the sixth
    # skater is the extra attacker, not a man advantage
    assert en["empty_net_for"] == "away" and en["label"] == "EV" and en["extra_attacker"] is False
    assert situation_strength("0651", "away")["label"] == "EV"
    assert situation_strength("0651", "away")["extra_attacker"] is True
    # a real power play with the goalie pulled as well stays a power play
    assert situation_strength("0641", "away")["label"] == "PP"
    assert situation_strength("0641", "home")["label"] == "SH"
    assert situation_strength("1541", "home")["skaters"] == "4v5"


def test_shot_distance_uses_attacked_net():
    assert shot_distance_ft(-85, 0, "left") == 4.0
    assert shot_distance_ft(80, 0, "right") == 9.0
    assert shot_distance_ft(None, 0, "left") is None


def test_clock_index_first_vs_last_rule():
    idx = GameClockIndex(_clock_rows())
    # a stoppage: the clock reached 03:00 at video 280, stayed until 300
    first, err = idx.video_time(1, 180, kind="first")
    last, _ = idx.video_time(1, 180, kind="last")
    assert first == 280.0 and err == 0.0
    assert last == 300.0
    # nearest-second fallback shifts by the miss
    assert idx.video_time(2, 1200.4)[0] == 2000.0
    assert idx.video_time(4, 3700) is None
    runs = game_clock_runs(VideoGameClock.from_rows(_clock_rows()))
    assert [r["period"] for r in runs] == [1, 1, 2, 3]
    assert runs[0]["v0"] == 100 and runs[0]["g1"] == 180


def test_normalize_plays_stamps_video_and_roles():
    pbp = _pbp()
    game = GamePeriods.from_play_by_play(pbp)
    roster = build_roster(pbp, None)
    plays = normalize_plays(pbp, game, roster, GameClockIndex(_clock_rows()))
    by_id = {p["event_id"]: p for p in plays}
    assert by_id[3]["team"] == "CAR" and by_id[3]["side"] == "home"
    assert by_id[3]["video_time_sec"] == 160.0          # 01:00 -> video 160
    assert by_id[5]["video_time_sec"] == 280.0          # penalty at the freeze
    assert by_id[6]["strength"]["label"] == "PP"
    assert by_id[6]["desc"].startswith("GOAL CAR — T. Hall (J. Staal)")
    assert by_id[6]["shot_distance_ft"] == 4.5          # home attacks left in P1
    assert {p["role"] for p in by_id[6]["players"]} == {"scorer", "assist1", "goalie"}
    assert by_id[9]["game_sec"] == 1500 and by_id[9]["video_time_sec"] == 2300.0


def test_team_totals_and_pp_bookkeeping():
    pbp = _pbp()
    game = GamePeriods.from_play_by_play(pbp)
    roster = build_roster(pbp, None)
    plays = normalize_plays(pbp, game, roster, None)
    tot = team_totals(plays, pbp, None, roster)
    h, a = tot["home"], tot["away"]
    assert h["goals"] == 2 and a["goals"] == 1
    assert h["sog"] == 3 and a["sog"] == 1
    # blocked shot: MTL attempted, CAR blocked
    assert a["blocked_for"] == 1 and h["blocks"] == 1
    assert a["attempts"] == 3 and h["attempts"] == 3
    assert h["pp_opps"] == 1 and h["pp_goals"] == 1 and h["pp_pct"] == 1.0
    # the empty-net goal against six attackers is not a short-handed goal
    assert h.get("sh_goals", 0) == 0 and h["en_goals"] == 1 and a.get("pp_goals", 0) == 0
    assert a["pim"] == 2 and a["faceoff_wins"] == 1 and h["faceoff_pct"] == 0.0
    assert h["corsi_pct"] == 0.5
    assert h["per_period"]["1"]["goals"] == 1 and h["per_period"]["3"]["goals"] == 1


def test_team_totals_count_overtime_but_exclude_shootout_attempts():
    pbp = _pbp()
    pbp["gameType"] = 2
    pbp["plays"] = [
        _play(1, 1, "01:00", "goal", 12),
        _play(2, 2, "02:00", "goal", 8),
        _play(3, 3, "03:00", "shot-on-goal", 12),
        _play(4, 3, "04:00", "shot-on-goal", 8),
        _play(5, 4, "01:00", "shot-on-goal", 12, period_type="OT", situationCode="1331"),
        _play(6, 5, "00:00", "missed-shot", 8, period_type="SO"),
        _play(7, 5, "00:00", "goal", 12, period_type="SO"),
        _play(8, 5, "00:00", "shot-on-goal", 8, period_type="SO"),
    ]
    plays = normalize_plays(pbp, GamePeriods.from_play_by_play(pbp), {}, None)
    totals = team_totals(plays, pbp, None, {})
    assert [p["event_id"] for p in plays if p["period_type"] == "SO"] == [6, 7, 8]
    h, a = totals["home"], totals["away"]
    assert h["score"] == 2 and h["goals"] == 1
    assert h["shooting_pct"] == 0.333
    assert h["sog"] == h["sog_official"] == h["attempts"] == h["fenwick"] == 3
    assert a["sog"] == a["sog_official"] == a["attempts"] == a["fenwick"] == 2
    assert h["corsi_pct"] == h["fenwick_pct"] == 0.6
    assert h["per_period"]["4"]["sog"] == 1
    assert "5" not in h["per_period"] and "5" not in a["per_period"]


def test_four_on_four_goal_during_coincidental_minors_is_even_strength():
    pbp = _pbp()
    pbp["plays"] = [
        _play(1, 1, "03:00", "penalty", 8, typeCode="MIN", duration=2),
        _play(2, 1, "03:00", "penalty", 12, typeCode="MIN", duration=2),
        _play(3, 1, "03:30", "goal", 12, situationCode="1441"),
    ]
    plays = normalize_plays(pbp, GamePeriods.from_play_by_play(pbp), {}, None)
    home = team_totals(plays, pbp, None, {})["home"]
    assert home["goals"] == 1 and home.get("pp_goals", 0) == 0 and home["pp_opps"] == 0
    pens = penalty_rows(plays)
    assert len(pens) == 2
    assert all(p["pp_goal_against"] is False and p["pp_goal_at"] is None for p in pens)


def test_coincidental_minors_plus_additional_minor_attributes_only_extra_penalty():
    pbp = _pbp()
    pbp["plays"] = [
        _play(1, 1, "03:00", "penalty", 12, typeCode="MIN", duration=2, descKey="tripping"),
        _play(2, 1, "03:00", "penalty", 8, typeCode="MIN", duration=2, descKey="embellishment"),
        _play(3, 1, "03:15", "penalty", 8, typeCode="MIN", duration=2, descKey="interference"),
        _play(4, 1, "03:30", "goal", 12, situationCode="1341"),
    ]
    plays = normalize_plays(pbp, GamePeriods.from_play_by_play(pbp), {}, None)
    pens = {p["event_id"]: p for p in penalty_rows(plays)}
    assert pens[1]["pp_goal_against"] is False and pens[1]["pp_goal_at"] is None
    assert pens[2]["pp_goal_against"] is False and pens[2]["pp_goal_at"] is None
    assert pens[3]["pp_goal_against"] is True and pens[3]["pp_goal_at"] == "03:30"


def test_coincidental_fighting_majors_and_asymmetric_scrum_attribution():
    pbp = _pbp()
    pbp["plays"] = [
        # Coincidental fighting majors + extra minor at the same timestamp
        _play(1, 1, "09:34", "penalty", 8, typeCode="MIN", duration=2, descKey="roughing"),
        _play(2, 1, "09:34", "penalty", 12, typeCode="MAJ", duration=5, descKey="fighting"),
        _play(3, 1, "09:34", "penalty", 8, typeCode="MAJ", duration=5, descKey="fighting"),
        _play(4, 1, "09:45", "goal", 12, situationCode="1451"),
        # Asymmetric scrum: identical roughing pair cancels, leaving interference-goalkeeper
        _play(5, 2, "05:00", "penalty", 12, typeCode="MIN", duration=2, descKey="roughing"),
        _play(6, 2, "05:00", "penalty", 8, typeCode="MIN", duration=2, descKey="interference-goalkeeper"),
        _play(7, 2, "05:00", "penalty", 8, typeCode="MIN", duration=2, descKey="roughing"),
        _play(8, 2, "05:30", "goal", 12, situationCode="1451"),
    ]
    plays = normalize_plays(pbp, GamePeriods.from_play_by_play(pbp), {}, None)
    pens = {p["event_id"]: p for p in penalty_rows(plays)}
    assert pens[1]["pp_goal_against"] is True and pens[1]["pp_goal_at"] == "09:45"
    assert pens[2]["pp_goal_against"] is False and pens[3]["pp_goal_against"] is False
    assert pens[5]["pp_goal_against"] is False and pens[7]["pp_goal_against"] is False
    assert pens[6]["pp_goal_against"] is True and pens[6]["pp_goal_at"] == "05:30"


def test_late_ot_minor_followed_by_shootout_goal_is_not_pp_goal_against():
    pbp = _pbp()
    pbp["gameType"] = 2
    pbp["plays"] = [
        _play(1, 1, "00:00", "period-start"),
        _play(2, 2, "00:00", "period-start"),
        _play(3, 3, "00:00", "period-start"),
        _play(4, 4, "03:30", "penalty", 8, typeCode="MIN", duration=2, period_type="OT", situationCode="1331"),
        # Give the shootout goal a PP-looking situation code to exercise the SO guard directly
        _play(5, 5, "00:00", "goal", 12, period_type="SO", situationCode="1451"),
    ]
    plays = normalize_plays(pbp, GamePeriods.from_play_by_play(pbp), {}, None)
    pens = penalty_rows(plays)
    assert len(pens) == 1
    assert pens[0]["pp_goal_against"] is False and pens[0]["pp_goal_at"] is None


def test_penalty_rows_eligibility_for_types_strengths_and_cross_period():
    pbp = _pbp()
    pbp["plays"] = [
        # Non-PP types (MIS/GAM/PS) never take PP attribution even when a PP goal follows
        _play(1, 1, "02:00", "penalty", 8, typeCode="MIS", duration=10, descKey="misconduct"),
        _play(2, 1, "02:00", "penalty", 8, typeCode="GAM", duration=10, descKey="game-misconduct"),
        _play(3, 1, "02:00", "penalty", 8, typeCode="PS", duration=0, descKey="ps-tripping"),
        _play(4, 1, "02:00", "penalty", 8, typeCode="BEN", duration=2, descKey="too-many-men-on-the-ice"),
        _play(5, 1, "02:30", "goal", 12, situationCode="1451"),
        # Major penalty receives PP attribution, but not for an empty-net EV or SH goal
        _play(6, 1, "10:00", "penalty", 8, typeCode="MAJ", duration=5, descKey="boarding"),
        _play(7, 1, "10:30", "goal", 12, situationCode="0651"),
        _play(8, 1, "11:00", "goal", 12, situationCode="1541"),
        _play(9, 1, "11:30", "goal", 12, situationCode="1451"),
        # Cross-period minor carries into period 2
        _play(10, 1, "19:00", "penalty", 8, typeCode="MIN", duration=2, descKey="hooking"),
        _play(11, 2, "00:30", "goal", 12, situationCode="1451"),
    ]
    plays = normalize_plays(pbp, GamePeriods.from_play_by_play(pbp), {}, None)
    pens = {p["event_id"]: p for p in penalty_rows(plays)}
    assert all(pens[eid]["pp_goal_against"] is False for eid in (1, 2, 3))
    assert pens[4]["pp_goal_against"] is True and pens[4]["pp_goal_at"] == "02:30"
    assert pens[6]["pp_goal_against"] is True and pens[6]["pp_goal_at"] == "11:30"
    assert pens[10]["pp_goal_against"] is True and pens[10]["pp_goal_at"] == "00:30"


def test_scoreless_shootout_build_bundle_and_playoff_double_ot(tmp_path):
    # 0-0 regulation/OT game decided in shootout; official SOG differs from computed SOG
    pbp = _pbp()
    pbp["gameType"] = 2
    pbp["gameState"] = "OFF"
    pbp["homeTeam"]["score"], pbp["homeTeam"]["sog"] = 1, 25
    pbp["awayTeam"]["score"], pbp["awayTeam"]["sog"] = 0, 20
    pbp["plays"] = [
        _play(1, 1, "05:00", "shot-on-goal", 12, shootingPlayerId=1),
        _play(2, 2, "05:00", "shot-on-goal", 8, shootingPlayerId=3),
        _play(3, 3, "05:00", "shot-on-goal", 12, shootingPlayerId=1),
        _play(4, 4, "02:00", "shot-on-goal", 8, period_type="OT", situationCode="1331", shootingPlayerId=3),
        _play(5, 5, "00:00", "goal", 12, period_type="SO", situationCode="1010", scoringPlayerId=1),
        _play(6, 5, "00:00", "shot-on-goal", 8, period_type="SO", situationCode="0101", shootingPlayerId=3),
    ]
    bundle = build_bundle("2025029999", 2025, tmp_path, game_dir=tmp_path / "g",
                          feeds={"pbp": pbp, "boxscore": None, "shifts": None})
    assert bundle["game"]["winner"] == "home"
    assert len(bundle["goals"]) == 1 and bundle["goals"][0]["period_type"] == "SO"
    h, a = bundle["team_stats"]["home"], bundle["team_stats"]["away"]
    assert h["score"] == 1 and h.get("goals", 0) == 0 and h["shooting_pct"] == 0.0
    assert h["sog"] == 2 and h["sog_official"] == 25
    assert a["score"] == 0 and a.get("goals", 0) == 0 and a["sog"] == 2 and a["sog_official"] == 20
    assert "5" not in h["per_period"] and "5" not in a["per_period"]

    # Playoff period 5 (2OT) is NOT a shootout and must be counted
    po = _pbp()
    po["gameType"] = 3
    po["plays"] = [
        _play(1, 1, "00:00", "period-start"),
        _play(2, 2, "00:00", "period-start"),
        _play(3, 3, "00:00", "period-start"),
        _play(4, 4, "00:00", "period-start", period_type="OT"),
        _play(5, 5, "03:15", "goal", 12, period_type="OT"),
    ]
    po_plays = normalize_plays(po, GamePeriods.from_play_by_play(po), {}, None)
    po_home = team_totals(po_plays, po, None, {})["home"]
    assert po_home["goals"] == 1 and po_home["sog"] == 1
    assert po_home["per_period"]["5"]["goals"] == 1


def test_products_stage_version_1_2_0_minor_compatibility():
    from deephockeyvision.tracking import stage_versions

    assert stage_versions.parts(stage_versions.current("products")) >= (1, 2, 0)
    for prior in ("1.0.0", "1.1.0"):
        cmp = stage_versions.compare("products", prior, (), ())
        assert cmp.status == "COMPATIBLE" and cmp.usable


def test_goals_penalties_and_on_ice():
    pbp = _pbp()
    game = GamePeriods.from_play_by_play(pbp)
    roster = build_roster(pbp, None)
    plays = normalize_plays(pbp, game, roster, None)
    shifts = {"data": [
        {"typeCode": 517, "period": 1, "startTime": "03:30", "endTime": "04:30", "playerId": 1},
        {"typeCode": 517, "period": 1, "startTime": "04:00", "endTime": "05:00", "playerId": 2},  # starts AT the goal -> not on
        {"typeCode": 517, "period": 1, "startTime": "00:00", "endTime": "20:00", "playerId": 4},
        {"typeCode": 505, "period": 1, "startTime": "04:00", "endTime": "04:00", "playerId": 1},  # goal row, ignored
    ]}
    goals = goal_rows(plays, roster, shifts_on_ice(shifts, roster))
    assert [g["scorer"]["name"] for g in goals] == ["T. Hall", "N. Suzuki", "J. Staal"]
    assert goals[0]["score_after"] == {"home": 1, "away": 0}
    assert sorted(p["id"] for p in goals[0]["on_ice"]) == [1, 4]
    pens = penalty_rows(plays)
    assert len(pens) == 1
    assert pens[0]["infraction"] == "tripping" and pens[0]["pp_goal_against"] is True
    assert pens[0]["pp_goal_at"] == "04:00"


def test_on_ice_goals_split_plus_minus():
    pbp = _pbp()
    game = GamePeriods.from_play_by_play(pbp)
    roster = build_roster(pbp, None)
    plays = normalize_plays(pbp, game, roster, None)
    shifts = {"data": [
        {"typeCode": 517, "period": 1, "startTime": "03:30", "endTime": "04:30", "playerId": 1},  # PP goal for
        {"typeCode": 517, "period": 1, "startTime": "00:00", "endTime": "20:00", "playerId": 3},  # PP goal against
        {"typeCode": 517, "period": 2, "startTime": "04:00", "endTime": "06:00", "playerId": 1},  # even goal against
        {"typeCode": 517, "period": 2, "startTime": "04:00", "endTime": "06:00", "playerId": 3},  # even goal for
        {"typeCode": 517, "period": 3, "startTime": "18:00", "endTime": "20:00", "playerId": 2},  # empty-net goal for
    ]}
    goals = goal_rows(plays, roster, shifts_on_ice(shifts, roster))
    players = {"home": [{"playerId": 1}, {"playerId": 2}], "away": [{"playerId": 3}, {"playerId": 4}]}
    add_on_ice_goals(players, goals)
    hall, staal = players["home"]
    suzuki, dobes = players["away"]
    assert (hall["on_ice_gf"], hall["on_ice_ga"], hall["pm_gf"], hall["pm_ga"]) == (1, 1, 0, 1)
    assert (staal["on_ice_gf"], staal["on_ice_ga"], staal["pm_gf"], staal["pm_ga"]) == (1, 0, 1, 0)
    assert (suzuki["on_ice_gf"], suzuki["on_ice_ga"], suzuki["pm_gf"], suzuki["pm_ga"]) == (1, 1, 1, 0)
    assert dobes["on_ice_gf"] == 0 and dobes["on_ice_ga"] == 0
    # no shift chart: nothing is stamped rather than a column of zeros
    bare = {"home": [{"playerId": 1}], "away": []}
    add_on_ice_goals(bare, goal_rows(plays, roster, shifts_on_ice(None, roster)))
    assert "on_ice_gf" not in bare["home"][0]


def test_roster_names(tmp_path):
    roster = build_roster(_pbp(), None)
    assert roster["1"]["name"] == "T. Hall" and roster["1"]["team"] == "CAR" and roster["1"]["side"] == "home"
    assert json.dumps(roster)  # serializable


def test_bundle_from_documents_given_directly(tmp_path):
    """A game still being played has no stored files: its documents are handed in, and nothing is written."""
    pbp = _pbp()
    pbp.update({"id": 2025039999, "gameState": "LIVE", "periodDescriptor": {"number": 3},
                "clock": {"timeRemaining": "01:00", "running": True, "inIntermission": False}})
    bundle = build_bundle("2025039999", 2025, tmp_path, game_dir=tmp_path / "game",
                          feeds={"pbp": pbp, "boxscore": None, "shifts": None})
    game = bundle["game"]
    assert game["state"] == "LIVE" and game["final"] is False and game["winner"] == "home"     # the team in front
    assert game["clock"] == {"period": 3, "time_remaining": "01:00", "running": True, "intermission": False}
    assert len(bundle["goals"]) == 3 and len(bundle["plays"]) == 11
    assert bundle["video"]["exists"] is False and not any(bundle["deep"]["available"].values())
    assert not list(tmp_path.rglob("*"))
    pbp["gameState"] = "OFF"
    assert build_bundle("2025039999", 2025, tmp_path, game_dir=tmp_path / "game",
                        feeds={"pbp": pbp, "boxscore": None, "shifts": None})["game"]["final"] is True


def test_deep_block_preserves_entry_exit_actors_self_entry_and_passes(tmp_path):
    from deephockeyvision.metrics.game_report import deep_block

    pbp = _pbp()
    game = GamePeriods.from_play_by_play(pbp)
    mdir = tmp_path / "metrics"
    mdir.mkdir(parents=True)
    (mdir / "puck_zone_entries.json").write_text(json.dumps({
        "contract": "puck_zone_entries_v003",
        "entries": [
            {
                "event_id": "e1", "period": 1, "game_time_sec": 65.0, "video_time_sec": 165.0,
                "team": "CAR", "team_side": "home", "type": "C", "strength_scope": "5v5",
                "semantic_status": "attacking_entry",
                "actor": {"player_id": 1, "name": "Taylor Hall", "sweater": 71, "team": "CAR", "team_side": "home"},
            },
            {
                "event_id": "e2", "period": 1, "game_time_sec": 80.0, "video_time_sec": 180.0,
                "team": "CAR", "team_side": "home", "type": "C", "strength_scope": "5v5",
                "semantic_status": "self_entry",
                "actor": {"player_id": 2, "name": "Jordan Staal", "sweater": 11, "team": "CAR", "team_side": "home"},
            },
        ],
    }), encoding="utf-8")
    (mdir / "puck_zone_exits.json").write_text(json.dumps({
        "contract": "puck_zone_exits_v003",
        "exits": [
            {
                "event_id": "x1", "period": 1, "game_time_sec": 55.0, "video_time_sec": 155.0,
                "team": "CAR", "team_side": "home", "type": "carry", "strength_scope": "5v5",
                "semantic_status": "defensive_exit",
                "actor": {"player_id": 1, "name": "Taylor Hall", "sweater": 71, "team": "CAR", "team_side": "home"},
            },
        ],
    }), encoding="utf-8")
    (mdir / "game_passes.json").write_text(json.dumps({
        "contract": "game_passes_v003",
        "provenance": {"decoder": "all_pass_v002", "use_neural_passes": True, "all_pass_head": True},
        "summary": {"n_passes": 1},
        "by_team_all": {"CAR": {"passes": 1}, "MTL": {"passes": 0}},
        "by_team_5v5": {"CAR": {"passes": 1}, "MTL": {"passes": 0}},
        "players": [{"player_id": 1, "name": "Taylor Hall", "passes_made": 1}],
        "passes": [
            {
                "pass_id": "p1", "pass_index": 0, "period": 1, "game_time_sec": 62.0, "video_time_sec": 162.0,
                "team": "CAR", "team_side": "home", "strength_scope": "5v5",
                "passer": {"player_id": 1, "name": "Taylor Hall"},
                "receiver": {"player_id": 2, "name": "Jordan Staal"},
                "origin_zone": "N", "dest_zone": "O", "is_zone_entry_pass": True,
                "decoder": "all_pass_v002",
            },
        ],
    }), encoding="utf-8")

    deep = deep_block(tmp_path, game)
    assert deep["available"]["passes"] is True
    assert deep["passes"]["contract"] == "game_passes_v003"
    assert deep["passes"]["rows"][0]["decoder"] == "all_pass_v002"
    assert deep["entries"]["rows"][0]["actor"]["player_id"] == 1
    assert deep["entries"]["rows"][1]["semantic_status"] == "self_entry"
    # self_entry excluded from player entry summary
    assert len(deep["entries"]["by_player"]) == 1
    assert deep["entries"]["by_player"][0]["player_id"] == 1
    assert deep["entries"]["by_player"][0]["controlled"] == 1
    assert deep["exits"]["rows"][0]["actor"]["player_id"] == 1
    assert deep["exits"]["by_player"][0]["controlled"] == 1
    assert len(deep["passes"]["rows"]) == 1
    assert deep["passes"]["rows"][0]["clock"] == "01:02"
