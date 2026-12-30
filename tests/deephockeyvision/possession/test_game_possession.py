"""Full-game possession assembler on synthetic production artifacts."""

from __future__ import annotations

import json
import pytest

from deephockeyvision.possession import config as p_config
from deephockeyvision.possession.game_possession import (
    GAME_POSSESSION_CONTRACT,
    build_game_possession,
    decode_segment,
    segment_frames,
)


def _track(track_id, pid, side, name, sweater, xs, t0=10.0, dt=1 / 15, y=500.0):
    frames = [{"video_time_sec": round(t0 + k * dt, 4), "x_in": x, "y_in": y} for k, x in enumerate(xs)]
    identity = {"player_id": pid, "team_side": side, "name": name, "sweater": sweater} if pid else None
    return {"track_id": track_id, "clf": {"pred": side}, "identity": identity, "frames": frames}


def _puck(xs, t0=10.0, dt=1 / 30, y=500.0):
    return [{"t": round(t0 + k * dt, 4), "x": x, "y": y, "state": "tracked", "vx": 0.0, "vy": 0.0}
            for k, x in enumerate(xs)]


def _segment_docs():
    # 6 s: home player 100 carries 0-3 s, then puck runs to away player 200 who carries 3.5-6 s
    n_track = 6 * 15 + 1
    n_puck = 6 * 30 + 1
    home_xs = [400.0 + 20.0 * (k / 15) for k in range(n_track)]                 # ~20 in/s eastwards
    away_xs = [900.0 for _ in range(n_track)]
    puck_xs = []
    for k in range(n_puck):
        t = k / 30
        if t <= 3.0:
            puck_xs.append(410.0 + 20.0 * t)         # with the home carrier
        elif t < 3.5:
            puck_xs.append(470.0 + (t - 3.0) * 840)  # flight to the away player
        else:
            puck_xs.append(890.0)                    # with the away player
    tracks = {"tracks": [
        _track(1, 100, "home", "Hall", 71, home_xs),
        _track(2, 200, "away", "Suzuki", 14, away_xs),
        _track(3, None, "home", None, None, [1500.0] * n_track),  # unnamed home skater far away
        {"track_id": 4, "clf": {"pred": "ref"}, "identity": None, "frames": []},
    ], "solve_window_sec": [10.0, 16.0]}
    puck = {"frames": _puck(puck_xs), "window_sec": [10.0, 16.0]}
    return tracks, puck


def test_segment_frames_assembles_entities_on_the_grid():
    tracks, puck = _segment_docs()
    frames, players, sampler = segment_frames(tracks, puck, segment=7)
    assert len(frames) == 61 and frames[0]["time_sec"] == 10.0 and frames[-1]["time_sec"] == 16.0
    kinds = {e["type"] for e in frames[0]["entities"]}
    assert kinds == {"puck", "skater"}
    assert set(players) == {"100", "200", "trk7_3"}
    assert players["100"]["identified"] and not players["trk7_3"]["identified"]
    assert players["trk7_3"]["side"] == "home"
    assert sampler.at(10.0) is not None


def test_rejected_camera_and_all_missing_puck_retain_no_call_denominator():
    tracks, puck = _segment_docs()
    tracks["stride"] = 1
    tracks["source_fps"] = 10
    tracks["frames"] = [{"frame_index": k, "video_time_sec": 10 + k / 10,
        "camera_trust": "non_broadcast" if 20 <= k <= 30 else "broadcast"}
        for k in range(61)]
    frames, _, _ = segment_frames(tracks, puck, segment=0)
    assert len(frames) == 61
    assert all(not f["entities"] for f in frames[20:31])
    puck["frames"] = []
    frames, _, _ = segment_frames(tracks, puck, segment=0)
    assert len(frames) == 61  # no observations is still observed product time
    assert all(f["state"] == "unknown" for f in decode_segment(frames, frozenset())["frames"])


def test_decode_segment_finds_the_handover_turnover():
    tracks, puck = _segment_docs()
    frames, _players, _ = segment_frames(tracks, puck, segment=0)
    pred = decode_segment(frames, frozenset())
    ctl = [(s["player_id"], s.get("team")) for s in pred["segments"] if s["state"] == p_config.CONTROLLED]
    assert ("100", "home") in ctl and ("200", "away") in ctl
    assert len(pred["events"]) == 1
    ev = pred["events"][0]
    assert ev["from_player"] == "100" and ev["to_player"] == "200"
    assert ev["from_team"] == "home" and ev["to_team"] == "away"


@pytest.mark.parametrize("unresolved", [False, True])
def test_build_game_possession_end_to_end(tmp_path, monkeypatch, unresolved):
    game_id = "2025030315"
    game_dir = tmp_path / "games" / game_id
    (game_dir / "tracks").mkdir(parents=True)
    (game_dir / "puck").mkdir()
    (game_dir / "segments").mkdir()
    tracks, puck = _segment_docs()
    tracks["video_path"] = str(tmp_path / "nonexistent.mp4")
    # the segment-span clock fallback reads per-frame video times off the tracks payload
    tracks["frames"] = [{"video_time_sec": 10.0}, {"video_time_sec": 16.0}]
    (game_dir / "tracks" / f"{game_id}_seg0000.tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
    (game_dir / "puck" / f"{game_id}_seg0000.puck.json").write_text(json.dumps(puck), encoding="utf-8")
    (game_dir / "segments" / "seg_0000.json").write_text(json.dumps({
        "segment": 0, "period": 1, "game_clock_elapsed_span": [100.0, 106.0], "video_span_sec": [10.0, 16.0]}), encoding="utf-8")
    (game_dir / "puck" / "game_puck_summary.json").write_text(json.dumps({"contract": "game_puck_active_play_v001",
                                                                          "puck_version": "v11d"}), encoding="utf-8")
    pbp = {"id": int(game_id), "gameType": 3,
           "homeTeam": {"id": 12, "abbrev": "CAR"}, "awayTeam": {"id": 8, "abbrev": "MTL"},
           "plays": [{"periodDescriptor": {"number": p, "periodType": "REG"}, "homeTeamDefendingSide": s,
                      "timeInPeriod": "00:00", "sortOrder": p, "typeDescKey": "period-start", "situationCode": "1551"}
                     for p, s in ((1, "right"), (2, "left"), (3, "right"))]}

    from deephockeyvision.possession import game_possession as gp

    monkeypatch.setattr(gp, "load_play_by_play", lambda *a, **k: pbp)
    monkeypatch.setattr(gp.GoalieCache, "get", lambda self, gid: frozenset())
    if unresolved:
        original_decode = gp.decode_segment
        def decode_with_gap(*a, **k):
            pred = original_decode(*a, **k)
            pred["events"][0].update(no_call_gap_s=2.0, gap_s=2.5)
            return pred
        monkeypatch.setattr(gp, "decode_segment", decode_with_gap)
    payload = build_game_possession(game_id, 2025, tmp_path, game_dir=game_dir, gapfill=False)
    # Exercise the real sorted-key JSON writer, including unknown path buckets.
    saved = gp.write_game_possession(payload, game_dir)
    assert json.loads(saved.read_text())["contract"] == GAME_POSSESSION_CONTRACT

    assert payload["contract"] == GAME_POSSESSION_CONTRACT and payload["gapfill"] is False
    assert payload["truth_consulted"] is False
    assert payload["inputs"]["segments_decoded"] == 1
    ts = payload["team_stats"]
    assert ts["CAR"]["controlled_s"] > 0 and ts["MTL"]["controlled_s"] > 0
    assert abs(ts["CAR"]["share_of_controlled"] + ts["MTL"]["share_of_controlled"] - 1.0) < 1e-6
    assert ts["CAR"]["turnovers_committed"] == 1 and ts["MTL"]["turnovers_forced"] == 1
    to = payload["turnovers"][0]
    if unresolved:
        assert len(payload["uncertain_transfers"]) == 1
        assert payload["uncertain_transfers"] == [to]
        assert to["strength"] is None
        assert to["attribution_status"] == "unresolved_gap" and to["no_call_gap_s"] == 2.0
        assert to["from_player_id"] is None and to["to_player_id"] is None
        assert to["path"] is None and to["zone"] is None and to["strength"] is None
        assert to["last_control"]["name"] == "Hall" and to["next_control"]["name"] == "Suzuki"
        assert to["video_end_sec"] - to["video_time_sec"] == 2.5
        assert sum(p["turnovers"] for p in payload["players"]) == 0
        assert sum(p["takeaways"] for p in payload["players"]) == 0
        assert ts["CAR"]["uncertain_transfers_out"] == 1
        return
    assert to["from_team"] == "CAR" and to["to_team"] == "MTL" and to["from_name"] == "Hall"
    # segment-span clock fallback: video 10-16 s <-> P1 elapsed 100-106 s
    assert to["period"] == 1 and 100.0 <= to["game_time_sec"] <= 106.5
    assert to["clock"].startswith("01:4")
    # the puck was at x~470 (left third) when lost; CAR defends RIGHT in P1 -> offensive zone for CAR
    assert to["side"] == "left" and to["zone"] == "offensive"
    hall = next(p for p in payload["players"] if p["entity_id"] == "100")
    assert hall["turnovers"] == 1 and hall["team"] == "CAR" and hall["runs"] >= 1
    assert payload["runs"] and all(r["video_time_sec"] >= 10.0 for r in payload["runs"])
    assert payload["segments"][0]["states"]
    assert 0.0 <= payload["coverage"]["no_call_share"] <= 1.0
