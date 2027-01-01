"""One-game data bundle: the NHL feeds, the clock sync and our products, joined.

Joins everything we know about one processed game into a single JSON that
game pages and analyses read: NHL play-by-play + boxscore + shift chart
(box stats, goals, penalties, every PBP event), the OCR clock sync (so
each event has a ``video_time_sec`` to seek to), and the DeepHockey
products written into ``identity/games/<game>/metrics/`` — zone time,
puck-aware zone entries/exits, and the full-game possession stream
(``possession.game_possession``). It recomputes nothing about the vision
products; it only reads, joins, and stamps video times. It models nothing:
analysis built on top of it (expected goals, win probability, how chances
came about) lives with the analysis code, outside this package.

Honesty travels with the data: every DeepHockey block carries its
contract, creation time, and the emitter's own caveats (provisional team
attribution on entries/exits, possession's no-call share).

Run (writes ``metrics/game_bundle.json`` next to the other metrics)::

    python -m deephockeyvision.metrics.game_report --game-id 2025030315 --season-start 2025
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import write_json
from deephockeyvision.identity import config as i_config
from deephockeyvision.identity.clock_validation import read_clock_rows, validate_clock
from deephockeyvision.metrics.gamedata import (
    GameClockIndex,
    VideoGameClock,
    default_game_db_path,
    pinned_recording_inputs,
    game_clock_runs,
    identity_game_dir,
    load_play_by_play,
    season_start_from_game_id,
    segment_frame_files,
    segment_metas,
)
from deephockeyvision.metrics.zones import GamePeriods

# v002: the story block; v003: chance origins, game scores, matchups; v004: no modelled
# blocks (story and origins left with the analysis code), everything else unchanged;
# v005 (2026-12-02): adds deep.shots (game_shots_v001) and possession.entity_puck metadata
# v006 (2026-12-03): EntityPuck 3.0.0 (game_possession_v007 + game_shots_v003)
# v007 (2026-12-04): EntityPuck 4.0.0 (game_possession_v008 + game_shots_v004 + puck_retracked)
# v008 (2026-12-05): EntityPuck 5.0.0 (game_possession_v009 + game_shots_v005 + puck_retracked)
# v009 (2026-12-06): EntityPuck 6.0.0 (game_possession_v010 + game_shots_v006 + 3D airborne puck_retracked)
# v010 (2026-12-07): EntityPuck 7.0.0 (game_possession_v011 + game_shots_v007 + PuckTrajNet3D + ControlTurnoverHead)
# v011 (2026-12-07): EntityPuck-powered zone entries & exits (puck_zone_entries_v003 + puck_zone_exits_v003)
# v012 (2026-12-07): exposes entry/exit player actors & semantic_status + per-player rollups + game_passes_v001/v002/v003 (ingests game_possession_v014, AllPassRefiner game_passes_v003, and game_shots_v008 seamlessly)
GAME_BUNDLE_CONTRACT = "game_bundle_v012"

# PBP events at which play RESUMES: the clock shows the event's second for the
# whole preceding stoppage, so the LAST video second with that value is the
# drop. Everything else happened while the clock ran (or stopped it).
RESUME_KINDS = frozenset({"faceoff", "period-start"})
PENALTY_PP_TYPES = frozenset({"MIN", "MAJ", "BEN"})
FINAL_STATES = frozenset({"OFF", "FINAL"})   # NHL game states of a finished game
NET_X_FT = 89.0


# ---------------------------------------------------------------------------
# small parsers
# ---------------------------------------------------------------------------


def parse_time_in_period(text: str | None) -> int | None:
    try:
        mm, ss = str(text).split(":")
        return int(mm) * 60 + int(ss)
    except (ValueError, AttributeError):
        return None


def fmt_clock(sec: float | None) -> str | None:
    if sec is None:
        return None
    sec = max(0, int(round(sec)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def situation_strength(code: str | None, side: str | None) -> dict:
    """NHL situationCode digits: away goalie, away skaters, home skaters,
    home goalie. Strength from ``side``'s point of view.

    The skater digits count an extra attacker, so a team with its goalie
    pulled shows one skater more than it has penalties to thank for. The
    label is judged without him: 6-on-5 with an empty net is even strength,
    not a power play."""
    out = {"code": code, "label": None, "skaters": None, "empty_net_for": None,
           "extra_attacker": False}
    if not code or len(code) != 4 or not code.isdigit():
        return out
    away_g, away_sk, home_sk, home_g = (int(c) for c in code)
    out["skaters"] = f"{home_sk}v{away_sk}" if side != "away" else f"{away_sk}v{home_sk}"
    out["empty_net_for"] = ("home" if home_g == 0 else "away" if away_g == 0 else None)
    home_men = home_sk - (1 if home_g == 0 else 0)
    away_men = away_sk - (1 if away_g == 0 else 0)
    if side not in ("home", "away"):
        out["label"] = "EV" if home_men == away_men else f"{home_sk}v{away_sk}"
        return out
    mine, opp = (home_men, away_men) if side == "home" else (away_men, home_men)
    my_g = home_g if side == "home" else away_g
    out["extra_attacker"] = my_g == 0
    if mine > opp:
        out["label"] = "PP"
    elif mine < opp:
        out["label"] = "SH"
    else:
        out["label"] = "EV"
    return out


def shot_distance_ft(x: float | None, y: float | None, attacking_side: str | None) -> float | None:
    """Distance to the attacked net; ``attacking_side`` is the physical side
    ('left'/'right') the shooter attacks."""
    if x is None or y is None or attacking_side not in ("left", "right"):
        return None
    net_x = NET_X_FT if attacking_side == "right" else -NET_X_FT
    return round(math.hypot(float(x) - net_x, float(y)), 1)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# roster + boxscore
# ---------------------------------------------------------------------------


def build_roster(pbp: dict, boxscore: dict | None) -> dict[str, dict]:
    teams = {}
    for side in ("home", "away"):
        t = pbp.get(f"{side}Team") or {}
        teams[t.get("id")] = (side, t.get("abbrev"))
    roster: dict[str, dict] = {}
    for spot in pbp.get("rosterSpots") or []:
        side, abbrev = teams.get(spot.get("teamId"), (None, None))
        first = (spot.get("firstName") or {}).get("default") or ""
        last = (spot.get("lastName") or {}).get("default") or ""
        roster[str(spot["playerId"])] = {
            "id": spot["playerId"], "first": first, "last": last,
            "name": f"{first[:1]}. {last}".strip(". "), "full": f"{first} {last}".strip(),
            "sweater": spot.get("sweaterNumber"), "pos": spot.get("positionCode"),
            "team": abbrev, "side": side, "headshot": spot.get("headshot"),
        }
    if boxscore:
        for side in ("home", "away"):
            groups = (boxscore.get("playerByGameStats") or {}).get(f"{side}Team") or {}
            for group in ("forwards", "defense", "goalies"):
                for p in groups.get(group) or []:
                    row = roster.setdefault(str(p["playerId"]), {
                        "id": p["playerId"], "first": "", "last": "",
                        "name": (p.get("name") or {}).get("default"), "full": None,
                        "sweater": p.get("sweaterNumber"), "pos": p.get("position"),
                        "team": (pbp.get(f"{side}Team") or {}).get("abbrev"), "side": side,
                        "headshot": None,
                    })
                    row.setdefault("pos", p.get("position"))
                    row["group"] = group
    return roster


def _toi_sec(text) -> float | None:
    v = parse_time_in_period(text)
    return float(v) if v is not None else None


def boxscore_players(boxscore: dict | None, side: str) -> list[dict]:
    if not boxscore:
        return []
    groups = (boxscore.get("playerByGameStats") or {}).get(f"{side}Team") or {}
    out = []
    for group in ("forwards", "defense", "goalies"):
        for p in groups.get(group) or []:
            row = {k: v for k, v in p.items() if k != "name"}
            row["name"] = (p.get("name") or {}).get("default")
            row["group"] = group
            row["toi_sec"] = _toi_sec(p.get("toi"))
            out.append(row)
    return out


# ---------------------------------------------------------------------------
# play-by-play normalization
# ---------------------------------------------------------------------------

ROLE_KEYS = (
    ("scoringPlayerId", "scorer"), ("assist1PlayerId", "assist1"), ("assist2PlayerId", "assist2"),
    ("shootingPlayerId", "shooter"), ("goalieInNetId", "goalie"), ("blockingPlayerId", "blocker"),
    ("hittingPlayerId", "hitter"), ("hitteePlayerId", "hittee"), ("winningPlayerId", "winner"),
    ("losingPlayerId", "loser"), ("committedByPlayerId", "committed"), ("drawnByPlayerId", "drawn"),
    ("servedByPlayerId", "served"), ("playerId", "player"),
)


def _pname(roster: dict, pid) -> str | None:
    r = roster.get(str(pid)) if pid is not None else None
    return r["name"] if r else (str(pid) if pid is not None else None)


def _describe(kind: str, det: dict, roster: dict, team: str | None) -> str:
    n = lambda k: _pname(roster, det.get(k))  # noqa: E731
    if kind == "goal":
        assists = [a for a in (n("assist1PlayerId"), n("assist2PlayerId")) if a]
        s = f"GOAL {team} — {n('scoringPlayerId')}"
        if assists:
            s += f" ({', '.join(assists)})"
        if det.get("shotType"):
            s += f" · {det['shotType']}"
        return s
    if kind == "shot-on-goal":
        return f"Shot {team} — {n('shootingPlayerId')} ({det.get('shotType') or 'shot'}) on {n('goalieInNetId')}"
    if kind == "missed-shot":
        return f"Missed shot {team} — {n('shootingPlayerId')} ({det.get('reason') or 'missed'})"
    if kind == "blocked-shot":
        return f"Blocked shot {team} — {n('shootingPlayerId')} blocked by {n('blockingPlayerId')}"
    if kind == "hit":
        return f"Hit {team} — {n('hittingPlayerId')} on {n('hitteePlayerId')}"
    if kind == "faceoff":
        return f"Faceoff won {team} — {n('winningPlayerId')} vs {n('losingPlayerId')}"
    if kind == "giveaway":
        return f"Giveaway {team} — {n('playerId')}"
    if kind == "takeaway":
        return f"Takeaway {team} — {n('playerId')}"
    if kind == "penalty":
        who = n("committedByPlayerId") or "bench"
        s = f"Penalty {team} — {who}: {(det.get('descKey') or '').replace('-', ' ')}"
        if det.get("duration"):
            s += f" ({det['duration']} min)"
        if det.get("drawnByPlayerId"):
            s += f", drawn by {n('drawnByPlayerId')}"
        return s
    if kind == "stoppage":
        return f"Stoppage — {(det.get('reason') or '').replace('-', ' ')}"
    if kind == "delayed-penalty":
        return f"Delayed penalty — {team}"
    return kind.replace("-", " ")


def normalize_plays(pbp: dict, game: GamePeriods, roster: dict,
                    clock_index: GameClockIndex | None) -> list[dict]:
    team_by_id = {}
    for side in ("home", "away"):
        t = pbp.get(f"{side}Team") or {}
        team_by_id[t.get("id")] = (side, t.get("abbrev"))
    out = []
    for play in sorted(pbp.get("plays") or [], key=lambda p: p.get("sortOrder", 0)):
        desc = play.get("periodDescriptor") or {}
        period = int(desc.get("number") or 0)
        tip = parse_time_in_period(play.get("timeInPeriod"))
        if not period or tip is None:
            continue
        det = play.get("details") or {}
        kind = play.get("typeDescKey")
        side, abbrev = team_by_id.get(det.get("eventOwnerTeamId"), (None, None))
        game_sec = game.period_start_sec(period) + tip
        video = None
        if clock_index is not None:
            video = clock_index.video_time(period, game_sec,
                                           kind="last" if kind in RESUME_KINDS else "first")
        players = [{"role": role, "id": det[key], "name": _pname(roster, det[key])}
                   for key, role in ROLE_KEYS if det.get(key) is not None]
        attacking = None
        if side in ("home", "away"):
            attacking = "right" if game.side_defended_by(period, side) == "left" else "left"
        row = {
            "event_id": play.get("eventId"), "sort": play.get("sortOrder"),
            "period": period, "period_type": desc.get("periodType"),
            "time_in_period": play.get("timeInPeriod"), "time_remaining": play.get("timeRemaining"),
            "game_sec": game_sec, "type": kind,
            "team": abbrev, "side": side,
            "strength": situation_strength(play.get("situationCode"), side),
            "x": det.get("xCoord"), "y": det.get("yCoord"), "zone": det.get("zoneCode"),
            "shot_distance_ft": shot_distance_ft(det.get("xCoord"), det.get("yCoord"), attacking)
            if kind in ("goal", "shot-on-goal", "missed-shot", "blocked-shot") else None,
            "players": players,
            "desc": _describe(kind, det, roster, abbrev),
            "video_time_sec": round(video[0], 2) if video else None,
            "video_clock_err_sec": video[1] if video else None,
            "details": {k: det.get(k) for k in (
                "shotType", "reason", "descKey", "typeCode", "duration", "homeScore", "awayScore",
                "homeSOG", "awaySOG", "scoringPlayerTotal", "assist1PlayerTotal", "assist2PlayerTotal",
                "highlightClipSharingUrl") if det.get(k) is not None},
        }
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# team totals, goals, penalties
# ---------------------------------------------------------------------------


def team_totals(plays: list[dict], pbp: dict, boxscore: dict | None, roster: dict) -> dict:
    # The official score includes the shootout decision. Count only regulation
    # and overtime in the play-derived totals, keeping the full event log intact.
    plays = [p for p in plays if p.get("period_type") != "SO"]
    sides = {"home": (pbp.get("homeTeam") or {}), "away": (pbp.get("awayTeam") or {})}
    tot = {s: defaultdict(int) for s in sides}
    per_period: dict[str, dict[int, Counter]] = {s: defaultdict(Counter) for s in sides}
    side_of_pid = {pid: r.get("side") for pid, r in roster.items()}

    def bump(side, key, period=None, n=1):
        if side not in tot:
            return
        tot[side][key] += n
        if period is not None:
            per_period[side][period][key] += n

    for p in plays:
        s, k, per = p["side"], p["type"], p["period"]
        if k == "goal":
            bump(s, "goals", per)
            bump(s, "sog", per)
            bump(s, "attempts", per)
            bump(s, "fenwick", per)
            if p["strength"]["label"] == "PP":
                bump(s, "pp_goals")
            if p["strength"]["label"] == "SH":
                bump(s, "sh_goals")
            if p["strength"]["empty_net_for"] and p["strength"]["empty_net_for"] != s:
                bump(s, "en_goals")
        elif k == "shot-on-goal":
            bump(s, "sog", per)
            bump(s, "attempts", per)
            bump(s, "fenwick", per)
        elif k == "missed-shot":
            bump(s, "missed", per)
            bump(s, "attempts", per)
            bump(s, "fenwick", per)
        elif k == "blocked-shot":
            # the event's team is the SHOOTING team (verified on the feed); the blocker's
            # team gets the block credit
            bump(s, "blocked_for", per)
            bump(s, "attempts", per)
            blocker = next((pl["id"] for pl in p["players"] if pl["role"] == "blocker"), None)
            bump(side_of_pid.get(str(blocker)) or ("away" if s == "home" else "home"), "blocks", per)
        elif k == "hit":
            bump(s, "hits", per)
            bump("away" if s == "home" else "home", "hits_taken", per)
        elif k == "faceoff":
            bump(s, "faceoff_wins", per)
            bump("away" if s == "home" else "home", "faceoff_losses", per)
        elif k == "giveaway":
            bump(s, "giveaways", per)
        elif k == "takeaway":
            bump(s, "takeaways", per)
        elif k == "penalty":
            typ = p["details"].get("typeCode")
            dur = p["details"].get("duration") or 0
            bump(s, "penalties", per)
            bump(s, "pim", per, int(dur))
            if typ in PENALTY_PP_TYPES and dur:
                bump("away" if s == "home" else "home", "pp_opps_raw")
    # coincidental minors: same second, both teams -> not a power play
    pens = [p for p in plays if p["type"] == "penalty" and p["details"].get("typeCode") in PENALTY_PP_TYPES
            and p["details"].get("duration")]
    by_sec = defaultdict(set)
    for p in pens:
        by_sec[(p["period"], p["game_sec"])].add(p["side"])
    coincidental = sum(1 for sides_ in by_sec.values() if len(sides_) == 2)
    for s in tot:
        tot[s]["pp_opps"] = max(0, tot[s]["pp_opps_raw"] - coincidental)
    out = {}
    for s, team in sides.items():
        d = dict(tot[s])
        fo_total = d.get("faceoff_wins", 0) + d.get("faceoff_losses", 0)
        d["faceoff_total"] = fo_total
        d["faceoff_pct"] = round(d.get("faceoff_wins", 0) / fo_total, 3) if fo_total else None
        d["pp_pct"] = round(d.get("pp_goals", 0) / d["pp_opps"], 3) if d.get("pp_opps") else None
        d["score"] = team.get("score")
        d["sog_official"] = team.get("sog")
        d["shooting_pct"] = round(d.get("goals", 0) / d["sog"], 3) if d.get("sog") else None
        d["per_period"] = {str(k): dict(v) for k, v in sorted(per_period[s].items())}
        if boxscore:
            skaters = [p for p in boxscore_players(boxscore, s) if p["group"] != "goalies"]
            d["box"] = {
                "hits": sum(p.get("hits") or 0 for p in skaters),
                "blockedShots": sum(p.get("blockedShots") or 0 for p in skaters),
                "giveaways": sum(p.get("giveaways") or 0 for p in skaters),
                "takeaways": sum(p.get("takeaways") or 0 for p in skaters),
                "pim": sum(p.get("pim") or 0 for p in boxscore_players(boxscore, s)),
                "sog": sum(p.get("sog") or 0 for p in skaters),
            }
            goalies = [p for p in boxscore_players(boxscore, s) if p["group"] == "goalies"]
            d["goalies"] = [{"id": g["playerId"], "name": g["name"], "saves": g.get("saves"),
                             "shotsAgainst": g.get("shotsAgainst"), "savePctg": g.get("savePctg"),
                             "goalsAgainst": g.get("goalsAgainst"), "toi": g.get("toi"),
                             "decision": g.get("decision"), "starter": g.get("starter")}
                            for g in goalies]
        out[s] = d
    corsi = out["home"].get("attempts", 0) + out["away"].get("attempts", 0)
    for s in out:
        out[s]["corsi_pct"] = round(out[s].get("attempts", 0) / corsi, 3) if corsi else None
        fen = out["home"].get("fenwick", 0) + out["away"].get("fenwick", 0)
        out[s]["fenwick_pct"] = round(out[s].get("fenwick", 0) / fen, 3) if fen else None
    return out


def shifts_on_ice(shifts: dict | None, roster: dict) -> "callable":
    rows = []
    for sh in (shifts or {}).get("data") or []:
        if sh.get("typeCode") != 517:
            continue
        a, b = parse_time_in_period(sh.get("startTime")), parse_time_in_period(sh.get("endTime"))
        if a is None or b is None:
            continue
        rows.append((int(sh.get("period") or 0), a, b, str(sh.get("playerId"))))

    def on_ice(period: int, tip: int) -> list[dict]:
        out = []
        for per, a, b, pid in rows:
            if per == period and a < tip <= b:
                r = roster.get(pid) or {}
                out.append({"id": int(pid), "name": r.get("name"), "side": r.get("side"),
                            "team": r.get("team"), "pos": r.get("pos"), "sweater": r.get("sweater")})
        out.sort(key=lambda r: (r["side"] or "", r["pos"] == "G", r["pos"] or "", r["sweater"] or 0))
        return out

    return on_ice


def goal_rows(plays: list[dict], roster: dict, on_ice) -> list[dict]:
    goals = []
    for p in plays:
        if p["type"] != "goal":
            continue
        det = p["details"]
        who = {pl["role"]: pl for pl in p["players"]}
        row = dict(p)
        row.update({
            "scorer": who.get("scorer"), "assists": [who[k] for k in ("assist1", "assist2") if k in who],
            "goalie": who.get("goalie"),
            "scorer_total": det.get("scoringPlayerTotal"),
            "assist_totals": [det.get("assist1PlayerTotal"), det.get("assist2PlayerTotal")],
            "shot_type": det.get("shotType"),
            "score_after": {"home": det.get("homeScore"), "away": det.get("awayScore")},
            "on_ice": on_ice(p["period"], parse_time_in_period(p["time_in_period"]) or 0),
            "headshot": (roster.get(str(who["scorer"]["id"])) or {}).get("headshot") if "scorer" in who else None,
        })
        goals.append(row)
    return goals


def add_on_ice_goals(players: dict[str, list[dict]], goals: list[dict]) -> None:
    """Stamp each boxscore player with the goals scored while he was on the
    ice: ``on_ice_gf`` / ``on_ice_ga`` count every goal at any strength;
    ``pm_gf`` / ``pm_ga`` leave out the goals plus-minus leaves out (scored by
    a team on the power play), so ``pm_gf - pm_ga`` is his plus-minus.
    Shootout goals are not counted. Left unset when the shift chart is
    missing (no goal has anyone on the ice)."""
    counted = [g for g in goals if g.get("period_type") != "SO" and g.get("side") in ("home", "away")]
    if not any(g.get("on_ice") for g in counted):
        return
    tally: dict[int, Counter] = defaultdict(Counter)
    for g in counted:
        power_play = (g.get("strength") or {}).get("label") == "PP"
        for p in g.get("on_ice") or []:
            key = "gf" if p.get("side") == g["side"] else "ga"
            tally[p["id"]]["on_ice_" + key] += 1
            if not power_play:
                tally[p["id"]]["pm_" + key] += 1
    for rows in players.values():
        for row in rows:
            t = tally.get(row.get("playerId"), Counter())
            for key in ("on_ice_gf", "on_ice_ga", "pm_gf", "pm_ga"):
                row[key] = t[key]


def _coincidental_penalty_indices(penalties: list[dict]) -> set[int]:
    """Indices into ``penalties`` cancelled by equal-duration opposing calls at the same clock tick.

    Matches identical infractions first (e.g. offsetting roughing/fighting when an
    additional minor is also assessed at the same stoppage), then pairs any
    remaining equal-duration opposing PP-eligible penalties in play order.
    """
    buckets: dict[tuple, dict[str, list[tuple[int, str]]]] = defaultdict(lambda: {"home": [], "away": []})
    for idx, p in enumerate(penalties):
        det = p["details"]
        dur = det.get("duration") or 0
        side = p.get("side")
        if det.get("typeCode") in PENALTY_PP_TYPES and dur > 0 and side in ("home", "away"):
            key = (p["period"], p["game_sec"], dur)
            buckets[key][side].append((idx, det.get("descKey") or ""))
    cancelled: set[int] = set()
    for sides in buckets.values():
        home, away = sides["home"], sides["away"]
        if not home or not away:
            continue
        rem_home: list[int] = []
        away_by_desc: dict[str, list[int]] = defaultdict(list)
        for idx, desc in away:
            away_by_desc[desc].append(idx)
        for idx, desc in home:
            if desc and away_by_desc.get(desc):
                cancelled.add(idx)
                cancelled.add(away_by_desc[desc].pop(0))
            else:
                rem_home.append(idx)
        rem_away = [idx for idx, _ in away if idx not in cancelled]
        for h_idx, a_idx in zip(rem_home, rem_away):
            cancelled.add(h_idx)
            cancelled.add(a_idx)
    return cancelled


def penalty_rows(plays: list[dict]) -> list[dict]:
    penalties = [p for p in plays if p["type"] == "penalty"]
    coincidental = _coincidental_penalty_indices(penalties)
    # Opposing minors can overlap during even-strength play. Use the scoring
    # team's strength at the goal, just as team_totals does, and exclude
    # equal-duration coincidental penalties that cancel each other out.
    pp_goals = [p for p in plays if p["type"] == "goal" and p.get("period_type") != "SO"
                and (p.get("strength") or {}).get("label") == "PP"]
    pens = []
    for idx, p in enumerate(penalties):
        det = p["details"]
        who = {pl["role"]: pl for pl in p["players"]}
        dur = det.get("duration") or 0
        end = p["game_sec"] + 60 * dur
        pp_goal = None
        if idx not in coincidental and det.get("typeCode") in PENALTY_PP_TYPES and p["side"]:
            pp_goal = next((g for g in pp_goals if g["side"] and g["side"] != p["side"]
                            and p["game_sec"] < g["game_sec"] <= end), None)
        row = dict(p)
        row.update({
            "committed": who.get("committed"), "drawn": who.get("drawn"), "served": who.get("served"),
            "infraction": (det.get("descKey") or "").replace("-", " "),
            "penalty_type": det.get("typeCode"), "duration_min": dur,
            "pp_goal_against": pp_goal is not None,
            "pp_goal_at": pp_goal["time_in_period"] if pp_goal else None,
        })
        pens.append(row)
    return pens


# ---------------------------------------------------------------------------
# DeepHockey products
# ---------------------------------------------------------------------------

ENTRY_KEEP = ("event_id", "period", "game_time_sec", "video_time_sec", "team", "team_side", "type",
              "entered_side", "crossing_class", "entering_team", "strength_scope", "typing_stage",
              "semantic_status", "actor", "features", "segment", "source")
EXIT_KEEP = ("event_id", "period", "game_time_sec", "video_time_sec", "team", "team_side", "type",
             "exited_side", "exiting_team_anchor", "strength_scope", "semantic_status", "actor",
             "features", "segment", "source")
PASS_KEEP = ("pass_id", "pass_index", "period", "game_time_sec", "video_time_sec",
             "t_release_video", "t_receive_video", "flight_s", "team", "team_side",
             "strength_scope", "passer", "receiver", "origin_xy_ft", "dest_xy_ft",
             "origin_zone", "dest_zone", "dist_ft", "lateral_dy_ft", "speed_mph",
             "receiver_hold_s", "is_breakout", "is_zone_entry_pass", "is_oz_pass",
             "crosses_royal_road", "is_cross_ice", "to_slot", "is_stretch_pass",
             "is_one_touch_recv", "confidence", "decoder", "segment")


def _entry_player_summary(rows: list[dict]) -> list[dict]:
    acc: dict[str, dict] = {}
    for r in rows:
        if r.get("semantic_status") == "self_entry":
            continue
        act = r.get("actor") or {}
        pid = act.get("player_id")
        if pid is None:
            continue
        key = str(pid)
        if key not in acc:
            acc[key] = {
                "player_id": pid,
                "name": act.get("name"),
                "sweater": act.get("sweater"),
                "team": act.get("team") or r.get("team"),
                "team_side": act.get("team_side") or r.get("team_side"),
                "entries": 0, "entries_5v5": 0,
                "controlled": 0, "controlled_5v5": 0,
                "dumped": 0, "dumped_5v5": 0,
                "dk": 0,
            }
        slot = acc[key]
        is_5v5 = r.get("strength_scope") == "5v5"
        typ = str(r.get("type") or "")
        slot["entries"] += 1
        if is_5v5:
            slot["entries_5v5"] += 1
        if typ in ("C", "CARRIED"):
            slot["controlled"] += 1
            if is_5v5:
                slot["controlled_5v5"] += 1
        elif typ in ("D", "DUMPED"):
            slot["dumped"] += 1
            if is_5v5:
                slot["dumped_5v5"] += 1
        else:
            slot["dk"] += 1
    return sorted(acc.values(), key=lambda x: (-x["controlled"], -x["entries"], str(x["player_id"])))


def _exit_player_summary(rows: list[dict]) -> list[dict]:
    acc: dict[str, dict] = {}
    for r in rows:
        if r.get("semantic_status") == "attacking_pullback":
            continue
        act = r.get("actor") or {}
        pid = act.get("player_id")
        if pid is None:
            continue
        key = str(pid)
        if key not in acc:
            acc[key] = {
                "player_id": pid,
                "name": act.get("name"),
                "sweater": act.get("sweater"),
                "team": act.get("team") or r.get("team"),
                "team_side": act.get("team_side") or r.get("team_side"),
                "exits": 0, "exits_5v5": 0,
                "controlled": 0, "controlled_5v5": 0,
                "carry": 0, "fwd_kept": 0, "fwd_lost": 0, "fwd_chip_deep": 0, "dk": 0,
            }
        slot = acc[key]
        is_5v5 = r.get("strength_scope") == "5v5"
        typ = str(r.get("type") or "")
        slot["exits"] += 1
        if is_5v5:
            slot["exits_5v5"] += 1
        if typ in ("carry", "fwd_kept"):
            slot["controlled"] += 1
            if is_5v5:
                slot["controlled_5v5"] += 1
        if typ in ("carry", "fwd_kept", "fwd_lost", "fwd_chip_deep"):
            slot[typ] += 1
        else:
            slot["dk"] += 1
    return sorted(acc.values(), key=lambda x: (-x["controlled"], -x["exits"], str(x["player_id"])))


def _slim(rows: list[dict], keep: tuple[str, ...], game: GamePeriods) -> list[dict]:
    out = []
    for r in rows:
        s = {k: r.get(k) for k in keep}
        ev = r.get("evidence") or {}
        if ev:
            s["dwell_s"] = ev.get("dwell_s")
            s["penetration_in"] = ev.get("penetration_in")
            s["icing_after"] = ev.get("icing_after")
            s["stoppage_reason"] = ev.get("stoppage_reason")
        if s.get("game_time_sec") is not None and s.get("period"):
            s["clock"] = fmt_clock(s["game_time_sec"] - game.period_start_sec(int(s["period"])))
        out.append(s)
    out.sort(key=lambda r: (r.get("video_time_sec") or 0))
    return out


def deep_block(game_dir: Path, game: GamePeriods) -> dict:
    mdir = Path(game_dir) / "metrics"
    deep: dict = {"available": {}}

    zt = _read_json(mdir / "zone_time.json")
    deep["available"]["zone_time"] = zt is not None
    if zt:
        deep["zone_time"] = {k: zt.get(k) for k in (
            "metric", "source", "created_utc", "config", "n_samples", "observed_sec",
            "clock_total_sec", "coverage_frac", "end_sec", "team_view", "per_period", "timeline")}

    ent = _read_json(mdir / "puck_zone_entries.json")
    deep["available"]["entries"] = ent is not None
    if ent:
        rows = _slim(ent.get("entries") or [], ENTRY_KEEP, game)
        by_team_all = defaultdict(Counter)
        for r in rows:
            by_team_all[r["team"]][r["type"]] += 1
        deep["entries"] = {
            "contract": ent.get("contract"), "created_utc": ent.get("created_utc"),
            "typing_status": ent.get("typing_status"),
            "team_assignment": (ent.get("source") or {}).get("team_assignment"),
            "countable_minutes": ent.get("countable_minutes"),
            "n": ent.get("n_entries"), "n_5v5": ent.get("n_entries_5v5"),
            "by_team_5v5": ent.get("by_team_5v5"), "by_team_all": {k: dict(v) for k, v in by_team_all.items()},
            "by_player": _entry_player_summary(rows),
            "type_counts_5v5": ent.get("type_counts_5v5"),
            "suppressed": len(ent.get("suppressed_entries") or []),
            "rows": rows,
        }

    ex = _read_json(mdir / "puck_zone_exits.json")
    deep["available"]["exits"] = ex is not None
    if ex:
        rows = _slim(ex.get("exits") or [], EXIT_KEEP, game)
        by_team_all = defaultdict(Counter)
        for r in rows:
            by_team_all[r["team"]][r["type"]] += 1
        deep["exits"] = {
            "contract": ex.get("contract"), "created_utc": ex.get("created_utc"),
            "typing": ex.get("typing"), "countable_minutes": ex.get("countable_minutes"),
            "n": ex.get("n_exits"), "n_5v5": ex.get("n_exits_5v5"),
            "by_team_5v5": ex.get("by_team_5v5"), "by_team_all": {k: dict(v) for k, v in by_team_all.items()},
            "by_player": _exit_player_summary(rows),
            "type_counts_5v5": ex.get("type_counts_5v5"), "anchor_counts_5v5": ex.get("anchor_counts_5v5"),
            "rows": rows,
        }

    poss = _read_json(mdir / "game_possession.json")
    deep["available"]["possession"] = poss is not None
    if poss:
        deep["possession"] = {k: poss.get(k) for k in (
            "contract", "created_utc", "spec_sha", "decoder_rev", "gapfill", "entity_puck", "coverage", "notes",
            "team_stats", "players", "turnovers", "uncertain_transfers", "runs", "segments", "inputs",
            "decoder_provenance", "event_evidence_version")}

    shots = _read_json(mdir / "game_shots.json")
    deep["available"]["shots"] = shots is not None
    if shots:
        deep["shots"] = {k: shots.get(k) for k in (
            "contract", "created_utc", "provenance", "summary", "shots")}

    passes = _read_json(mdir / "game_passes.json")
    deep["available"]["passes"] = passes is not None
    if passes:
        deep["passes"] = {
            "contract": passes.get("contract"),
            "created_utc": passes.get("created_utc"),
            "provenance": passes.get("provenance"),
            "summary": passes.get("summary"),
            "by_team_all": passes.get("by_team_all"),
            "by_team_5v5": passes.get("by_team_5v5"),
            "players": passes.get("players") or [],
            "rows": _slim(passes.get("passes") or [], PASS_KEEP, game),
        }
    return deep


def coverage_block(game_dir: Path, game: GamePeriods) -> dict:
    metas = segment_metas(game_dir)
    segs = []
    for seg, meta in sorted(metas.items()):
        v = meta.get("video_span_sec") or [None, None]
        c = meta.get("game_clock_elapsed_span") or [None, None]
        per = meta.get("period")
        offcam = [s.get("video_span_sec") for s in meta.get("shots") or [] if s.get("offcam")]
        segs.append({"segment": seg, "period": per, "video_span_sec": v, "clock_elapsed_span": c,
                     "game_sec_span": ([game.period_start_sec(per) + c[0], game.period_start_sec(per) + c[1]]
                                       if per and c[0] is not None else None),
                     "offcam_spans": offcam})
    return {"segments": segs, "n_segments": len(segs),
            "segment_video_sec": round(sum((s["video_span_sec"][1] or 0) - (s["video_span_sec"][0] or 0)
                                           for s in segs), 1)}


def provenance_block(game_dir: Path) -> dict:
    out = {}
    summ = _read_json(game_dir / "summary.json") or {}
    out["identity"] = {k: summ.get(k) for k in ("players_identified", "dressed_players", "covered_min", "segments")}
    tr = _read_json(game_dir / "tracks" / "game_tracks_summary.json") or {}
    out["tracks"] = {k: tr.get(k) for k in ("total_tracks", "total_identified", "camera_input_mode")}
    pk = _read_json(game_dir / "puck" / "game_puck_summary.json") or {}
    out["puck"] = {k: pk.get(k) for k in ("contract", "puck_version", "complete", "total_tracked_frames",
                                         "total_emitted_frames", "created_utc")}
    return out


# ---------------------------------------------------------------------------
# video + clock
# ---------------------------------------------------------------------------


def find_video(game_id: str, game_dir: Path) -> tuple[Path | None, Path | None]:
    pinned = pinned_recording_inputs(game_dir, prefer_archive=True)
    if pinned:
        return pinned
    try:
        from deephockeyvision.tracking.production_game_run import find_video_inputs

        video, db = find_video_inputs(game_id)
        if video is not None:
            return video, db
    except Exception:  # noqa: BLE001 - fall back to the artifacts' own path
        pass
    for _seg, path in segment_frame_files(game_dir):
        doc = _read_json(path) or {}
        vp = doc.get("video_path")
        if vp and Path(vp).exists():
            return Path(vp), default_game_db_path(game_dir)
        break
    return None, default_game_db_path(game_dir)


def playlist_duration(path: Path) -> tuple[float, bool]:
    """Seconds of media an HLS playlist lists, and whether it is still being
    written (it has no end tag yet)."""
    total, ended = 0.0, False
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#EXTINF:"):
            try:
                total += float(line[8:].split(",", 1)[0])
            except ValueError:
                pass
        elif line.startswith("#EXT-X-ENDLIST"):
            ended = True
    return total, not ended


def video_info(video: Path | None) -> dict:
    info = {"path": str(video) if video else None, "exists": bool(video and Path(video).exists())}
    if not info["exists"]:
        return info
    if Path(video).suffix.lower() == ".m3u8":
        # a recording kept as segments: its length is what the playlist lists, and it may still be growing
        duration, growing = playlist_duration(Path(video))
        info.update({"hls": True, "duration_sec": round(duration, 2), "growing": growing})
        return info
    try:
        import cv2

        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        info.update({"fps": round(fps, 3), "frames": int(n), "duration_sec": round(n / fps, 2) if fps else None,
                     "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})
        cap.release()
    except Exception as exc:  # noqa: BLE001
        info["probe_error"] = str(exc)
    info["size_bytes"] = Path(video).stat().st_size
    return info


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------


def build_bundle(game_id: str, season_start: int,
                 base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
                 *, game_dir: Path | None = None, game_db: Path | None = None,
                 video: Path | None = None, feeds: dict | None = None) -> dict:
    """``feeds`` gives the NHL documents directly (``pbp``, ``boxscore``,
    ``shifts``; a missing key is read from the season's files): that is how a
    game still being played, which has no stored files yet, gets a bundle."""
    game_dir = Path(game_dir) if game_dir else identity_game_dir(game_id, season_start, base_directory)
    feeds = feeds or {}
    pbp = feeds.get("pbp") or load_play_by_play(game_id, season_start, base_directory)
    boxscore = (feeds["boxscore"] if "boxscore" in feeds
                else _read_json(i_config.boxscore_path(game_id, season_start, base_directory)))
    shifts = (feeds["shifts"] if "shifts" in feeds
              else _read_json(i_config.shifts_path(game_id, season_start, base_directory)))
    game = GamePeriods.from_play_by_play(pbp)
    roster = build_roster(pbp, boxscore)

    found_video, found_db = find_video(game_id, game_dir)
    video = Path(video) if video else found_video
    game_db = Path(game_db) if game_db else found_db
    clock_index = clock_runs = None
    coverage = coverage_block(game_dir, game)
    rows = read_clock_rows(Path(game_db)) if game_db and Path(game_db).is_file() else None
    spans = [{"period": s["period"], "game_clock_elapsed_span": s["clock_elapsed_span"]}
             for s in coverage["segments"]]
    if rows is not None or spans:
        validate_clock(game_id, pbp, rows, spans or None)
    if rows is not None:
        clock_index = GameClockIndex(rows)
        clock_runs = game_clock_runs(VideoGameClock.from_game_db(game_db))

    plays = normalize_plays(pbp, game, roster, clock_index)
    on_ice = shifts_on_ice(shifts, roster)
    totals = team_totals(plays, pbp, boxscore, roster)
    teams = {}
    for side in ("home", "away"):
        t = pbp.get(f"{side}Team") or {}
        teams[side] = {
            "id": t.get("id"), "abbrev": t.get("abbrev"),
            "name": (t.get("commonName") or {}).get("default"),
            "place": (t.get("placeName") or {}).get("default"),
            "logo": t.get("logo"), "dark_logo": t.get("darkLogo"),
            "score": t.get("score"), "sog": t.get("sog"),
        }
    hs, as_ = teams["home"]["score"] or 0, teams["away"]["score"] or 0
    winner = "home" if hs > as_ else "away" if as_ > hs else None
    goals = goal_rows(plays, roster, on_ice)
    players = {side: boxscore_players(boxscore, side) for side in ("home", "away")}
    add_on_ice_goals(players, goals)

    deep = deep_block(game_dir, game)
    return {
        "contract": GAME_BUNDLE_CONTRACT,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "game": {
            "id": game_id, "season": pbp.get("season"), "game_type": pbp.get("gameType"),
            "date": pbp.get("gameDate"), "venue": (pbp.get("venue") or {}).get("default"),
            "venue_location": (pbp.get("venueLocation") or {}).get("default"),
            "start_utc": pbp.get("startTimeUTC"), "state": pbp.get("gameState"),
            # a game still being played: "winner" is then the team in front, and the clock says where it stands
            "final": pbp.get("gameState") in FINAL_STATES,
            "clock": {"period": (pbp.get("periodDescriptor") or {}).get("number"),
                      "time_remaining": (pbp.get("clock") or {}).get("timeRemaining"),
                      "running": (pbp.get("clock") or {}).get("running"),
                      "intermission": (pbp.get("clock") or {}).get("inIntermission")},
            "outcome": pbp.get("gameOutcome"), "winner": winner,
            "teams": teams,
            "periods": [{"number": p.number, "type": p.period_type, "start_sec": p.start_sec,
                         "length_sec": p.length_sec, "home_defending_side": p.home_defending_side}
                        for p in sorted(game.periods.values(), key=lambda p: p.number)],
        },
        "video": {**video_info(video), "game_db": str(game_db) if game_db else None,
                  "clock_runs": clock_runs, "clock_available": clock_index is not None},
        "roster": roster,
        "team_stats": totals,
        "players": players,
        "plays": plays,
        "goals": goals,
        "penalties": penalty_rows(plays),
        "deep": deep,
        "coverage": coverage,
        "provenance": provenance_block(game_dir),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--season-start", type=int, default=None)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--game-dir", default=None)
    ap.add_argument("--game-db", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None, help="default: <game-dir>/metrics/game_bundle.json")
    args = ap.parse_args(argv)
    season = args.season_start or season_start_from_game_id(args.game_id)
    game_dir = Path(args.game_dir) if args.game_dir else identity_game_dir(args.game_id, season, args.base_directory)
    bundle = build_bundle(args.game_id, season, args.base_directory, game_dir=game_dir,
                          game_db=Path(args.game_db) if args.game_db else None,
                          video=Path(args.video) if args.video else None)
    out = Path(args.out) if args.out else game_dir / "metrics" / "game_bundle.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, bundle)
    g = bundle["game"]
    print(f"{g['teams']['away']['abbrev']} {g['teams']['away']['score']} @ "
          f"{g['teams']['home']['abbrev']} {g['teams']['home']['score']}  "
          f"plays {len(bundle['plays'])} (video-stamped "
          f"{sum(1 for p in bundle['plays'] if p['video_time_sec'] is not None)}), "
          f"goals {len(bundle['goals'])}, penalties {len(bundle['penalties'])}, "
          f"deep {bundle['deep']['available']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
