"""v0 heuristic puck-possession decoder: a state stream over player and puck positions.

Nearest-skater established runs, run-based carry tolerance and honest
abstention, as a whole-clip **state stream** on a 10 Hz frame grid:

* ``controlled(player)`` — a player holds an *established run*: nearest
  skater (goalies included, via the roster join) within ``reach_in`` of
  the puck, runs merged across ≤ ``run_gap_frames`` interruptions (the
  one-frame poke / position flicker lesson), total duration ≥ the min-dwell.
  Sub-dwell contacts never become control — a poke, tip, or drive-by
  stays ``loose``/``in_flight``.
* ``in_flight`` — free fast transport (internal only; every report folds
  it into ``loose``).
* ``loose`` — free slow puck.
* ``contested`` — ≥2 *opposing* players within ``battle_in`` of a slow
  uncontrolled puck, persisting ≥ ``contested_min_s``.
* ``unknown(puck_dropout)`` — puck unobserved longer than ``gap_max_s``
  (short holes carry the previous state forward);
  ``unknown(dead_play)`` — after the clip's estimated goal instant.

Derived layers: segments, and **turnover events** (established control
by team A → next established control by team B, stamped at the loss
instant, path ∈ direct / via_loose / via_contested; never across dead
play).

The trivial baselines are degenerate specs of the same decoder
(`BASELINES`): ``nearest`` (no dwell, no battle logic) and
``hysteresis`` (dwell only).

Frames are dicts with ``time_sec`` and ``entities`` (players with
``player_id``, ``team_abbrev``, ``x``, ``y``; the puck as ``type: "puck"``),
in rink inches.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import math

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.possession import config as p_config

STEP_S = p_config.STEP_SEC  # 0.1 s

# Bump on ANY decode-logic change that alters output for a fixed Spec —
# the Spec sha alone cannot see code changes (rev 1 initial; rev 2 input
# warm-up ramp censor; rev 3 faceoff-lineup censor; rev 4/5 ownership
# hysteresis built, measured on round01, and DEFAULTED OFF along with the
# run-core trim: each fixed one mined family while minting more errors in
# the other direction — trim traded carries 1:1, stickiness handed pinned
# battles to whoever sat nearest, tenure gate included. Both knobs remain
# for a velocity-aware revisit; rev 5 default behavior = rev 3.)
DECODER_REV = 5


# ---------------------------------------------------------------------------
# spec
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Spec:
    """v0 knobs. Defaults inherit the exit_possession_v003 constants where
    one exists (reach = the validated run-based carry radius); the dwell is
    provisional until the §6.1 study freezes it."""

    reach_in: float = 84.0          # candidate control radius (carry-validated)
    run_gap_frames: int = 1         # same-player run survives this many holes
    run_gap_max_s: float = 0.3      # ... if the hole is also short in time
    min_dwell_s: float = 0.4        # frozen by round01 (0.3 scored worse; ≥0.4 tied)
    incumbent_ratio: float = 1.0    # ownership stickiness DISABLED (1.0 =
                                    # incumbent holds only while nearest):
                                    # at 1.25 it rescued 3 pressured carries
                                    # but minted 8 battle-instants as
                                    # controlled on round01 — even tenure-
                                    # gated, because a pinned battle keeps
                                    # one player nearest ≥ the dwell. Knob
                                    # kept for a velocity-aware revisit.
    core_max_in: float = 1e9        # run-edge trim DISABLED by default: at
                                    # 66/76 in it traded real carries for
                                    # mints ~1:1 on round01 (mint and carry
                                    # distances overlap in rink geometry);
                                    # the knob stays for a velocity-aware v2
    flight_speed: float = 250.0     # in/s, central-diff; free+faster = in_flight
    battle_in: float = 96.0         # opposing players this close to a free puck
    battle_speed: float = 250.0     # puck slower than this can be contested
    # (battle knobs opened from 72/150 after the 2026-08-29 probe: position noise
    #  makes central-diff speed ~200 in/s at rest, and 72 in fired on 0.3% of
    #  live frames — too dead for the verdict banks to calibrate)
    contested_min_s: float = 0.3    # battle persistence
    gap_max_s: float = 0.5          # puck holes longer than this -> no_call
    speed_span_max_s: float = 0.4   # central-diff span cap (else speed unknown)
    contested_on: bool = True       # baselines switch these off
    flight_on: bool = True

    def sha(self) -> str:
        payload = {"rev": DECODER_REV, **dataclasses.asdict(self)}
        return hashlib.sha1(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:10]


V0 = Spec()
BASELINES = {
    "nearest": Spec(reach_in=120.0, min_dwell_s=STEP_S, run_gap_frames=0,
                    contested_on=False, flight_on=False),
    "hysteresis": Spec(reach_in=120.0, contested_on=False, flight_on=False),
}


# ---------------------------------------------------------------------------
# clip io
# ---------------------------------------------------------------------------


class GoalieCache:
    """game_id -> set of goalie player_id strings (roster join; the input
    types everyone 'skater', so goalies come from the roster)."""

    def __init__(self, season_start: int,
                 base_directory=t_config.DEFAULT_BASE_DIRECTORY):
        self.season_start = season_start
        self.base_directory = base_directory
        self._cache: dict[str, frozenset[str]] = {}

    def get(self, game_id: str) -> frozenset[str]:
        if game_id not in self._cache:
            ids: set[str] = set()
            try:
                from deephockeyvision.identity.game_roster import GameRoster

                roster = GameRoster.load(game_id, self.season_start, self.base_directory)
                ids = {str(pid) for pid, pl in roster.players.items() if pl.is_goalie}
            except Exception:  # noqa: BLE001 - roster is a nicety
                ids = set()
            self._cache[game_id] = frozenset(ids)
        return self._cache[game_id]


# ---------------------------------------------------------------------------
# frame extraction
# ---------------------------------------------------------------------------


def _rows(frames: list[dict]) -> list[dict]:
    """Per frame: t, puck xy (or None), players [(x, y, team, pid)]."""
    out = []
    for fr in frames:
        t = fr["time_sec"]  # KeyError, not a silent skip, on frames without the decoder key
        if t is None:
            continue
        puck = None
        players = []
        for e in fr.get("entities") or []:
            if e.get("type") == "puck" or str(e.get("entity_id")) == "puck":
                puck = (float(e["x"]), float(e["y"]))
                continue
            pid = e.get("player_id")
            team = e.get("team_abbrev")
            if pid is None or not team:
                continue
            players.append((float(e["x"]), float(e["y"]), str(team), str(pid)))
        out.append({"t": float(t), "puck": puck, "players": players})
    out.sort(key=lambda r: r["t"])
    return out


def _speeds(rows: list[dict], spec: Spec) -> dict[int, float | None]:
    """Puck speed per puck-frame index (central difference over neighbours;
    None when the bracketing span exceeds ``speed_span_max_s``)."""
    obs = [i for i, r in enumerate(rows) if r["puck"] is not None]
    speeds: dict[int, float | None] = {}
    for k, i in enumerate(obs):
        lo = obs[k - 1] if k > 0 else i
        hi = obs[k + 1] if k + 1 < len(obs) else i
        if hi == lo:
            speeds[i] = None
            continue
        dt = rows[hi]["t"] - rows[lo]["t"]
        if dt <= 0 or dt > spec.speed_span_max_s:
            speeds[i] = None
            continue
        (x0, y0), (x1, y1) = rows[lo]["puck"], rows[hi]["puck"]
        speeds[i] = math.hypot(x1 - x0, y1 - y0) / dt
    return speeds


# ---------------------------------------------------------------------------
# control runs
# ---------------------------------------------------------------------------


def candidate_runs(rows: list[dict], spec: Spec) -> list[dict]:
    """Maximal same-owner candidate runs over puck-observed frames.

    Candidate at a puck frame = the nearest player, if within ``reach_in``.
    A run breaks when the owner changes, the candidate disappears, or the
    puck goes unobserved past ``gap_max_s``. Runs of the same owner
    separated by ≤ ``run_gap_frames`` puck-frames AND ≤ ``run_gap_max_s``
    are then merged (poke / position-flicker tolerance).
    Returns ``{pid, team, i0, i1, t0, t1, n}`` (frame indices inclusive;
    merged runs may span hole frames).
    """
    raw: list[dict] = []
    prev_obs_t = None
    incumbent: tuple[str, str] | None = None  # (pid, team) of the last owner
    inc_since: float | None = None            # when their current tenure began
    for i, row in enumerate(rows):
        if row["puck"] is None:
            continue
        px, py = row["puck"]
        best = None
        inc_d = None
        for x, y, team, pid in row["players"]:
            d = math.hypot(x - px, y - py)
            if best is None or d < best[0]:
                best = (d, pid, team)
            if incumbent is not None and pid == incumbent[0]:
                inc_d = d
        broke_gap = prev_obs_t is not None and row["t"] - prev_obs_t > spec.gap_max_s
        prev_obs_t = row["t"]
        if broke_gap:
            incumbent, inc_since, inc_d = None, None, None
        cand = cand_d = None
        if best is not None and best[0] <= spec.reach_in:
            cand, cand_d = (best[1], best[2]), best[0]
            # ownership hysteresis (round01 mining, family B; rev 5): under
            # pressure the nearest player flickers and real carries shatter
            # into sub-dwell fragments. An ESTABLISHED incumbent (tenure ≥
            # the min-dwell) keeps candidacy while in reach unless the
            # challenger is decisively closer. Tenure gating is what keeps
            # scrambles honest — rev 4 gave stickiness to 0.2 s fragments
            # and handed battles to whoever grabbed the first frame.
            established_tenure = (
                incumbent is not None and inc_since is not None
                and row["t"] - inc_since + STEP_S >= spec.min_dwell_s - 1e-9)
            if (established_tenure and cand[0] != incumbent[0]
                    and inc_d is not None and inc_d <= spec.reach_in
                    and inc_d <= best[0] * spec.incumbent_ratio):
                cand, cand_d = incumbent, inc_d
        if cand is None:
            incumbent, inc_since = None, None
        elif incumbent is None or cand[0] != incumbent[0]:
            incumbent, inc_since = cand, row["t"]
        else:
            incumbent = cand
        if cand is None:
            continue
        raw.append({"pid": cand[0], "team": cand[1], "i": i, "t": row["t"],
                    "d": cand_d, "gap_break": broke_gap})

    # group consecutive candidate frames into runs
    runs: list[dict] = []
    for c in raw:
        if (runs and runs[-1]["pid"] == c["pid"] and not c["gap_break"]
                and c["i"] - runs[-1]["i1"] == _next_obs_step(rows, runs[-1]["i1"], c["i"])):
            runs[-1].update(i1=c["i"], t1=c["t"], n=runs[-1]["n"] + 1)
            runs[-1]["frames"].append((c["i"], c["t"], c["d"]))
        else:
            runs.append({"pid": c["pid"], "team": c["team"], "i0": c["i"],
                         "i1": c["i"], "t0": c["t"], "t1": c["t"], "n": 1,
                         "frames": [(c["i"], c["t"], c["d"])]})

    # merge same-owner runs across short interruptions
    merged: list[dict] = []
    for run in runs:
        if merged:
            prev = merged[-1]
            holes = _obs_between(rows, prev["i1"], run["i0"])
            if (run["pid"] == prev["pid"] and holes <= spec.run_gap_frames
                    and run["t0"] - prev["t1"] <= spec.run_gap_max_s + 1e-9):
                prev.update(i1=run["i1"], t1=run["t1"], n=prev["n"] + run["n"])
                prev["frames"].extend(run["frames"])
                continue
        merged.append({**run, "frames": list(run["frames"])})
    return merged


def _next_obs_step(rows: list[dict], i_prev: int, i_cur: int) -> int:
    """i_cur - i_prev when i_cur is the next puck observation after i_prev."""
    for j in range(i_prev + 1, i_cur):
        if rows[j]["puck"] is not None:
            return -1  # an observed frame sat between: not consecutive
    return i_cur - i_prev


def _obs_between(rows: list[dict], i_a: int, i_b: int) -> int:
    return sum(1 for j in range(i_a + 1, i_b) if rows[j]["puck"] is not None)


def established(runs: list[dict], spec: Spec) -> list[dict]:
    """Runs whose CORE clears the min-dwell.

    The core trims approach/departure edges — leading/trailing frames
    with owner distance ≥ ``core_max_in`` (round01 mining, family A: a
    touch-then-departure run kept claiming control while the puck slid
    away inside the reach radius; true carries measure d_mean p50 46 /
    max 60 in, so 66 in edges are never real carry time). Duration
    counts the frame step itself: n samples span (n-1)*0.1 s + one step.
    """
    out = []
    for run in runs:
        frames = run.get("frames") or []
        a, b = 0, len(frames) - 1
        while a <= b and frames[a][2] is not None and frames[a][2] >= spec.core_max_in:
            a += 1
        while b >= a and frames[b][2] is not None and frames[b][2] >= spec.core_max_in:
            b -= 1
        if a > b:
            continue
        core = frames[a:b + 1]
        t0, t1 = core[0][1], core[-1][1]
        if t1 - t0 + STEP_S >= spec.min_dwell_s - 1e-9:
            out.append({**run, "i0": core[0][0], "i1": core[-1][0],
                        "t0": t0, "t1": t1, "n": len(core),
                        "frames": core})
    return out


# ---------------------------------------------------------------------------
# the state stream
# ---------------------------------------------------------------------------


def clip_stream(frames: list[dict], *, spec: Spec = V0,
                goalies: frozenset[str] = frozenset(),
                goal_time: float | None = None) -> dict:
    """Decode one clip into the v0 possession stream.

    Returns ``{frames, segments, events, occupancy_s, spec_sha}`` where
    ``frames`` rows are ``(t, state, player_id, reason)`` on the frame grid
    (state uses the internal 5-state vocabulary; reports fold), segments
    merge identical semantics, and events are turnovers.
    """
    rows = _rows(frames)
    if not rows:
        return {"frames": [], "segments": [], "events": [], "occupancy_s": {},
                "spec_sha": spec.sha()}
    censored = _ramp_censor(rows)
    lineup = _faceoff_lineup_censor(rows)
    speeds = _speeds(rows, spec)
    control = established(candidate_runs(rows, spec), spec)
    ctl_at: dict[int, dict] = {}
    for run in control:
        for i in range(run["i0"], run["i1"] + 1):
            ctl_at.setdefault(i, run)

    # per-frame decode (pass 1: raw states; contested persistence in pass 2)
    states: list[tuple[float, str, str | None, str | None]] = []
    battle_flags: list[bool] = []
    last_state: tuple[str, str | None, str | None] = (p_config.LOOSE, None, None)
    prev_obs_t: float | None = None
    for i, row in enumerate(rows):
        t = row["t"]
        battle = False
        if i in censored:
            cur = (p_config.UNKNOWN, None, "window_censored")
        elif i in lineup:  # outranks control: the centres are on the puck
            cur = (p_config.UNKNOWN, None, "dead_play")
        elif goal_time is not None and t > goal_time + 1e-9:
            cur = (p_config.UNKNOWN, None, "dead_play")
        elif i in ctl_at:
            cur = (p_config.CONTROLLED, ctl_at[i]["pid"], None)
        elif row["puck"] is not None:
            px, py = row["puck"]
            near_teams = {team for x, y, team, _pid in row["players"]
                          if math.hypot(x - px, y - py) <= spec.battle_in}
            speed = speeds.get(i)
            slow = speed is None or speed < spec.battle_speed
            anyone_in_reach = any(
                math.hypot(x - px, y - py) <= spec.reach_in
                for x, y, _team, _pid in row["players"])
            if spec.contested_on and slow and len(near_teams) >= 2:
                battle = True
                cur = (p_config.LOOSE, None, None)  # promoted in pass 2
            elif (spec.flight_on and speed is not None
                    and speed >= spec.flight_speed and not anyone_in_reach):
                cur = (p_config.IN_FLIGHT, None, None)
            else:
                cur = (p_config.LOOSE, None, None)
        else:
            gap_ok = prev_obs_t is not None and t - prev_obs_t <= spec.gap_max_s
            # inside-control holes were already claimed by ctl_at
            cur = last_state if gap_ok else (p_config.UNKNOWN, None, "puck_dropout")
        if row["puck"] is not None:
            prev_obs_t = t
        states.append((t, *cur))
        battle_flags.append(battle)
        last_state = cur

    # pass 2: battle stretches >= contested_min_s become contested
    n_min = max(1, int(round(spec.contested_min_s / STEP_S)))
    i = 0
    while i < len(states):
        if battle_flags[i]:
            j = i
            while j + 1 < len(states) and battle_flags[j + 1]:
                j += 1
            if states[j][0] - states[i][0] + STEP_S >= n_min * STEP_S - 1e-9:
                for k in range(i, j + 1):
                    states[k] = (states[k][0], p_config.CONTESTED, None, None)
            i = j + 1
        else:
            i += 1

    segments = _segments(states)
    events = _turnovers(segments, spec)
    occ: dict[str, float] = collections.defaultdict(float)
    for seg in segments:
        occ[seg["state"]] += seg["t1"] - seg["t0"] + STEP_S
    return {
        "frames": [{"t": round(t, 3), "state": s, "player_id": pid,
                    "reason": reason}
                   for t, s, pid, reason in states],
        "segments": segments,
        "events": events,
        "occupancy_s": {k: round(v, 2) for k, v in sorted(occ.items())},
        "goalie_controlled_s": round(sum(
            seg["t1"] - seg["t0"] + STEP_S for seg in segments
            if seg["state"] == p_config.CONTROLLED
            and seg.get("player_id") in goalies), 2),
        "spec_sha": spec.sha(),
    }


DOT_RADIUS_IN = 40.0     # puck parked this close to a faceoff dot
LINEUP_SPAN_IN = 25.0    # total puck drift over the parked run
LINEUP_MIN_S = 1.2       # parked at least this long
LINEUP_NEAR_IN = 60.0    # the centres stand this close
LINEUP_BOTH_FRAC = 0.6   # both teams present on this share of run frames


def _faceoff_dots() -> list[tuple[float, float]]:
    g = t_config.rink_geometry()["faceoff"]
    dots = [(g["center"]["x"], g["center"]["y"])]
    dots += [(d["x"], d["y"]) for d in g["neutral_spots"]]
    dots += [(d["x"], d["y"]) for d in g["end_circles"]]
    return dots


def _faceoff_lineup_censor(rows: list[dict]) -> set[int]:
    """Pre-drop faceoff lineups → dead play (2026-08-30).

    Round01 sampled several instants BEFORE the puck drop; a reviewer
    marks them dead. Geometrically a lineup is a 'battle' (opposing players
    around a slow free puck) and the centres even mint fake control, so
    the decoder must recognize it: puck parked (≤ span over ≥ min-dwell
    time) within a dot radius, with BOTH teams inside centre distance on
    most frames. The run ends when the puck leaves — the drop itself.
    Post-whistle milling away from dots is NOT caught here (PBP
    stoppages are the later, planned mask).
    """
    dots = _faceoff_dots()
    on_dot_rows: list[tuple[int, float, tuple, int, bool]] = []
    for i, row in enumerate(rows):
        p = row["puck"]
        if p is None:
            continue
        d, best = min(
            (math.hypot(dx - p[0], dy - p[1]), k)
            for k, (dx, dy) in enumerate(dots))
        if d > DOT_RADIUS_IN:
            on_dot_rows.append((i, row["t"], p, -1, False))
            continue
        both = len({team for x, y, team, _pid in row["players"]
                    if math.hypot(x - p[0], y - p[1]) <= LINEUP_NEAR_IN}) >= 2
        on_dot_rows.append((i, row["t"], p, best, both))

    # split into PARKED stretches: every point within LINEUP_SPAN_IN of the
    # stretch's first point, same dot, no long observation hole. The drop
    # (or the post-drop scrum drifting off the anchor) ends the stretch —
    # a whole-run span test would let the aftermath disqualify the parked
    # prefix (that bug shipped first: specimen run t=0..4.1 span 40 in).
    out: set[int] = set()
    stretch: list[tuple[int, float, tuple, int, bool]] = []

    def flush():
        if not stretch:
            return
        dur = stretch[-1][1] - stretch[0][1] + STEP_S
        both_n = sum(1 for s in stretch if s[4])
        if dur >= LINEUP_MIN_S and both_n >= LINEUP_BOTH_FRAC * len(stretch):
            out.update(range(stretch[0][0], stretch[-1][0] + 1))

    for entry in on_dot_rows:
        i, t, p, dot, _both = entry
        if stretch:
            i0, t0, p0, dot0, _ = stretch[0]
            parked = (dot == dot0 and t - stretch[-1][1] <= 0.5
                      and math.hypot(p[0] - p0[0], p[1] - p0[1]) <= LINEUP_SPAN_IN)
            if not parked:
                flush()
                stretch = []
        if dot >= 0 and not stretch:
            stretch = [entry]
        elif dot >= 0:
            stretch.append(entry)
    flush()
    return out


def _ramp_censor(rows: list[dict]) -> set[int]:
    """Frame indices in the input feed's warm-up/wind-down ramp.

    Specimen `2024021028_1184` (2026-08-30): the first frame holds a
    single player, all 12 appear one frame later — the feed streams
    entities in at the clip-window edges. Corpus census (400 clips): 3.8%
    of clips have a head ramp (usually 1-2 frames, max seen 5.6 s), 2%
    a 1-2 frame tail ramp. Leading/trailing frames whose on-ice count
    sits below (median - 2) are `unknown(window_censored)` — a clip-window
    artifact, never scored and never sampled. Only applied when the
    clip's stable count looks like real hockey (median ≥ 8: covers 5v5
    through 3v3+goalies), so synthetic/degenerate inputs are untouched.
    """
    counts = [len(r["players"]) for r in rows]
    ordered = sorted(counts)
    stable = ordered[len(ordered) // 2]
    if stable < 8:
        return set()
    thr = stable - 2
    out: set[int] = set()
    for i, c in enumerate(counts):
        if c >= thr:
            break
        out.add(i)
    for j in range(len(counts) - 1, -1, -1):
        if counts[j] >= thr or j in out:
            break
        out.add(j)
    return out


def _segments(states) -> list[dict]:
    segs: list[dict] = []
    for t, state, pid, reason in states:
        if (segs and segs[-1]["state"] == state and segs[-1]["player_id"] == pid
                and segs[-1]["reason"] == reason):
            segs[-1]["t1"] = round(t, 3)
            continue
        segs.append({"t0": round(t, 3), "t1": round(t, 3), "state": state,
                     "player_id": pid, "reason": reason})
    return segs


def _turnovers(segments: list[dict], spec: Spec,
               team_of: dict[str, str] | None = None) -> list[dict]:
    """Contract §3.3: control(team A) → next control(team B ≠ A), never
    across dead play; stamped at the loss instant; path from the states in
    between (contested ≥0.3 s > direct <0.5 s gap > via_loose)."""
    del spec
    ctl = [(k, s) for k, s in enumerate(segments)
           if s["state"] == p_config.CONTROLLED]
    out: list[dict] = []
    for (ka, a), (kb, b) in zip(ctl, ctl[1:]):
        team_a, team_b = a.get("team"), b.get("team")
        if team_of:
            team_a = team_of.get(a["player_id"] or "", team_a)
            team_b = team_of.get(b["player_id"] or "", team_b)
        between = segments[ka + 1:kb]
        if any(s["state"] == p_config.UNKNOWN
               and s["reason"] in ("dead_play", "window_censored")
               for s in between):
            continue
        if team_a is None or team_b is None or team_a == team_b:
            continue
        contested_s = sum(s["t1"] - s["t0"] + STEP_S for s in between
                          if s["state"] == p_config.CONTESTED)
        no_call_s = sum(s["t1"] - s["t0"] + STEP_S for s in between
                        if s["state"] == p_config.UNKNOWN)
        gap_s = round(b["t0"] - a["t1"], 3)
        if contested_s >= 0.3 - 1e-9:
            path = "via_contested"
        elif gap_s < 0.5:
            path = "direct"
        else:
            path = "via_loose"
        out.append({"t_loss": a["t1"], "from_player": a["player_id"],
                    "from_team": team_a, "to_player": b["player_id"],
                    "to_team": team_b, "path": path, "gap_s": gap_s,
                    "contested_s": round(contested_s, 2),
                    "no_call_gap_s": round(no_call_s, 2)})
    return out


def instant_context(frames: list[dict], t: float, *, spec: Spec = V0) -> dict:
    """The decoder's own view of one instant — for verdict-round mining.

    Reports the nearest players, puck speed, and the candidate run (if
    any) covering the instant: its duration, how CLOSE the owner ever
    gets, and the co-movement between owner and puck over the run (a
    carried puck travels with its carrier; a merely-nearby player does
    not track a free puck).
    """
    rows = _rows(frames)
    speeds = _speeds(rows, spec)
    i = min(range(len(rows)), key=lambda k: abs(rows[k]["t"] - t))
    row = rows[i]
    out: dict = {"t": row["t"], "puck": row["puck"],
                 "puck_speed": round(speeds.get(i), 1) if speeds.get(i) else speeds.get(i)}
    if row["puck"] is not None:
        px, py = row["puck"]
        near = sorted((math.hypot(x - px, y - py), team, pid)
                      for x, y, team, pid in row["players"])[:3]
        out["nearest"] = [{"d_in": round(d, 1), "team": team, "pid": pid}
                          for d, team, pid in near]
    run = next((r for r in candidate_runs(rows, spec)
                if r["i0"] <= i <= r["i1"]), None)
    if run is not None:
        pid = run["pid"]
        ds, own_pts, pk_pts = [], [], []
        for k in range(run["i0"], run["i1"] + 1):
            rk = rows[k]
            if rk["puck"] is None:
                continue
            for x, y, _team, p in rk["players"]:
                if p == pid:
                    ds.append(math.hypot(x - rk["puck"][0], y - rk["puck"][1]))
                    own_pts.append((x, y))
                    pk_pts.append(rk["puck"])
                    break
        travel = (math.hypot(pk_pts[-1][0] - pk_pts[0][0],
                             pk_pts[-1][1] - pk_pts[0][1]) if len(pk_pts) > 1 else 0.0)
        own_travel = (math.hypot(own_pts[-1][0] - own_pts[0][0],
                                 own_pts[-1][1] - own_pts[0][1]) if len(own_pts) > 1 else 0.0)
        out["run"] = {
            "pid": pid, "team": run["team"], "n": run["n"],
            "dur_s": round(run["t1"] - run["t0"] + STEP_S, 1),
            "d_min_in": round(min(ds), 1) if ds else None,
            "d_mean_in": round(sum(ds) / len(ds), 1) if ds else None,
            "puck_travel_in": round(travel, 1),
            "owner_travel_in": round(own_travel, 1),
            "co_travel_gap_in": round(abs(travel - own_travel), 1),
        }
    return out


def attach_teams(stream: dict, frames: list[dict]) -> dict:
    """Stamp each controlled segment/event with the controller's team and
    (re)derive turnovers — team comes from the entity rows."""
    team_of: dict[str, str] = {}
    for fr in frames:
        for e in fr.get("entities") or []:
            pid, team = e.get("player_id"), e.get("team_abbrev")
            if pid is not None and team:
                team_of.setdefault(str(pid), str(team))
    for seg in stream["segments"]:
        if seg["state"] == p_config.CONTROLLED and seg["player_id"]:
            seg["team"] = team_of.get(seg["player_id"])
    stream["events"] = _turnovers(stream["segments"], V0, team_of)
    return stream
