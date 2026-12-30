"""Type full-game entry claims with the serialized production model.

The clip evaluators featurise rows via `factorized_experiment.build`, which
is welded to the hand-charted clip corpus (entries.jsonl, npclf sidecar files). A
full game has richer substrate: production identity TRACKS whose `clf`
probs are the same classifier family npclf provides per detection, plus
team and roster identity. `TrackVision` adapts tracks to the exact
players_at/teams_at API the feature functions consume, and
`featurize_claim` mirrors build()'s row body (stage routing included) at a
claim's video time with delta = 0.

Substrate caveat, stated once and carried in the output: the typing model
was TRAINED on clip features built from raw camera detections + npclf
posteriors; the game apply path feeds it track-backed equivalents (fewer
ghosts, harder team posteriors). The comparison in
`metrics.puck_entries --typing` is the empirical check on that transfer.
"""

from __future__ import annotations

import bisect
import math

from deephockeyvision.events.zone_geometry import _zone_of
from deephockeyvision.events.arm_features import arm_features
from deephockeyvision.events.blue_line_depth import _depth
from deephockeyvision.events.entry_typing_features import F_CROSS0, F_PLAYER0, WIDE_GAP_S, _approach_features, _behind_skaters_2d_features, _behind_skaters_features, _camera_pan_features, _goalie_features, _set_features, _team_features, _traj_features, _tube_features
from deephockeyvision.events.production_puck import ProdPuck

_TOL_S = 0.06
_PLAYER_MASS_MIN = 0.5


class TrackVision:
    """players_at/teams_at over production tracks (RichVision-compatible)."""

    def __init__(self, tracks: list[dict]):
        self._by_time: dict[float, list[tuple]] = {}
        for tr in tracks or []:
            team = tr.get("team")
            probs = (tr.get("clf") or {}).get("probs") or []
            h = float(probs[0]) if len(probs) >= 2 else None
            a = float(probs[1]) if len(probs) >= 2 else None
            for fr in tr.get("frames") or []:
                t, x, y = fr.get("video_time_sec"), fr.get("x_in"), fr.get("y_in")
                if t is None or x is None or y is None:
                    continue
                self._by_time.setdefault(round(float(t), 2), []).append(
                    (float(x), float(y), h, a, team))
        self._times = sorted(self._by_time)

    def _at(self, tv: float):
        if not self._times:
            return None
        import bisect
        i = bisect.bisect_left(self._times, round(tv, 2))
        best = None
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(self._times) and abs(self._times[j] - tv) <= _TOL_S:
                if best is None or abs(self._times[j] - tv) < abs(best - tv):
                    best = self._times[j]
        return None if best is None else self._by_time[best]

    def players_at(self, tv: float, *, veto: bool = False):
        pts = self._at(tv)
        if pts is None:
            return None
        out = []
        for x, y, h, a, _team in pts:
            if veto:
                mass = None if h is None else h + a
                if mass is not None and mass < _PLAYER_MASS_MIN:
                    continue
            out.append((x, y))
        return out or None

    def teams_at(self, tv: float, att_is_home: bool):
        pts = self._at(tv)
        if pts is None:
            return None
        out = []
        for x, y, h, a, team in pts:
            if team not in ("home", "away") or h is None or (h + a) < _PLAYER_MASS_MIN:
                continue
            p_att = h / (h + a) if att_is_home else a / (h + a)
            out.append((x, y, p_att, 1.0 - p_att))
        return out or None


def featurize_claim(*, t_video: float, side: str, att_is_home: bool,
                    prod: ProdPuck, vision: TrackVision, tracks: list[dict],
                    cam_payload: dict, det_frames: list[dict],
                    grid_span_s: float = 4.5) -> tuple[str, dict | None, bool]:
    """(stage, feats-or-None, wide_gap) for one claim, mirroring build()."""
    delta = 0.0
    t = float(t_video)
    grid = [t + 0.1 * k for k in range(-10, int(grid_span_s * 10) + 1)]
    puck_now = prod.puck_at(t)
    players_now = vision.players_at(t)
    F: dict = {}
    if puck_now is not None and players_now:
        base = arm_features(grid=grid, puck_at=prod.puck_at,
                            players_at=vision.players_at, t_cross=t, attack=side)
        vet = arm_features(grid=grid, puck_at=prod.puck_at,
                           players_at=lambda tt: vision.players_at(tt, veto=True),
                           t_cross=t, attack=side)
        if base is None:
            return "abstain", None, False
        stage = "crossing"
        F.update({k: base[k] for k in F_CROSS0})
        F.update({k + "_v": (vet or base)[k] for k in F_CROSS0})
    else:
        sf = _set_features(vision, delta, t, side, veto=False)
        sfv = _set_features(vision, delta, t, side, veto=True)
        rf = None
        if prod is not None:
            for tvv, xy in zip(prod.t, prod.xy):
                if tvv <= t or tvv > t + 3.0:
                    continue
                near = near_v = None
                pl = vision.players_at(tvv)
                if pl:
                    near = min(math.hypot(px - xy[0], py - xy[1]) for px, py in pl)
                plv = vision.players_at(tvv, veto=True)
                if plv:
                    near_v = min(math.hypot(px - xy[0], py - xy[1]) for px, py in plv)
                rf = {"reacq_delay_s": round(tvv - t, 2),
                      "reacq_depth_in": round(_depth(xy[0], side), 1),
                      "reacq_nearest_player_in": round(near, 1) if near is not None else float("nan"),
                      "reacq_nearest_player_in_v": round(near_v, 1) if near_v is not None else float("nan"),
                      "reacq_state_tracked": 1 if prod.state[prod.t.index(tvv)] == "tracked" else 0}
                break
        if sf is not None and rf is not None:
            stage = "delayed"
            F.update(sf)
            F.update({k + "_v": (sfv or sf)[k] for k in F_PLAYER0})
            F.update(rf)
        elif sf is not None:
            stage = "noreacq"
            F.update(sf)
            F.update({k + "_v": (sfv or sf)[k] for k in F_PLAYER0})
        else:
            return "abstain", None, False

    tf = _team_features(vision, prod, delta, t, side, att_is_home)
    if tf:
        F.update(tf)
    F.update(_traj_features(tracks, vision, delta, t, side))
    F.update(_tube_features(det_frames, delta, t, side))
    F.update(_goalie_features(tracks, delta, t, side))
    F.update(_camera_pan_features(cam_payload, delta, t))
    F.update(_approach_features(prod, t, side))
    F.update(_behind_skaters_features(prod, tracks, delta, t, side))
    F.update(_behind_skaters_2d_features(prod, tracks, delta, t, side))
    wide_gap = bool(not math.isnan(F.get("approach_gap_s", float("nan")))
                    and F["approach_gap_s"] > WIDE_GAP_S)
    return stage, F, wide_gap


# ------------------------------------------------------- crossing semantics
# A full-game adjudication of 2025030315, two rounds (2026-08-03),
# named three crossing classes that are not countable entries. Round 2
# rebuilt the rules on PLAY-BY-PLAY context after video review showed the
# geometry-only versions over-fired (4 of 5 reviewed clears were real
# entries — an interception, a dump-pass tip-in, a red-line dump, a
# breakaway pass). Every constant below is measured; failed signatures are
# recorded so nobody re-tries them:
#
# * line_jitter / continuation — a point pass hugs the blue line, camera
#   error briefly marks the puck outside, and the "re-entry" is claimed
#   while the attacking team never left. The assumed shallow-excursion
#   signature FAILED (the same camera error manufactures deep phantom
#   outside samples: 899 in on the specimen); the clean signal is the
#   offside law itself — attackers already inside at the claim, where
#   every genuine entry control measured ZERO. GOALIES are excluded from
#   the count (roster ids): on the dump-pass specimen the count was 5 only
#   because the MTL goalie was projected into the attacking zone by a
#   non-broadcast-camera stretch — 4 without him, and the entry is real.
#   Suppressed from the entry stream: it is a detection artifact.
# * stoppage_adjacent — ONLY an offside whistle at the crossing (PBP
#   stoppage reason). Round 1 flagged any segment end within 3 s, which
#   mislabeled real entries ending in goalie saves (2 adjudicated) and one
#   sitting 3 s before a GOAL. Kept, labeled — offside negates the entry
#   in the charting sense but the crossing happened.
# * clear_down — a conservative rule: a clear needs an ICING whistle
#   after the crossing, or a SHORTHANDED claiming team (PK clears are
#   legal, no icing) with physical release evidence. Even-strength release
#   evidence alone FAILED review (the 4 wrong specimens above); when in
#   doubt, err toward entry. Measured on the full game: all 6 PBP icings
#   sit +1.3..+3.2 s after a claim; matched clears went 18 -> 1 (the one
#   being the adjudicated seg10 icing dump-down).
# >=5, not >=3: at >=3 the first full-game run suppressed 2 hand-charted
# entries (recall 100 -> 98) — legal entries with attackers inside
# exist under DELAYED offside (attackers retreating as the puck enters).
# The jitter specimen measured 6 (goalie-free).
JITTER_MIN_ATTACKERS_INSIDE = 5
STOPPAGE_ADJ_END_S = 3.0
CLEAR_RELEASE_MIN_OUTSIDE_IN = 550.0
CLEAR_CAMERA_LOOKBACK_S = 4.0
# Camera release-evidence is SPEED-GATED, learned the hard way: on the
# first run "target was deep outside recently" classified 69 MATCHED real
# entries as clears — the broadcast camera sweeps up-ice on every normal
# rush. The discriminator is traversal speed: a rush pan follows skaters
# (~200-350 in/s), a clear whips after a flying puck. The gate applies to
# every claim source: puck-sourced clears are usually BLIND in flight, so
# their puck release reads near the line and only the camera saw the
# launch (both blind-flight specimens needed this). Round 2 keeps the gate
# but only under a shorthanded claimant — at even strength the specimen
# set showed it still catches breakout pans (seg24 red-line dump).
CLEAR_CAMERA_MIN_SPEED_IN_S = 500.0
# NOT wired, measured 2026-08-03 (probe_blip): "shallow blip" vetoes for
# the two D-section rows have NO clean margin on this game —
# the re-entry blip (190 in / 0.22 s / 0 tracked outside) is bracketed by
# three MATCHED real entries at (189 in, 0.28 s), (214 in, 0.1 s) and
# (221 in, 0.3 s, also coast-only, the seg47 entry right after a
# non-broadcast-camera stretch); the entry blip (175 in pen, 0.40 s dwell)
# sits next to matched whistle-truncated entries at (166 in, 0.32 s).
# Penetration/dwell are emitted as evidence instead, for future rounds.


def classify_crossing(*, t_video: float, side: str, claiming_team_side: str,
                      prod: ProdPuck, tracks: list[dict],
                      cam_trace: list[tuple[float, float, float]],
                      segment_last_t: float | None,
                      claim_source: str = "production_puck",
                      icing_after: bool = False,
                      claimant_shorthanded: bool = False,
                      stoppage_reason: str | None = None,
                      goalie_ids: frozenset | set = frozenset()) -> tuple[str, dict]:
    """(crossing_class, evidence). Classes: entry / clear_down /
    stoppage_adjacent / line_jitter — only line_jitter is a suppression.

    The three PBP inputs (icing_after, claimant_shorthanded,
    stoppage_reason) default to the no-information state, under which
    everything except jitter classifies as a plain entry — the
    err-toward-entry direction."""
    from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT
    line = BLUE_RIGHT if side == "right" else BLUE_LEFT

    n_att_in = 0
    for tr in tracks or []:
        if tr.get("team") != claiming_team_side:
            continue
        if (tr.get("identity") or {}).get("player_id") in goalie_ids:
            continue
        for fr in tr.get("frames") or []:
            t = fr.get("video_time_sec")
            if t is None or abs(float(t) - t_video) > 0.1:
                continue
            x = fr.get("x_in")
            if x is not None and _zone_of(float(x), side) == "inside":
                n_att_in += 1
            break

    release_puck = None
    for t, (x, _y), st in zip(prod.t, prod.xy, prod.state):
        if st == "tracked" and t <= t_video and _zone_of(x, side) == "outside":
            release_puck = abs(x - line)
    # Per-POINT scan, not deepest-point: the camera often SITS deep during
    # defensive-zone play before the whip, so deepest-to-claim average
    # speed dilutes to a rush-pan number (283 in/s on a specimen whose whip
    # ran 851 in/s from the 974 in point). A point qualifies when it is
    # both deep AND reachable at flying-puck speed; a rush pan's deep
    # points are seconds old and its recent points shallow.
    release_cam = None
    for t, x, _y in cam_trace or []:
        if not (t_video - CLEAR_CAMERA_LOOKBACK_S <= t <= t_video - 0.2):
            continue
        if _zone_of(x, side) != "outside":
            continue
        d = abs(x - line)
        if d < CLEAR_RELEASE_MIN_OUTSIDE_IN:
            continue
        if d / (t_video - t) >= CLEAR_CAMERA_MIN_SPEED_IN_S:
            release_cam = d if release_cam is None else max(release_cam, d)
    release = max(v for v in (release_puck, release_cam, -1.0) if v is not None)

    seg_end_gap = (None if segment_last_t is None
                   else segment_last_t - t_video)

    # informational: how convincingly the puck ENTERED (for future
    # shallow-blip rounds — see the NOT-wired note above the constants)
    pen, dwell, pen_tracked = 0.0, None, 0
    for t, (x, _y), st in zip(prod.t, prod.xy, prod.state):
        if t < t_video:
            continue
        if _zone_of(x, side) == "inside":
            pen = max(pen, abs(x - line))
            pen_tracked += st == "tracked"
            dwell = t - t_video
        elif dwell is not None and t > t_video + 0.15:
            break

    ev = {"attackers_inside_at_claim": n_att_in,
          "release_outside_in": None if release < 0 else round(release, 1),
          "segment_end_gap_s": None if seg_end_gap is None else round(seg_end_gap, 2),
          "icing_after": icing_after,
          "claimant_shorthanded": claimant_shorthanded,
          "stoppage_reason": stoppage_reason,
          "penetration_in": round(pen, 1),
          "dwell_s": None if dwell is None else round(dwell, 2),
          "penetration_tracked_n": pen_tracked}

    if (n_att_in >= JITTER_MIN_ATTACKERS_INSIDE
            and (seg_end_gap is None or seg_end_gap > STOPPAGE_ADJ_END_S)):
        return "line_jitter", ev
    if (stoppage_reason == "offside"
            and seg_end_gap is not None and seg_end_gap < STOPPAGE_ADJ_END_S):
        return "stoppage_adjacent", ev
    if icing_after or (claimant_shorthanded
                       and release >= CLEAR_RELEASE_MIN_OUTSIDE_IN):
        return "clear_down", ev
    return "entry", ev


# ---------------------------------------------------------------- P2b field
# Entering-team attribution, deployable form the team of the
# last unambiguous controlled-possession anchor AT OR BEFORE the crossing,
# searched backward only — the dump-retrieval trap (nearest team AFTER a
# dump is the defender) is measured, so forward evidence never attributes.
# Emitted as an informational field; SUPPRESSION stays gated on the owner's
# adjudication (the rule mined from reference tracking scored ~94% on carries but only ~75% on
# dumps/failed against the hand-recorded enterer).
ANCHOR_RADIUS_IN = 60.0
ANCHOR_MARGIN_IN = 24.0
ANCHOR_LOOKBACK_S = 3.0
# Puck and player samples are joined by time. Full games sample both on the
# same lattice (exact match); goal-clip puck files sit one frame off the
# player lattice, so the nearest player sample within one frame is accepted.
ANCHOR_JOIN_TOL_S = 0.02


def entering_team_anchor(prod: ProdPuck, tracks: list[dict], t_video: float,
                         claiming_side: str) -> str:
    """'attacking' / 'defending' / 'unknown' for a claim at t_video.

    ``claiming_side`` is the home/away side the offensive-end assumption
    credits; the anchor either corroborates it (attacking) or refutes it
    (defending — the regroup/self-entry signature)."""
    by_time: dict[float, list[tuple[float, float, str]]] = {}
    for tr in tracks or []:
        team = tr.get("team")
        if team not in ("home", "away"):
            continue
        for fr in tr.get("frames") or []:
            t, x, y = fr.get("video_time_sec"), fr.get("x_in"), fr.get("y_in")
            if t is None or x is None or y is None:
                continue
            by_time.setdefault(round(float(t), 2), []).append(
                (float(x), float(y), team))
    if not by_time:
        return "unknown"
    times = sorted(by_time)
    tracked = [(t, xy) for t, xy, st in zip(prod.t, prod.xy, prod.state)
               if st == "tracked" and t_video - ANCHOR_LOOKBACK_S <= t <= t_video + 0.05]
    for t, (px, py) in sorted(tracked, reverse=True):
        pts = by_time.get(round(t, 2))
        if not pts:
            i = bisect.bisect_left(times, t)
            near = [times[j] for j in (i - 1, i) if 0 <= j < len(times)]
            near = [u for u in near if abs(u - t) <= ANCHOR_JOIN_TOL_S]
            if not near:
                continue
            pts = by_time[min(near, key=lambda u: abs(u - t))]
        best: dict[str, float] = {}
        for x, y, team in pts:
            d = math.hypot(x - px, y - py)
            best[team] = min(best.get(team, 1e9), d)
        ranked = sorted(best.items(), key=lambda kv: kv[1])
        d1 = ranked[0][1]
        d2 = ranked[1][1] if len(ranked) > 1 else 1e9
        if d1 <= ANCHOR_RADIUS_IN and d2 - d1 >= ANCHOR_MARGIN_IN:
            return "attacking" if ranked[0][0] == claiming_side else "defending"
    return "unknown"
