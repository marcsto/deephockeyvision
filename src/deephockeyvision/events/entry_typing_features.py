"""Feature builders for the production zone-entry typer.

Moved verbatim from ``deephockeyvision.events.factorized_experiment`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import math
import statistics
from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT, _zone_of
from deephockeyvision.events.clip_time import clip_to_video
from deephockeyvision.events.blue_line_depth import _depth


PLAYER_MASS_MIN = 0.5


# ---- feature sets, cumulative ------------------------------------------------
F_CROSS0 = ["nearest_any_in", "players_inside_any", "any_reach_s"]


F_PLAYER0 = ["n_inside_at_cross", "n_inside_p1", "n_inside_p2", "d_inside_0_to_2",
             "deepest_depth_p1_in", "deepest_depth_p2_in", "mean_depth_p2_in",
             "spread_y_p1_in"]


# ---- the wide-gap stage (2026-08-01, the physics argument) ----------------
# A crossing whose bracketing DETECTIONS are more than WIDE_GAP_S apart is a
# different measurement problem from one the detector watched across the line:
# every feature built from "where the puck was at the crossing" is really
# built from the tracker's interpolation. What survives is the physics of the
# two real sightings. Measured on exactly those rows, approach speed scores
# AUC 0.929 and reacquisition depth 0.911, against 0.79 and 0.59 on rows the
# detector did watch — the signal is strongest precisely where the current
# policy throws the crossing away.
WIDE_GAP_S = 1.0


class RichVision:
    """Camera players with npclf posteriors joined by (frame, det index)."""

    def __init__(self, cam_payload: dict, npclf_payload: dict | None):
        probs_by = {}
        for fi, dets in ((npclf_payload or {}).get("frames") or {}).items():
            for d in dets:
                probs_by[(int(fi), int(d["det"]))] = d["probs"]
        rows = []
        for fr in cam_payload.get("frames") or []:
            tv = fr.get("video_time_sec")
            if tv is None or not fr.get("passed_gate"):
                continue
            fi = int(fr["frame_index"])
            pts = []
            for di, p in enumerate(fr.get("players") or []):
                if p.get("x_in") is None or not p.get("on_rink", True):
                    continue
                pr = probs_by.get((fi, di))
                pts.append((float(p["x_in"]), float(p["y_in"]),
                            None if pr is None else float(pr[0]),   # p_home
                            None if pr is None else float(pr[1])))  # p_away
            rows.append((float(tv), pts))
        rows.sort(key=lambda r: r[0])
        self.t = [r[0] for r in rows]
        self.pts = [r[1] for r in rows]
        self._pool_posteriors()

    def _pool_posteriors(self, radius_in: float = 40.0, span: int = 2):
        """Average each detection's npclf posterior over spatially-matched
        detections in the ±``span`` adjacent classified frames.

        Codex's top lever: the cache holds soft per-frame posteriors but the
        features consumed frame-local values — one blurry crop's flicker
        became the row's team. This is track pooling without needing track
        ids: nearest-neighbour under 40 in across adjacent frames IS the
        same skater at 15 Hz.
        """
        pooled = []
        for i, pts in enumerate(self.pts):
            new = []
            for x, y, h, a in pts:
                if h is None:
                    new.append((x, y, h, a))
                    continue
                hs, as_ = [h], [a]
                for j in range(max(0, i - span), min(len(self.pts), i + span + 1)):
                    if j == i:
                        continue
                    best = None
                    for x2, y2, h2, a2 in self.pts[j]:
                        if h2 is None:
                            continue
                        d = ((x2 - x) ** 2 + (y2 - y) ** 2) ** 0.5
                        if d <= radius_in and (best is None or d < best[0]):
                            best = (d, h2, a2)
                    if best is not None:
                        hs.append(best[1])
                        as_.append(best[2])
                new.append((x, y, sum(hs) / len(hs), sum(as_) / len(as_)))
            pooled.append(new)
        self.pts = pooled

    def at(self, tv: float, tol: float = 0.20):
        if not self.t:
            return None
        import bisect
        i = bisect.bisect_left(self.t, tv)
        best = None
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(self.t) and abs(self.t[j] - tv) <= tol:
                if best is None or abs(self.t[j] - tv) < abs(self.t[best] - tv):
                    best = j
        return None if best is None else self.pts[best]

    def players_at(self, tv: float, *, veto: bool = False):
        pts = self.at(tv)
        if pts is None:
            return None
        if not veto:
            return [(x, y) for x, y, _h, _a in pts] or None
        out = []
        for x, y, h, a in pts:
            mass = None if h is None else h + a
            if mass is None or mass >= PLAYER_MASS_MIN:
                out.append((x, y))
        return out or None

    def teams_at(self, tv: float, att_is_home: bool):
        """[(x, y, p_att, p_def)] for classified, player-mass-passing dets."""
        pts = self.at(tv)
        if pts is None:
            return None
        out = []
        for x, y, h, a in pts:
            if h is None or (h + a) < PLAYER_MASS_MIN:
                continue
            p_att = h / (h + a) if att_is_home else a / (h + a)
            out.append((x, y, p_att, 1.0 - p_att))
        return out or None


def _set_features(vision: RichVision, delta, t_cross, attack, *, veto: bool):
    def at(dt):
        return vision.players_at(clip_to_video(t_cross + dt, delta), veto=veto)
    p0, p1, p2 = at(0.0), at(1.0), at(2.0)
    if not p0:
        return None
    def inside(ps):
        return sum(1 for x, _y in ps or [] if _zone_of(x, attack) == "inside")
    def depths(ps):
        return [_depth(x, attack) for x, _y in ps or [] if _zone_of(x, attack) == "inside"]
    d1, d2 = depths(p1), depths(p2)
    ys = [y for _x, y in p1 or []]
    return {
        "n_inside_at_cross": inside(p0), "n_inside_p1": inside(p1),
        "n_inside_p2": inside(p2), "d_inside_0_to_2": inside(p2) - inside(p0),
        "deepest_depth_p1_in": round(max(d1), 1) if d1 else 0.0,
        "deepest_depth_p2_in": round(max(d2), 1) if d2 else 0.0,
        "mean_depth_p2_in": round(statistics.fmean(d2), 1) if d2 else 0.0,
        "spread_y_p1_in": round(max(ys) - min(ys), 1) if len(ys) > 1 else 0.0,
    }


def _team_features(vision: RichVision, prod, delta, t_cross, attack, att_is_home):
    tv0 = clip_to_video(t_cross, delta)
    tp = vision.teams_at(tv0, att_is_home)
    if not tp:
        return None
    atts = [(x, y) for x, y, pa, _pd in tp if pa >= 0.5]
    defs = [(x, y) for x, y, pa, _pd in tp if pa < 0.5]
    out = {
        "att_inside_p1": 0, "def_inside_p1": 0,
        "od_gap_at_cross_in": None, "od_gap_p15_in": None, "od_gap_change_in": None,
        "att_deepest_p1_in": 0.0, "def_deepest_p1_in": 0.0,
        "team_conf_mean": round(statistics.fmean(max(pa, 1 - pa) for _x, _y, pa, _pd in tp), 3),
        "reacq_nearest_team": float("nan"),
        "reacq_nearest_att_in": float("nan"), "reacq_nearest_def_in": float("nan"),
    }
    # O/D gap: nearest defender to the line-front attacker
    if atts and defs:
        line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
        ax, ay = min(atts, key=lambda p: abs(p[0] - line))
        out["od_gap_at_cross_in"] = round(min(math.hypot(x - ax, y - ay) for x, y in defs), 1)
    tp1 = vision.teams_at(clip_to_video(t_cross + 1.0, delta), att_is_home)
    if tp1:
        out["att_inside_p1"] = sum(1 for x, _y, pa, _pd in tp1
                                   if pa >= 0.5 and _zone_of(x, attack) == "inside")
        out["def_inside_p1"] = sum(1 for x, _y, pa, _pd in tp1
                                   if pa < 0.5 and _zone_of(x, attack) == "inside")
        da = [_depth(x, attack) for x, _y, pa, _pd in tp1 if pa >= 0.5]
        dd = [_depth(x, attack) for x, _y, pa, _pd in tp1 if pa < 0.5]
        out["att_deepest_p1_in"] = round(max(da), 1) if da else 0.0
        out["def_deepest_p1_in"] = round(max(dd), 1) if dd else 0.0
    tp15 = vision.teams_at(clip_to_video(t_cross + 1.5, delta), att_is_home)
    if tp15 and atts and defs:
        line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
        a15 = [(x, y) for x, y, pa, _pd in tp15 if pa >= 0.5]
        d15 = [(x, y) for x, y, pa, _pd in tp15 if pa < 0.5]
        if a15 and d15:
            ax, ay = min(a15, key=lambda p: abs(p[0] - line))
            g15 = min(math.hypot(x - ax, y - ay) for x, y in d15)
            out["od_gap_p15_in"] = round(g15, 1)
            if out["od_gap_at_cross_in"] is not None:
                out["od_gap_change_in"] = round(g15 - out["od_gap_at_cross_in"], 1)
    # race-to-the-puck (camera-side): FIXED +1.5/+2.5 s
    # samples of the production puck (coasted allowed — measured no worse
    # than tracked), mirroring the reference-tracking race features (AUC 0.882 alone).
    # First-reacquisition context kept as before.
    if prod is not None:
        for dt, key in ((1.5, "race_team_p15"), (2.5, "race_team_p25")):
            xy = prod.puck_at(tv0 + dt)
            tpr = vision.teams_at(tv0 + dt, att_is_home) if xy else None
            if xy and tpr:
                na = [math.hypot(x - xy[0], y - xy[1]) for x, y, pa, _pd in tpr if pa >= 0.5]
                nd = [math.hypot(x - xy[0], y - xy[1]) for x, y, pa, _pd in tpr if pa < 0.5]
                if na and nd:
                    out[key] = -1.0 if min(na) < min(nd) else 1.0
                    out[key + "_margin_in"] = round(min(nd) - min(na), 1)
        for tv, xy in zip(prod.t, prod.xy):
            if tv <= tv0 or tv > tv0 + 3.0:
                continue
            tpr = vision.teams_at(tv, att_is_home)
            if tpr:
                na = [math.hypot(x - xy[0], y - xy[1]) for x, y, pa, _pd in tpr if pa >= 0.5]
                nd = [math.hypot(x - xy[0], y - xy[1]) for x, y, pa, _pd in tpr if pa < 0.5]
                if na:
                    out["reacq_nearest_att_in"] = round(min(na), 1)
                if nd:
                    out["reacq_nearest_def_in"] = round(min(nd), 1)
                if na and nd:
                    out["reacq_nearest_team"] = -1.0 if min(na) < min(nd) else 1.0
            break
    for k in ("race_team_p15", "race_team_p15_margin_in",
              "race_team_p25", "race_team_p25_margin_in"):
        out.setdefault(k, float("nan"))
    # missing evidence stays missing: HistGradientBoosting handles NaN
    # natively, and 999/0 conflated absence with physical measurements
    nan = float("nan")
    for k in ("od_gap_at_cross_in", "od_gap_p15_in", "od_gap_change_in"):
        if out[k] is None:
            out[k] = nan
    return out


def _traj_features(tracks: list[dict], vision: RichVision, delta, t_cross, attack):
    tv0 = clip_to_video(t_cross, delta)
    sign = 1.0 if attack == "right" else -1.0
    p0 = vision.players_at(tv0, veto=True)
    p2 = vision.players_at(clip_to_video(t_cross + 2.0, delta), veto=True)
    out = {"centroid_advance_0_to_2_in": 0.0, "depth_p90_advance_in": 0.0,
           "inside_flux": 0, "spread_change_in": 0.0,
           "vx_attack_p50": 0.0, "vx_attack_p90": 0.0, "speed_p90": 0.0}
    def stats(ps):
        ins = [(_depth(x, attack), y) for x, y in ps or [] if _zone_of(x, attack) == "inside"]
        if not ins:
            return None
        depths = sorted(d for d, _y in ins)
        ys = [y for _d, y in ins]
        return (statistics.fmean(depths), depths[int(0.9 * (len(depths) - 1))],
                (max(ys) - min(ys)) if len(ys) > 1 else 0.0, len(ins))
    s0, s2 = stats(p0), stats(p2)
    if s0 and s2:
        out["centroid_advance_0_to_2_in"] = round(s2[0] - s0[0], 1)
        out["depth_p90_advance_in"] = round(s2[1] - s0[1], 1)
        out["spread_change_in"] = round(s2[2] - s0[2], 1)
        out["inside_flux"] = s2[3] - s0[3]
    vxs, sps = [], []
    for tr in tracks:
        for f in tr.get("frames") or []:
            tvf = float(f["video_time_sec"])
            if tv0 - 0.5 <= tvf <= tv0 + 2.0:
                vxs.append(sign * float(f.get("vx_in_s") or 0.0))
                sps.append(float(f.get("speed_in_s") or 0.0))
    if vxs:
        vxs.sort(); sps.sort()
        out["vx_attack_p50"] = round(vxs[len(vxs) // 2], 1)
        out["vx_attack_p90"] = round(vxs[int(0.9 * (len(vxs) - 1))], 1)
        out["speed_p90"] = round(sps[int(0.9 * (len(sps) - 1))], 1)
    return out


# The canonical rink geometry, not a hand-typed approximation: an earlier
# version used 111/2289 and put every goalie 21 inches off (codex r9). The
# error was a uniform translation so it never moved an AUC — which is
# exactly why it needed catching by reading the constant rather than by
# looking at a metric.
RINK_MID_Y = t_config.RINK_WIDTH_INCHES / 2.0


GOAL_LINE_X = {"left": t_config.RINK_GOAL_LINE_X_INCHES[0],
               "right": t_config.RINK_GOAL_LINE_X_INCHES[1]}


def _goalie_features(tracks: list[dict], delta, t_cross, attack, post_s: float = 2.5):
    """What the DEFENDING goalie does in the seconds after the entry.

    A field observation (2026-07-31): on a dump the goalie leaves the crease to
    play the puck, often ending behind his own net; on a carry he stays home.
    Measured as a single scalar this is the strongest feature in the plan —
    AUC 0.891 on production identity tracks, matching a ground-truth oracle,
    with the goalie present on 95% of rows.

    Requires roster position on the tracks (``identity.is_goalie``), i.e. the
    production identity substrate; returns NaN on raw tracker output, where
    the goalie is not identifiable and this signal collapses to ~0.64.
    """
    sign = 1.0 if attack == "right" else -1.0
    gx = GOAL_LINE_X[attack]
    lo, hi = clip_to_video(t_cross, delta), clip_to_video(t_cross + post_s, delta)
    advance, n_samples, ys = None, 0, []
    for tr in tracks:
        if not ((tr.get("identity") or {}).get("is_goalie")):
            continue
        for fr in tr.get("frames") or []:
            tv, x = fr.get("video_time_sec"), fr.get("x_in")
            if tv is None or x is None or not (lo <= float(tv) <= hi):
                continue
            if sign * (float(x) - 1200.0) <= 0:
                continue                      # the far-end goalie, not ours
            d = sign * (float(x) - gx)        # + is past his own goal line
            advance = d if advance is None else max(advance, d)
            n_samples += 1
            if fr.get("y_in") is not None:
                ys.append(float(fr["y_in"]))
    # `goalie_samples` is not a signal — it is the honesty column. The
    # advance is a MAXIMUM over whatever samples exist, so a row with 0.4s
    # of goalie coverage is not comparable to one with the full window, and
    # a complete-case AUC would hide that.
    if advance is None:
        return {"goalie_advance_in": float("nan"), "goalie_samples": 0,
                "goalie_lateral_in": float("nan"),
                "goalie_lateral_travel_in": float("nan")}
    return {"goalie_advance_in": round(advance, 1), "goalie_samples": n_samples,
            # A correction from 2024020520_1094: on that clip the goalie
            # goes out to play a dumped puck almost entirely SIDEWAYS -- y
            # 491 -> 656 (165in) against ~50in of x. An x-only feature reads
            # that as him sitting still. Two views: how far off centre he
            # gets, and how far he slides within the window.
            "goalie_lateral_in": (round(max(abs(y - RINK_MID_Y) for y in ys), 1)
                                  if ys else float("nan")),
            "goalie_lateral_travel_in": (round(max(ys) - min(ys), 1)
                                         if ys else float("nan"))}


def _approach_features(prod: "ProdPuck | None", tv: float, attack: str):
    """The physics of reaching the line, from the two REAL detections that
    bracket our crossing.

    A field argument (2026-08-01): when we lose the puck through the
    neutral zone, the two sightings we DO have still constrain what can have
    happened. If the puck was 104 ft outside the line and is 24 ft inside it
    1.9 s later, that is 46 mph average — roughly twice a fast skater's top
    speed, so no one carried it in. The entry is a dump on physics alone,
    with no sighting anywhere near the line.

    Deliberately built on ``t_tracked`` (frames where the DETECTOR spoke) and
    not on the emitted series, which is dense everywhere because the tracker
    coasts through holes: a speed computed across coasted samples measures
    the tracker's own interpolation, not the puck.

    Units are inches and inches/second, as everywhere else here. For reading
    the numbers: 440 in/s = 25 mph = about a fast skater's ceiling; NHL
    shots run 1600-1800 in/s.
    """
    nan = float("nan")
    blank = {"approach_speed_in_s": nan, "approach_gap_s": nan,
             "last_seen_outside_in": nan, "reacq_inside_in": nan}
    if prod is None or not prod.t_tracked:
        return blank
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    t0 = max((t for t in prod.t_tracked if t <= tv), default=None)
    t1 = min((t for t in prod.t_tracked if t >= tv), default=None)
    if t0 is None or t1 is None or t1 <= t0:
        return blank
    (x0, y0) = prod.xy[prod.t.index(t0)]
    (x1, y1) = prod.xy[prod.t.index(t1)]
    # signed so that + is on the defending side of the line in both directions
    sign = 1.0 if attack == "right" else -1.0
    return {
        "approach_speed_in_s": round(math.hypot(x1 - x0, y1 - y0) / (t1 - t0), 1),
        "approach_gap_s": round(t1 - t0, 3),
        "last_seen_outside_in": round(-sign * (x0 - line), 1),
        "reacq_inside_in": round(sign * (x1 - line), 1),
    }


# A production track counts as a SKATER only if our own non-player classifier
# says it is on the ice for one of the two teams, and the roster does not call
# it a goalie.
#
# The earlier geometric proxy ("drop anything within 180in of the goal line")
# was a leftover from the raw-detection era and was rightly rejected: we
# classify these bodies. On 2024020520_1094 the two bodies that were wrecking
# the margin are labelled by our own model — one `not_on_ice` at p=0.961, one
# `ref` at p=0.765 — and a geometric rule was being used to remove them by
# accident of where they stood.
#
# `is_goalie` alone is NOT sufficient: 54.9% of production tracks carry no
# roster identity at all, so `not is_goalie` silently promotes every
# unidentified body to skater. Of those identity-less tracks, 89% are `ref`
# or `not_on_ice` — which is exactly the population the clf field exists to
# reject.
SKATER_CLF = ("home", "away")


def _is_skater(track: dict) -> bool:
    ident = track.get("identity") or {}
    if ident.get("is_goalie"):
        return False
    return (track.get("clf") or {}).get("pred") in SKATER_CLF


def _behind_skaters_features(prod: "ProdPuck | None", tracks: list[dict],
                             delta, t_cross, attack, post_s: float = 2.5):
    """How far the puck gets BEYOND every skater after the entry.

    A field rule, and the thing seen on 2024020520_1094: a bunch of
    players chasing a puck that is clearly deeper than all of them is a
    dump, and a carrier never gets far ahead of himself. Measured at the
    matched production crossing on production identity tracks it is the
    strongest single feature on wide-gap rows (AUC 0.915 there, 0.825
    overall) — and until now no player-relative column existed on that stage
    at all, because `nearest_any_in` is crossing-only and
    `reacq_nearest_player_in` is delayed-only.

    Scored at TRACKED puck samples only, and as a max over the window, so a
    single frame of the puck genuinely being deepest is what counts.
    """
    nan = float("nan")
    if prod is None or not tracks:
        return {"puck_beyond_skaters_in": nan, "puck_beyond_skaters_samples": 0}
    sign = 1.0 if attack == "right" else -1.0
    gx = GOAL_LINE_X[attack]
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    lo, hi = clip_to_video(t_cross, delta), clip_to_video(t_cross + post_s, delta)
    skaters = [tr for tr in tracks if _is_skater(tr)]
    best, n = nan, 0
    for tv, xy, st in zip(prod.t, prod.xy, prod.state):
        if st != "tracked" or not (lo <= tv <= hi):
            continue
        deepest = None
        for tr in skaters:
            for fr in tr.get("frames") or []:
                t, x = fr.get("video_time_sec"), fr.get("x_in")
                if t is None or x is None or abs(float(t) - tv) > 0.05:
                    continue
                d = sign * (float(x) - line)
                deepest = d if deepest is None else max(deepest, d)
        if deepest is None:
            continue
        m = sign * (xy[0] - line) - deepest
        best = m if math.isnan(best) else max(best, m)
        n += 1
    return {"puck_beyond_skaters_in": (nan if math.isnan(best) else round(best, 1)),
            "puck_beyond_skaters_samples": n}


# Half-width of the "lane" for the 2-D variant: a skater more than this far
# across the ice is not contesting this puck even if his x-depth matches.
# 300 in is about a third of the rink's width (1020 in).
LANE_HALF_WIDTH_IN = 300.0


def _behind_skaters_2d_features(prod: "ProdPuck | None", tracks: list[dict],
                                delta, t_cross, attack, post_s: float = 2.5):
    """The 2-D reading of "nobody is with the puck".

    `puck_beyond_skaters_in` projects everything onto x, so a puck in one
    corner and a skater at the same depth on the far side of the ice are
    indistinguishable — which is exactly the rim-around case (e.g.
    2024021060_862, 2024020237_454), where the puck is reacquired in the
    OPPOSITE corner. Two quantities that x alone cannot express:

    ``puck_isolation_in``  the most isolated the puck ever gets — max over the
                           window of the 2-D distance to the nearest skater.
                           This is "is anybody carrying it", not "is it deep".
    ``puck_beyond_lane_in`` the same beyond-everyone margin, but only against
                           skaters within LANE_HALF_WIDTH_IN across the ice.
                           A rimmed puck with an empty lane reads large here
                           and unremarkable in the x-only version.

    ``puck_lane_empty`` marks the frames where no skater was in the lane at
    all, so "large margin" and "nobody to compare against" stay separable.
    """
    nan = float("nan")
    blank = {"puck_isolation_in": nan, "puck_beyond_lane_in": nan,
             "puck_lane_empty": nan}
    if prod is None or not tracks:
        return blank
    sign = 1.0 if attack == "right" else -1.0
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    lo, hi = clip_to_video(t_cross, delta), clip_to_video(t_cross + post_s, delta)
    skaters = [tr for tr in tracks if _is_skater(tr)]
    iso, lane_best, n, n_empty = nan, nan, 0, 0
    for tv, xy, st in zip(prod.t, prod.xy, prod.state):
        if st != "tracked" or not (lo <= tv <= hi):
            continue
        near, lane_deepest, seen = None, None, False
        for tr in skaters:
            for fr in tr.get("frames") or []:
                t, x, y = (fr.get("video_time_sec"), fr.get("x_in"), fr.get("y_in"))
                if t is None or x is None or y is None or abs(float(t) - tv) > 0.05:
                    continue
                seen = True
                d2 = math.hypot(float(x) - xy[0], float(y) - xy[1])
                near = d2 if near is None else min(near, d2)
                if abs(float(y) - xy[1]) <= LANE_HALF_WIDTH_IN:
                    d = sign * (float(x) - line)
                    lane_deepest = d if lane_deepest is None else max(lane_deepest, d)
                break
        if not seen:
            continue
        n += 1
        if near is not None:
            iso = near if math.isnan(iso) else max(iso, near)
        if lane_deepest is None:
            n_empty += 1
        else:
            m = sign * (xy[0] - line) - lane_deepest
            lane_best = m if math.isnan(lane_best) else max(lane_best, m)
    return {"puck_isolation_in": (nan if math.isnan(iso) else round(iso, 1)),
            "puck_beyond_lane_in": (nan if math.isnan(lane_best)
                                    else round(lane_best, 1)),
            "puck_lane_empty": (nan if not n else round(n_empty / n, 3))}


def _camera_pan_features(cam_payload: dict, delta, t_cross, post_s: float = 2.5):
    """How hard the broadcast camera swings just after the entry.

    Also a field observation: the operator whips to the corner on a dump and tracks the
    carrier smoothly on a carry. Free — the solved camera target is already
    stored per frame. Incremental AUC +0.022 with an interval clear of zero.
    Gate-failed frames are excluded: an unsolved camera has no trustworthy
    target and would read as a huge pan.
    """
    lo, hi = clip_to_video(t_cross, delta), clip_to_video(t_cross + post_s, delta)
    speeds, prev = [], None
    for fr in cam_payload.get("frames") or []:
        tv = fr.get("video_time_sec")
        if tv is None or not (lo <= float(tv) <= hi) or not fr.get("passed_gate"):
            continue
        target = (fr.get("camera") or {}).get("target_xy_inches")
        if target and prev is not None and float(tv) > prev[0]:
            speeds.append(math.hypot(target[0] - prev[1][0], target[1] - prev[1][1])
                          / max(float(tv) - prev[0], 1e-3))
        if target:
            prev = (float(tv), target)
    if not speeds:
        return {"camera_pan_p90_in_s": float("nan"), "camera_pan_max_in_s": float("nan")}
    speeds.sort()
    return {"camera_pan_p90_in_s": round(speeds[int(0.9 * (len(speeds) - 1))], 1),
            "camera_pan_max_in_s": round(speeds[-1], 1)}


def _tube_features(det_frames: list[dict], delta, t_cross, attack):
    from deephockeyvision.events.puck_tubes import build_tubes
    tv0 = clip_to_video(t_cross, delta)
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    at_scores, near_scores = [], []
    n_at = 0
    for df in det_frames:
        tvd = float(df.get("t", -1))
        cands = [float(c["score"]) for c in df.get("rink_candidates") or []]
        if abs(tvd - tv0) <= 0.06 and cands:
            at_scores = sorted(cands, reverse=True)
            n_at = len(cands)
        if abs(tvd - tv0) <= 0.5 and cands:
            near_scores.append(max(cands))
    tubes = build_tubes(det_frames, tv0 - 0.75, tv0 + 0.75)
    best_len, crossing = 0, 0.0
    for t in tubes:
        if len(t) < 3:
            continue
        best_len = max(best_len, len(t))
        xs = [n[1] for n in t]
        if min(xs) <= line <= max(xs):
            inward = xs[-1] > xs[0] if attack == "right" else xs[-1] < xs[0]
            if inward:
                crossing = 1.0
    return {
        "cand_top_at_cross": at_scores[0] if at_scores else 0.0,
        "cand_top_1s": max(near_scores) if near_scores else 0.0,
        "cand_margin": (at_scores[0] - at_scores[1]) if len(at_scores) > 1 else 0.0,
        "cand_n_at_cross": n_at,
        "tube_best_len": best_len,
        "tube_crossing_in": crossing,
    }
