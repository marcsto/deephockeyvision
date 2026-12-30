"""The production zone-exit typer: claim features and the deployed kinematic rules.

Moved verbatim from ``deephockeyvision.events.exit_typing_model`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from deephockeyvision.events.exit_depth import depth_out
from deephockeyvision.events.production_puck import ProdPuck, crossing_candidates


FEATURE_SCHEMA_VERSION = "exit_typing_features_v003"


NEAR_IN = 120.0


FWD_MIN_S = 3.0                  # structural-DK horizon rule


POSS_LAG_S = 1.5


REENTER_S = 4.0


FEATURES = [
    "speed_at_claim", "speed_pre", "our_depth_1s", "our_depth_2s",
    "reentered_4s", "poss_team", "poss_opp", "poss_none", "poss_unavail",
    "poss25_team", "poss25_opp", "poss25_none", "poss25_unavail",
    "near_def_in", "src_camera",
    "avail_speed", "avail_depth1", "avail_depth2", "avail_near_def",
    # reacquisition / dwell evidence (specimen 2024020002_1613220,
    # 2026-08-22): the rule probed two instants that fell in a tracking
    # gap while our own data showed the puck reacquired on the exiting
    # team's stick at the red line 0.35 s after the crossing
    "reacq_dt_s", "reacq_team", "reacq_opp", "reacq_none", "reacq_unavail",
    "reacq_depth_out", "dwell_team_frac", "dwell_opp_frac", "dwell_obs_s",
    "max_depth_6s",
    "dwell_team_frac_2s", "dwell_opp_frac_2s", "dwell_obs_2s",
    "dwell_team_frac_3s", "dwell_opp_frac_3s", "dwell_obs_3s",
    # v003: the truth-read structure on product data (see POSS2_* above)
    "poss2_team", "poss2_opp", "poss2_none", "poss2_contested",
    "poss2_unavail", "poss2_team_s", "poss2_opp_s", "poss2_obs_s",
    # Explicit sparse-puck evidence.  Fixed-instant probes make a blackout
    # look like a hockey outcome; these say how much detector support really
    # brackets the claim and how strongly the endpoints move through the line.
    "candidate_available", "candidate_gap_s", "candidate_directional_speed",
    "candidate_before_support", "candidate_after_support", "candidate_long_gap",
    # Puck-independent hockey motion around the exit.  Team comes from the
    # PBP-defined zone-owning team passed to claim_features, never from a hand-tracked label.
    "flow_avail_m1", "flow_avail_0", "flow_avail_p1", "flow_avail_p2",
    "team_inside_m1", "team_inside_0", "team_inside_p1", "team_inside_p2",
    "opp_inside_m1", "opp_inside_0", "opp_inside_p1", "opp_inside_p2",
    "team_lead_out_m1", "team_lead_out_0", "team_lead_out_p1", "team_lead_out_p2",
    "opp_lead_out_m1", "opp_lead_out_0", "opp_lead_out_p1", "opp_lead_out_p2",
    "team_crossers_3s", "opp_crossers_3s",
    # Camera aim is an independent play-location proxy during puck gaps.
    "aim_avail_0", "aim_avail_p1", "aim_avail_p2",
    "aim_depth_out_0", "aim_depth_out_p1", "aim_depth_out_p2",
    "aim_max_depth_out_3s", "aim_advance_0_to_2",
]


REACQ_MIN_S, REACQ_MAX_S = 0.25, 6.0


# v003 product possession read: the frozen exit_possession_v003 TRUTH-read
# structure ported to OUR puck + tracks, constants inherited verbatim from
# the calibration-passed label spec — no tuning, one variant;
# census: 61/63 scalar errors are controlled typed as
# lost, the exact family the truth-read refinements fixed at label level)
POSS2_NETS_IN = ((120.0, 510.0), (2280.0, 510.0))


POSS2_NET_EXCL_IN = 140.0     # never read possession at the net mouth


POSS2_RUN_MIN_S = 0.3         # a run this long establishes possession


POSS2_CLOSURE_S = 1.5         # first run this long settles the exit


POSS2_FLOOR_S = 1.0           # less total evidence -> no call


POSS2_CONTESTED_MARGIN = 0.2


def _puck_speed(prod: ProdPuck, t: float, half_w: float = 0.4):
    pts = [(tt, xy) for tt, xy in zip(prod.t, prod.xy) if abs(tt - t) <= half_w]
    if len(pts) < 2:
        return None
    (t0, p0), (t1, p1) = pts[0], pts[-1]
    if t1 - t0 < 1e-3:
        return None
    return math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (t1 - t0)


def load_track_frames(tracks_path: Path) -> list:
    try:
        return json.loads(tracks_path.read_text(encoding="utf-8")).get("frames") or []
    except Exception:  # noqa: BLE001
        return []


def _nearest_player(frames, t_v: float, pk, tol: float = 0.5):
    """(distance, clf) of the nearest on-rink home/away tracked player to
    ``pk`` at the frame nearest ``t_v``; None when no frame/players."""
    fr = min(frames, key=lambda x: abs(x["video_time_sec"] - t_v), default=None)
    if fr is None or abs(fr["video_time_sec"] - t_v) > tol:
        return None
    best = None
    for pl in fr.get("players") or []:
        if pl.get("clf") not in ("home", "away") or not pl.get("on_rink"):
            continue
        x = pl.get("x_smooth_in", pl.get("x_in"))
        y = pl.get("y_smooth_in", pl.get("y_in"))
        if x is None or y is None:
            continue
        d = math.hypot(x - pk[0], y - pk[1])
        if best is None or d < best[0]:
            best = (d, pl["clf"])
    return best


_FLOW_LAGS = ((-1.0, "m1"), (0.0, "0"), (1.0, "p1"), (2.0, "p2"))


def _rink_players_at(frames: list, t_v: float, tol: float = 0.5) -> list[dict]:
    """On-rink home/away players at the nearest production frame."""
    fr = min(frames, key=lambda x: abs(x["video_time_sec"] - t_v), default=None)
    if fr is None or abs(fr["video_time_sec"] - t_v) > tol:
        return []
    out = []
    for pl in fr.get("players") or []:
        if pl.get("clf") not in ("home", "away") or not pl.get("on_rink"):
            continue
        x = pl.get("x_smooth_in", pl.get("x_in"))
        y = pl.get("y_smooth_in", pl.get("y_in"))
        if x is not None and y is not None:
            out.append({"x": float(x), "y": float(y), "clf": pl["clf"],
                        "track_id": pl.get("track_id")})
    return out


def _flow_and_aim_features(frames: list, t_v: float, side: str,
                           exiting_is_home: bool) -> dict[str, float]:
    """Team-conditioned skater flow plus camera aim around an exit claim.

    No puck is used here.  That is the point: these columns remain populated
    when a fast pass/dump disappears between detector observations.
    """
    out: dict[str, float] = {}
    want = "home" if exiting_is_home else "away"
    snapshots: dict[str, list[dict]] = {}
    for lag, suffix in _FLOW_LAGS:
        ps = _rink_players_at(frames, t_v + lag)
        snapshots[suffix] = ps
        out[f"flow_avail_{suffix}"] = float(bool(ps))
        for prefix, clf in (("team", want), ("opp", "away" if want == "home" else "home")):
            depths = [depth_out(p["x"], side) for p in ps if p["clf"] == clf]
            out[f"{prefix}_inside_{suffix}"] = float(sum(d < 0.0 for d in depths))
            out[f"{prefix}_lead_out_{suffix}"] = max(depths, default=0.0)

    for prefix, clf in (("team", want), ("opp", "away" if want == "home" else "home")):
        before = {p["track_id"] for p in snapshots["m1"]
                  if p["clf"] == clf and p["track_id"] is not None
                  and depth_out(p["x"], side) < 0.0}
        after = {p["track_id"] for p in snapshots["p2"]
                 if p["clf"] == clf and p["track_id"] is not None
                 and depth_out(p["x"], side) >= 0.0}
        out[f"{prefix}_crossers_3s"] = float(len(before & after))

    aims: dict[str, float | None] = {}
    for lag, suffix in ((0.0, "0"), (1.0, "p1"), (2.0, "p2")):
        fr = min(frames, key=lambda x: abs(x["video_time_sec"] - (t_v + lag)),
                 default=None)
        tgt = ((fr or {}).get("camera") or {}).get("target_xy_inches")
        ok = (fr is not None and abs(fr["video_time_sec"] - (t_v + lag)) <= 0.5
              and tgt is not None)
        aims[suffix] = depth_out(float(tgt[0]), side) if ok else None
        out[f"aim_avail_{suffix}"] = float(ok)
        out[f"aim_depth_out_{suffix}"] = aims[suffix] or 0.0
    aim_window = []
    for fr in frames:
        if not (t_v <= float(fr["video_time_sec"]) <= t_v + 3.0):
            continue
        tgt = (fr.get("camera") or {}).get("target_xy_inches")
        if tgt is not None:
            aim_window.append(depth_out(float(tgt[0]), side))
    out["aim_max_depth_out_3s"] = max(aim_window, default=0.0)
    out["aim_advance_0_to_2"] = (
        float(aims["p2"] - aims["0"])
        if aims["0"] is not None and aims["p2"] is not None else 0.0
    )
    return out


def _candidate_gap_features(prod: ProdPuck, t_v: float, side: str) -> dict[str, float]:
    """Evidence from the canonical candidate nearest this puck claim."""
    out = {"candidate_available": 0.0, "candidate_gap_s": 0.0,
           "candidate_directional_speed": 0.0,
           "candidate_before_support": 0.0, "candidate_after_support": 0.0,
           "candidate_long_gap": 0.0}
    cands = crossing_candidates(prod, side, direction="outward")
    cand = min(cands, key=lambda c: abs(float(c["t"]) - t_v), default=None)
    if cand is None or abs(float(cand["t"]) - t_v) > 0.25:
        return out
    gap = float(cand["observation_gap_s"])
    out.update({
        "candidate_available": 1.0,
        "candidate_gap_s": gap,
        "candidate_directional_speed": float(cand["directional_speed_in_s"]),
        "candidate_before_support": float(cand["before_segment_support"]),
        "candidate_after_support": float(cand["after_segment_support"]),
        "candidate_long_gap": float(gap > 2.0),
    })
    return out


def claim_features(prod: ProdPuck, frames: list, t_v: float, side: str,
                   exiting_is_home: bool, source: str) -> dict:
    """THE product-computable feature block for one exit claim — shared by
    the dev typer (`build_rows`) and the full-game emitter
    (`metrics.puck_exits`), so the two cannot drift. ``t_v`` is the claim
    on the VIDEO clock; ``frames`` is the tracks payload's frame list;
    team identity comes only from the clf home/away field vs the
    PBP-derived zone-defending side."""
    f = dict.fromkeys(FEATURES, 0.0)
    f.update(_candidate_gap_features(prod, t_v, side))
    f.update(_flow_and_aim_features(frames, t_v, side, exiting_is_home))
    sp = _puck_speed(prod, t_v)
    f["avail_speed"] = float(sp is not None)
    f["speed_at_claim"] = sp if sp is not None else 0.0
    sp_pre = _puck_speed(prod, t_v - 0.8)
    f["speed_pre"] = sp_pre if sp_pre is not None else 0.0
    for lag, key, avail in ((1.0, "our_depth_1s", "avail_depth1"),
                            (2.0, "our_depth_2s", "avail_depth2")):
        pk = prod.puck_at(t_v + lag)
        f[avail] = float(pk is not None)
        f[key] = depth_out(pk[0], side) if pk is not None else 0.0
    f["reentered_4s"] = float(any(
        st == "tracked" and t_v < tt <= t_v + REENTER_S
        and depth_out(xy[0], side) < -60.0
        for tt, xy, st in zip(prod.t, prod.xy, prod.state)))
    f["src_camera"] = float(source == "camera")

    # possession proxy at +1.5 s and +2.5 s (probe-validated construction;
    # the second lag separates a completed pass, which STAYS team, from a
    # lost puck that flickers to none/opp)
    def poss_at(lag):
        pk = prod.puck_at(t_v + lag)
        if pk is None:
            return "unavail"
        best = _nearest_player(frames, t_v + lag, pk)
        if best is None:
            return "unavail"
        if best[0] > NEAR_IN:
            return "none"
        return "team" if (best[1] == "home") == exiting_is_home else "opp"

    proxy, proxy25 = poss_at(POSS_LAG_S), poss_at(2.5)
    for k in ("team", "opp", "none", "unavail"):
        f[f"poss_{k}"] = float(proxy == k)
        f[f"poss25_{k}"] = float(proxy25 == k)

    # nearest defending-team tracked player at the claim (carry signal)
    nd = None
    pk0 = prod.puck_at(t_v)
    if frames and pk0 is not None:
        fr = min(frames, key=lambda x: abs(x["video_time_sec"] - t_v), default=None)
        if fr is not None and abs(fr["video_time_sec"] - t_v) <= 0.6:
            want = "home" if exiting_is_home else "away"
            ds = [math.hypot(pl.get("x_smooth_in", pl.get("x_in", 1e9)) - pk0[0],
                             pl.get("y_smooth_in", pl.get("y_in", 1e9)) - pk0[1])
                  for pl in fr.get("players") or []
                  if pl.get("clf") == want and pl.get("on_rink")]
            nd = min(ds) if ds else None
    f["avail_near_def"] = float(nd is not None)
    f["near_def_in"] = nd if nd is not None else 0.0

    # reacquisition: the first TRACKED puck sample after the crossing --
    # who is on it and how far out; dwell: share of the tracked time in
    # the next 6 s where the nearest player is the exiting team vs the
    # opponent (holes capped at 0.5 s so a blackout is not evidence)
    after = [(tt, xy) for tt, xy, st in zip(prod.t, prod.xy, prod.state)
             if st == "tracked" and t_v + REACQ_MIN_S <= tt <= t_v + REACQ_MAX_S]
    reacq = "unavail"
    if after:
        t0, xy0 = after[0]
        f["reacq_dt_s"] = t0 - t_v
        f["reacq_depth_out"] = depth_out(xy0[0], side)
        b0 = _nearest_player(frames, t0, xy0)
        if b0 is not None:
            reacq = ("none" if b0[0] > NEAR_IN
                     else ("team" if (b0[1] == "home") == exiting_is_home else "opp"))
        acc = {w: [0.0, 0.0, 0.0] for w in (2.0, 3.0, REACQ_MAX_S)}  # team, opp, obs
        prev_t = None
        for tt, xy in after:
            dt = 0.1 if prev_t is None else min(tt - prev_t, 0.5)
            prev_t = tt
            b = _nearest_player(frames, tt, xy)
            who = None
            if b is not None and b[0] <= NEAR_IN:
                who = "team" if (b[1] == "home") == exiting_is_home else "opp"
            for w, a in acc.items():
                if tt - t_v <= w:
                    a[2] += dt
                    if who == "team":
                        a[0] += dt
                    elif who == "opp":
                        a[1] += dt
        for w, suffix in ((2.0, "_2s"), (3.0, "_3s"), (REACQ_MAX_S, "")):
            team_s, opp_s, obs_s = acc[w]
            f[f"dwell_obs{suffix or '_s'}"] = obs_s
            f[f"dwell_team_frac{suffix}"] = team_s / obs_s if obs_s else 0.0
            f[f"dwell_opp_frac{suffix}"] = opp_s / obs_s if obs_s else 0.0
        f["max_depth_6s"] = max(depth_out(xy[0], side) for _, xy in after)

        # v003 possession read: the truth spec's structure on OUR samples —
        # net-mouth excluded, runs establish, closure settles, floor guards
        prev_t = None
        runs: list[tuple[str, float]] = []
        cur, dur = None, 0.0
        for tt, xy in after:
            dt = 0.1 if prev_t is None else min(tt - prev_t, 0.5)
            prev_t = tt
            if min(math.hypot(xy[0] - nx, xy[1] - ny)
                   for nx, ny in POSS2_NETS_IN) < POSS2_NET_EXCL_IN:
                s = None
            else:
                b = _nearest_player(frames, tt, xy)
                s = None
                if b is not None and b[0] <= NEAR_IN:
                    s = "team" if (b[1] == "home") == exiting_is_home else "opp"
            if s is not None and s == cur:
                dur += dt
                continue
            if cur is not None and dur >= POSS2_RUN_MIN_S:
                runs.append((cur, dur))
            cur, dur = (s, dt) if s is not None else (None, 0.0)
        if cur is not None and dur >= POSS2_RUN_MIN_S:
            runs.append((cur, dur))
        team2 = sum(d for s, d in runs if s == "team")
        opp2 = sum(d for s, d in runs if s == "opp")
        f["poss2_team_s"], f["poss2_opp_s"] = team2, opp2
        f["poss2_obs_s"] = f["dwell_obs_s"]
        outcome2 = None
        for s, d in runs:
            if d >= POSS2_CLOSURE_S:
                outcome2 = s
                break
        if outcome2 is None:
            total2 = team2 + opp2
            if total2 < POSS2_FLOOR_S:
                outcome2 = "none"
            elif (team2 and opp2
                  and abs(team2 - opp2) / total2 < POSS2_CONTESTED_MARGIN):
                outcome2 = "contested"
            else:
                outcome2 = "team" if team2 > opp2 else "opp"
        for k in ("team", "opp", "none", "contested"):
            f[f"poss2_{k}"] = float(outcome2 == k)
    else:
        f["poss2_unavail"] = 1.0
    for k in ("team", "opp", "none", "unavail"):
        f[f"reacq_{k}"] = float(reacq == k)
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()}


def kinematic_production(row: dict) -> str:
    """The frozen kinematic rule ported to the PRODUCTION features — the
    deployable baseline the learned model must beat."""
    if row["poss_team"]:
        return "CEX" if (row["avail_near_def"] and row["near_def_in"] <= 100.0) else "PEX"
    if row["reentered_4s"]:
        return "UNC"
    if row["avail_depth1"] or row["avail_depth2"]:
        return "UNC"
    return "DK"


DWELL_CONTROLLED_MIN = 0.6      # share of tracked 6 s with the exiting team on the puck


DWELL_UNCONTROLLED_MIN = 0.4    # share with the opponent on it


DWELL_MIN_OBS_S = 0.3


def kinematic_production_v002(row: dict) -> str:
    """v001 plus 6 s DWELL evidence, used ONLY where v001 had no
    instantaneous possession evidence (the specimen class of 2026-08-22,
    clip 2024020002_1613220: our puck reacquired on the exiting team's
    stick inside a tracking gap that v001's two probes fell into).

    Dwell = share of the tracked puck time in the 6 s after the crossing
    where the nearest player is the exiting team (controlled when it
    dominates) vs the opponent (uncontrolled). The bare first-touch
    (reacquisition) clause was measured and REJECTED: a teammate picking
    up a chip-and-chase clear looks identical (only ~70% controlled even
    at <=0.5 s), and it flipped 39 true uncontrolled exits. Shorter dwell
    windows (2 s / 3 s) lose the late pass evidence. Dev 2024-25, paired
    vs v001 with a predeclared pick rule (max macro joint s.t. UNC joint
    non-inferior by 0.05) over an 18-variant grid: +0.0352, CI
    [+0.0043, +0.0660]; CEX .538->.635, PEX .283->.325, UNC .478->.446.
    Selection optimism over the grid is real; the 2025-26 confirmation
    read is the test that counts."""
    if row["poss_team"]:
        return kinematic_production(row)
    obs = row.get("dwell_obs_s", 0.0) or 0.0
    team_f, opp_f = row.get("dwell_team_frac", 0.0), row.get("dwell_opp_frac", 0.0)
    if obs >= DWELL_MIN_OBS_S and team_f >= DWELL_CONTROLLED_MIN and team_f > opp_f:
        return ("CEX" if (row["avail_near_def"] and row["near_def_in"] <= 100.0)
                else "PEX")
    if obs >= DWELL_MIN_OBS_S and opp_f >= DWELL_UNCONTROLLED_MIN:
        return "UNC"
    if row.get("reacq_opp") and team_f < 0.3:
        return "UNC"
    return kinematic_production(row)


def kinematic_production_v003(row: dict) -> str:
    """CANDIDATE (census-driven): v002 with the possession read
    replaced by the poss2 read — the frozen exit_possession_v003 TRUTH-read
    structure (net-mouth exclusion, established runs, closure, evidence
    floor) computed on OUR puck + tracks, constants inherited verbatim, no
    grid. Where poss2 makes a call it outranks the instant probes (the
    census's 61 controlled-typed-lost errors are instant/dwell false
    negatives); none/contested/unavail fall through to v002 unchanged."""
    if row.get("poss2_team"):
        return ("CEX" if (row["avail_near_def"] and row["near_def_in"] <= 100.0)
                else "PEX")
    if row.get("poss2_opp"):
        return "UNC"
    return kinematic_production_v002(row)


# PROMOTED ON DEV 2026-08-27 under the pooled scalar:
# .5881 -> .6228, delta +0.0347 CI [+0.0103, +0.0733], 16 fixed / 2 broken,
# ONE predeclared variant (constants inherited from the frozen truth spec,
# no grid). The 2025-26 P3 read is the test that counts.
PRODUCTION_TYPING_VERSION = "kinematic_production_v003"


production_typer = kinematic_production_v003
