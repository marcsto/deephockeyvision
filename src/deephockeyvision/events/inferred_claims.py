"""Inferred-puck sidecar points as a THIRD zone-entry claim source (dev-side).

The pipeline ships two 72-inch-grade report lanes on tracker-silent frames:
``prior_inferred`` (production-computable frozen selector, val40: 52.5% of
silence at 71.1% within-72) and ``latent_inferred`` (S4.83 family consensus;
reference-gated row lattice, not yet production-computable). Neither touches the
24-inch puck product, and this module keeps that contract: it READS a sidecar
directory and turns outside->inside transitions of the tracked+inferred union
series into entry claims, exactly parallel to ``events.camera_claims``. It
never writes puck state.

Shape of the rule (mirrors camera_claims' guard set):

- points below ``MIN_PROB`` are ignored (the sidecar's own tau is looser);
- a crossing must have at least one INFERRED endpoint (pure-tracked
  crossings already belong to the puck source) and a bracket gap at most
  ``MAX_GAP_S``;
- ``PERSIST_K`` consecutive union samples must hold the inside zone within
  1.2 s of the crossing (single-point junk cannot claim an entry);
- claims are debounced (``DEBOUNCE_S``), suppressed near existing
  puck/camera claims by the caller, and subject to the same forward
  puck-contradiction veto camera claims use.

Constants are dev-side defaults selected by a census
(2026-08-17) under the predeclared rule "max recovered rows s.t. added
false <= 0.10/min"; they are NOT production-frozen.
"""

from __future__ import annotations

import json
from pathlib import Path

from deephockeyvision.events.zone_geometry import BLUE_LEFT, BLUE_RIGHT, _zone_of

CLAIM_MIN_PROB = 0.60    # claims floor: T0 census p60_k2 (17C+2D recovered at
                         # +0.115 false/min; total 0.437 within the 0.45 cap)
MIN_PROB = 0.40          # feature floor (typing evidence; GBM sees prob too)
PERSIST_K = 2            # consecutive inside samples required after crossing
# Sidecar sources that may NEVER seed a claim (typing-grade only). Measured
# 2026-08-17: latent points as claims breach the 0.45/min false cap at every
# prob floor (0.291/min realized at 0.60 — its prob is an observability
# head, not a correctness score), while the same points as typing features
# are CI-clean positive. Prior-lane sources stay claim-grade.
NON_CLAIM_SOURCES = frozenset({"latent"})
MAX_GAP_S = 2.0          # union-series bracket, same bracket the puck source uses
DEBOUNCE_S = 1.0         # min spacing between inferred claims (camera parity)
SUPPRESS_NEAR_S = 1.5    # yield to puck/camera claims (camera parity)
PERSIST_WIN_S = 1.2      # window the persistence run must live in


def load_sidecar(sidecar_dir: str | Path, clip_id: str) -> dict | None:
    p = Path(sidecar_dir) / f"{clip_id}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


COLLIDE_TOL_S = 0.02     # half a stride-2 step at 59.94 fps


def union_series(prod, sidecar: dict | None,
                 min_prob: float = MIN_PROB,
                 exclude_sources: frozenset[str] = frozenset(),
                 ) -> list[tuple[float, float, float, str]]:
    """Tracked emissions + prob-gated inferred fills, time-sorted.

    ``prod`` is a ``source_grid.ProdPuck``. The prior_inferred lane derives
    its silence from the same tracks payload, so collisions cannot happen
    there; the latent lane derives silence from a re-tracked surface, so an
    "inferred" point can land on a frame the baseline actually emitted —
    the tracked emission wins inside ``COLLIDE_TOL_S``. ``exclude_sources``
    drops sidecar frames by their ``source`` tag (the claims path passes
    ``NON_CLAIM_SOURCES``; typing features read the sidecar directly and
    see every lane).
    """
    rows = [(t, xy[0], xy[1], "tracked")
            for t, xy, st in zip(prod.t, prod.xy, prod.state) if st == "tracked"]
    tracked_t = sorted(t for t, _x, _y, _k in rows)

    def collides(t: float) -> bool:
        import bisect
        i = bisect.bisect_left(tracked_t, t)
        for j in (i - 1, i):
            if 0 <= j < len(tracked_t) and abs(tracked_t[j] - t) <= COLLIDE_TOL_S:
                return True
        return False

    for f in (sidecar or {}).get("frames", []):
        if f.get("source") in exclude_sources:
            continue
        if float(f["prob"]) >= min_prob and not collides(float(f["t"])):
            rows.append((float(f["t"]), float(f["x"]), float(f["y"]), "inferred"))
    rows.sort()
    return rows


def inferred_crossings(series: list[tuple[float, float, float, str]],
                       attack: str, *, min_gap_kind: str = "inferred",
                       max_gap_s: float = MAX_GAP_S,
                       persist_k: int = PERSIST_K) -> list[float]:
    """Outside->inside crossing times (video seconds) of the union series.

    Only crossings with an inferred endpoint are emitted — the pure-tracked
    ones are exactly the puck source's own candidate table and must stay
    attributed to it.
    """
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    out: list[float] = []
    for i in range(1, len(series)):
        t0, x0, _y0, k0 = series[i - 1]
        t1, x1, _y1, k1 = series[i]
        if _zone_of(x0, attack) != "outside" or _zone_of(x1, attack) != "inside":
            continue
        if t1 - t0 > max_gap_s:
            continue
        if min_gap_kind not in (k0, k1):
            continue
        run, j = 0, i
        while j < len(series) and series[j][0] - t1 <= PERSIST_WIN_S:
            if _zone_of(series[j][1], attack) != "inside":
                run = 0
                break
            run += 1
            if run >= persist_k:
                break
            j += 1
        if run < persist_k:
            continue
        denom = (x1 - x0) or 1e-9
        out.append(t0 + (line - x0) / denom * (t1 - t0))
    kept: list[float] = []
    for t in out:
        if kept and t - kept[-1] < DEBOUNCE_S:
            continue
        kept.append(t)
    return kept


def suppress_near(inferred_ts: list[float], other_ts: list[float],
                  spacing_s: float = SUPPRESS_NEAR_S) -> list[float]:
    """Drop inferred claims near any existing puck/camera claim (video s)."""
    return [t for t in inferred_ts
            if all(abs(t - o) > spacing_s for o in other_ts)]


# ---- corroboration vetoes (2026-08-18, from a full-game phantom
# adjudication: 3 phantoms / 2 reals on trusted cameras — n=5, so the
# constants are cue-derived and predeclared, not fitted) -----------------

TARGET_NEAR_LINE_IN = 120.0   # phantom II-1: camera never <224 in of the line
                              # in ±1.5 s; both reals ≤7 in. 120 sits between
                              # and matches camera_claims' jump-scale family.
AGREE_WIN_S = 1.5
TRUST_TOL_S = 0.05            # nearest camera frame lookup tolerance


def trust_flags(camera_payload: dict | None) -> tuple[list[float], list[bool]]:
    """(times, is_non_broadcast) from a refined camera payload.

    Payloads without per-frame ``camera_trust`` (older generations)
    yield an empty series — the veto then never fires (fail-open: this is
    a guard on a REPORT-grade source, not a product gate)."""
    ts: list[float] = []
    nb: list[bool] = []
    for f in (camera_payload or {}).get("frames") or []:
        trust = f.get("camera_trust")
        t = f.get("video_time_sec")
        if trust is None or t is None:
            continue
        ts.append(float(t))
        nb.append(trust == "non_broadcast")
    return ts, nb


def drop_non_broadcast(sidecar: dict | None,
                       camera_payload: dict | None) -> dict | None:
    """Sidecar copy without points on non_broadcast-flagged frames.

    Sidecar points were projected through whatever camera their build run
    trusted; on frames flagged as non-broadcast those projections are
    garbage (7/14 full-game inferred claims sat on them — every one an
    confirmed phantom class)."""
    if sidecar is None:
        return None
    ts, nb = trust_flags(camera_payload)
    if not ts:
        return sidecar
    import bisect

    def flagged(t: float) -> bool:
        i = bisect.bisect_left(ts, t)
        best, bd = None, None
        for j in (i - 1, i):
            if 0 <= j < len(ts):
                d = abs(ts[j] - t)
                if bd is None or d < bd:
                    best, bd = j, d
        return best is not None and nb[best]

    return {**sidecar,
            "frames": [f for f in sidecar.get("frames") or []
                       if not flagged(float(f["t"]))]}


def camera_agrees(camera_payload: dict | None, t: float, attack: str,
                  near_in: float = TARGET_NEAR_LINE_IN,
                  win_s: float = AGREE_WIN_S) -> bool:
    """Does the trusted broadcast target approach the claimed blue line?

    A real entry drags the broadcast to the line (both adjudicated reals:
    target within ≤7 in inside ±1.5 s); phantom II-1's target never came
    within 224 in. Payloads without targets/trust fields return True
    (fail-open, same rationale as ``trust_flags``)."""
    line = BLUE_RIGHT if attack == "right" else BLUE_LEFT
    saw_target = False
    for f in (camera_payload or {}).get("frames") or []:
        ts = f.get("video_time_sec")
        xy = (f.get("camera") or {}).get("target_xy_inches")
        if ts is None or xy is None:
            continue
        if f.get("camera_trust") == "non_broadcast" or not f.get("passed_gate"):
            continue
        if abs(float(ts) - t) > win_s:
            continue
        saw_target = True
        if abs(float(xy[0]) - line) <= near_in:
            return True
    return not saw_target


# ---- typing features (Arm 2) -------------------------------------------------
# Post-crossing inferred evidence for the puck-blind typing stages. NaN means
# the sidecar is absent (no measurement); a present sidecar with no points in
# the window is a legitimate 0-count observation. Depth is signed INTO the
# attacked zone, matching reacq_depth_in's convention.

F_INFERRED = ["inf_reacq_delay_s", "inf_reacq_depth_in", "inf_post_depth_max_in",
              "inf_post_n", "inf_prob_max_post", "inf_last_outside_dt_s"]
POST_WIN_S = 2.5
PRE_WIN_S = 3.0


def depth_into_zone(x: float, attack: str) -> float:
    return (x - BLUE_RIGHT) if attack == "right" else (BLUE_LEFT - x)


def typing_features(sidecar: dict | None, tv: float, attack: str,
                    min_prob: float = MIN_PROB) -> dict[str, float]:
    """F_INFERRED values at video-time crossing ``tv`` for one row."""
    nan = float("nan")
    out = {k: nan for k in F_INFERRED}
    if sidecar is None:
        return out
    pts = [(float(f["t"]), float(f["x"]), float(f["prob"]))
           for f in sidecar.get("frames", []) if float(f["prob"]) >= min_prob]
    post = sorted((t, x, p) for t, x, p in pts if tv < t <= tv + POST_WIN_S)
    out["inf_post_n"] = float(len(post))
    if post:
        t0, x0, _p0 = post[0]
        out["inf_reacq_delay_s"] = t0 - tv
        out["inf_reacq_depth_in"] = depth_into_zone(x0, attack)
        out["inf_post_depth_max_in"] = max(depth_into_zone(x, attack)
                                           for _t, x, _p in post)
        out["inf_prob_max_post"] = max(p for _t, _x, p in post)
    pre = [t for t, x, _p in pts
           if tv - PRE_WIN_S <= t <= tv and _zone_of(x, attack) == "outside"]
    if pre:
        out["inf_last_outside_dt_s"] = tv - max(pre)
    return out
