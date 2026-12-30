"""The production zone-exit recipes and claim building.

Moved verbatim from ``deephockeyvision.events.exit_product_eval`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

from deephockeyvision.events import camera_claims
from deephockeyvision.events.entry_policy import CandidatePolicy, apply_policy, dp_match
from deephockeyvision.events.exit_situations import EXIT_FEATURES_VERSION, FIVE_V_FIVE, _situations
from deephockeyvision.events.exit_depth import depth_out
from deephockeyvision.events.production_puck import ProdPuck, crossing_candidates


CAMERA_SPEED_GATE_IN_S = 500.0     # per-point outward traversal, §3 arm


def production_exit_recipe() -> dict:
    """The promoted P1 detection configuration (2026-08-20).

    Puck candidates at gap 2.0 + the outward camera lane, speed-gated at
    500 in/s with the 4 s outward contradiction veto.  The default-off
    ``exit_sparse_bridge_v001`` arm improved dev but failed its frozen
    2025-26 confirmation.
    """
    return {"policy": CandidatePolicy(), "camera_mode": "gated500"}


def contextual_sparse_exit_recipe() -> dict:
    """Default-off contextual v002 sparse-exit recipe."""
    return {
        "policy": CandidatePolicy(
            exit_sparse_context=True,
            name="gap2.0+exit_context_v002",
        ),
        "camera_mode": "gated500",
    }


def camera_outward_speed(trace, t_video: float, own: str) -> float:
    """Max per-point OUTWARD traversal speed of the look-at target around
    the claim (in/s). Per-point, never averaged — a whip diluted across a
    window is the exact trap the entry-side release evidence hit."""
    win = [(t, depth_out(x, own)) for t, x, _y in trace
           if t_video - 0.5 <= t <= t_video + 1.0]
    best = 0.0
    for (t0, d0), (t1, d1) in zip(win, win[1:]):
        if 0 < t1 - t0 <= camera_claims.CHAIN_MAX_DT_S:
            best = max(best, (d1 - d0) / (t1 - t0))
    return best


OUTWARD_CONTRADICTION_WINDOW_S = 4.0


def exit_claims(prod: ProdPuck, trace, side: str, delta: float,
                lo: float, hi: float, policy: CandidatePolicy,
                camera_mode: str | None, *,
                player_frames: list | None = None) -> list[tuple[float, str]]:
    """THE canonical exit claim construction: one defended side's fused
    claim list [(time, source)], sorted. The dev harness
    (`evaluate_b0`) and the full-game emitter both call this — the
    entry stack's matcher defect was exactly a harness/product
    divergence, so there is deliberately no second copy.

    Puck candidates under ``policy`` → camera look-at crossings where
    the puck is silent (trust substrate, cold-prior veto inside
    `target_trace`), subject to the OUTWARD puck-contradiction veto —
    a 4 s window vs the entry side's 1.5 s: exit evidence develops
    slower, and the extension was measured free (0/34 real camera
    finds killed; it only eats reacquired-inside phantoms) — and, for
    ``camera_mode="gated500"``, the per-point outward traversal speed
    gate. Times clamp to [lo, hi] on the clip clock.
    """
    cands = apply_policy(crossing_candidates(prod, side, direction="outward"),
                         policy)
    if policy.exit_sparse_context:
        from deephockeyvision.events.exit_sparse_context import sparse_exit_context_admitted
        cands = [c for c in cands if c["observation_gap_s"] <= policy.max_gap_s
                 or sparse_exit_context_admitted(
                     c, frames=player_frames or [], trace=trace or [], side=side)]
    fused = [
        (
            c["t"] + delta,
            ("puck_sparse_context" if policy.exit_sparse_context
             and c["observation_gap_s"] > policy.max_gap_s
             else "puck_sparse" if c["observation_gap_s"] > policy.max_gap_s
             else "puck"),
        )
        for c in cands
        if lo <= c["t"] + delta <= hi
    ]
    if trace is not None and camera_mode:
        tracked_tx = [(t, xy[0]) for t, xy, st
                      in zip(prod.t, prod.xy, prod.state) if st == "tracked"]
        cam_ts = [t for t in camera_claims.suppress_near(
                      camera_claims.camera_crossings(trace, side,
                                                     direction="outward"),
                      [t - delta for t, _ in fused])
                  if not camera_claims.contradicted_by_puck(
                      t, tracked_tx, side, direction="outward",
                      window_s=OUTWARD_CONTRADICTION_WINDOW_S)]
        if camera_mode == "gated500":
            cam_ts = [t for t in cam_ts
                      if camera_outward_speed(trace, t, side)
                      >= CAMERA_SPEED_GATE_IN_S]
        fused += [(t + delta, "camera") for t in cam_ts if lo <= t + delta <= hi]
    fused.sort()
    return fused
