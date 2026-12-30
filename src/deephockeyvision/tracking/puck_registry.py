"""Single source of truth for the shipping puck detector + tracker settings.

Every production consumer resolves the checkpoint and tracker configuration
from here: ``production_goal_run`` (the orchestrator), ``puck_track
--tracker-preset production`` (the stage it invokes), and the game-track
viewer's raw-peak inspector. Experiments pin their own checkpoints and are
exempt (the context-transformer caches stay frozen on v082 until
that stream rebases).

Promotion record (v012, 2026-11-14):
v012 = the v11d recipe retrained from scratch with the positive-target fix
(``PuckDatasetConfig.positive_center="cell"``; every checkpoint through v11d
gave a positive focal term on only ~0.4% of positive draws), seed 0, epoch
17, with a score calibration embedded in the checkpoint (``lam`` 0.5). A
fixed checkpoint scores true pucks ~4x higher, so ``puck.score_calibration``
maps its scores back to v11d units when peaks are decoded; that is why the
tracker preset below did NOT change. Evidence against v11d: 70 unseen
2025-26 games correct 46.54 -> 53.33 (+6.79pp, CI95 [+5.50, +8.12]), far
4.57 -> 3.01, precision@24 77.1 -> 80.9, 114/137 clips better; 49 held-out
2024-25 games correct 42.09 -> 47.86 (+5.77pp [+4.49, +7.04]); second seed
agrees on both; possession right-call rate +3-4 points on both seasons.
Known tails: about 20 clips per ruler get worse (worst clip correct -6.7pp
on 2025-26, -12.1pp on 2024-25). val40 and the sealed holdouts were not
read. Promoted on 2026-11-14 on this evidence. Full
provenance: ``data/production_models/puck/puck_net_v012.provenance.json``.

Rollback (v012 -> v11d): point PRODUCTION_PUCK_* back at the ROLLBACK_PUCK_*
values below. Nothing else moves — v11d shipped with this same
``production`` preset. Resume fingerprints (checkpoint SHA, and for
calibrated checkpoints the calibration digest) then invalidate and rebuild
stale puck outputs automatically.

Previous promotion record (v11d, 2026-07-31) — promoted by override:
v11d = v8.2 + carried-puck bag/MIL supervision (reference-projection bags on
carry frames, frozen-v082 visibility gate, capped own-FP bank), seed 1,
epoch 15. The sealed seed-1802 holdout (39 untouched 2024-25 games) passed
every pooled gate decisively — correct +7.25pp (bootstrap LB +5.15),
precision@24 +2.68 UP, far/emitted −0.50pp DOWN, 34/39 clips improved —
but failed the per-clip tail clauses on two clips (2024010051_117 correct
−19.4pp on a through-the-netting corner battle; 2024020648_968 far +35.7pp
on a goal-mouth scramble v8.2 abstained from). Per the frozen contract that
verdict is NOT an evidence-backed promotion; it was promoted over
the per-clip tail rule on 2026-07-31. Both tail mechanisms are known
residual classes targeted by the promoted coast-emission policy below.

Rollback from v11d to v8.2 (two generations back): point PRODUCTION_PUCK_*
at the LEGACY_PUCK_* values below AND revert the ``production`` preset to
``p1_candidate_config()`` (coast 1.5, emission gate off). To roll back only the coast emission policy, keep
v11d/coast 1.0 and set ``coast_emission_enabled=False``. Resume fingerprints
(checkpoint SHA + full tracker config recorded in every payload) then
invalidate and rebuild stale puck outputs automatically; camera and player
artifacts are untouched by construction. Full provenance:
``data/production_models/puck/puck_net_v011d.provenance.json``.
"""

from __future__ import annotations


from deephockeyvision.model_registry import models_dir  # noqa: E402

_MODELS_DIR = models_dir() / "puck"

# The shipping generation (calibrated: the checkpoint carries its own score map).
PRODUCTION_PUCK_VERSION = "v012"
PRODUCTION_PUCK_CHECKPOINT = _MODELS_DIR / "puck_net_v012.pt"
PRODUCTION_PUCK_SHA256 = "fdd054338cf1e02ee3b4db21bc87d2f12f1a6444d10fdeff43d5e566f471498a"

# The previous production generation (2026-07-31 .. 2026-11-14), kept for
# rollback. It pairs with the SAME production_tracker_config() as v012.
ROLLBACK_PUCK_VERSION = "v11d"
ROLLBACK_PUCK_CHECKPOINT = _MODELS_DIR / "puck_net_v011d.pt"
ROLLBACK_PUCK_SHA256 = "19357d26601062ba2e8983716434901dd97427d6c6c33afb55f569d49061f1c5"

# Two generations back. v082 shipped with the guarded
# stack at the PuckTrackConfig defaults — pair it with p1_candidate_config()
# (coast 1.5), never with production_tracker_config().
LEGACY_PUCK_VERSION = "v082"
LEGACY_PUCK_CHECKPOINT = _MODELS_DIR / "puck_net_v082.pt"
LEGACY_PUCK_SHA256 = "68cb8b015f5680304e564ba0b5a32867570234a787e41932d5a77e448fd7c29e"


# The coast emission policy hides a coasted frame whose smoother sigma exceeds
# this cut (and that travelled > 105 in). Sigma is a smoother output, so the cut
# belongs to the smoother's backward gain: 50 in was fitted on the
# legacy gain, whose sigmas run about twice as wide; 15 in is the same
# operating point under the corrected gain (measured on s25 / valsplit129).
COAST_SIGMA_CUT_IN = {"legacy": 50.0, "rts": 15.0}


def production_tracker_config():
    """Tracker settings the ``production`` preset ships with.

    guarded stack + ``coast_max_sec`` 1.0 and the coast
    emission policy, pinned HERE rather than via the dataclass default so
    ``legacy_tracker_config`` (earlier rollback) and
    ``p1_candidate_config`` (the v082 pairing) keep their
    historical 1.5 s. v012 inherits this preset unchanged: its embedded
    score calibration puts candidates back in v11d score units, so no
    constant here was refitted. The shorter coast is part of the v11d operating
    point: the bag-supervised detector emits denser true candidates, and
    >1 s coasts carried most of its residual far mass (dev knob isolation:
    coast 1.5→1.0 alone = correct −0.15pp, far −1.97pp).
    The emission policy then suppresses a coast only when smoother sigma exceeds 50 in
    AND travel from the nearest detector-backed point exceeds 105 in. A fresh
    40-game one-shot confirm measured correct -0.265pp, wrong -1.309pp, and
    far -1.846pp with a -2.78pp worst-clip correct tail (promoted 2026-08-04).

    The static-segment emission policy then hides a completed segment that
    stays inside a 36 in radius of its own median for 2 s or more. Both
    constants are inherited from the per-candidate ``static_*`` suppressor,
    which keys on path travel and is therefore defeated by jitter. Measured
    2026-08-06 on exact v11d candidates: it fires on 3 of 164 long segments
    across dev60 + val40 + holdout40, every one 100% far, removing 352 far
    frames for 0 correct frames (dev60 far -1.449pp / precision +1.732pp;
    val40 no-op; spent holdout40 far -0.492pp / precision +0.548pp).
    Rollback is ``static_segment_emission_enabled=False``.
    """
    from dataclasses import replace

    from deephockeyvision.tracking.puck_track import p1_candidate_config
    from deephockeyvision.tracking.robust_smoother import backward_gain

    return replace(
        p1_candidate_config(),
        coast_max_sec=1.0,
        coast_emission_enabled=True,
        coast_emission_max_sigma_in=COAST_SIGMA_CUT_IN[backward_gain()],
        coast_emission_max_travel_in=105.0,
        static_segment_emission_enabled=True,
        static_segment_min_sec=2.0,
        static_segment_max_radius_in=36.0,
    )
