"""Gap-aware admission model for sparse production-puck zone exits.

The production puck tracker often loses a fast pass or dump between the
defensive-zone sighting and the neutral-zone reacquisition.  A plain maximum
gap either misses those exits or stitches unrelated false anchors.  This
small, deterministic model admits a long bracket only when four independent
pieces of production evidence agree:

* the gap is bounded (the event time is still localizable);
* both endpoints belong to known, different tracker segments;
* the release-side segment has sustained detector support; and
* the detector endpoints imply meaningful motion through the blue line.

The thresholds were selected on the 2024-25 dev set with the
existing <=2 s puck path, gated camera lane, truth mask, and typing held
fixed.  ``SPARSE_EXIT_MODEL_VERSION`` is persisted through the candidate
policy description so production artifacts cannot silently mix recipes.
"""

from __future__ import annotations

SPARSE_EXIT_MODEL_VERSION = "exit_sparse_bridge_v001"
SPARSE_EXIT_MIN_GAP_S = 2.0
SPARSE_EXIT_MAX_GAP_S = 8.0
SPARSE_EXIT_MIN_DIRECTIONAL_SPEED_IN_S = 150.0
SPARSE_EXIT_MIN_BEFORE_SUPPORT = 7
SPARSE_EXIT_MIN_AFTER_SUPPORT = 3


def sparse_exit_bridge_admitted(candidate: dict) -> bool:
    """Return whether an outward candidate is a supported sparse exit.

    Missing segment metadata fails closed.  The asymmetric support floor is
    intentional: the last in-zone segment establishes a real release anchor,
    while reacquisition after a fast flight may legitimately be brief.
    """
    return (
        candidate.get("direction") == "outward"
        and SPARSE_EXIT_MIN_GAP_S
        < float(candidate.get("observation_gap_s", 0.0))
        <= SPARSE_EXIT_MAX_GAP_S
        and candidate.get("cross_segment") is True
        and int(candidate.get("before_segment_support", 0))
        >= SPARSE_EXIT_MIN_BEFORE_SUPPORT
        and int(candidate.get("after_segment_support", 0))
        >= SPARSE_EXIT_MIN_AFTER_SUPPORT
        and float(candidate.get("directional_speed_in_s", 0.0))
        >= SPARSE_EXIT_MIN_DIRECTIONAL_SPEED_IN_S
    )
