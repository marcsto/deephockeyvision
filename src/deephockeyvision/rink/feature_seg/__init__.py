"""HRNet rink-feature segmentation student (distills the SAM feature pipeline).

This package trains a compact, high-resolution CNN that predicts the
camera-solver rink features directly from a broadcast frame, plus a coarse
pose head (aim point + fov) used to initialize the differentiable camera
solver. It is the runtime replacement for ``SAM -> sam_feature_filter`` in the
``rink.sam_camera`` pipeline: the SAM pipeline becomes an *offline teacher*
that produces the per-feature mask targets here; at inference only this model
runs, then ``rink.sam_camera`` refines the camera against the predicted masks.

Design rationale:
  * Output is per-feature *segmentation* (not keypoints): the solver chamfers
    projected primitives against distance fields built from masks, and dense
    fields sidestep the landmark-identity confusion that hurt the keypoint net.
  * HRNet backbone keeps a high-resolution branch so thin lines (blue/red
    lines, faceoff arcs, kickplate) survive; supervision is at full image
    resolution for the same reason.
  * The pose head only needs to land the solver in its coarse capture basin,
    so it regresses a coarse (target_x, target_y, fov) -- this removes the
    template-matcher dependency for initialization.

Channel order is ``FEATURE_NAMES``: the seven ``sam_camera.rink_primitives
.FOCUS_FEATURES`` followed by the v2 end-zone additions (``red_goal_line``,
``goal_post``), which feed the solver as opt-in ``OPTIONAL_FEATURES``.
"""

from __future__ import annotations

import os
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.feature_seg.spec import FEATURE_NAMES, NUM_FEATURES

# The blessed production checkpoint tag: the **7-channel** student. Jobs that
# take a feature_seg model default to this run; pass --model to pin a different
# checkpoint (e.g. for A/B against another run).
#
# PROMOTED 2026-07-25: `hrnet_w18_yellowline_v2_solverpose`. Same 7 channels,
# same recipe (24 epochs, batch 10) and the same cache frames as
# `hrnet_w18_yellowline_v1` -- the ONLY change is that the pose head is
# supervised by the camera SOLVER's homography instead of the template
# matcher's (cache `feature_seg_targets_v005_yellowline_v2`).
#
# Why: the pose head supplies the prior that `prior_deviation_px` is measured
# against, and a template-trained prior is biased per arena (~20px BOS/OTT,
# ~105px FLA), so the fixed 45px quality gate was vetoing *correct* cameras.
# Measured on val40 (40 clips, advancing-clock play only):
#   * camera gate pass 67.2% -> 83.4%   (fast12: 63.2% -> 82.6%, replicated)
#   * accepted-frame reference-projection error 14.48 -> 13.74 px median
#     -- more frames accepted AND the accepted ones more accurate
#   * the gate becomes discriminative: prior-120+ rejections go from +7.74px
#     worse than accepted (better on 2/5 clips) to +44.98px worse (0/3)
#   * segmentation itself is unchanged: mean F1 0.8746 -> 0.8752, every
#     per-feature F1 within +-0.006
# Puck-path A/B (v8.2 seed-1 peaks held fixed, val40): +5.52 correct / +0.82 far.
#
# `max_prior_deviation_px` stays at 45 deliberately. Loosening it is a
# SUBSTITUTE for this retrain, not a complement: both admit the same good
# cameras, and on this head the 45-80 residue is genuinely degraded (p90 34.6px
# vs 25.6 accepted). Stacking both on val40 buys +0.70 correct for +0.92 far --
# the worst correct:far of the four arms.
#
# Player product (`identity.eval_e2e`, fast tier, stride 1, live-play window,
# only the checkpoint differing): recall **0.7926 -> 0.8296 (+3.70 pt)**, driven
# entirely by `no_camera` 9.40% -> 4.76%. `recall_covered` is flat (-0.004) and
# foot p50 identical, so the gain is purely frames that had no usable camera
# before. Watch: foot p90 39.2 -> 41.1 in -- a tail on the newly covered samples,
# the same "new frames are harder" pattern the puck path shows.
#
# History, because the obvious question is "why not the 9-channel v2?":
#   * f170a06 (2026-07-06) adopted `hrnet_w18_v2_9ch` on better per-frame median
#     accuracy -- a per-frame probe has it ahead
#     (model_better_frac 0.578 vs 0.530 for this run, 117 frames).
#   * dc326dd (2026-07-21) reverted to this run. The tracking metrics caught
#     what per-frame medians hid: on val40 the 9-channel camera scores
#     fragments/entity 3.4, ID switches 2396, position p50 23.9 in against
#     1.4 / 926 / 15.4 in here -- its extra `red_goal_line`/`goal_post` channels
#     misfire on non-end-zone clips, so median accuracy improves while variance
#     and garbage frames roughly double tracking fragmentation.
# So do NOT re-adopt 9-channel on a per-frame accuracy ruler alone; it needs
# context-gated extras and evidence area caps first, and the tracking
# metrics are the sensitive detector.
#
# PROMOTED 2026-12-21: `hrnet_w18_v3_multiseason` (DeepHockeyVision-Camera 1.1.0,
# Stage-2 `camera` 1.2.0 compatible minor). Same 7-channel HRNet-W18 architecture,
# trained via deep distillation (`stage4` + `incre_modules` + FPN/seg + `pose_head`
# unfrozen against frozen `v2_solverpose` teacher logits + P1-smoothed bundle-locked
# poses across 2,226 goal clips / 1,052 games / all 32 NHL arenas with pan-stratified
# neutral-zone coverage, mirror flip, and exact centered crop FOV scaling). Unseen
# 4-game / 211-seg raw gate pass 85.40% -> 96.56% (+11.16 pp), prior-deviation fails
# -78.0% rel, cold-solve fallback -71.8% rel, Stage-2 camera wall -7.99% and solve
# CPU -25.2%.
#
# NOTE `targets.NUM_FEATURES` is 9 -- it tracks the CURRENT target builder, not
# production. Anything sizing a model must read the cache's `feature_names`
# (see feature_seg.train.cache_features), never this constant.
PRODUCTION_RUN_TAG = "hrnet_w18_v3_multiseason"
MULTISEASON_RUN_TAG = "hrnet_w18_v3_multiseason"
ROLLBACK_RUN_TAG = "hrnet_w18_yellowline_v2_solverpose"
CAMERA_V2_SOLVERPOSE_SHA256 = "ba12f4ed5ba65ea36aa2fb665d2d411ee43433cf057354b6560687685b851cc7"

# Default-ON switch for DeepHockeyVision-Camera 1.1.0 (multi-season 32-arena
# HRNet-W18 student). HOCKEYVISION_CAMERA_V3_MULTISEASON=0 rolls back cleanly
# to hrnet_w18_yellowline_v2_solverpose.
DEFAULT_MULTISEASON_CAMERA: bool = True
_MULTISEASON_CAMERA_ENV = "HOCKEYVISION_CAMERA_V3_MULTISEASON"


def multiseason_camera_enabled(environ=os.environ) -> bool:
    """Resolve whether the multi-season 32-arena camera student is selected."""
    raw = environ.get(_MULTISEASON_CAMERA_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_MULTISEASON_CAMERA)


def active_run_tag(environ=os.environ) -> str:
    """Active feature_seg checkpoint tag (honors rollback/opt-in env switch)."""
    return MULTISEASON_RUN_TAG if multiseason_camera_enabled(environ) else ROLLBACK_RUN_TAG


def production_checkpoint(
    season_start: int = t_config.DEFAULT_SEASON_START,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    """Path to the production feature_seg checkpoint (``best.pt``).

    Falls back to the newest EARLIER season that has the promoted run when this
    season's tree doesn't (the promoted checkpoint is trained once and serves
    later seasons until re-promoted — same convention as ``rink.arena_centers``).
    Raises when no season has it, rather than returning a path that cannot load.
    """
    run_tag = active_run_tag()

    def _path(season: int) -> Path:
        return (
            t_config.temporal_intermediate_dir(season, base_directory)
            / "feature_seg_runs"
            / run_tag
            / "best.pt"
        )

    preferred = _path(season_start)
    if preferred.is_file():
        return preferred
    for season in range(season_start - 1, season_start - 6, -1):
        fallback = _path(season)
        if fallback.is_file():
            print(
                f"[feature_seg] no {run_tag} checkpoint under season {season_start}; "
                f"using the promoted {season}-{season + 1} checkpoint {fallback}",
                flush=True,
            )
            return fallback
    # A machine without the training tree
    # uses the byte-identical copy committed under data/production_models/rink.
    from deephockeyvision.model_registry import path as model_path

    packaged = model_path(f"rink/{run_tag}.pt")
    if packaged.is_file():
        print(f"[feature_seg] no {run_tag} training run under {base_directory}; "
              f"using the repo copy {packaged}", flush=True)
        return packaged
    raise FileNotFoundError(
        f"production feature_seg checkpoint {run_tag!r} not found for season "
        f"{season_start} or any of the 5 prior seasons under {base_directory}"
    )


__all__ = [
    "CAMERA_V2_SOLVERPOSE_SHA256",
    "DEFAULT_MULTISEASON_CAMERA",
    "FEATURE_NAMES",
    "MULTISEASON_RUN_TAG",
    "NUM_FEATURES",
    "PRODUCTION_RUN_TAG",
    "ROLLBACK_RUN_TAG",
    "active_run_tag",
    "multiseason_camera_enabled",
    "production_checkpoint",
]
