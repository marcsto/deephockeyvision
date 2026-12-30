"""The rink segmentation model's channel order and pose scaling.

Moved verbatim from ``deephockeyvision.rink.feature_seg.targets`` on 2026-11-23 so
inference does not import the training-target builder. That module re-exports these names.
"""

from __future__ import annotations

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.features import FEATURE_GOAL_POST, FEATURE_RED_GOAL_LINE
from deephockeyvision.rink.sam_camera.rink_primitives import FOCUS_FEATURES

# Fixed channel order for the segmentation head. The first seven mirror the
# solver's ``FOCUS_FEATURES`` (unchanged runtime/gate semantics); ``red_goal_line``
# and ``goal_post`` are the two end-zone recall channels added in v2 (they feed the
# solver as opt-in ``OPTIONAL_FEATURES`` via ``recommended_extra_features``). The
# model channel list is deliberately DECOUPLED from ``FOCUS_FEATURES`` so adding a
# model channel does not change the default solve/gate for SAM-sourced consumers.
#
# Provenance of each channel's teacher mask differs:
#   * the 7 core + ``red_goal_line`` come from ``sam_feature_filter`` (full-frame);
#   * ``goal_post`` comes from the cropped-SAM recipe (``goal_post_crop``), cached
#     offline, because full-frame ``red post`` prompts latch onto clutter.
CORE_FEATURE_NAMES: tuple[str, ...] = tuple(FOCUS_FEATURES)
FILTER_FEATURE_NAMES: tuple[str, ...] = CORE_FEATURE_NAMES + (FEATURE_RED_GOAL_LINE,)
CROP_FEATURE_NAMES: tuple[str, ...] = (FEATURE_GOAL_POST,)
FEATURE_NAMES: tuple[str, ...] = FILTER_FEATURE_NAMES + CROP_FEATURE_NAMES
NUM_FEATURES: int = len(FEATURE_NAMES)

# Pose normalization bounds. target_x/y are aim points on the ice (rink inches);
# fov is the vertical field of view in degrees (solver bounds 5..40).
RINK_LENGTH_IN = float(t_config.RINK_LENGTH_INCHES)
RINK_WIDTH_IN = float(t_config.RINK_WIDTH_INCHES)
FOV_MIN_DEG = 5.0
FOV_MAX_DEG = 40.0


def normalize_pose(pose: np.ndarray) -> np.ndarray:
    """Raw ``(tx_in, ty_in, fov_deg)`` -> normalized ``[~0,1]^3`` for regression."""
    pose = np.asarray(pose, dtype=np.float32)
    return np.asarray(
        [
            pose[0] / RINK_LENGTH_IN,
            pose[1] / RINK_WIDTH_IN,
            (pose[2] - FOV_MIN_DEG) / (FOV_MAX_DEG - FOV_MIN_DEG),
        ],
        dtype=np.float32,
    )


def denormalize_pose(pose_n: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_pose` -> raw ``(tx_in, ty_in, fov_deg)``."""
    pose_n = np.asarray(pose_n, dtype=np.float32)
    return np.asarray(
        [
            pose_n[0] * RINK_LENGTH_IN,
            pose_n[1] * RINK_WIDTH_IN,
            pose_n[2] * (FOV_MAX_DEG - FOV_MIN_DEG) + FOV_MIN_DEG,
        ],
        dtype=np.float32,
    )
