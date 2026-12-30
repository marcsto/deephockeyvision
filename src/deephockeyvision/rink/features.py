"""Names of the rink markings the camera solver and segmentation model use.

Moved verbatim from ``deephockeyvision.rink.sam_feature_filter`` on 2026-11-23 so the
camera solver does not import the SAM mask filter.
That module re-exports these names.
"""

from __future__ import annotations

FEATURE_ICE_SURFACE = "ice_surface"
FEATURE_KICKPLATE = "far_boards_yellow_kickplate"
FEATURE_BOARDS = "far_boards"
FEATURE_BLUE_LINE = "blue_line"
FEATURE_BLUE_LINE_ON_ICE = "blue_line_on_ice"
FEATURE_BLUE_LINE_ON_BOARDS = "blue_line_on_boards"
FEATURE_CENTER_RED_LINE = "center_red_line"
FEATURE_CENTER_RED_LINE_ON_ICE = "center_red_line_on_ice"
FEATURE_CENTER_RED_LINE_ON_BOARDS = "center_red_line_on_boards"
FEATURE_RED_GOAL_LINE = "red_goal_line"
FEATURE_CENTER_CIRCLE = "center_circle"
FEATURE_FACEOFF_CIRCLE = "faceoff_circle"
FEATURE_FACEOFF_DOT = "faceoff_dot"
FEATURE_HASH_MARK = "hash_mark"
FEATURE_FACEOFF_RESTRAINT_LINE = "faceoff_restraint_line"
FEATURE_CREASE_FILL = "goal_crease_fill"
FEATURE_GOAL_POST = "goal_post"

FEATURES: tuple[str, ...] = (
    FEATURE_ICE_SURFACE,
    FEATURE_KICKPLATE,
    FEATURE_BOARDS,
    FEATURE_BLUE_LINE,
    FEATURE_BLUE_LINE_ON_ICE,
    FEATURE_BLUE_LINE_ON_BOARDS,
    FEATURE_CENTER_RED_LINE,
    FEATURE_CENTER_RED_LINE_ON_ICE,
    FEATURE_CENTER_RED_LINE_ON_BOARDS,
    FEATURE_RED_GOAL_LINE,
    FEATURE_CENTER_CIRCLE,
    FEATURE_FACEOFF_CIRCLE,
    FEATURE_FACEOFF_DOT,
    FEATURE_HASH_MARK,
    FEATURE_FACEOFF_RESTRAINT_LINE,
    FEATURE_CREASE_FILL,
    FEATURE_GOAL_POST,
)
