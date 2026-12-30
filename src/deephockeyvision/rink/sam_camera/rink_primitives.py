"""World-space sample points for the focus rink features.

Each focus feature is reduced to a set of world points (inches, top-left, ice at
``z = 0``) that the solver projects and matches against the corresponding SAM
distance field. Most paint features are rink-plane ``[x, y]`` samples at ``z = 0``.
The yellow kickplate is different: it is a vertical band on the boards, so it is
represented as true ``[x, y, z]`` samples along the rounded board perimeter. In
the active Unity/template branch, physical height above the ice is negative
``z``.
Geometry comes from ``alignment.temporal.config.rink_geometry`` so this stays
the single source of truth shared with the analytical renderer.

The focus features:
  * ``far_boards_yellow_kickplate`` -- far visible vertical kickplate samples on
                                       the rounded board perimeter.
  * ``faceoff_dot``                 -- the 8 non-center faceoff spot centers.
  * ``blue_line``                   -- the two blue lines, board to board.
  * ``center_red_line``             -- the center red line, board to board.
  * ``faceoff_circle``              -- the 4 end-zone faceoff-circle rings.
  * ``goal_crease_fill``            -- the crease outline (sides + arc) at each net
                                       (matched to the blue crease fill's boundary).
  * ``center_circle``               -- the centre-ice faceoff-circle ring.

``ice_surface`` was dropped (redundant with the kickplate near the far boards,
unreliable on the near boards); ``rink_perimeter`` / ``rink_perimeter_xyz`` remain
for the near-ice experiment but are not in the default solve.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.projection import project_world_points
from deephockeyvision.rink.features import (
    FEATURE_BLUE_LINE,
    FEATURE_CENTER_CIRCLE,
    FEATURE_CENTER_RED_LINE,
    FEATURE_CREASE_FILL,
    FEATURE_FACEOFF_CIRCLE,
    FEATURE_FACEOFF_DOT,
    FEATURE_GOAL_POST,
    FEATURE_ICE_SURFACE,
    FEATURE_KICKPLATE,
    FEATURE_RED_GOAL_LINE,
)

# NOTE: ``ice_surface`` is intentionally NOT a focus feature. Its boundary is
# redundant with the far-board yellow kickplate where the kickplate is visible,
# and it is unreliable on the near boards (occluded by the boards / behind glass,
# where the near kickplate is not visible). Optimizing on it did not help, so it
# is excluded from the solve, residual stats, and evidence counting.
FOCUS_FEATURES: tuple[str, ...] = (
    FEATURE_KICKPLATE,
    FEATURE_FACEOFF_DOT,
    FEATURE_BLUE_LINE,
    FEATURE_CENTER_RED_LINE,
    FEATURE_FACEOFF_CIRCLE,
    FEATURE_CREASE_FILL,
    FEATURE_CENTER_CIRCLE,
)

# Derived solver-only feature: the top edge of the (white) boards, matched as a
# 3D curve at board height. Not a SAM prompt or a model channel; the mask is
# derived from ``far_boards`` + kickplate (see ``sam_camera.board_top``).
FEATURE_BOARD_TOP = "board_top"

# Opt-in solver features. These are NOT part of ``FOCUS_FEATURES`` (which fixes
# the feature-seg model channels and the default solve/gate semantics); they are
# enabled per solve via ``build_frame_input(extra_features=...)`` when the frame
# has evidence for them. Validated on a bad-frame quick set before any of
# them is promoted into the default solve.
OPTIONAL_FEATURES: tuple[str, ...] = (
    FEATURE_RED_GOAL_LINE,
    FEATURE_GOAL_POST,
    FEATURE_BOARD_TOP,
)

# Features that are matched as a curve/region boundary (sampled polyline) vs a
# small set of point landmarks (faceoff dots). Used by the objective to pick the
# distance-field flavour.
LINE_FEATURES: frozenset[str] = frozenset(
    {
        FEATURE_KICKPLATE,
        FEATURE_BLUE_LINE,
        FEATURE_CENTER_RED_LINE,
        FEATURE_FACEOFF_CIRCLE,
        FEATURE_CREASE_FILL,
        FEATURE_CENTER_CIRCLE,
    }
)
POINT_FEATURES: frozenset[str] = frozenset({FEATURE_FACEOFF_DOT})


def _sample_segment(p0: np.ndarray, p1: np.ndarray, n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, int(n))[:, None]
    return (1.0 - t) * np.asarray(p0, float) + t * np.asarray(p1, float)


def _sample_arc(center: tuple[float, float], radius: float, a0: float, a1: float, n: int) -> np.ndarray:
    ang = np.linspace(float(a0), float(a1), int(n))
    return np.stack([center[0] + radius * np.cos(ang), center[1] + radius * np.sin(ang)], axis=1)


def _as_xyz(points_xy: np.ndarray, z_values: tuple[float, ...]) -> np.ndarray:
    xy = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    zs = np.asarray(z_values, dtype=float).reshape(-1)
    return np.concatenate([np.column_stack([xy, np.full(len(xy), z, dtype=float)]) for z in zs], axis=0)


def _board_y_bounds_at_x(x: float, geometry: Mapping) -> tuple[float, float]:
    """Top/bottom board intersections of a vertical rink line (rounded corners)."""
    length = float(geometry["length"])
    width = float(geometry["width"])
    radius = float(geometry["corner_radius"])
    if radius <= 0.0 or radius <= x <= length - radius:
        return 0.0, width
    center_x = radius if x < radius else length - radius
    dx = min(radius, abs(float(x) - center_x))
    dy = float(np.sqrt(max(radius * radius - dx * dx, 0.0)))
    return radius - dy, width - radius + dy


def bounded_vertical_line(x: float, geometry: Mapping, n: int = 96) -> np.ndarray:
    """A vertical rink line at ``x`` sampled from board to board."""
    y0, y1 = _board_y_bounds_at_x(float(x), geometry)
    return _sample_segment([x, y0], [x, y1], n)


def long_board_lines(geometry: Mapping) -> tuple[np.ndarray, np.ndarray]:
    """The two straight long-board lines (``y=0`` and ``y=width``) as polylines."""
    length = float(geometry["length"])
    width = float(geometry["width"])
    radius = float(geometry["corner_radius"])
    x0, x1 = radius, length - radius
    n = 160
    return (
        _sample_segment([x0, 0.0], [x1, 0.0], n),
        _sample_segment([x0, width], [x1, width], n),
    )


def board_perimeter_xy(geometry: Mapping, per_segment: int = 160, per_arc: int = 56) -> np.ndarray:
    """Ordered NHL board inner perimeter with correct 28 ft rounded corners.

    Coordinates are the inner edge of the boards / ice boundary. The corner arc
    centers are one radius in from both adjacent boards, exactly matching the NHL
    definition used throughout the repo (200 ft x 85 ft, 28 ft radius).
    """
    length = float(geometry["length"])
    width = float(geometry["width"])
    r = float(geometry["corner_radius"])
    cx0, cx1 = r, length - r
    cy0, cy1 = r, width - r
    half_pi = np.pi / 2.0
    parts = [
        _sample_segment([cx0, 0.0], [cx1, 0.0], per_segment),
        _sample_arc((cx1, cy0), r, -half_pi, 0.0, per_arc),
        _sample_segment([length, cy0], [length, cy1], per_segment),
        _sample_arc((cx1, cy1), r, 0.0, half_pi, per_arc),
        _sample_segment([cx1, width], [cx0, width], per_segment),
        _sample_arc((cx0, cy1), r, half_pi, np.pi, per_arc),
        _sample_segment([0.0, cy1], [0.0, cy0], per_segment),
        _sample_arc((cx0, cy0), r, np.pi, 1.5 * np.pi, per_arc),
    ]
    return np.concatenate(parts, axis=0)


def far_board_curve_xy(geometry: Mapping, homography: np.ndarray, n_side: int = 160, n_arc: int = 56) -> np.ndarray:
    """Far side-board kickplate centerline, including the two rounded corners.

    This keeps the geometry deterministic and continuous: select the long board
    that projects higher in the image (the far board), then add its adjacent NHL
    28 ft corner arcs. It intentionally does not use an image-space upper
    envelope, which can select disjoint board pieces and destabilize the fit.
    """
    length = float(geometry["length"])
    width = float(geometry["width"])
    r = float(geometry["corner_radius"])
    half_pi = np.pi / 2.0
    far_is_top = far_board_line(geometry, homography)[:, 1].mean() < width / 2.0
    if far_is_top:
        parts = [
            _sample_arc((r, r), r, np.pi, 1.5 * np.pi, n_arc),
            _sample_segment([r, 0.0], [length - r, 0.0], n_side),
            _sample_arc((length - r, r), r, -half_pi, 0.0, n_arc),
        ]
    else:
        parts = [
            _sample_arc((length - r, width - r), r, 0.0, half_pi, n_arc),
            _sample_segment([length - r, width], [r, width], n_side),
            _sample_arc((r, width - r), r, half_pi, np.pi, n_arc),
        ]
    return np.concatenate(parts, axis=0)


def kickplate_z_values(geometry: Mapping, lanes: tuple[float, ...] = (0.2, 0.5, 0.8)) -> tuple[float, ...]:
    """Vertical support samples through the yellow kickplate band.

    The NHL rules define the kickplate as yellow but do not give a precise band
    height. The repo uses a configurable default height in rink geometry. In this
    solver's active camera branch, physical height above ice is negative ``z``,
    so the returned lanes are negative.
    """
    height = float(geometry.get("kickplate_height", 8.0))
    return tuple(-height * float(lane) for lane in lanes)


def visible_kickplate_curve_xy(geometry: Mapping, homography: np.ndarray, n_side: int = 160, n_arc: int = 56) -> np.ndarray:
    """The full board perimeter MINUS the camera-near long board.

    The yellow kickplate runs the entire perimeter, and from the elevated
    broadcast camera everything is visible except the near long board (it faces
    away / is occluded by its own top rail). So the kickplate primitive should
    span the far long board, BOTH end boards (behind each net) and the connecting
    corners -- not just the far long board (which left the behind-the-net
    kickplate unmatched). The near long board is dropped because its kickplate is
    not visible; the solver's on-screen + occlusion + robust-chamfer weighting
    then ignores any of these samples that fall off-frame or behind players.
    """
    length = float(geometry["length"])
    width = float(geometry["width"])
    r = float(geometry["corner_radius"])
    cx0, cx1, cy0, cy1 = r, length - r, r, width - r
    half_pi = np.pi / 2.0
    far_is_top = far_board_line(geometry, homography)[:, 1].mean() < width / 2.0
    top_board = _sample_segment([cx0, 0.0], [cx1, 0.0], n_side)
    bottom_board = _sample_segment([cx1, width], [cx0, width], n_side)
    tr_corner = _sample_arc((cx1, cy0), r, -half_pi, 0.0, n_arc)
    bl_corner = _sample_arc((cx0, cy1), r, half_pi, np.pi, n_arc)
    br_corner = _sample_arc((cx1, cy1), r, 0.0, half_pi, n_arc)
    tl_corner = _sample_arc((cx0, cy0), r, np.pi, 1.5 * np.pi, n_arc)
    # End-board kickplate ONLY across the behind-the-net band (the net sits at the
    # middle, y = width/2). Sampling the full end board pulled corner-adjacent /
    # near-side points into the solve and destabilised sparse end-zone frames; the
    # behind-net band is the part that's actually visible + worth matching.
    band = 150.0
    by0, by1 = width / 2.0 - band, width / 2.0 + band
    right_end = _sample_segment([length, by0], [length, by1], n_side // 2)
    left_end = _sample_segment([0.0, by1], [0.0, by0], n_side // 2)
    # Keep the far long board + its two (visible) corners + the behind-net end-board
    # bands. Drop the near long board and the two near corners (occluded bottom).
    if far_is_top:
        parts = [tl_corner, top_board, tr_corner, right_end, left_end]
    else:
        parts = [bl_corner, bottom_board, br_corner, right_end, left_end]
    return np.concatenate(parts, axis=0)


def far_kickplate_surface(geometry: Mapping, homography: np.ndarray) -> np.ndarray:
    """Visible yellow kickplate as ``[x, y, z]`` samples.

    Samples the far long board + both end boards (behind the nets) + connecting
    corners -- the whole visible perimeter minus the occluded near long board --
    then expands those perimeter points into vertical kickplate-height support
    samples. (Was far-board-only, which missed the behind-the-net kickplate.)
    """
    xy = visible_kickplate_curve_xy(geometry, homography)
    return _as_xyz(xy, kickplate_z_values(geometry))


def far_board_line(geometry: Mapping, homography: np.ndarray) -> np.ndarray:
    """Pick the long-board line that projects farther (higher in image).

    The yellow kickplate SAM feature is the *far* boards; under any plausible
    broadcast pose the far long board projects to a smaller mean image ``y`` than
    the near one. Chosen once from the prior homography (stable; the pose never
    flips sides during optimization).
    """
    lo, hi = long_board_lines(geometry)
    mean_v = [float(project_world_points(homography, line)[:, 1].mean()) for line in (lo, hi)]
    return lo if mean_v[0] <= mean_v[1] else hi


def faceoff_dot_centers(geometry: Mapping) -> np.ndarray:
    """The 8 non-center faceoff spot centers (4 neutral + 4 end-zone)."""
    faceoff = geometry["faceoff"]
    spots = list(faceoff["neutral_spots"]) + list(faceoff["end_circles"])
    return np.asarray([[float(s["x"]), float(s["y"])] for s in spots], dtype=float)


def faceoff_circle_rings(geometry: Mapping, n_per_circle: int = 120) -> np.ndarray:
    """Full faceoff-circle rings at the 4 end-zone faceoff spots (rink-plane).

    The painted circle is a thin ring, so the projected ring matches the SAM
    ``faceoff_circle`` mask directly (filled-mask distance field). All four
    end-zone circles are emitted; the robust kernel ignores the ones with no
    nearby evidence, and the rings are far enough apart not to cross-match.
    """
    faceoff = geometry["faceoff"]
    radius = float(faceoff["circle_radius"])
    rings = [
        _sample_arc((float(s["x"]), float(s["y"])), radius, 0.0, 2.0 * np.pi, n_per_circle)
        for s in faceoff["end_circles"]
    ]
    return np.concatenate(rings, axis=0)


def center_circle_ring(geometry: Mapping, n: int = 120) -> np.ndarray:
    """The centre-ice faceoff-circle ring (rink-plane)."""
    center = geometry["faceoff"]["center"]
    return _sample_arc(
        (float(center["x"]), float(center["y"])), float(center["circle_radius"]), 0.0, 2.0 * np.pi, n
    )


def crease_outlines(geometry: Mapping, n_per_arc: int = 64, n_per_side: int = 16) -> np.ndarray:
    """The visible goal-crease outline at each net: two straight sides + the arc.

    True NHL crease geometry: a goal-line chord (width ``crease.width``), two
    straight sides, and a ``crease.radius`` arc across the front. The straight
    sides run from the goal line out to where the arc begins -- at radius
    ``crease.radius`` and angle ``arcsin(half_width/radius)`` either side of the
    toward-centre direction. We sample the sides + arc (the goal-line chord
    coincides with the red goal line and is usually occluded) and match them to the
    *boundary* of the filled blue crease. Sampling the sides as well as the arc
    pins the crease depth/position, not just the front curve.
    """
    crease = geometry["crease"]
    radius = float(crease["radius"])
    half = float(crease["width"]) / 2.0
    sweep = float(np.arcsin(min(1.0, half / radius)))
    length = float(geometry["length"])
    parts = []
    for goal in geometry["goals"]:
        line_x = float(goal["line_x"])
        center_y = float(goal["center_y"])
        toward_center = 0.0 if line_x < length / 2.0 else np.pi
        arc = _sample_arc((line_x, center_y), radius, toward_center - sweep, toward_center + sweep, n_per_arc)
        side1 = _sample_segment([line_x, arc[0][1]], arc[0], n_per_side)  # goal line -> arc start
        side2 = _sample_segment(arc[-1], [line_x, arc[-1][1]], n_per_side)  # arc end -> goal line
        parts.extend([side1, arc, side2])
    return np.concatenate(parts, axis=0)


def rink_perimeter(geometry: Mapping, per_segment: int = 80, per_arc: int = 40) -> np.ndarray:
    """Closed rink-boundary polyline (long sides + end sides + corner arcs)."""
    return board_perimeter_xy(geometry, per_segment=per_segment, per_arc=per_arc)


def rink_perimeter_xyz(
    geometry: Mapping,
    homography: np.ndarray,
    *,
    board_height: float,
    per_segment: int = 80,
    per_arc: int = 40,
) -> np.ndarray:
    """Rink boundary as ``[x, y, z]`` with the near long board lifted to its top edge.

    From an elevated broadcast camera the near (lower-in-image) boards are opaque
    up to their top rail and occlude the strip of near ice behind them, so the
    *visible* near-ice boundary is the projection of the board **top edge** --
    ``board_height`` above the ice (negative ``z`` here, matching the kickplate
    convention). The far board, end boards, and corners still bound ice at ice
    level (``z = 0``). ``homography`` (the prior) selects which long board is near:
    the one projecting lower in the image. Mirrors :func:`board_perimeter_xy`'s
    segment order so the projected loop matches the ice-mask outline.
    """
    length = float(geometry["length"])
    width = float(geometry["width"])
    r = float(geometry["corner_radius"])
    cx0, cx1 = r, length - r
    cy0, cy1 = r, width - r
    half_pi = np.pi / 2.0
    lo, hi = long_board_lines(geometry)  # (y=0 board, y=width board)
    mean_v = [float(project_world_points(homography, line)[:, 1].mean()) for line in (lo, hi)]
    near_is_y0 = mean_v[0] >= mean_v[1]  # near = projects lower (larger image v)
    z_near = -abs(float(board_height))
    z_y0 = z_near if near_is_y0 else 0.0
    z_yw = 0.0 if near_is_y0 else z_near
    parts: list[tuple[np.ndarray, float]] = [
        (_sample_segment([cx0, 0.0], [cx1, 0.0], per_segment), z_y0),
        (_sample_arc((cx1, cy0), r, -half_pi, 0.0, per_arc), 0.0),
        (_sample_segment([length, cy0], [length, cy1], per_segment), 0.0),
        (_sample_arc((cx1, cy1), r, 0.0, half_pi, per_arc), 0.0),
        (_sample_segment([cx1, width], [cx0, width], per_segment), z_yw),
        (_sample_arc((cx0, cy1), r, half_pi, np.pi, per_arc), 0.0),
        (_sample_segment([0.0, cy1], [0.0, cy0], per_segment), 0.0),
        (_sample_arc((cx0, cy0), r, np.pi, 1.5 * np.pi, per_arc), 0.0),
    ]
    xy = np.concatenate([p for p, _ in parts], axis=0)
    zs = np.concatenate([np.full(len(p), z, dtype=float) for p, z in parts])
    return np.column_stack([xy, zs])


# NHL rule 3.1: the goal frame opening is 72 in wide x 48 in tall. Rink geometry
# carries the goal width/depth but not the height, so the height lives here.
GOAL_FRAME_HEIGHT_INCHES = 48.0


def goal_lines(geometry: Mapping, n: int = 96) -> np.ndarray:
    """Both red goal lines, board to board (rink-plane)."""
    return np.concatenate(
        [bounded_vertical_line(float(x), geometry, n=n) for x in geometry["goal_line_x"]], axis=0
    )


def board_top_curve(geometry: Mapping, homography: np.ndarray, n_side: int = 180, n_arc: int = 64) -> np.ndarray:
    """Top edge of the visible boards as ``[x, y, z]`` at ``z = -board_height``.

    Same visible perimeter as the kickplate primitive (far long board + far
    corners + behind-net end-board bands), lifted to the board top rail. Being a
    true 3D curve it constrains zoom/elevation in ways the rink-plane paint
    cannot ("how tall do the boards look").
    """
    xy = visible_kickplate_curve_xy(geometry, homography, n_side=n_side, n_arc=n_arc)
    z = -abs(float(geometry.get("board_height", 42.0)))
    return np.column_stack([xy, np.full(len(xy), z, dtype=float)])


def goal_frame_uprights(
    geometry: Mapping,
    *,
    side: str | None = None,
    n_post: int = 48,
    n_bar: int = 72,
) -> np.ndarray:
    """Goal posts + crossbar as a 3D U-frame on the goal line.

    ``side`` selects one goal (``"left"`` / ``"right"``); ``None`` emits both
    (the robust chamfer + off-screen weighting ignore an invisible net, but on
    frames where both nets are visible prefer selecting a side explicitly).
    """
    parts: list[np.ndarray] = []
    top_z = -GOAL_FRAME_HEIGHT_INCHES
    for goal in geometry["goals"]:
        if side is not None and str(goal.get("side")) != side:
            continue
        x = float(goal["line_x"])
        center_y = float(goal["center_y"])
        half = float(goal["width"]) / 2.0
        z = np.linspace(0.0, top_z, int(n_post))
        y_bar = np.linspace(center_y - half, center_y + half, int(n_bar))
        parts.append(np.column_stack([np.full_like(z, x), np.full_like(z, center_y - half), z]))
        parts.append(np.column_stack([np.full_like(z, x), np.full_like(z, center_y + half), z]))
        parts.append(np.column_stack([np.full_like(y_bar, x), y_bar, np.full_like(y_bar, top_z)]))
    if not parts:
        raise ValueError(f"No goal with side={side!r} in rink geometry")
    return np.concatenate(parts, axis=0)


def nearest_goal_side(geometry: Mapping, homography: np.ndarray, mask: np.ndarray) -> str | None:
    """Pick the goal whose projected post bases sit closest to the mask centroid.

    Returns ``None`` when the mask is empty or neither goal projects finitely
    (caller should then fall back to emitting both goals).
    """
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    best: tuple[float, str] | None = None
    for goal in geometry["goals"]:
        x = float(goal["line_x"])
        center_y = float(goal["center_y"])
        half = float(goal["width"]) / 2.0
        bases = np.asarray([[x, center_y - half], [x, center_y + half]], dtype=float)
        uv = project_world_points(np.asarray(homography, dtype=float), bases)
        mean = uv.mean(axis=0)
        if not np.isfinite(mean).all():
            continue
        dist = float(np.hypot(mean[0] - cx, mean[1] - cy))
        if best is None or dist < best[0]:
            best = (dist, str(goal.get("side")))
    return best[1] if best is not None else None


def optional_feature_primitive(
    feature: str,
    homography: np.ndarray,
    *,
    geometry: Mapping | None = None,
    feature_mask: np.ndarray | None = None,
) -> np.ndarray:
    """World sample points for one :data:`OPTIONAL_FEATURES` entry.

    ``feature_mask`` (the image-space evidence) is only used to pick the goal
    side for ``goal_post``; the points themselves stay pose-independent apart
    from the far-board selection baked into ``board_top_curve``.
    """
    geometry = geometry or t_config.rink_geometry()
    if feature == FEATURE_RED_GOAL_LINE:
        return goal_lines(geometry)
    if feature == FEATURE_BOARD_TOP:
        return board_top_curve(geometry, homography)
    if feature == FEATURE_GOAL_POST:
        side = None
        if feature_mask is not None:
            side = nearest_goal_side(geometry, homography, feature_mask)
        return goal_frame_uprights(geometry, side=side)
    raise ValueError(f"Unknown optional feature: {feature!r} (expected one of {OPTIONAL_FEATURES})")


_FOCUS_PRIMITIVES_CACHE: dict[str, dict[str, object]] = {}


def _geometry_cache_key(geometry: Mapping) -> str:
    import json

    return json.dumps(geometry, sort_keys=True, default=str)


def _cached_focus_geometry(geometry: Mapping) -> dict[str, object]:
    key = _geometry_cache_key(geometry)
    cached = _FOCUS_PRIMITIVES_CACHE.get(key)
    if cached is not None:
        return cached
    lo, hi = long_board_lines(geometry)
    length = float(geometry["length"])
    width = float(geometry["width"])
    r = float(geometry["corner_radius"])
    cx0, cx1, cy0, cy1 = r, length - r, r, width - r
    half_pi = np.pi / 2.0
    n_side, n_arc = 160, 56
    top_board = _sample_segment([cx0, 0.0], [cx1, 0.0], n_side)
    bottom_board = _sample_segment([cx1, width], [cx0, width], n_side)
    tr_corner = _sample_arc((cx1, cy0), r, -half_pi, 0.0, n_arc)
    bl_corner = _sample_arc((cx0, cy1), r, half_pi, np.pi, n_arc)
    br_corner = _sample_arc((cx1, cy1), r, 0.0, half_pi, n_arc)
    tl_corner = _sample_arc((cx0, cy0), r, np.pi, 1.5 * np.pi, n_arc)
    band = 150.0
    by0, by1 = width / 2.0 - band, width / 2.0 + band
    right_end = _sample_segment([length, by0], [length, by1], n_side // 2)
    left_end = _sample_segment([0.0, by1], [0.0, by0], n_side // 2)
    z_vals = kickplate_z_values(geometry)
    kp_top = _as_xyz(np.concatenate([tl_corner, top_board, tr_corner, right_end, left_end], axis=0), z_vals)
    kp_bot = _as_xyz(np.concatenate([bl_corner, bottom_board, br_corner, right_end, left_end], axis=0), z_vals)
    blue = np.concatenate(
        [bounded_vertical_line(float(x), geometry) for x in geometry["blue_line_x"]], axis=0
    )
    entry: dict[str, object] = {
        "lo": lo,
        "hi": hi,
        "kp_top": kp_top,
        "kp_bot": kp_bot,
        "static": {
            FEATURE_FACEOFF_DOT: faceoff_dot_centers(geometry),
            FEATURE_BLUE_LINE: blue,
            FEATURE_CENTER_RED_LINE: bounded_vertical_line(float(geometry["center_line_x"]), geometry),
            FEATURE_FACEOFF_CIRCLE: faceoff_circle_rings(geometry),
            FEATURE_CREASE_FILL: crease_outlines(geometry),
            FEATURE_CENTER_CIRCLE: center_circle_ring(geometry),
        },
    }
    if len(_FOCUS_PRIMITIVES_CACHE) < 16:
        _FOCUS_PRIMITIVES_CACHE[key] = entry
    return entry


def focus_primitives(
    homography: np.ndarray,
    *,
    geometry: Mapping | None = None,
) -> dict[str, np.ndarray]:
    """World sample points (inches) for every focus feature.

    ``homography`` (rink->image prior) only selects which long board is the far
    kickplate; the returned points themselves are pose-independent.
    """
    from deephockeyvision.rink.sam_camera.objective import fast_sam_camera_enabled

    geometry = geometry or t_config.rink_geometry()
    if fast_sam_camera_enabled():
        cached = _cached_focus_geometry(geometry)
        lo = cached["lo"]
        hi = cached["hi"]
        mean_v0 = float(project_world_points(homography, lo)[:, 1].mean())
        mean_v1 = float(project_world_points(homography, hi)[:, 1].mean())
        far_is_top = (mean_v0 <= mean_v1)
        static = cached["static"]
        return {
            FEATURE_KICKPLATE: cached["kp_top"] if far_is_top else cached["kp_bot"],
            **static,
        }
    blue = np.concatenate(
        [bounded_vertical_line(float(x), geometry) for x in geometry["blue_line_x"]], axis=0
    )
    # ``ice_surface`` is no longer a focus feature (see FOCUS_FEATURES note); the
    # rink perimeter / rink_perimeter_xyz helpers are kept for the near-ice
    # experiment but are not part of the default solve.
    return {
        FEATURE_KICKPLATE: far_kickplate_surface(geometry, homography),
        FEATURE_FACEOFF_DOT: faceoff_dot_centers(geometry),
        FEATURE_BLUE_LINE: blue,
        FEATURE_CENTER_RED_LINE: bounded_vertical_line(float(geometry["center_line_x"]), geometry),
        FEATURE_FACEOFF_CIRCLE: faceoff_circle_rings(geometry),
        FEATURE_CREASE_FILL: crease_outlines(geometry),
        FEATURE_CENTER_CIRCLE: center_circle_ring(geometry),
    }
