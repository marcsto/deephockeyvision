"""Public coordinates: feet from centre ice, NHL play-by-play axes.

Inside the pipeline every rink position is in inches from the top-left corner
of the rink diagram (x 0..2400 along the rink, y 0..1020 across it, y growing
toward the main camera). The public bundle uses NHL play-by-play's frame:
feet from centre ice,
x along the rink (-100..100), y across it (-42.5..42.5).

The mapping is the measured one (pbp_map_v001): ``x_in = 1200 + 12 x_ft`` and
``y_in = 510 - 12 y_ft``; it won 143 of 152 game-periods, and the x sign is
not a close call. Heights follow from keeping the frame right-handed: the
internal z axis points into the ice, the public one out of it.

Only the export boundary converts; nothing inside the pipeline changes.
"""

from __future__ import annotations

import numpy as np

COORDS_VERSION = "nhl_feet_centre_v1"
INCHES_PER_FOOT = 12.0
CENTRE_X_IN, CENTRE_Y_IN = 1200.0, 510.0
RINK_LENGTH_FT, RINK_WIDTH_FT = 200.0, 85.0

# rink feet (homogeneous) -> rink inches
FEET_TO_INCHES = np.array([
    [INCHES_PER_FOOT, 0.0, CENTRE_X_IN],
    [0.0, -INCHES_PER_FOOT, CENTRE_Y_IN],
    [0.0, 0.0, 1.0],
])

DESCRIPTION = {
    "version": COORDS_VERSION,
    "units": "feet",
    "origin": "centre ice",
    "x": "along the rink, -100 to 100; positive is the right-hand end as the "
         "main broadcast camera sees it (the same axis as NHL play-by-play)",
    "y": "across the rink, -42.5 to 42.5; positive is the far side from the "
         "main camera (the same axis as NHL play-by-play)",
    "z": "height above the ice",
    "attack_direction": "per period in roster.json: which end each team "
                        "attacks; attack-normalised coordinates are a derived view",
}


def x_ft(x_in):
    return (np.asarray(x_in, np.float64) - CENTRE_X_IN) / INCHES_PER_FOOT


def y_ft(y_in):
    return (CENTRE_Y_IN - np.asarray(y_in, np.float64)) / INCHES_PER_FOOT


def vx_ft(vx_in):
    return np.asarray(vx_in, np.float64) / INCHES_PER_FOOT


def vy_ft(vy_in):
    return -np.asarray(vy_in, np.float64) / INCHES_PER_FOOT


def length_ft(length_in):
    return np.asarray(length_in, np.float64) / INCHES_PER_FOOT


def height_ft(z_in):
    return -np.asarray(z_in, np.float64) / INCHES_PER_FOOT


def image_from_rink_feet(h_image_from_rink_in: np.ndarray) -> np.ndarray:
    """A rink-inches -> image homography re-expressed for rink feet, scaled
    so its last entry is 1."""
    h = np.asarray(h_image_from_rink_in, np.float64) @ FEET_TO_INCHES
    return h / h[2, 2]


# --- the way back, for readers that draw on the internal rink (the viewer) ---


def x_in(x_ft):
    return CENTRE_X_IN + INCHES_PER_FOOT * np.asarray(x_ft, np.float64)


def y_in(y_ft):
    return CENTRE_Y_IN - INCHES_PER_FOOT * np.asarray(y_ft, np.float64)


def vx_in(vx_ft):
    return INCHES_PER_FOOT * np.asarray(vx_ft, np.float64)


def vy_in(vy_ft):
    return -INCHES_PER_FOOT * np.asarray(vy_ft, np.float64)


def length_in(length_ft):
    return INCHES_PER_FOOT * np.asarray(length_ft, np.float64)


def height_in(z_ft):
    return -INCHES_PER_FOOT * np.asarray(z_ft, np.float64)


def image_from_rink_inches(h_image_from_rink_ft: np.ndarray) -> np.ndarray:
    """The inverse of ``image_from_rink_feet``: a rink-feet -> image homography
    re-expressed for rink inches, scaled so its last entry is 1."""
    h = np.asarray(h_image_from_rink_ft, np.float64) @ np.linalg.inv(FEET_TO_INCHES)
    return h / h[2, 2]
