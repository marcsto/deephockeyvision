"""Rink coordinate transforms.

Two frames are used in this project:

* **Canonical runtime frame** - inches, top-left origin. Matches Stage 1
  (``alignment.temporal.config.rink_geometry``) and the normalized tracking data.
  ``x`` in ``[0, 2400]`` along the length, ``y`` in ``[0, 1020]`` along the
  width increasing downward.
* **Authoring frame** - feet, center-ice origin. The human-readable NHL
  convention used to write the keypoint schema: ``x`` in ``[-100, +100]``,
  ``y`` in ``[-42.5, +42.5]``.

Keypoints are authored in feet/center for readability but stored/used in
inches/top-left so only one frame exists at runtime.
"""

from __future__ import annotations

RINK_LENGTH_FEET = 200.0
RINK_WIDTH_FEET = 85.0
INCHES_PER_FOOT = 12.0
HALF_LENGTH_FEET = RINK_LENGTH_FEET / 2.0  # 100.0
HALF_WIDTH_FEET = RINK_WIDTH_FEET / 2.0  # 42.5


def feet_center_to_inches_topleft(x_feet: float, y_feet: float) -> tuple[float, float]:
    """Convert feet/center-ice coordinates to inches/top-left."""
    x_inch = (float(x_feet) + HALF_LENGTH_FEET) * INCHES_PER_FOOT
    y_inch = (HALF_WIDTH_FEET - float(y_feet)) * INCHES_PER_FOOT
    return x_inch, y_inch


def inches_topleft_to_feet_center(x_inch: float, y_inch: float) -> tuple[float, float]:
    """Convert inches/top-left coordinates to feet/center-ice."""
    x_feet = float(x_inch) / INCHES_PER_FOOT - HALF_LENGTH_FEET
    y_feet = HALF_WIDTH_FEET - float(y_inch) / INCHES_PER_FOOT
    return x_feet, y_feet
