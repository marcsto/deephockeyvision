from __future__ import annotations

import pytest

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.coordinates import (
    feet_center_to_inches_topleft,
    inches_topleft_to_feet_center,
)


@pytest.mark.parametrize(
    "feet,inches",
    [
        ((-89.0, 42.5), (132.0, 0.0)),
        ((0.0, 0.0), (1200.0, 510.0)),
        ((89.0, -42.5), (2268.0, 1020.0)),
        ((69.0, 22.0), (2028.0, 246.0)),
        ((-20.0, 22.0), (960.0, 246.0)),
    ],
)
def test_feet_center_to_inches_topleft(feet, inches) -> None:
    assert feet_center_to_inches_topleft(*feet) == pytest.approx(inches)


def test_roundtrip_is_identity() -> None:
    for x_feet in (-100.0, -25.0, 0.0, 37.5, 89.0):
        for y_feet in (-42.5, -22.0, 0.0, 15.0, 42.5):
            x_inch, y_inch = feet_center_to_inches_topleft(x_feet, y_feet)
            back = inches_topleft_to_feet_center(x_inch, y_inch)
            assert back == pytest.approx((x_feet, y_feet))


def test_agreement_with_stage1_geometry() -> None:
    geom = t_config.rink_geometry()
    # Center line and blue lines.
    assert feet_center_to_inches_topleft(0.0, 0.0)[0] == pytest.approx(geom["center_line_x"])
    assert feet_center_to_inches_topleft(-25.0, 0.0)[0] == pytest.approx(geom["blue_line_x"][0])
    assert feet_center_to_inches_topleft(89.0, 0.0)[0] == pytest.approx(geom["goal_line_x"][1])
    # End-zone faceoff dot matches a configured end circle center.
    end = feet_center_to_inches_topleft(69.0, 22.0)
    assert [end[0], end[1]] in [[c["x"], c["y"]] for c in geom["faceoff"]["end_circles"]]
