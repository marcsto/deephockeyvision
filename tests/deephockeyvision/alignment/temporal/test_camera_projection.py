from __future__ import annotations

import pytest

from deephockeyvision.alignment.temporal.camera_model import build_projector


def test_linear_rink_projector_projects_expected_pixels() -> None:
    projector = build_projector({"model_type": "linear_rink", "x_scale": 2.0, "y_scale": 3.0, "x_offset": 10, "y_offset": 20})

    assert projector.project({"x": 5, "y": 7}, 0.0) == (20.0, 41.0)


def test_template_homography_projector_maps_known_rink_landmark() -> None:
    prior = {
        "model_type": "template_homography",
        "frames": [
            {
                "video_time_sec": 0.0,
                "image_landmarks": [[10, 20], [110, 20], [110, 70], [10, 70]],
            }
        ],
    }
    projector = build_projector(prior)

    # 31 ft, 20.5 ft is the first landmark; normalized through rink inches.
    assert projector.project({"x": 31 * 12, "y": 20.5 * 12}, 0.0) == pytest.approx((10.0, 20.0))
