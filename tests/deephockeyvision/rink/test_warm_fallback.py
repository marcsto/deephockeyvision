"""Warm-start cold-fallback also triggers on a wrong pose (high prior deviation).

Regression for the FLA/CGY batch bug: a warm solve can fit the visible features (low
chamfer) while sitting in a globally-wrong pose (high prior deviation); the fallback keyed
only on chamfer, so whole clips got stuck warm-wrong and never cold-recovered.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from deephockeyvision.rink.rink_pipeline import (
    WARM_FALLBACK_CHAMFER_PX,
    WARM_FALLBACK_PRIOR_DEV_PX,
    RinkCameraPipeline,
)

_fit_ok = RinkCameraPipeline._fit_ok


def _sol(chamfer, prior_dev):
    return SimpleNamespace(median_residual_px=chamfer, prior_deviation_px=prior_dev)


def test_good_warm_fit_is_accepted():
    assert _fit_ok(_sol(1.0, 20.0)) is True


def test_high_chamfer_falls_back():
    assert _fit_ok(_sol(WARM_FALLBACK_CHAMFER_PX + 1.0, 10.0)) is False


def test_wrong_pose_low_chamfer_falls_back():
    # The actual bug: chamfer ~0 but the pose is wrong (prior deviation well past the gate).
    assert _fit_ok(_sol(0.0, WARM_FALLBACK_PRIOR_DEV_PX + 40.0)) is False


def test_missing_prior_deviation_does_not_force_fallback():
    # nan prior deviation (no prior) must not trip the new check.
    assert _fit_ok(_sol(1.0, math.nan)) is True


def test_prior_dev_at_threshold_is_accepted():
    assert _fit_ok(_sol(1.0, WARM_FALLBACK_PRIOR_DEV_PX)) is True
