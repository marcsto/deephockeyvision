"""A jointly-solved (bundled) camera centre wins over the averaged consensus."""

from __future__ import annotations

import numpy as np
import pytest

from deephockeyvision.tracking.camera_smooth import bundled_center, estimate_clip_center

BUNDLE = [1186.0, 1526.0, -307.0]


def _payload(n=12, **extra):
    frames = [
        {
            "frame_index": i,
            "video_time_sec": i * 0.1,
            "num_features": 6,
            "solve_mode": "cold",
            "camera": {
                # per-frame centres wander (weakly-observed position) around a wrong place
                "center_inches": [1200.0 + (i % 5) * 20, 1900.0 + (i % 4) * 30, -520.0],
                "target_xy_inches": [1200.0, 510.0],
                "fov_deg": 16.0,
                "roll_deg": 0.0,
                "chamfer_median_px": 0.5,
                "prior_deviation_px": 30.0,
            },
        }
        for i in range(n)
    ]
    return {"frame_size": [1280, 720], "frames": frames, **extra}


def test_bundled_center_detected_only_for_bundle_sources():
    assert bundled_center(_payload(camera_center_source="game_bundle",
                                   camera_center_inches=BUNDLE)) == tuple(BUNDLE)
    assert bundled_center(_payload(camera_center_source="clip_bundle",
                                   camera_center_inches=BUNDLE)) == tuple(BUNDLE)
    # an un-bundled prior must NOT be mistaken for a jointly-solved centre
    assert bundled_center(_payload(camera_center_source="arena_prior",
                                   camera_center_inches=BUNDLE)) is None
    assert bundled_center(_payload(camera_center_source="global_canonical",
                                   camera_center_inches=BUNDLE)) is None
    assert bundled_center(_payload()) is None


def test_bundle_overrides_consensus_and_reports_the_gap():
    out = estimate_clip_center(_payload(camera_center_source="game_bundle",
                                        camera_center_inches=BUNDLE))
    assert out is not None
    center, n_good, diag = out
    assert list(center) == BUNDLE                      # bundle wins
    assert diag["center_source"] == "game_bundle"
    assert "consensus_center_inches" in diag           # consensus kept for audit
    # the health signal: how far the averaged consensus sat from the joint solve
    expected = float(np.linalg.norm(np.asarray(BUNDLE) - np.asarray(diag["consensus_center_inches"])))
    assert diag["bundle_vs_consensus_px"] == pytest.approx(expected, abs=0.2)
    assert n_good >= 1


def test_legacy_payload_still_uses_consensus():
    out = estimate_clip_center(_payload())
    assert out is not None
    center, _n, diag = out
    assert "bundle_vs_consensus_px" not in diag        # no bundle -> unchanged behaviour
    assert center is not None


def test_unusable_payload_returns_none():
    assert estimate_clip_center({"frames": [], "frame_size": [1280, 720]}) is None
    assert estimate_clip_center({"frames": [{"camera": {}}]}) is None
