"""Unit tests for the canonical selector feature builder."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deephockeyvision.puck.selector_features import (
    FEATURE_NAMES, K_CANDIDATES, NO_VALUE, RANK_NO_VALUE,
    build_proposals, check_manifest, coast_from_history, featurize_frame,
    manifest, quantize_score, quantize_xy)

ZERO_MODES = np.zeros((5, 3), np.float64)


def test_quantization_idempotent():
    # dump values are already rounded; the builder must not move them
    assert quantize_xy(1203.4) == 1203.4
    assert quantize_xy(1203.44) == 1203.4
    assert quantize_score(0.98765) == 0.9877
    assert quantize_score(0.9877) == 0.9877


def test_candidate_truncation_and_sources():
    cands = [[float(i), float(i), 0.5] for i in range(30)]
    modes = np.array([[100.0, 200.0, 0.7]] + [[0, 0, 0]] * 4)
    props = build_proposals(cands, modes, (50.0, 60.0))
    assert sum(p.is_candidate for p in props) == K_CANDIDATES
    assert sum(p.is_mode for p in props) == 1
    assert sum(p.is_coast for p in props) == 1
    assert props[-1].score == 0.0  # coast carries no detector score


def test_zero_mode_rows_are_padding():
    props = build_proposals([[1.0, 2.0, 0.9]], ZERO_MODES, None)
    assert len(props) == 1


def test_feature_vector_hand_computed():
    cands = [[100.0, 200.0, 0.9]]
    modes = np.array([[130.0, 240.0, 0.6]] + [[0, 0, 0]] * 4)
    props = build_proposals(cands, modes, None)
    X = featurize_frame(props, modes, None, float("nan"), (103.0, 204.0))
    assert X.shape == (2, len(FEATURE_NAMES))
    row = dict(zip(FEATURE_NAMES, X[0]))
    assert row["score"] == pytest.approx(0.9)
    assert row["rank"] == 0
    assert (row["is_candidate"], row["is_mode"], row["is_coast"]) == (1, 0, 0)
    assert row["x_norm"] == pytest.approx(100.0 / 2400.0)
    d_mode = math.hypot(100 - 130, 200 - 240)
    assert row["min_mode_dist"] == pytest.approx(d_mode)
    assert row["mode1_dist"] == pytest.approx(d_mode)
    assert row["mode1_weight"] == pytest.approx(0.6)
    assert row["coast_dist"] == NO_VALUE
    assert row["coast_age"] == pytest.approx(99.0)
    assert row["emit_dist"] == pytest.approx(5.0)
    assert row["nearest_other_dist"] == pytest.approx(d_mode)
    assert row["n_proposals"] == 2
    # the mode row
    mrow = dict(zip(FEATURE_NAMES, X[1]))
    assert mrow["rank"] == RANK_NO_VALUE
    assert (mrow["is_candidate"], mrow["is_mode"]) == (0, 1)
    assert mrow["min_mode_dist"] == pytest.approx(0.0)


def test_coast_history():
    xy, age = coast_from_history([], 5.0)
    assert xy is None and math.isnan(age)
    # single emission = hold
    xy, age = coast_from_history([(1.0, (10.0, 20.0))], 1.5)
    assert xy == (10.0, 20.0) and age == pytest.approx(0.5)
    # two emissions = linear extrapolation
    xy, age = coast_from_history([(1.0, (10.0, 20.0)), (2.0, (20.0, 20.0))], 2.5)
    assert xy[0] == pytest.approx(25.0)
    assert xy[1] == pytest.approx(20.0)
    assert age == pytest.approx(0.5)


def test_manifest_roundtrip_and_mismatch():
    m = manifest()
    check_manifest(m)  # identical passes
    bad = dict(m, k_candidates=5)
    with pytest.raises(RuntimeError, match="feature-contract mismatch"):
        check_manifest(bad)
