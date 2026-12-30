"""The puck timing-offset confidence guard (p_config.confident_alignment_delta).

A LOW / boundary-pinned temporal alignment (e.g. 2025020439_453) places the projected
reference puck seconds off; puck mining/gold must not seed from it.
"""

from __future__ import annotations

import pytest

from deephockeyvision.puck import config as p_config


def test_high_confidence_returns_delta():
    delta, reason = p_config.confident_alignment_delta(
        {"best_delta_sec": -14.17, "confidence": "HIGH"}
    )
    assert delta == pytest.approx(-14.17)
    assert reason == "ok"


@pytest.mark.parametrize("confidence", ["MEDIUM", "LOW", "REJECT"])
def test_below_high_is_rejected(confidence):
    delta, reason = p_config.confident_alignment_delta(
        {"best_delta_sec": -12.167, "confidence": confidence}
    )
    assert delta is None
    assert reason == f"alignment_confidence_{confidence}_below_HIGH"


def test_the_broken_specimen_is_rejected():
    # The real 2025020439_453 record: boundary-pinned best_delta, LOW confidence.
    delta, reason = p_config.confident_alignment_delta(
        {"best_delta_sec": -12.166667, "confidence": "LOW", "accepted_for_self_training": False}
    )
    assert delta is None
    assert reason == "alignment_confidence_LOW_below_HIGH"


def test_missing_delta_is_rejected():
    delta, reason = p_config.confident_alignment_delta({"confidence": "HIGH"})
    assert delta is None
    assert reason == "no_best_delta"


def test_missing_confidence_is_rejected():
    delta, reason = p_config.confident_alignment_delta({"best_delta_sec": 1.0})
    assert delta is None
    assert reason == "alignment_confidence_UNKNOWN_below_HIGH"


def test_min_confidence_override_allows_medium():
    delta, reason = p_config.confident_alignment_delta(
        {"best_delta_sec": 0.5, "confidence": "MEDIUM"}, min_confidence="MEDIUM"
    )
    assert delta == pytest.approx(0.5)
    assert reason == "ok"
