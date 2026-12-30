"""The coast sigma cut follows the smoother's backward gain."""
from deephockeyvision.tracking import puck_registry, robust_smoother


def test_default_gain_keeps_the_shipped_cut(monkeypatch):
    monkeypatch.delenv(robust_smoother.BACKWARD_GAIN_ENV, raising=False)
    expected = puck_registry.COAST_SIGMA_CUT_IN[robust_smoother.DEFAULT_BACKWARD_GAIN]
    assert puck_registry.production_tracker_config().coast_emission_max_sigma_in == expected


def test_each_gain_has_its_own_cut(monkeypatch):
    monkeypatch.setenv(robust_smoother.BACKWARD_GAIN_ENV, "legacy")
    assert puck_registry.production_tracker_config().coast_emission_max_sigma_in == 50.0
    monkeypatch.setenv(robust_smoother.BACKWARD_GAIN_ENV, "rts")
    assert puck_registry.production_tracker_config().coast_emission_max_sigma_in == 15.0
