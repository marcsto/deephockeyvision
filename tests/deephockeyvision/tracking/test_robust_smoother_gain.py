"""The smoother's backward gain: the corrected pass is the exact posterior, the legacy one is not."""

from __future__ import annotations

import numpy as np
import pytest

from deephockeyvision.tracking import robust_smoother as rs


def _series(seed: int = 3):
    """A decelerating track on an uneven time base with a long hole in it."""
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.choice([1 / 30, 1 / 30, 1 / 15], size=60))
    truth = 900.0 * times - 350.0 * times ** 2
    z = truth + rng.normal(0.0, 6.0, size=times.size)
    z[22:34] = np.nan                                   # 12 missed frames
    z[5] = np.nan
    return times, z, truth


def _dense_map(times, z, sigma, q, init_rate_std):
    """Posterior mean of the same linear-Gaussian model by one dense solve."""
    n = times.size
    valid = np.isfinite(z)
    first = int(np.argmax(valid))
    A = np.zeros((2 * n, 2 * n))
    b = np.zeros(2 * n)
    prior_cov = np.diag([(10.0 * sigma) ** 2, init_rate_std ** 2])
    prior_inv = np.linalg.inv(prior_cov)
    A[:2, :2] += prior_inv
    b[:2] += prior_inv @ np.array([z[first], 0.0])
    for t in range(n - 1):
        dt = times[t + 1] - times[t]
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0], [dt ** 2 / 2.0, dt]])
        Qi = np.linalg.inv(Q)
        i, j = slice(2 * t, 2 * t + 2), slice(2 * t + 2, 2 * t + 4)
        A[i, i] += F.T @ Qi @ F
        A[i, j] -= F.T @ Qi
        A[j, i] -= Qi @ F
        A[j, j] += Qi
    for t in np.flatnonzero(valid):
        A[2 * t, 2 * t] += 1.0 / sigma ** 2
        b[2 * t] += z[t] / sigma ** 2
    return np.linalg.solve(A, b).reshape(n, 2), np.linalg.inv(A)


def _pass(times, z, sigma, q, init_rate_std, gain):
    valid = np.isfinite(z)
    return rs._rts_pass(times, np.where(valid, z, 0.0)[:, None], np.full((times.size, 1), sigma ** 2),
                        valid, np.array([q]), init_rate_std, gain=gain)


def test_the_corrected_gain_is_the_exact_posterior_and_the_legacy_gain_is_not():
    times, z, truth = _series()
    sigma, q, init = 6.0, 4.0e5, 500.0
    mean, cov = _dense_map(times, z, sigma, q, init)

    m_rts, p_rts = _pass(times, z, sigma, q, init, "rts")
    assert np.abs(m_rts[:, 0, :] - mean).max() < 1e-5
    assert np.abs(np.sqrt(p_rts[:, 0, 0, 0]) - np.sqrt(np.diag(cov)[0::2])).max() < 1e-5

    m_old, p_old = _pass(times, z, sigma, q, init, "legacy")
    hole = slice(22, 34)
    assert np.abs(m_old[hole, 0, 0] - mean[hole, 0]).max() > 5.0            # inches, inside the hole
    # the legacy pass reports far more uncertainty in the hole than the model has
    assert np.sqrt(p_old[hole, 0, 0, 0]).max() > 1.5 * np.sqrt(np.diag(cov)[0::2][hole]).max()


def test_in_holes_the_corrected_gain_is_closer_to_the_truth_on_draws_from_the_model():
    # the posterior mean is the minimum-error estimate when the series really follows the model
    rng = np.random.default_rng(0)
    q, sigma, n = 4.0e5, 6.0, 60
    squared = {"legacy": [], "rts": []}
    for _ in range(80):
        times = np.cumsum(rng.choice([1 / 30, 1 / 30, 1 / 15], size=n))
        x = np.zeros((n, 2))
        x[0] = [rng.normal(0.0, 50.0), rng.normal(0.0, 400.0)]
        for t in range(1, n):
            dt = times[t] - times[t - 1]
            Q = q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0], [dt ** 2 / 2.0, dt]])
            x[t] = np.array([[1.0, dt], [0.0, 1.0]]) @ x[t - 1] + rng.multivariate_normal([0.0, 0.0], Q)
        z = x[:, 0] + rng.normal(0.0, sigma, n)
        z[22:34] = np.nan
        for gain in squared:
            m, _p = _pass(times, z, sigma, q, 500.0, gain)
            squared[gain].append(((m[22:34, 0, 0] - x[22:34, 0]) ** 2).mean())
    rms = {gain: float(np.sqrt(np.mean(v))) for gain, v in squared.items()}
    assert rms["rts"] < 0.75 * rms["legacy"]


def test_the_corrected_gain_is_the_default_and_legacy_is_the_rollback(monkeypatch):
    monkeypatch.delenv(rs.BACKWARD_GAIN_ENV, raising=False)
    assert rs.DEFAULT_BACKWARD_GAIN == "rts" and rs.backward_gain() == "rts"   # promoted 2026-11-15
    times, z, _truth = _series()
    corrected = rs.smooth(times, z, 6.0, 4.0e5, iterations=1)
    monkeypatch.setenv(rs.BACKWARD_GAIN_ENV, "legacy")
    assert rs.backward_gain() == "legacy"
    legacy = rs.smooth(times, z, 6.0, 4.0e5, iterations=1)
    assert np.abs(corrected.value - legacy.value).max() > 5.0
    # where every frame is observed and motion is steady the two agree closely: the bug bites in holes
    assert np.abs(corrected.value[40:] - legacy.value[40:]).max() < np.abs(corrected.value[22:34] - legacy.value[22:34]).max()
    monkeypatch.setenv(rs.BACKWARD_GAIN_ENV, "exact")
    with pytest.raises(ValueError):
        rs.backward_gain()


def test_cameras_smoothed_with_the_corrected_gain_are_a_different_generation(monkeypatch):
    from deephockeyvision.rink.provenance import camera_smoother_provenance

    def fingerprint():
        return camera_smoother_provenance(source_camera_fingerprint="raw", config={"q": 1.0},
                                          game_lock=True, game_lock_members=["a"])["fingerprint"]

    monkeypatch.delenv(rs.BACKWARD_GAIN_ENV, raising=False)
    default = fingerprint()
    monkeypatch.setenv(rs.BACKWARD_GAIN_ENV, "rts")
    assert fingerprint() == default                     # the default IS the corrected gain
    monkeypatch.setenv(rs.BACKWARD_GAIN_ENV, "legacy")
    assert fingerprint() != default                     # a rollback run can never pass for production

