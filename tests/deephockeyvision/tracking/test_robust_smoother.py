import numpy as np
import pytest

from deephockeyvision.tracking.robust_smoother import smooth, smooth_series

FPS = 30.0
Q_PLAYER = 1e4  # in²/s³ — hockey-plausible white-noise acceleration


def _cv_track(n=120, v=(200.0, -80.0), start=(400.0, 600.0)):
    times = np.arange(n) / FPS
    gt = np.asarray(start) + times[:, None] * np.asarray(v)
    return times, gt


def test_reduces_noise_on_constant_velocity_track():
    rng = np.random.default_rng(0)
    times, gt = _cv_track()
    noisy = gt + rng.normal(0.0, 6.0, gt.shape)
    res = smooth(times, noisy, sigmas=6.0, q=Q_PLAYER)
    raw_rmse = np.sqrt(np.mean((noisy - gt) ** 2))
    smooth_rmse = np.sqrt(np.mean((res.value - gt) ** 2))
    assert smooth_rmse < 0.5 * raw_rmse


def test_outlier_downweighted_not_followed():
    rng = np.random.default_rng(1)
    times, gt = _cv_track()
    noisy = gt + rng.normal(0.0, 4.0, gt.shape)
    noisy[60] += np.array([200.0, -150.0])  # a footpoint glitch
    res = smooth(times, noisy, sigmas=4.0, q=Q_PLAYER)
    assert np.linalg.norm(res.value[60] - gt[60]) < 10.0
    assert res.robust_weight[60] < 0.2
    assert np.nanmedian(res.robust_weight) == 1.0


def test_gap_interpolated_with_grown_uncertainty():
    rng = np.random.default_rng(2)
    times, gt = _cv_track()
    noisy = gt + rng.normal(0.0, 3.0, gt.shape)
    noisy[50:60] = np.nan  # a dropout spell
    res = smooth(times, noisy, sigmas=3.0, q=Q_PLAYER)
    assert not res.observed[55]
    assert np.linalg.norm(res.value[55] - gt[55]) < 5.0  # bridged
    assert np.all(res.value_std[55] > 1.5 * res.value_std[30])  # honest sigma growth


def test_velocity_recovered_from_positions():
    rng = np.random.default_rng(3)
    times, gt = _cv_track(v=(200.0, -80.0))
    noisy = gt + rng.normal(0.0, 4.0, gt.shape)
    res = smooth(times, noisy, sigmas=4.0, q=Q_PLAYER)
    mid = slice(30, 90)
    assert np.abs(np.mean(res.rate[mid, 0]) - 200.0) < 15.0
    assert np.abs(np.mean(res.rate[mid, 1]) + 80.0) < 15.0


def test_non_uniform_timesteps():
    rng = np.random.default_rng(4)
    times, gt = _cv_track(n=150)
    keep = np.sort(rng.choice(150, size=90, replace=False))
    times, gt = times[keep], gt[keep]
    noisy = gt + rng.normal(0.0, 5.0, gt.shape)
    res = smooth(times, noisy, sigmas=5.0, q=Q_PLAYER)
    assert np.sqrt(np.mean((res.value - gt) ** 2)) < 4.0


def test_rejects_non_increasing_times():
    with pytest.raises(ValueError, match="strictly increasing"):
        smooth(np.array([0.0, 0.1, 0.1]), np.zeros((3, 2)), 1.0, Q_PLAYER)


def test_scalar_series_path():
    rng = np.random.default_rng(5)
    times = np.arange(200) / FPS
    gt = 1200.0 + 300.0 * np.sin(times / 2.0)
    noisy = gt + rng.normal(0.0, 3.0, gt.shape)
    res = smooth_series(times, noisy, sigmas=3.0, q=4e5)
    assert res.value.shape == (200, 1)
    assert np.sqrt(np.mean((res.value[:, 0] - gt) ** 2)) < 2.0
