"""Robust fixed-interval smoother (the shared core of the smoothing pass).

Constant-velocity Kalman filter + RTS backward pass on a white-noise-
acceleration model, wrapped in an IRLS/Huber loop so gross outliers are
down-weighted instead of dragging the trajectory. Equivalently: acceleration-
penalized robust least squares. Used both for player tracks
(``D = 2`` rink XY) and camera parameter series (``D = 1``).

Design points:
  * Non-uniform timesteps — everything keys off ``times`` in seconds, so frame
    stride / dropped frames / 30 vs 60 fps need no special handling.
  * Missing observations (``NaN`` rows) are smoothed through: the state coasts
    with growing covariance, which is exactly the flagged-interpolation
    behavior downstream consumers want.
  * Per-observation noise ``sigma`` — border boxes / scrums / (later) the
    learned σ head feed straight in.
  * Axes share one robust weight per observation (an outlier detection is
    wrong in x and y together), computed from the RMS-normalized residual so
    ``huber_delta`` means the same thing for any ``D``.

Units: ``q`` is the acceleration power spectral density in (units/s²)²·s,
i.e. units²/s³; over ``dt`` the velocity random-walk variance is ``q·dt``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

_MIN_WEIGHT = 1e-3

# The backward (Rauch-Tung-Striebel) gain is C = P_f Fᵀ P_pred⁻¹.
#
#   "legacy"  forms P_f · F instead of P_f · Fᵀ. This is what the module
#             computed until an audit on 2026-11-15 and it is WRONG — but it
#             is the generation every stored camera, player-track and puck
#             artifact was built with, and thresholds downstream were fitted
#             on its output (the puck tracker's coast-emission sigma cut
#             above all: legacy coast sigmas are about twice the true ones).
#   "rts"     the correct gain; equal to a dense MAP solve of the same model
#             to rounding error (tests/deephockeyvision/tracking/
#             test_robust_smoother_gain.py).
#
# PROMOTED 2026-11-15 (2026-11-15): the corrected gain is the
# default. It changes every smoothed camera, every player track and every
# coasted puck frame at once, so the camera smoother contract and the tracking
# version were bumped with it.
# HOCKEYVISION_RTS_GAIN=legacy reproduces the previous generation for a
# process and its children — rollback and A/B only, never production.
BACKWARD_GAINS = ("legacy", "rts")
DEFAULT_BACKWARD_GAIN = "rts"
BACKWARD_GAIN_ENV = "HOCKEYVISION_RTS_GAIN"


def backward_gain() -> str:
    """The backward gain in force for this process."""
    mode = os.environ.get(BACKWARD_GAIN_ENV) or DEFAULT_BACKWARD_GAIN
    if mode not in BACKWARD_GAINS:
        raise ValueError(f"{BACKWARD_GAIN_ENV} must be one of {BACKWARD_GAINS}; got {mode!r}")
    return mode


@dataclass(frozen=True)
class SmoothResult:
    """Smoothed series; arrays are ``(N, D)`` unless noted."""

    value: np.ndarray  # posterior mean position
    rate: np.ndarray  # posterior mean velocity (units/s)
    value_std: np.ndarray  # posterior std of value
    rate_std: np.ndarray  # posterior std of rate
    observed: np.ndarray  # (N,) bool — had a (finite) observation
    robust_weight: np.ndarray  # (N,) final IRLS weight in (0, 1]; NaN where unobserved
    normalized_residual: np.ndarray  # (N,) RMS residual / sigma; NaN where unobserved


def _as_2d(a, n: int, d: int, name: str) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 0:
        return np.full((n, d), float(arr))
    if arr.shape == (n,):
        return np.repeat(arr[:, None], d, axis=1)
    if arr.shape == (n, d):
        return arr.copy()
    raise ValueError(f"{name} must be scalar, (N,), or (N, D); got {arr.shape}")


def _rts_pass(
    times: np.ndarray,
    z: np.ndarray,
    r_var: np.ndarray,
    valid: np.ndarray,
    q: np.ndarray,
    init_rate_std: float,
    gain: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One filter+smoother sweep. Returns means ``(N, D, 2)`` and covs ``(N, D, 2, 2)``."""
    correct_gain = (gain or backward_gain()) == "rts"
    n, d = z.shape
    m_pred = np.zeros((n, d, 2))
    p_pred = np.zeros((n, d, 2, 2))
    m_filt = np.zeros((n, d, 2))
    p_filt = np.zeros((n, d, 2, 2))

    first = int(np.argmax(valid))
    m = np.zeros((d, 2))
    m[:, 0] = z[first]
    p = np.zeros((d, 2, 2))
    sigma0 = np.sqrt(r_var[first])
    p[:, 0, 0] = (10.0 * sigma0) ** 2
    p[:, 1, 1] = float(init_rate_std) ** 2

    for t in range(n):
        if t > 0:
            dt = times[t] - times[t - 1]
            # Predict: F = [[1, dt], [0, 1]], Q = q·[[dt³/3, dt²/2], [dt²/2, dt]].
            p00, p01, p11 = p[:, 0, 0], p[:, 0, 1], p[:, 1, 1]
            n00 = p00 + dt * 2.0 * p01 + dt * dt * p11 + q * dt**3 / 3.0
            n01 = p01 + dt * p11 + q * dt * dt / 2.0
            n11 = p11 + q * dt
            m = np.stack([m[:, 0] + dt * m[:, 1], m[:, 1]], axis=1)
            p = np.stack(
                [np.stack([n00, n01], axis=1), np.stack([n01, n11], axis=1)], axis=1
            )
        m_pred[t], p_pred[t] = m, p

        if valid[t]:
            s = p[:, 0, 0] + r_var[t]
            k0 = p[:, 0, 0] / s
            k1 = p[:, 1, 0] / s
            resid = z[t] - m[:, 0]
            m = np.stack([m[:, 0] + k0 * resid, m[:, 1] + k1 * resid], axis=1)
            n00 = (1.0 - k0) * p[:, 0, 0]
            n01 = (1.0 - k0) * p[:, 0, 1]
            n11 = p[:, 1, 1] - k1 * p[:, 0, 1]
            p = np.stack(
                [np.stack([n00, n01], axis=1), np.stack([n01, n11], axis=1)], axis=1
            )
        m_filt[t], p_filt[t] = m, p

    # RTS backward: C = P_f Fᵀ P_pred⁻¹ (per axis, 2x2 analytic inverse).
    m_smooth = m_filt.copy()
    p_smooth = p_filt.copy()
    for t in range(n - 2, -1, -1):
        dt = times[t + 1] - times[t]
        pf = p_filt[t]
        a = np.empty_like(pf)
        if correct_gain:
            # P_f Fᵀ with F = [[1, dt], [0, 1]]: columns -> [c0 + dt*c1, c1].
            a[:, :, 0] = pf[:, :, 0] + dt * pf[:, :, 1]
            a[:, :, 1] = pf[:, :, 1]
        else:
            # LEGACY: this is P_f F (columns [c0, c0*dt + c1]), not P_f Fᵀ.
            a[:, :, 0] = pf[:, :, 0]
            a[:, :, 1] = pf[:, :, 0] * dt + pf[:, :, 1]
        pp = p_pred[t + 1]
        det = pp[:, 0, 0] * pp[:, 1, 1] - pp[:, 0, 1] * pp[:, 1, 0]
        det = np.where(np.abs(det) < 1e-18, 1e-18, det)
        inv = np.empty_like(pp)
        inv[:, 0, 0] = pp[:, 1, 1] / det
        inv[:, 0, 1] = -pp[:, 0, 1] / det
        inv[:, 1, 0] = -pp[:, 1, 0] / det
        inv[:, 1, 1] = pp[:, 0, 0] / det
        c = a @ inv
        dm = (m_smooth[t + 1] - m_pred[t + 1])[:, :, None]
        m_smooth[t] = m_filt[t] + (c @ dm)[:, :, 0]
        dp = p_smooth[t + 1] - p_pred[t + 1]
        p_smooth[t] = pf + c @ dp @ np.swapaxes(c, 1, 2)
    return m_smooth, p_smooth


def smooth(
    times,
    values,
    sigmas,
    q,
    huber_delta: float = 2.5,
    iterations: int = 3,
    init_rate_std: float = 500.0,
) -> SmoothResult:
    """Robustly smooth an ``(N, D)`` series observed at ``times`` (seconds).

    ``values`` may contain ``NaN`` rows (missing observations). ``sigmas`` is
    the per-observation measurement std (scalar, ``(N,)``, or ``(N, D)``);
    ``q`` the acceleration PSD (scalar or per-axis). ``iterations = 1``
    disables the robust reweighting (plain Kalman smoother).
    """
    times = np.asarray(times, dtype=float)
    z = np.asarray(values, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    n, d = z.shape
    if n == 0:
        raise ValueError("empty series")
    if times.shape != (n,):
        raise ValueError("times must be (N,)")
    if n > 1 and not np.all(np.diff(times) > 0):
        raise ValueError("times must be strictly increasing")

    sig = _as_2d(sigmas, n, d, "sigmas")
    q_arr = np.asarray(q, dtype=float) * np.ones(d)
    valid = np.all(np.isfinite(z), axis=1)
    if not valid.any():
        raise ValueError("no valid observations")

    if n == 1:
        return SmoothResult(
            value=z.copy(),
            rate=np.zeros((1, d)),
            value_std=sig.copy(),
            rate_std=np.full((1, d), float(init_rate_std)),
            observed=valid,
            robust_weight=np.ones(1),
            normalized_residual=np.zeros(1),
        )

    z_safe = np.where(valid[:, None], z, 0.0)
    weight = np.ones(n)
    m_s = p_s = None
    resid_norm = np.full(n, np.nan)
    for _ in range(max(1, int(iterations))):
        r_var = sig**2 / np.maximum(weight, _MIN_WEIGHT)[:, None]
        m_s, p_s = _rts_pass(times, z_safe, r_var, valid, q_arr, init_rate_std)
        e = (z_safe - m_s[:, :, 0]) / sig
        resid_norm = np.where(valid, np.sqrt(np.mean(e**2, axis=1)), np.nan)
        exceeds = np.zeros(n, dtype=bool)
        exceeds[valid] = resid_norm[valid] > huber_delta
        new_weight = np.where(exceeds, huber_delta / np.maximum(np.nan_to_num(resid_norm), 1e-12), 1.0)
        if np.nanmax(np.abs(new_weight - weight)) < 1e-2:
            weight = new_weight
            break
        weight = new_weight

    return SmoothResult(
        value=m_s[:, :, 0],
        rate=m_s[:, :, 1],
        value_std=np.sqrt(np.maximum(p_s[:, :, 0, 0], 0.0)),
        rate_std=np.sqrt(np.maximum(p_s[:, :, 1, 1], 0.0)),
        observed=valid,
        robust_weight=np.where(valid, weight, np.nan),
        normalized_residual=resid_norm,
    )


def smooth_series(times, values, sigmas, q, **kwargs) -> SmoothResult:
    """1-D convenience wrapper (camera parameter series); arrays come back ``(N, 1)``."""
    return smooth(times, np.asarray(values, dtype=float)[:, None], sigmas, q, **kwargs)
