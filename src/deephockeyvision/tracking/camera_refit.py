"""Locked-center 4-DOF camera refit.

A per-frame solve measures the ground-plane mapping well, but the
center/PTZ trade-off is weakly observable, so per-frame centers wobble and
that wobble is pure common-mode error. The refit removes it: fix the mount
``center`` and re-fit the remaining 4 DOF ``(target_x, target_y, roll,
fov)`` so the locked camera reproduces the frame's original image→rink
mapping on an interior image grid.

The RMS grid residual doubles as a physical-consistency check: a frame
whose plane mapping cannot be reproduced from the locked mount (high
residual) is either a wrong-basin solve or a different physical camera
(replay / glass cam) — both must not feed the smoother as observations.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from deephockeyvision.tracking.camera_geometry import CameraParams, apply_homography_points

FOV_BOUNDS_DEG = (4.0, 75.0)
ROLL_BOUNDS_DEG = (-15.0, 15.0)
_GRID_NX, _GRID_NY = 6, 4


def _image_grid(width: int, height: int) -> np.ndarray:
    xs = np.linspace(width * 0.15, width * 0.85, _GRID_NX)
    ys = np.linspace(height * 0.25, height * 0.85, _GRID_NY)  # skip skyline rows
    return np.asarray([[x, y] for y in ys for x in xs], dtype=float)


def refit_locked(
    h_image_to_rink: np.ndarray,
    center: tuple[float, float, float],
    width: int,
    height: int,
    init: CameraParams,
    *,
    max_nfev: int = 80,
) -> tuple[CameraParams, float]:
    """Refit ``(target, roll, fov)`` under ``center`` to reproduce the mapping.

    Returns the locked-center camera and the RMS grid reprojection residual
    in px (``inf`` when the input mapping is unusable).
    """
    grid = _image_grid(width, height)
    rink_pts = apply_homography_points(np.asarray(h_image_to_rink, dtype=float), grid)
    if not np.all(np.isfinite(rink_pts)):
        return init, float("inf")

    def residuals(x: np.ndarray) -> np.ndarray:
        cam = CameraParams(center, (float(x[0]), float(x[1])), float(x[2]), float(x[3]))
        proj = apply_homography_points(cam.rink_to_image(width, height), rink_pts)
        return (proj - grid).ravel()

    x0 = np.asarray(
        [
            init.target[0],
            init.target[1],
            np.clip(init.roll_deg, *ROLL_BOUNDS_DEG),
            np.clip(init.fov_deg, *FOV_BOUNDS_DEG),
        ],
        dtype=float,
    )
    lower = [-1e4, -1e4, ROLL_BOUNDS_DEG[0], FOV_BOUNDS_DEG[0]]
    upper = [1e4, 1e4, ROLL_BOUNDS_DEG[1], FOV_BOUNDS_DEG[1]]
    try:
        result = least_squares(
            residuals, x0, bounds=(lower, upper), method="trf", xtol=1e-8, ftol=1e-8, max_nfev=max_nfev
        )
    except (ValueError, np.linalg.LinAlgError):
        return init, float("inf")
    rms = float(np.sqrt(np.mean((result.fun.reshape(-1, 2) ** 2).sum(axis=1))))
    cam = CameraParams(center, (float(result.x[0]), float(result.x[1])), float(result.x[2]), float(result.x[3]))
    return cam, rms


def consensus_center(
    h_maps: list[np.ndarray],
    inits: list[CameraParams],
    width: int,
    height: int,
    x0_center: tuple[float, float, float],
    *,
    maxiter: int = 120,
    residual_cap_px: float = 200.0,
) -> tuple[tuple[float, float, float], float]:
    """Mount position most consistent with a set of ground-plane mappings.

    The solver's per-frame ``center_inches`` wanders along the weakly
    observable depth/zoom direction (measured MAD up to ~150 in on end-zone
    clips) — its median is not a mount anyone solved from, and refitting
    good mappings under it warps them. The mappings
    themselves are the trustworthy observable, and because the wander
    direction rotates as the camera pans, the mount is triangulated by
    minimizing the mean mapping-reproduction residual over frames spanning
    the clip. Returns ``(center, mean_residual_px)``.
    """

    def cost(c: np.ndarray) -> float:
        center = (float(c[0]), float(c[1]), float(c[2]))
        res = [
            min(refit_locked(h, center, width, height, init, max_nfev=30)[1], residual_cap_px)
            for h, init in zip(h_maps, inits)
        ]
        # MEDIAN, not mean: whole-video samples include replay / other-camera
        # frames whose mappings no main-mount center can reproduce — a mean
        # lets them drag the optimum off the mount (observed: healthy clip
        # 7.7 px median-center refit vs 38 px mean-consensus).
        return float(np.median(res))

    from scipy.optimize import minimize

    # The cost valley is long and flat along the mean view direction (that IS
    # the ambiguity being resolved) — a restart escapes premature simplex
    # collapse there.
    x = np.asarray(x0_center, dtype=float)
    best = None
    for _ in range(2):
        result = minimize(
            cost,
            x,
            method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 0.5, "fatol": 0.01},
        )
        if best is None or result.fun < best.fun:
            best = result
        x = result.x
    return tuple(float(v) for v in best.x), float(best.fun)
