"""Stage A v0: smooth the solved camera trajectory and re-project footpoints.

The solver's per-frame camera wobble is common-mode error on every player in
the frame. This module removes it without touching video: lock the mount
center (it is physically fixed within a clip), robustly smooth the remaining
look-at parameters over time, rebuild the ground-plane homography per frame,
and re-project each detection's stored image footpoint ``(u, v)``.

v0 is the plan's *naive* variant — the 4-DOF refit that preserves each
frame's original ground-plane mapping under the locked center lands with P1. Wrong solves are handled twice: gate/chamfer-flagged frames
carry no observation, and a hard rejection pass drops frames whose parameters
sit far off the smooth trajectory (the un-flagged wrong solves).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import numpy as np

from deephockeyvision.tracking.camera_geometry import CameraParams, apply_homography_points
from deephockeyvision.tracking.robust_smoother import smooth_series

# Matches rink_pipeline.WARM_FALLBACK_CHAMFER_PX — above this the solve is suspect.
DEFAULT_CHAMFER_MAX_PX = 8.0


@dataclass(frozen=True)
class CameraSmoothConfig:
    chamfer_max_px: float = DEFAULT_CHAMFER_MAX_PX
    reject_sigma: float = 5.0  # hard-drop frames beyond this after the first pass
    huber_delta: float = 2.5
    iterations: int = 3
    # Measurement noise of the per-frame solve. ``None`` = estimate per clip
    # from robust second differences of the series itself (the solver's
    # frame-to-frame scatter), floored at ``*_sigma_floor``.
    target_sigma_in: float | None = None
    roll_sigma_deg: float | None = None
    log_zoom_sigma: float | None = None
    target_sigma_floor: float = 0.5
    roll_sigma_floor: float = 0.01
    log_zoom_sigma_floor: float = 1e-4
    # Acceleration PSDs — the priors that bound how fast a real camera aims.
    # Defaults are sized for genuine broadcast pans/zooms, which caps how much
    # 30 fps solver jitter the naive variant can remove (~half the amplitude);
    # the P1 refit and noise tuning are the levers beyond that.
    q_target: float = 4e5  # in²/s³
    q_roll: float = 0.01  # deg²/s³
    q_log_zoom: float = 4e-4


@dataclass
class CameraSmoothResult:
    times: np.ndarray  # (N,) video_time_sec
    cameras: list[CameraParams]  # smoothed camera per frame
    center: tuple[float, float, float]  # the locked mount position
    solve_valid: np.ndarray  # (N,) bool — frame contributed an observation
    frame_size: tuple[int, int]
    diagnostics: dict = field(default_factory=dict)

    def reproject_payload(self, payload: dict) -> dict:
        """Copy of the payload with smoothed cameras and re-projected player XY.

        Raw values are preserved: players keep ``x_in_raw`` / ``y_in_raw`` and
        each frame's camera record gains the smoothed parameters alongside a
        ``camera_interpolated`` flag.
        """
        out = copy.deepcopy(payload)
        width, height = self.frame_size
        for i, frame in enumerate(out["frames"]):
            cam = self.cameras[i]
            h_inv = cam.image_to_rink(width, height)
            frame["camera"]["center_inches"] = [round(c, 1) for c in cam.center]
            frame["camera"]["target_xy_inches"] = [round(v, 1) for v in cam.target]
            frame["camera"]["roll_deg"] = round(cam.roll_deg, 3)
            frame["camera"]["fov_deg"] = round(cam.fov_deg, 3)
            frame["camera_interpolated"] = not bool(self.solve_valid[i])
            players = frame.get("players", [])
            if players:
                uv = np.array([[p["u"], p["v"]] for p in players], dtype=float)
                xy = apply_homography_points(h_inv, uv)
                for p, (x, y) in zip(players, xy):
                    p["x_in_raw"], p["y_in_raw"] = p["x_in"], p["y_in"]
                    p["x_in"], p["y_in"] = round(float(x), 1), round(float(y), 1)
        return out


def _estimate_sigma(series: np.ndarray, times: np.ndarray, valid: np.ndarray, floor: float) -> float:
    """Per-clip measurement noise from robust second differences.

    For white noise on a smooth signal the second difference is ``noise·√6``;
    the MAD makes wrong-solve excursions irrelevant. Only near-uniform triplets
    of valid frames are used, so gaps and stride changes don't bias it.
    """
    idx = np.flatnonzero(valid)
    if len(idx) < 5:
        return floor
    i0, i1, i2 = idx[:-2], idx[1:-1], idx[2:]
    dt1, dt2 = times[i1] - times[i0], times[i2] - times[i1]
    uniform = np.abs(dt1 - dt2) < 0.2 * np.maximum(dt1, dt2)
    if uniform.sum() < 5:
        return floor
    d2 = series[i0] - 2.0 * series[i1] + series[i2]
    mad = np.median(np.abs(d2[uniform] - np.median(d2[uniform])))
    return max(float(1.4826 * mad / np.sqrt(6.0)), floor)


def _fov_to_log_zoom(fov_deg: np.ndarray) -> np.ndarray:
    return np.log(np.tan(np.radians(fov_deg) / 2.0))


def _log_zoom_to_fov(s: np.ndarray) -> np.ndarray:
    return np.degrees(2.0 * np.arctan(np.exp(s)))


def smooth_cameras(payload: dict, config: CameraSmoothConfig | None = None) -> CameraSmoothResult:
    """Smooth a batch_process payload's camera trajectory (single segment)."""
    cfg = config or CameraSmoothConfig()
    frames = payload["frames"]
    if not frames:
        raise ValueError("payload has no frames")
    if "frame_size" not in payload:
        raise KeyError("payload lacks frame_size (older batch_process outputs do not record it)")
    width, height = (int(v) for v in payload["frame_size"])

    times = np.array([f["video_time_sec"] for f in frames], dtype=float)
    cams = np.array(
        [
            [
                f["camera"]["target_xy_inches"][0],
                f["camera"]["target_xy_inches"][1],
                f["camera"]["roll_deg"],
                f["camera"]["fov_deg"],
            ]
            for f in frames
        ],
        dtype=float,
    )
    centers = np.array([f["camera"]["center_inches"] for f in frames], dtype=float)
    chamfer = np.array(
        [
            f["camera"].get("chamfer_median_px") if f["camera"].get("chamfer_median_px") is not None else np.inf
            for f in frames
        ],
        dtype=float,
    )
    gate = np.array([bool(f.get("passed_gate", True)) for f in frames])
    valid = gate & (chamfer <= cfg.chamfer_max_px) & np.all(np.isfinite(cams), axis=1)
    if not valid.any():
        raise ValueError("no valid camera solves in payload")

    center = tuple(float(v) for v in np.median(centers[valid], axis=0))

    series = np.column_stack([cams[:, 0], cams[:, 1], cams[:, 2], _fov_to_log_zoom(cams[:, 3])])
    overrides = (cfg.target_sigma_in, cfg.target_sigma_in, cfg.roll_sigma_deg, cfg.log_zoom_sigma)
    floors = (cfg.target_sigma_floor, cfg.target_sigma_floor, cfg.roll_sigma_floor, cfg.log_zoom_sigma_floor)
    sigmas = tuple(
        overrides[j] if overrides[j] is not None else _estimate_sigma(series[:, j], times, valid, floors[j])
        for j in range(4)
    )
    qs = (cfg.q_target, cfg.q_target, cfg.q_roll, cfg.q_log_zoom)
    init_rates = (2000.0, 2000.0, 5.0, 0.5)

    smoothed = np.empty_like(series)
    keep = valid.copy()
    rejected = np.zeros(len(frames), dtype=bool)
    for pass_idx in range(2):
        for j in range(4):
            obs = np.where(keep, series[:, j], np.nan)
            res = smooth_series(
                times,
                obs,
                sigmas[j],
                qs[j],
                huber_delta=cfg.huber_delta,
                iterations=cfg.iterations,
                init_rate_std=init_rates[j],
            )
            smoothed[:, j] = res.value[:, 0]
            if pass_idx == 0:
                bad = keep & (np.nan_to_num(res.normalized_residual) > cfg.reject_sigma)
                rejected |= bad
        if pass_idx == 0:
            if not rejected.any():
                break
            keep = keep & ~rejected  # un-flagged wrong solves: drop and re-smooth
            if not keep.any():
                keep = valid.copy()
                break

    cameras = [
        CameraParams(
            center,
            (float(smoothed[i, 0]), float(smoothed[i, 1])),
            float(smoothed[i, 2]),
            float(_log_zoom_to_fov(smoothed[i, 3])),
        )
        for i in range(len(frames))
    ]
    center_spread = float(np.median(np.abs(centers[valid] - np.asarray(center)))) if valid.sum() > 1 else 0.0
    return CameraSmoothResult(
        times=times,
        cameras=cameras,
        center=center,
        solve_valid=keep,
        frame_size=(width, height),
        diagnostics={
            "n_frames": len(frames),
            "n_gate_or_chamfer_invalid": int((~valid).sum()),
            "n_outlier_rejected": int(rejected.sum()),
            "center_abs_dev_in": center_spread,
            "sigmas": {"target_x": sigmas[0], "target_y": sigmas[1], "roll": sigmas[2], "log_zoom": sigmas[3]},
        },
    )


def smooth_and_reproject(payload: dict, config: CameraSmoothConfig | None = None) -> dict:
    """One-call convenience: smoothed-camera copy of ``payload``."""
    return smooth_cameras(payload, config).reproject_payload(payload)


# ---------------------------------------------------------------------------
# P1: segmentation + locked-center refit + graded weak observations
# ---------------------------------------------------------------------------
#
# The P0 baseline measured WHY frames are uncovered: 81-87% of gaps are
# near-gate rejections, and the worst clips are vetoed by prior_deviation
# alone while fitting features at ~0 chamfer (the template prior is wrong,
# not the solve — verified visually on 2024020698_1084). So P1 does not
# trust the binary gate at all on the way in:
#   * every finite solve is refit under the locked mount center; the refit
#     residual (physical consistency) and the smoother's own robust
#     temporal residual replace prior_deviation as the flyaway rejectors;
#   * chamfer grades each observation's sigma instead of vetoing it;
#   * the one hard use left for prior deviation: COLD restarts with extreme
#     deviation are no-observations (``cold_prior_dev_max_px``) — a scene
#     cut to another physical camera passes every relative check above;
#   * the OUTPUT gate is written per frame (`passed_gate` := trusted) so
#     downstream consumers and eval_camera score the rescued trajectory
#     directly.

from deephockeyvision.tracking.camera_refit import consensus_center, refit_locked  # noqa: E402


@dataclass(frozen=True)
class CameraSmoothP1Config:
    # segmentation
    seg_gap_sec: float = 0.75  # split when solved frames are further apart
    seg_split_on_cold: bool = True  # split where the solver fell back cold (scene cut)
    min_segment_obs: int = 5
    # observation admission + grading
    chamfer_soft_px: float = 4.0  # the solver gate; sigma inflation reference
    chamfer_max_px: float = 20.0  # beyond this the fit itself is garbage -> no obs
    min_features: int = 2
    sigma_inflation_max: float = 6.0
    prior_soft_px: float = 90.0  # prior deviation only mildly inflates sigma (see above)
    # Cold-restart wrong-camera veto (2024020520_1094 f288+): after a broadcast
    # scene cut the solver restarts cold on a DIFFERENT physical camera and
    # fits its 2-4 visible features at ~0 chamfer; the locked-mount refit
    # reproduces the few-feature homography within a few px, and the cold
    # segment split leaves temporal rejection nothing but self-consistency —
    # every relative admission check passes. The template prior is the one
    # absolute anchor left, so a cold solve deviating beyond this ceiling is
    # treated as no-observation. Warm solves are untouched (the rescue class
    # false-alarms at ~40-160 px) and cold rescues below the ceiling still
    # rescue. 200 px matches the measured 24-25 leak class (2.3% of trusted
    # frames) and the downstream entry-claims veto it should eventually make
    # redundant (events/camera_claims.py). ``None`` disables (pre-fix
    # behavior).
    cold_prior_dev_max_px: float | None = 200.0
    refit_max_px: float = 25.0  # locked-mount inconsistency -> no obs (other camera / wrong basin)
    # robust smoothing (v0 idiom)
    reject_sigma: float = 5.0
    huber_delta: float = 2.5
    iterations: int = 3
    target_sigma_floor: float = 0.5
    roll_sigma_floor: float = 0.01
    log_zoom_sigma_floor: float = 1e-4
    q_target: float = 4e5
    q_roll: float = 0.01
    q_log_zoom: float = 4e-4
    # output trust
    trust_gap_sec: float = 0.6  # frame trusted if a kept observation is this close in time
    # mount estimation: consensus over mappings (the per-frame center_inches
    # wander along the depth/zoom null direction — MAD up to ~150 in on
    # end-zone clips — makes their median unusable)
    center_consensus: bool = True
    center_consensus_frames: int = 16
    # When even the best single mount cannot reproduce the clip's mappings
    # (median consensus residual above this), the solve family is mutually
    # inconsistent — rescuing would manufacture confident wrong cameras
    # (2024021185_344: residual 42 px, A/B +26 in when forced). Fall back to
    # the raw gate, flagged.
    mount_consistent_max_px: float = 25.0


@dataclass
class CameraSmoothP1Result:
    times: np.ndarray
    cameras: list[CameraParams]  # smoothed (trusted segs) / refit / raw per frame
    trusted: np.ndarray  # (N,) bool — the OUTPUT gate
    observation_kept: np.ndarray  # (N,) bool — fed the smoother after rejections
    segment_id: np.ndarray  # (N,) int
    center: tuple[float, float, float]
    frame_size: tuple[int, int]
    diagnostics: dict = field(default_factory=dict)

    def reproject_payload(self, payload: dict) -> dict:
        out = copy.deepcopy(payload)
        width, height = self.frame_size
        out["camera_smooth"] = dict(self.diagnostics)
        for i, frame in enumerate(out["frames"]):
            cam = self.cameras[i]
            frame["passed_gate_raw"] = bool(frame.get("passed_gate"))
            frame["passed_gate"] = bool(self.trusted[i])
            frame["camera_smoothed"] = True
            frame["camera_interpolated"] = bool(self.trusted[i] and not self.observation_kept[i])
            frame["segment_id"] = int(self.segment_id[i])
            frame["camera"]["center_inches"] = [round(c, 1) for c in cam.center]
            frame["camera"]["target_xy_inches"] = [round(v, 1) for v in cam.target]
            frame["camera"]["roll_deg"] = round(cam.roll_deg, 3)
            frame["camera"]["fov_deg"] = round(cam.fov_deg, 3)
            players = frame.get("players", [])
            if players and self.trusted[i]:
                h_inv = cam.image_to_rink(width, height)
                uv = np.array([[p["u"], p["v"]] for p in players], dtype=float)
                xy = apply_homography_points(h_inv, uv)
                for p, (x, y) in zip(players, xy):
                    p["x_in_raw"], p["y_in_raw"] = p["x_in"], p["y_in"]
                    p["x_in"], p["y_in"] = round(float(x), 1), round(float(y), 1)
        return out


def _estimate_center(
    frames: list[dict],
    raw: list[CameraParams],
    has_solve: np.ndarray,
    chamfer: np.ndarray,
    width: int,
    height: int,
    cfg: CameraSmoothP1Config,
) -> tuple[tuple[float, float, float], dict]:
    """Per-clip mount estimate: mapping-consensus with a median fallback."""
    centers = np.array([f["camera"]["center_inches"] for f in frames], dtype=float)
    good = has_solve & (chamfer <= cfg.chamfer_soft_px)
    if not good.any():
        good = has_solve
    median = tuple(float(v) for v in np.median(centers[good], axis=0))
    good_idx = np.flatnonzero(good)
    if not cfg.center_consensus or len(good_idx) < cfg.min_segment_obs:
        return median, {"center_source": "median"}
    # Golden-ratio sampling: spans the clip (the pan sweep constrains the
    # mount) without aliasing against periodic content — an even stride can
    # resonate with alternating-camera segments and sample only one mount.
    k = min(cfg.center_consensus_frames, len(good_idx))
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    positions = np.sort((np.arange(k) * phi) % 1.0)
    sample = good_idx[np.unique((positions * (len(good_idx) - 1)).round().astype(int))]
    h_maps = [raw[i].image_to_rink(width, height) for i in sample]
    inits = [raw[i] for i in sample]
    center, residual = consensus_center(h_maps, inits, width, height, median)
    return center, {
        "center_source": "consensus",
        "center_consensus_residual_px": round(residual, 2),
        "center_median_inches": [round(v, 1) for v in median],
    }


def _cold_prior_vetoed(frames: list[dict], cfg: CameraSmoothP1Config) -> np.ndarray:
    """True where a cold-restart solve deviates from the template prior beyond
    ``cold_prior_dev_max_px`` — the wrong-camera signature no relative check
    catches (see the config field). Missing mode/prior never vetoes."""
    out = np.zeros(len(frames), dtype=bool)
    if cfg.cold_prior_dev_max_px is None:
        return out
    for i, f in enumerate(frames):
        if "cold" not in str(f.get("solve_mode") or ""):
            continue
        prior = f["camera"].get("prior_deviation_px")
        out[i] = prior is not None and float(prior) > cfg.cold_prior_dev_max_px
    return out


# Centre sources that were solved JOINTLY across frames (rink.batch_process /
# rink.game_batch --bundle-frames), rather than averaged from per-frame solves.
_BUNDLED_CENTER_SOURCES = {"game_bundle", "clip_bundle"}


def bundled_center(payload: dict) -> tuple[float, float, float] | None:
    """The payload's jointly-solved camera centre, if it has one."""
    if payload.get("camera_center_source") not in _BUNDLED_CENTER_SOURCES:
        return None
    center = payload.get("camera_center_inches")
    if not center or len(center) != 3:
        return None
    return tuple(float(c) for c in center)


def estimate_clip_center(payload: dict, cfg: CameraSmoothP1Config | None = None) -> tuple[tuple[float, float, float], int, dict] | None:
    """(center, n_good_frames, diagnostics) for the game-level lock; None if unusable.

    A jointly-solved (bundled) centre WINS over the consensus when the payload has one.
    The consensus is a robust average of the per-frame solved centres, but a single-frame
    solve only weakly observes position (it sits on a degenerate distance/zoom manifold),
    so averaging them averages contaminated inputs. The bundle instead re-optimises ONE
    centre against all the frames' raw evidence, and the per-frame centres in such a
    payload are tethered to it anyway — so re-deriving a consensus would be redundant.
    The consensus remains the fallback for payloads solved without bundling (the whole
    legacy corpus), and its distance from the bundle is reported as a health signal.
    """
    cfg = cfg or CameraSmoothP1Config()
    frames = payload.get("frames") or []
    if not frames or "frame_size" not in payload:
        return None
    width, height = (int(v) for v in payload["frame_size"])
    raw = [CameraParams.from_record(f["camera"]) for f in frames]
    params = np.array([[c.target[0], c.target[1], c.roll_deg, c.fov_deg] for c in raw], dtype=float)
    chamfer = np.array(
        [
            f["camera"].get("chamfer_median_px") if f["camera"].get("chamfer_median_px") is not None else np.inf
            for f in frames
        ],
        dtype=float,
    )
    features = np.array([f.get("num_features") if f.get("num_features") is not None else 0 for f in frames])
    has_solve = (
        np.all(np.isfinite(params), axis=1)
        & np.isfinite(chamfer)
        & (chamfer <= cfg.chamfer_max_px)
        & (features >= cfg.min_features)
        & ~_cold_prior_vetoed(frames, cfg)
    )
    if not has_solve.any():
        return None
    center, diag = _estimate_center(frames, raw, has_solve, chamfer, width, height, cfg)
    n_good = int((has_solve & (chamfer <= cfg.chamfer_soft_px)).sum())
    bundle = bundled_center(payload)
    if bundle is not None:
        diag = dict(diag)
        diag["center_source"] = payload.get("camera_center_source")
        diag["consensus_center_inches"] = [round(float(c), 1) for c in center]
        diag["bundle_vs_consensus_px"] = round(
            float(np.linalg.norm(np.asarray(bundle) - np.asarray(center, dtype=float))), 1
        )
        center = bundle
    return center, max(n_good, 1), diag


# Pose-continuous cold-split guard: suppresses spurious cold-fallback segment
# splits when the locked-mount camera pose is physically continuous across the
# transition (same live broadcast shot), eliminating chunk->cold micro-segment
# blackouts without relaxing min_segment_obs or altering CameraSmoothP1Config
# provenance. Promoted 2026-12-13 (Tier A auto-promote, shared across both
# production_game_run and production_goal_run; HOCKEYVISION_CONTINUOUS_COLD_GUARD=0
# rolls back bit-identically).
DEFAULT_CONTINUOUS_COLD_GUARD = True
_CONT_COLD_TARGET_BASE_IN = 50.0
_CONT_COLD_TARGET_RATE_IN_PER_S = 900.0
_CONT_COLD_TARGET_MAX_IN = 180.0
_CONT_COLD_ROLL_BASE_DEG = 2.5
_CONT_COLD_ROLL_RATE_DEG_PER_S = 2.5
_CONT_COLD_ROLL_MAX_DEG = 3.5
_CONT_COLD_FOV_BASE_DEG = 1.8
_CONT_COLD_FOV_RATE_DEG_PER_S = 6.0
_CONT_COLD_FOV_MAX_DEG = 3.5
_CONT_COLD_MED_PX_720_BASE = 65.0
_CONT_COLD_MED_PX_720_RATE = 750.0
_CONT_COLD_MED_PX_720_MAX = 180.0
_CONT_COLD_MAX_PX_720_BASE = 85.0
_CONT_COLD_MAX_PX_720_RATE = 950.0
_CONT_COLD_MAX_PX_720_MAX = 240.0


def continuous_cold_guard_enabled(override: bool | None = None) -> bool:
    """Resolve whether the pose-continuous cold-split guard is active."""
    if override is not None:
        return bool(override)
    env = os.environ.get("HOCKEYVISION_CONTINUOUS_COLD_GUARD", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return bool(DEFAULT_CONTINUOUS_COLD_GUARD)


def _poses_continuous(
    center: tuple[float, float, float],
    p_prev: np.ndarray,
    p_curr: np.ndarray,
    dt: float,
    width: int,
    height: int,
) -> bool:
    """True iff two locked-mount poses are physically continuous for one broadcast camera."""
    if dt <= 0.0 or not (np.all(np.isfinite(p_prev)) and np.all(np.isfinite(p_curr))):
        return False
    d_target = float(np.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]))
    if d_target > min(_CONT_COLD_TARGET_MAX_IN, _CONT_COLD_TARGET_BASE_IN + _CONT_COLD_TARGET_RATE_IN_PER_S * dt):
        return False
    if abs(float(p_curr[2] - p_prev[2])) > min(
        _CONT_COLD_ROLL_MAX_DEG, _CONT_COLD_ROLL_BASE_DEG + _CONT_COLD_ROLL_RATE_DEG_PER_S * dt
    ):
        return False
    if abs(float(p_curr[3] - p_prev[3])) > min(
        _CONT_COLD_FOV_MAX_DEG, _CONT_COLD_FOV_BASE_DEG + _CONT_COLD_FOV_RATE_DEG_PER_S * dt
    ):
        return False
    cam_prev = CameraParams(center, (float(p_prev[0]), float(p_prev[1])), float(p_prev[2]), float(p_prev[3]))
    cam_curr = CameraParams(center, (float(p_curr[0]), float(p_curr[1])), float(p_curr[2]), float(p_curr[3]))
    xs = np.linspace(0.2 * width, 0.8 * width, 3)
    ys = np.linspace(0.25 * height, 0.75 * height, 3)
    uv = np.array([[x, y] for y in ys for x in xs], dtype=float)
    try:
        h_inv = cam_prev.image_to_rink(width, height)
        h_fwd = cam_curr.rink_to_image(width, height)
    except (ValueError, np.linalg.LinAlgError):
        return False
    homog_uv = np.concatenate([uv, np.ones((len(uv), 1))], axis=1)
    rink_h = homog_uv @ np.asarray(h_inv, dtype=float).T
    if not np.all(np.isfinite(rink_h)) or np.any(np.abs(rink_h[:, 2]) < 1e-9):
        return False
    xy = rink_h[:, :2] / rink_h[:, 2:3]
    homog_xy = np.concatenate([xy, np.ones((len(xy), 1))], axis=1)
    proj_h = homog_xy @ np.asarray(h_fwd, dtype=float).T
    if not np.all(np.isfinite(proj_h)) or np.any(np.abs(proj_h[:, 2]) < 1e-9):
        return False
    uv_curr = proj_h[:, :2] / proj_h[:, 2:3]
    scale = 720.0 / float(max(height, 1))
    d_px = np.hypot(uv_curr[:, 0] - uv[:, 0], uv_curr[:, 1] - uv[:, 1]) * scale
    if not np.all(np.isfinite(d_px)):
        return False
    med_px = float(np.median(d_px))
    max_px = float(np.max(d_px))
    if med_px > min(_CONT_COLD_MED_PX_720_MAX, _CONT_COLD_MED_PX_720_BASE + _CONT_COLD_MED_PX_720_RATE * dt):
        return False
    if max_px > min(_CONT_COLD_MAX_PX_720_MAX, _CONT_COLD_MAX_PX_720_BASE + _CONT_COLD_MAX_PX_720_RATE * dt):
        return False
    return True


def _segment_ids(
    times: np.ndarray,
    has_solve: np.ndarray,
    modes: list[str],
    cfg: CameraSmoothP1Config,
    *,
    obs_ok: np.ndarray | None = None,
    center: tuple[float, float, float] | None = None,
    refit_params: np.ndarray | None = None,
    frame_size: tuple[int, int] | None = None,
    excluded: np.ndarray | None = None,
    continuous_cold_guard: bool = False,
) -> np.ndarray:
    n = len(times)
    seg = np.zeros(n, dtype=int)
    current = 0
    last_solved_t: float | None = None
    last_ok_idx: int | None = None
    use_guard = (
        continuous_cold_guard
        and obs_ok is not None
        and center is not None
        and refit_params is not None
        and frame_size is not None
    )
    width, height = frame_size if frame_size is not None else (0, 0)
    for i in range(n):
        if i > 0:
            # A warm-start fallback can persist across many frames in one
            # broadcast shot. Split once when entering that fallback run,
            # rather than creating one-frame segments that can never become
            # trusted by the production smoother.
            cold_now = "cold" in (modes[i] or "")
            cold_before = "cold" in (modes[i - 1] or "")
            cold = cfg.seg_split_on_cold and cold_now and not cold_before
            gap = has_solve[i] and last_solved_t is not None and (times[i] - last_solved_t) > cfg.seg_gap_sec
            if cold and not gap and use_guard and last_ok_idx is not None:
                # Never bridge across explicitly excluded (non_broadcast) frames.
                if excluded is None or not bool(excluded[i]):
                    target_idx: int | None = None
                    if obs_ok[i]:
                        if excluded is None or not np.any(excluded[last_ok_idx + 1 : i + 1]):
                            target_idx = i
                    else:
                        # Isolated glitch frame on a cold fallback: only suppress
                        # the split if the next valid observation within seg_gap_sec
                        # is non-excluded and pose-continuous with last_ok_idx.
                        for q in range(i + 1, n):
                            if times[q] - times[last_ok_idx] > cfg.seg_gap_sec:
                                break
                            if excluded is not None and bool(excluded[q]):
                                break
                            if obs_ok[q]:
                                if excluded is None or not np.any(excluded[last_ok_idx + 1 : q + 1]):
                                    target_idx = q
                                break
                    if target_idx is not None:
                        dt = float(times[target_idx] - times[last_ok_idx])
                        if 0.0 < dt <= cfg.seg_gap_sec and _poses_continuous(
                            center, refit_params[last_ok_idx], refit_params[target_idx], dt, width, height
                        ):
                            cold = False
            if cold or gap:
                current += 1
                last_ok_idx = None
        seg[i] = current
        if has_solve[i]:
            last_solved_t = times[i]
        if use_guard and obs_ok[i]:
            last_ok_idx = i
    return seg


def smooth_cameras_p1(
    payload: dict,
    config: CameraSmoothP1Config | None = None,
    *,
    center_override: tuple[float, float, float] | None = None,
    mount_inconsistent: bool = False,
    exclude_observations: "np.ndarray | None" = None,
    pass1_result: "CameraSmoothP1Result | None" = None,
    refit_cache: dict | None = None,
    continuous_cold_guard: bool | None = None,
) -> CameraSmoothP1Result:
    """Segmented, refit-locked, weak-observation Stage A.

    ``exclude_observations``: per-frame bool mask of solves that must not
    feed the smoother regardless of admission checks — the
    camera-trust stage passes flagged non-broadcast runs here. Exclusion
    leaves a solve gap, so segmentation splits at the cut and the frames
    AFTER a wrong-camera stretch re-anchor on their own solves instead of
    blending with rescued wrong-camera observations (the measured
    contamination class: good raw solves at prior-dev 8-19 px under a
    poisoned smoothed camera for ~60 frames until the next split).

    ``pass1_result`` and ``refit_cache`` are optional exact-reuse caches from
    Pass 1 so a Pass-2 camera-trust re-smooth skips redundant work (identical
    result when no observations are excluded; exact cached locked-center refits
    when observations are excluded).
    """
    if pass1_result is not None and (exclude_observations is None or not np.any(exclude_observations)):
        return pass1_result
    cfg = config or CameraSmoothP1Config()
    frames = payload["frames"]
    if not frames:
        raise ValueError("payload has no frames")
    if "frame_size" not in payload:
        raise KeyError("payload lacks frame_size (inject it — probe the mp4 — before smoothing)")
    width, height = (int(v) for v in payload["frame_size"])

    n = len(frames)
    times = np.array([f["video_time_sec"] for f in frames], dtype=float)
    raw = [CameraParams.from_record(f["camera"]) for f in frames]
    params = np.array([[c.target[0], c.target[1], c.roll_deg, c.fov_deg] for c in raw], dtype=float)
    chamfer = np.array(
        [
            f["camera"].get("chamfer_median_px") if f["camera"].get("chamfer_median_px") is not None else np.inf
            for f in frames
        ],
        dtype=float,
    )
    prior = np.array(
        [
            f["camera"].get("prior_deviation_px") if f["camera"].get("prior_deviation_px") is not None else 0.0
            for f in frames
        ],
        dtype=float,
    )
    features = np.array([f.get("num_features") if f.get("num_features") is not None else 0 for f in frames])
    modes = [str(f.get("solve_mode") or "") for f in frames]

    has_solve = (
        np.all(np.isfinite(params), axis=1)
        & np.isfinite(chamfer)
        & (chamfer <= cfg.chamfer_max_px)
        & (features >= cfg.min_features)
    )
    cold_vetoed = _cold_prior_vetoed(frames, cfg) & has_solve
    has_solve &= ~cold_vetoed
    excl: np.ndarray | None = None
    if exclude_observations is not None:
        excl = np.asarray(exclude_observations, dtype=bool)
        if excl.shape != (n,):
            raise ValueError(f"exclude_observations must have shape ({n},)")
        has_solve &= ~excl

    raw_gate = np.array([bool(f.get("passed_gate")) for f in frames])
    if not has_solve.any():
        # All-garbage clip: emit an honest all-untrusted result (the smoothed
        # JSON must still exist so eval tiers keep the clip in-set).
        seg = _segment_ids(times, has_solve, modes, cfg)
        return CameraSmoothP1Result(
            times=times,
            cameras=raw,
            trusted=np.zeros(n, dtype=bool),
            observation_kept=np.zeros(n, dtype=bool),
            segment_id=seg,
            center=(float("nan"),) * 3,
            frame_size=(width, height),
            diagnostics={
                "center_source": "none",
                "n_frames": n,
                "n_raw_gate": int(raw_gate.sum()),
                "n_solves": 0,
                "n_cold_prior_vetoed": int(cold_vetoed.sum()),
                "n_obs_kept": 0,
                "n_trusted": 0,
                "n_rescued": 0,
                "refit_res_p50_px": None,
                "segments": [],
            },
        )

    # Mount center: consensus over mappings (or the caller's game-level lock).
    if not mount_inconsistent:
        if center_override is not None:
            center = tuple(float(v) for v in center_override)
            center_diag = {"center_source": "override"}
        else:
            center, center_diag = _estimate_center(frames, raw, has_solve, chamfer, width, height, cfg)
            residual = center_diag.get("center_consensus_residual_px")
            if residual is not None and residual > cfg.mount_consistent_max_px:
                mount_inconsistent = True

    if mount_inconsistent:
        # No single mount reproduces this clip's mappings: keep the raw
        # cameras and the raw gate, flagged — never rescue by force.
        seg = _segment_ids(times, has_solve, modes, cfg)
        return CameraSmoothP1Result(
            times=times,
            cameras=raw,
            trusted=raw_gate.copy(),
            observation_kept=raw_gate.copy(),
            segment_id=seg,
            center=(float("nan"),) * 3,
            frame_size=(width, height),
            diagnostics={
                "mount_inconsistent": True,
                "n_frames": n,
                "n_raw_gate": int(raw_gate.sum()),
                "n_solves": int(has_solve.sum()),
                "n_cold_prior_vetoed": int(cold_vetoed.sum()),
                "n_obs_kept": int(raw_gate.sum()),
                "n_trusted": int(raw_gate.sum()),
                "n_rescued": 0,
                "refit_res_p50_px": None,
                "segments": [],
            },
        )

    # Locked-center refit of every solved frame; residual = physical consistency.
    refit_params = params.copy()
    refit_res = np.full(n, np.inf)
    cache_hit = (
        refit_cache is not None
        and refit_cache.get("center") == center
        and refit_cache.get("frame_size") == (width, height)
        and refit_cache.get("n") == n
    )
    if cache_hit:
        cached_params = refit_cache["refit_params"]
        cached_res = refit_cache["refit_res"]
        cached_valid = refit_cache["computed"]
        for i in np.flatnonzero(has_solve):
            if cached_valid[i]:
                refit_params[i] = cached_params[i]
                refit_res[i] = cached_res[i]
            else:
                cam, res = refit_locked(raw[i].image_to_rink(width, height), center, width, height, raw[i])
                refit_params[i] = [cam.target[0], cam.target[1], cam.roll_deg, cam.fov_deg]
                refit_res[i] = res
    else:
        for i in np.flatnonzero(has_solve):
            cam, res = refit_locked(raw[i].image_to_rink(width, height), center, width, height, raw[i])
            refit_params[i] = [cam.target[0], cam.target[1], cam.roll_deg, cam.fov_deg]
            refit_res[i] = res
        if refit_cache is not None:
            refit_cache.clear()
            refit_cache.update(
                center=center,
                frame_size=(width, height),
                n=n,
                refit_params=refit_params.copy(),
                refit_res=refit_res.copy(),
                computed=has_solve.copy(),
            )
    obs_ok = has_solve & (refit_res <= cfg.refit_max_px)
    use_cold_guard = continuous_cold_guard_enabled(continuous_cold_guard)
    seg = _segment_ids(
        times,
        has_solve,
        modes,
        cfg,
        obs_ok=obs_ok,
        center=center,
        refit_params=refit_params,
        frame_size=(width, height),
        excluded=excl,
        continuous_cold_guard=use_cold_guard,
    )

    # Graded sigma scale: chamfer grades the fit, prior only mildly inflates.
    scale = np.sqrt(1.0 + (np.nan_to_num(chamfer, posinf=cfg.chamfer_max_px) / cfg.chamfer_soft_px) ** 2)
    scale = np.clip(scale, 1.0, cfg.sigma_inflation_max)
    scale = scale * (1.0 + 0.5 * np.clip(np.nan_to_num(prior) / cfg.prior_soft_px, 0.0, 1.0))

    series = np.column_stack(
        [refit_params[:, 0], refit_params[:, 1], refit_params[:, 2], _fov_to_log_zoom(refit_params[:, 3])]
    )
    floors = (cfg.target_sigma_floor, cfg.target_sigma_floor, cfg.roll_sigma_floor, cfg.log_zoom_sigma_floor)
    qs = (cfg.q_target, cfg.q_target, cfg.q_roll, cfg.q_log_zoom)
    init_rates = (2000.0, 2000.0, 5.0, 0.5)

    smoothed = series.copy()
    kept = np.zeros(n, dtype=bool)
    trusted = np.zeros(n, dtype=bool)
    seg_diags: list[dict] = []
    subseg_cache = refit_cache.get("subseg_cache") if cache_hit else None
    new_subseg_cache: dict = {} if (refit_cache is not None and not cache_hit) else None
    for s in range(int(seg.max()) + 1):
        idx = np.flatnonzero(seg == s)
        seg_obs = idx[obs_ok[idx]]
        if len(seg_obs) < cfg.min_segment_obs:
            seg_diags.append({"segment": s, "frames": len(idx), "obs": int(len(seg_obs)), "smoothed": False})
            continue
        seg_key = (int(idx[0]), int(idx[-1]), obs_ok[idx].tobytes())
        if subseg_cache is not None and seg_key in subseg_cache:
            c_sm, c_kept, c_tr, c_diag = subseg_cache[seg_key]
            smoothed[idx] = c_sm
            kept[idx] = c_kept
            trusted[idx] = c_tr
            seg_diags.append({"segment": s, **c_diag})
            continue
        t_seg = times[idx]
        keep_seg = obs_ok[idx].copy()
        rejected = np.zeros(len(idx), dtype=bool)
        for pass_idx in range(2):
            for j in range(4):
                base = _estimate_sigma(series[idx, j], t_seg, keep_seg, floors[j])
                sig = base * scale[idx]
                obs = np.where(keep_seg, series[idx, j], np.nan)
                res = smooth_series(
                    t_seg,
                    obs,
                    sig,
                    qs[j],
                    huber_delta=cfg.huber_delta,
                    iterations=cfg.iterations,
                    init_rate_std=init_rates[j],
                )
                smoothed[idx, j] = res.value[:, 0]
                if pass_idx == 0:
                    rejected |= keep_seg & (np.nan_to_num(res.normalized_residual) > cfg.reject_sigma)
            if pass_idx == 0:
                if not rejected.any():
                    break
                keep_seg = keep_seg & ~rejected
                if keep_seg.sum() < cfg.min_segment_obs:
                    keep_seg = obs_ok[idx].copy()
                    break
        kept[idx] = keep_seg
        kept_times = t_seg[keep_seg]
        near = np.min(np.abs(t_seg[:, None] - kept_times[None, :]), axis=1)
        trusted[idx] = near <= cfg.trust_gap_sec
        diag_body = {
            "frames": len(idx),
            "obs": int(len(seg_obs)),
            "rejected": int(rejected.sum()),
            "trusted": int(trusted[idx].sum()),
            "smoothed": True,
        }
        seg_diags.append({"segment": s, **diag_body})
        if new_subseg_cache is not None:
            new_subseg_cache[seg_key] = (
                smoothed[idx].copy(),
                kept[idx].copy(),
                trusted[idx].copy(),
                diag_body,
            )
    if new_subseg_cache is not None and refit_cache is not None:
        refit_cache["subseg_cache"] = new_subseg_cache

    cameras = [
        CameraParams(
            center,
            (float(smoothed[i, 0]), float(smoothed[i, 1])),
            float(smoothed[i, 2]),
            float(_log_zoom_to_fov(smoothed[i, 3])),
        )
        if trusted[i]
        else raw[i]
        for i in range(n)
    ]
    return CameraSmoothP1Result(
        times=times,
        cameras=cameras,
        trusted=trusted,
        observation_kept=kept,
        segment_id=seg,
        center=center,
        frame_size=(width, height),
        diagnostics={
            "config": {
                k: getattr(cfg, k)
                for k in ("chamfer_max_px", "refit_max_px", "trust_gap_sec", "seg_gap_sec", "cold_prior_dev_max_px")
            },
            "center_inches": [round(v, 1) for v in center],
            **center_diag,
            "n_frames": n,
            "n_raw_gate": int(raw_gate.sum()),
            "n_solves": int(has_solve.sum()),
            "n_cold_prior_vetoed": int(cold_vetoed.sum()),
            "n_obs_kept": int(kept.sum()),
            "n_trusted": int(trusted.sum()),
            "n_rescued": int((trusted & ~raw_gate).sum()),
            "refit_res_p50_px": round(float(np.median(refit_res[has_solve])), 2) if has_solve.any() else None,
            "segments": seg_diags,
        },
    )
