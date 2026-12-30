"""Coarse-to-fine differentiable solver for camera location + PTZ.

Fits the broadcast camera to the SAM feature distance fields. The physical model
(``sam_camera.camera_model``) shares one mount position across a batch of trusted
frames while each frame carries its own pan/tilt (aim point), roll and fov, so
the weakly-observed-per-frame position is constrained jointly (a small bundle
adjustment). Optimization is Adam with a Geman-McClure chamfer annealed from a
wide capture radius to a tight one; gentle priors tether the pose to the template
matcher's prior and keep fov in physical bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import torch

from deephockeyvision.rink.camera_recovery import robust_mean_center
from deephockeyvision.rink.projection import project_world_points
from deephockeyvision.rink.sam_camera import camera_model as cm
from deephockeyvision.rink.sam_camera.objective import (
    _EPS,
    FrameFields,
    feature_chamfer,
    in_bounds_weight,
    robust_rho,
    sample_field,
    sample_field_stack,
)
_CONFIDENCE_SCALE_PX = 8.0
# Rink-plane grid (inches) for measuring how far a solve moved the projection vs
# the template prior -- a flyaway sanity check (the prior is a decent anchor).
_PRIOR_GRID = np.asarray(
    [[x, y] for x in np.linspace(200.0, 2200.0, 9) for y in np.linspace(120.0, 900.0, 6)], dtype=float
)


@dataclass(frozen=True)
class SamCameraSolverConfig:
    # CPU is the default: each iteration is a few hundred-point projection +
    # grid_sample, where GPU kernel-launch overhead dominates (~10x slower here).
    device: str = "cpu"
    # Coarse-to-fine chamfer scale (px): wide capture first, tight precision last.
    tau_schedule: tuple[float, ...] = (48.0, 24.0, 12.0, 6.0)
    iters_per_stage: int = 90
    # Shorter per-frame warm-start pass before the joint bundle refine.
    stage_a_iters_per_stage: int = 50
    # Hybrid targeting: stages with tau <= this switch from the wide filled-mask
    # fields to the precise centerline/centroid fields (when the frame has them),
    # so coarse capture stays robust while the final fit locks onto the center.
    fine_tau_switch_px: float = 16.0
    # Per-group Adam step sizes, each in the parameter's own units / iteration.
    lr_center_inches: float = 3.0
    lr_target_inches: float = 12.0
    lr_roll_rad: float = 0.004
    lr_fov_rad: float = 0.003
    # Feature weights. ``ice_surface`` was removed from the solve (redundant with
    # the far-board kickplate, unreliable on the near boards); see FOCUS_FEATURES.
    feature_weights: dict[str, float] = field(
        default_factory=lambda: {
            "far_boards_yellow_kickplate": 1.0,
            "faceoff_dot": 1.0,
            "blue_line": 1.0,
            "center_red_line": 1.0,
            "faceoff_circle": 1.0,
            "center_circle": 1.0,
            # Crease is half-weighted: present in fewer frames and only mildly
            # informative, so it helps some frames and lightly biases others.
            "goal_crease_fill": 0.5,
            # Optional features (rink_primitives.OPTIONAL_FEATURES). Inert unless
            # the frame input was built with ``extra_features`` enabling them.
            # Starting weights come from bad-frame probes: goal line /
            # posts helped at ~0.75; board_top was only stable at low weight.
            "red_goal_line": 0.75,
            "goal_post": 0.75,
            "board_top": 0.25,
        }
    )
    # Gentle priors (loss units ~ chamfer in [0,1)).
    center_prior_weight: float = 0.05
    center_prior_scale_inches: float = 120.0
    target_prior_weight: float = 0.01
    target_prior_scale_inches: float = 600.0
    fov_prior_weight: float = 0.02
    # Broadcast hard cams are ~level: empirically roll sits at ~0.5 deg, and the
    # only frames with multi-degree roll are under-constrained solves where roll
    # absorbs error and tilts the rink (esp. the long far board). The old prior
    # (scale 5.7 deg / weight 0.02) was effectively no constraint; this keeps the
    # real <=1 deg roll cheap while penalising the spurious 2-6 deg wander.
    roll_prior_weight: float = 0.05
    roll_prior_scale_rad: float = 0.0175  # ~1 deg
    # Share ONE roll across a bundle (the mount doesn't re-level per frame), so a
    # single weakly-constrained frame cannot pick a spurious roll. No effect on a
    # single-frame solve. See solve_bundle.
    share_roll: bool = True
    fov_bound_weight: float = 5.0
    fov_min_deg: float = 5.0
    fov_max_deg: float = 40.0
    # Camera elevation is negative in this convention (up = (0,0,-1)); keep the
    # solve on that branch and a minimum height above the ice.
    min_height_inches: float = 120.0
    # Single-frame mode tightens the position tether (position is weakly observed).
    single_frame_center_prior_weight: float = 0.20

    @classmethod
    def warm_start(
        cls,
        base: "SamCameraSolverConfig | None" = None,
        *,
        tau_schedule: tuple[float, ...] = (12.0, 6.0),
        iters_per_stage: int = 40,
    ) -> "SamCameraSolverConfig":
        """A short fine-only schedule for warm-started solves (see :func:`solve_frame`).

        When the optimization starts near the basin (a previous frame's camera, or
        a dataset's existing homography prior) the wide coarse-capture stages are
        unnecessary; only the centerline-precision refine is needed. Both taus are
        <= ``fine_tau_switch_px`` so the precise fields are used throughout. ~4-5x
        faster than the cold schedule at equal (slightly better, temporally) fit.
        """
        return replace(base or cls(), tau_schedule=tuple(tau_schedule), iters_per_stage=iters_per_stage)


@dataclass
class FrameInput:
    """One trusted frame's solver inputs (torch tensors live on the device)."""

    width: int
    height: int
    fields: FrameFields  # wide filled-mask fields (coarse stages)
    primitives: dict[str, torch.Tensor]  # feature -> world points [N, 2] or [N, 3] inches
    has_evidence: frozenset[str]
    init_center: tuple[float, float, float]  # metric look-at fit to the prior (z < 0)
    init_target_xy: tuple[float, float]
    init_fov_deg: float
    prior_homography: np.ndarray
    fields_fine: FrameFields | None = None  # centerline/centroid fields (fine stages)
    clip_id: str | None = None
    frame_index: int | None = None
    video_time_sec: float | None = None


@dataclass
class FrameSolution:
    center_inches: tuple[float, float, float]
    target_xy_inches: tuple[float, float]
    roll_deg: float
    fov_deg: float
    homography_rink_to_image: np.ndarray
    homography_image_to_rink: np.ndarray
    median_residual_px: float
    p90_residual_px: float
    per_feature_median_px: dict[str, float]
    num_primitive_points: int
    camera_confidence: float
    prior_deviation_px: float = float("nan")
    clip_id: str | None = None
    frame_index: int | None = None
    video_time_sec: float | None = None

    def to_dict(self) -> dict:
        return {
            "clip_id": self.clip_id,
            "frame_index": self.frame_index,
            "video_time_sec": self.video_time_sec,
            "camera": {
                "center_inches": list(self.center_inches),
                "target_xy_inches": list(self.target_xy_inches),
                "roll_deg": self.roll_deg,
                "fov_deg": self.fov_deg,
            },
            "homography_rink_to_image": self.homography_rink_to_image.tolist(),
            "homography_image_to_rink": self.homography_image_to_rink.tolist(),
            "median_residual_px": self.median_residual_px,
            "p90_residual_px": self.p90_residual_px,
            "per_feature_median_px": self.per_feature_median_px,
            "num_primitive_points": self.num_primitive_points,
            "camera_confidence": self.camera_confidence,
            "prior_deviation_px": self.prior_deviation_px,
        }


@dataclass
class BundleSolution:
    center_inches: tuple[float, float, float]
    frames: list[FrameSolution]
    success: bool


@dataclass(frozen=True)
class QualityGate:
    """Accept a solved frame as ground truth only when it is well-constrained."""

    # Of the 4 focus features (ice_surface dropped); was 4-of-5 before that.
    min_features_with_evidence: int = 3
    max_chamfer_median_px: float = 4.0
    min_primitive_points: int = 30
    # Reject flyaways: a solve that moves the projection this far from the decent
    # template prior is not trustworthy even if its chamfer is low.
    max_prior_deviation_px: float = 45.0


def frame_passes_gate(solution: FrameSolution, num_features: int, gate: QualityGate | None = None) -> bool:
    gate = gate or QualityGate()
    if num_features < gate.min_features_with_evidence:
        return False
    if not math.isfinite(solution.median_residual_px) or solution.median_residual_px > gate.max_chamfer_median_px:
        return False
    if solution.num_primitive_points < gate.min_primitive_points:
        return False
    if math.isfinite(solution.prior_deviation_px) and solution.prior_deviation_px > gate.max_prior_deviation_px:
        return False
    return True


def _tensor(value, device, dtype=torch.float32, requires_grad=False) -> torch.Tensor:
    return torch.tensor(value, dtype=dtype, device=device, requires_grad=requires_grad)


def _stage_fields(finput: FrameInput, *, fine: bool) -> FrameFields:
    return finput.fields_fine if (fine and finput.fields_fine is not None) else finput.fields


def _frame_data_loss(
    center: torch.Tensor,
    target: torch.Tensor,
    roll: torch.Tensor,
    fov: torch.Tensor,
    finput: FrameInput,
    tau: float,
    weights: dict[str, float],
    fields: FrameFields,
) -> tuple[torch.Tensor, dict[str, float]]:
    total = center.new_zeros(())
    medians: dict[str, float] = {}
    # ``primitives`` holds the focus features plus any opt-in extras the frame
    # input enabled (dict order: FOCUS_FEATURES first, extras after).
    for feature in finput.primitives:
        if feature not in finput.has_evidence:
            continue
        world = finput.primitives[feature]
        pixels, depth = cm.project_points(center, target, roll, fov, world, finput.width, finput.height)
        term = feature_chamfer(
            pixels, depth, fields.fields[feature], fields.usable,
            finput.width, finput.height, tau=tau,
        )
        total = total + float(weights.get(feature, 1.0)) * term.loss
        medians[feature] = term.median_px
    return total, medians


def _frame_residual_stats(
    center: torch.Tensor,
    target: torch.Tensor,
    roll: torch.Tensor,
    fov: torch.Tensor,
    finput: FrameInput,
    fields: FrameFields,
) -> tuple[float, float, dict[str, float], int]:
    """Pooled raw distance stats over visible, unoccluded primitive points."""
    pooled: list[torch.Tensor] = []
    per_feature: dict[str, float] = {}
    with torch.no_grad():
        for feature in finput.primitives:
            if feature not in finput.has_evidence:
                continue
            world = finput.primitives[feature]
            pixels, depth = cm.project_points(center, target, roll, fov, world, finput.width, finput.height)
            u, v = pixels[:, 0], pixels[:, 1]
            vis = (depth > 1e-6) & (u >= 0) & (u <= finput.width - 1) & (v >= 0) & (v <= finput.height - 1)
            occ = sample_field(fields.usable, pixels, finput.width, finput.height) > 0.5
            keep = vis & occ
            if int(keep.sum()) == 0:
                per_feature[feature] = float("nan")
                continue
            d = sample_field(fields.fields[feature], pixels, finput.width, finput.height)[keep]
            per_feature[feature] = float(d.median())
            pooled.append(d)
    if not pooled:
        return float("nan"), float("nan"), per_feature, 0
    alld = torch.cat(pooled)
    return float(alld.median()), float(torch.quantile(alld, 0.90)), per_feature, int(alld.numel())


def _prior_deviation_px(h_solved: np.ndarray, h_prior: np.ndarray, width: int, height: int) -> float:
    """Median pixel shift of the prior-visible rink grid: solved vs prior."""
    ps = project_world_points(h_solved, _PRIOR_GRID)
    pp = project_world_points(np.asarray(h_prior, dtype=float), _PRIOR_GRID)
    inb = (pp[:, 0] > -0.2 * width) & (pp[:, 0] < 1.2 * width) & (pp[:, 1] > -0.2 * height) & (pp[:, 1] < 1.2 * height)
    if not inb.any():
        return float("nan")
    return float(np.median(np.linalg.norm(ps[inb] - pp[inb], axis=1)))


def _to_solution(
    center: torch.Tensor,
    target: torch.Tensor,
    roll: torch.Tensor,
    fov: torch.Tensor,
    finput: FrameInput,
) -> FrameSolution:
    # Report accuracy against the fine (centerline) targets when available.
    median, p90, per_feat, npts = _frame_residual_stats(center, target, roll, fov, finput, _stage_fields(finput, fine=True))
    with torch.no_grad():
        h = cm.homography_rink_to_image(center, target, roll, fov, finput.width, finput.height)
    h_np = h.detach().cpu().numpy().astype(np.float64)
    h_inv = np.linalg.inv(h_np)
    h_inv = h_inv / h_inv[2, 2]
    prior_dev = _prior_deviation_px(h_np, finput.prior_homography, finput.width, finput.height)
    conf = 1.0 / (1.0 + median / _CONFIDENCE_SCALE_PX) if math.isfinite(median) else 0.0
    c = center.detach().cpu().numpy()
    t = target.detach().cpu().numpy()
    roll_val = float(roll.detach())
    fov_val = float(fov.detach())
    return FrameSolution(
        center_inches=(float(c[0]), float(c[1]), float(c[2])),
        target_xy_inches=(float(t[0]), float(t[1])),
        roll_deg=float(math.degrees(roll_val)),
        fov_deg=float(math.degrees(fov_val)),
        homography_rink_to_image=h_np,
        homography_image_to_rink=h_inv,
        median_residual_px=median,
        p90_residual_px=p90,
        per_feature_median_px=per_feat,
        num_primitive_points=npts,
        camera_confidence=conf,
        prior_deviation_px=prior_dev,
        clip_id=finput.clip_id,
        frame_index=finput.frame_index,
        video_time_sec=finput.video_time_sec,
    )


_PerFrameInit = tuple[tuple[float, float], float, float]  # (target_xy, roll_rad, fov_rad)


@dataclass
class _FusedFrame:
    """One frame's data-term inputs packed for a batched (loop-free) chamfer.

    All evidence features share the camera params, so their primitive points are
    concatenated and projected in a single call; each feature's own distance field
    is sampled in a single batched ``grid_sample``. This is the exact same math as
    the per-feature :func:`_frame_data_loss` loop, reorganized to slash per-iter
    op-dispatch (the solver's bottleneck) -- see :func:`_fused_frame_data_loss`.
    """

    world: torch.Tensor  # [Ntot, 3] all evidence points (2D features padded z=0)
    usable: torch.Tensor  # [H, W] occlusion weight map
    field_stack: torch.Tensor  # [F, 1, H, W] per-feature distance fields
    gather_idx: torch.Tensor  # [F * Nmax] long: row f, col n -> index into [Ntot]
    valid: torch.Tensor  # [F, Nmax] {0,1}: real point vs padding
    feat_weights: torch.Tensor  # [F] per-feature loss weight
    n_feats: int
    n_max: int


def _build_fused(finput: "FrameInput", fields: FrameFields, weights: dict[str, float]) -> _FusedFrame | None:
    """Pack a frame's evidence features for the fused chamfer (once per solve)."""
    feats = [f for f in finput.primitives if f in finput.has_evidence]
    if not feats:
        return None
    device = fields.usable.device
    dtype = fields.usable.dtype
    worlds, field_list, counts = [], [], []
    for f in feats:
        w = finput.primitives[f]
        if w.shape[-1] == 2:  # rink-plane feature -> pad z = 0 to match 3D board points
            w = torch.cat([w, torch.zeros_like(w[:, :1])], dim=1)
        worlds.append(w)
        field_list.append(fields.fields[f])
        counts.append(int(w.shape[0]))
    world = torch.cat(worlds, dim=0)  # [Ntot, 3]
    n_max = max(counts)
    n_feats = len(feats)
    gather_idx = torch.zeros(n_feats, n_max, dtype=torch.long, device=device)
    valid = torch.zeros(n_feats, n_max, dtype=dtype, device=device)
    start = 0
    for i, c in enumerate(counts):
        gather_idx[i, :c] = torch.arange(start, start + c, device=device)
        valid[i, :c] = 1.0
        start += c
    field_stack = torch.stack(field_list, dim=0).unsqueeze(1)  # [F, 1, H, W]
    feat_weights = torch.tensor([float(weights.get(f, 1.0)) for f in feats], dtype=dtype, device=device)
    return _FusedFrame(
        world=world,
        usable=fields.usable,
        field_stack=field_stack,
        gather_idx=gather_idx.reshape(-1),
        valid=valid,
        feat_weights=feat_weights,
        n_feats=n_feats,
        n_max=n_max,
    )


def _fused_frame_data_loss(
    center: torch.Tensor,
    target: torch.Tensor,
    roll: torch.Tensor,
    fov: torch.Tensor,
    fused: _FusedFrame,
    width: int,
    height: int,
    tau: float,
    margin: float = 32.0,
) -> torch.Tensor:
    """Weighted robust chamfer over all evidence features, without a Python loop.

    Numerically equivalent to summing :func:`objective.feature_chamfer` over
    features (padding contributes zero weight): one projection, one occlusion
    sample, one batched field sample.
    """
    pixels, depth = cm.project_points(center, target, roll, fov, fused.world, width, height)
    vis = in_bounds_weight(pixels, depth, width, height, margin).detach()  # [Ntot]
    occ = sample_field(fused.usable, pixels, width, height).detach().clamp(0.0, 1.0)  # [Ntot]
    weight = vis * occ  # [Ntot]
    p = pixels[fused.gather_idx].reshape(fused.n_feats, fused.n_max, 2)  # [F, Nmax, 2]
    d = sample_field_stack(fused.field_stack, p, width, height)  # [F, Nmax]
    w = weight[fused.gather_idx].reshape(fused.n_feats, fused.n_max) * fused.valid  # [F, Nmax]
    num = (w * robust_rho(d, tau)).sum(dim=1)  # [F]
    den = w.sum(dim=1).clamp_min(_EPS)  # [F]; empty feature -> num 0 -> loss 0 (matches ref)
    return (fused.feat_weights * (num / den)).sum()


def _optimize(
    frames: Sequence[FrameInput],
    center_init: tuple[float, float, float],
    inits: Sequence[_PerFrameInit],
    cfg: SamCameraSolverConfig,
    *,
    center_prior_weight: float,
    iters_per_stage: int,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Adam coarse-to-fine over a shared center + per-frame (target, roll, fov).

    ``inits`` are the *starting* values; the prior tethers always pull toward each
    frame's template prior (``fr.init_target_xy`` / ``fr.init_fov_deg``), so a warm
    start from an earlier stage never weakens the regularization.
    """
    device = torch.device(cfg.device)
    center = _tensor(list(center_init), device, requires_grad=True)
    center_prior = _tensor(list(center_init), device)
    targets, fovs, target_priors, fov_priors = [], [], [], []
    for fr, (t_init, r_init, f_init) in zip(frames, inits):
        targets.append(_tensor(list(t_init), device, requires_grad=True))
        fovs.append(_tensor(float(f_init), device, requires_grad=True))
        target_priors.append(_tensor(list(fr.init_target_xy), device))
        fov_priors.append(_tensor(math.radians(fr.init_fov_deg), device))

    # Roll: one shared param across a bundle (the camera doesn't re-level between
    # frames), else per-frame. ``rolls[i]`` references the param for frame i;
    # ``roll_params`` holds the unique optimised tensors (1 if shared).
    share_roll = cfg.share_roll and len(frames) > 1
    if share_roll:
        roll0 = float(np.median([float(r_init) for (_t, r_init, _f) in inits]))
        shared_roll = _tensor(roll0, device, requires_grad=True)
        rolls = [shared_roll for _ in frames]
        roll_params = [shared_roll]
    else:
        rolls = [_tensor(float(r_init), device, requires_grad=True) for (_t, r_init, _f) in inits]
        roll_params = rolls

    optimizer = torch.optim.Adam(
        [
            {"params": [center], "lr": cfg.lr_center_inches},
            {"params": targets, "lr": cfg.lr_target_inches},
            {"params": roll_params, "lr": cfg.lr_roll_rad},
            {"params": fovs, "lr": cfg.lr_fov_rad},
        ]
    )
    fov_min, fov_max = math.radians(cfg.fov_min_deg), math.radians(cfg.fov_max_deg)
    # Pack each frame's data-term inputs once per stage-field variant (coarse /
    # fine), reused across that stage's iterations -- the fused chamfer is the
    # per-feature loop hoisted into batched ops (same math, far fewer dispatches).
    fused_cache: dict[tuple[int, bool], _FusedFrame | None] = {}

    def _fused(i: int, fr: FrameInput, fine: bool) -> _FusedFrame | None:
        key = (i, fine)
        if key not in fused_cache:
            fused_cache[key] = _build_fused(fr, _stage_fields(fr, fine=fine), cfg.feature_weights)
        return fused_cache[key]

    for tau in cfg.tau_schedule:
        fine = tau <= cfg.fine_tau_switch_px
        fused_frames = [_fused(i, fr, fine) for i, fr in enumerate(frames)]
        for _ in range(iters_per_stage):
            optimizer.zero_grad(set_to_none=True)
            loss = center.new_zeros(())
            for i, fr in enumerate(frames):
                if fused_frames[i] is not None:
                    loss = loss + _fused_frame_data_loss(
                        center, targets[i], rolls[i], fovs[i], fused_frames[i], fr.width, fr.height, tau
                    )
                loss = loss + cfg.target_prior_weight * (
                    ((targets[i] - target_priors[i]) / cfg.target_prior_scale_inches) ** 2
                ).sum()
                loss = loss + cfg.fov_prior_weight * ((fovs[i] - fov_priors[i]) / fov_priors[i]) ** 2
                loss = loss + cfg.fov_bound_weight * (
                    torch.relu(fov_min - fovs[i]) ** 2 + torch.relu(fovs[i] - fov_max) ** 2
                )
            # Roll prior once per unique roll param (1 if shared across the bundle).
            for rp in roll_params:
                loss = loss + cfg.roll_prior_weight * (rp / cfg.roll_prior_scale_rad) ** 2
            loss = loss + center_prior_weight * (((center - center_prior) / cfg.center_prior_scale_inches) ** 2).sum()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for f in fovs:
                    f.clamp_(fov_min, fov_max)
                center[2].clamp_(max=-cfg.min_height_inches)  # negative-z branch, above the ice
    return center, targets, rolls, fovs


def _prior_init(frame: FrameInput) -> _PerFrameInit:
    return (frame.init_target_xy, 0.0, math.radians(frame.init_fov_deg))


def solve_frame(
    frame: FrameInput,
    center_init: tuple[float, float, float] | None = None,
    *,
    cfg: SamCameraSolverConfig | None = None,
    init: FrameSolution | None = None,
    fast: bool | None = None,
) -> FrameSolution:
    """Single-frame solve (position weakly observed -> tight center tether).

    ``init`` warm-starts the per-frame pose + shared center from an already-solved
    camera (the previous video frame, or a dataset's existing homography prior).
    Pair it with a short ``cfg`` (:meth:`SamCameraSolverConfig.warm_start`) to skip
    the wide coarse-capture stages: near the basin only the fine refine is needed,
    which is several times faster at equal accuracy. The pose priors still tether
    toward the frame's own template prior, so warm-starting cannot drift the fit.
    """
    from deephockeyvision.rink.sam_camera.objective import fast_sam_camera_enabled

    cfg = cfg or SamCameraSolverConfig()
    if init is not None:
        center_init = init.center_inches
        per_init = (tuple(init.target_xy_inches), math.radians(init.roll_deg), math.radians(init.fov_deg))
    else:
        center_init = center_init if center_init is not None else frame.init_center
        per_init = _prior_init(frame)
    if fast_sam_camera_enabled(fast) and torch.device(cfg.device).type == "cpu":
        from deephockeyvision.rink.sam_camera.batched import _solve_packed_fast

        need_coarse = any(tau > cfg.fine_tau_switch_px for tau in cfg.tau_schedule)
        sols, _ = _solve_packed_fast(
            [frame],
            [center_init],
            [per_init],
            cfg,
            need_coarse=need_coarse,
            share_center=False,
            share_roll=False,
            center_prior_weight=cfg.single_frame_center_prior_weight,
        )
        return sols[0]
    center, targets, rolls, fovs = _optimize(
        [frame], center_init, [per_init], cfg,
        center_prior_weight=cfg.single_frame_center_prior_weight, iters_per_stage=cfg.iters_per_stage,
    )
    return _to_solution(center, targets[0], rolls[0], fovs[0], frame)


def solve_bundle(
    frames: Sequence[FrameInput],
    center_init: tuple[float, float, float] | None = None,
    *,
    cfg: SamCameraSolverConfig | None = None,
) -> BundleSolution:
    """Shared-center bundle: per-frame independent warm start, then a joint solve.

    Stage A solves each frame alone with a tight center tether -- well-conditioned
    and alias-free -- to pin per-frame PTZ near the truth. Stage B then frees the
    shared center (moderately tethered) and refines it jointly from that warm
    start, so the position is driven by all frames' SAM evidence at once without
    a single sparse frame dragging the solve into a wrong-but-low-chamfer alias.

    ``center_init`` defaults to the robust mean of the per-frame metric look-at
    fits to the priors (the physical shared mount).
    """
    cfg = cfg or SamCameraSolverConfig()
    if not frames:
        return BundleSolution(center_inches=center_init or (0.0, 0.0, -480.0), frames=[], success=False)
    if center_init is None:
        center_init = robust_mean_center([fr.init_center for fr in frames])
    if len(frames) == 1:
        return BundleSolution(center_inches=center_init, frames=[solve_frame(frames[0], center_init, cfg=cfg)], success=True)

    # Both stages run as batched tensor programs (same math, the per-frame
    # dispatch cost paid once) -- see sam_camera.batched.
    from deephockeyvision.rink.sam_camera.batched import (  # local: avoids import cycle
        solve_bundle_stage_b_batched,
        solve_frames_cold_batched,
    )

    # Stage A: independent per-frame warm start (PTZ only matters; centers discarded).
    cfg_a = replace(cfg, iters_per_stage=cfg.stage_a_iters_per_stage)
    stage_a = solve_frames_cold_batched(list(frames), cfg_a, center_inits=[center_init] * len(frames))
    warm: list[_PerFrameInit] = [
        (
            (float(sol.target_xy_inches[0]), float(sol.target_xy_inches[1])),
            math.radians(sol.roll_deg),
            math.radians(sol.fov_deg),
        )
        for sol in stage_a
    ]

    # Stage B: joint shared-center refine from the warm start.
    solutions, center = solve_bundle_stage_b_batched(list(frames), center_init, warm, cfg)
    return BundleSolution(center_inches=center, frames=solutions, success=True)
