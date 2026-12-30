"""Reusable broadcast-frame -> camera + player-XY pipeline.

One place that runs the runtime stack on a single frame:

    frame (+ optional precomputed boxes, + optional prior homography)
        -> YOLO person detection (Stage-1 params) [skipped if boxes given]
        -> team classification (home/away/ref; crowd dropped)
        -> RinkFeatureSegNet (per-feature masks + coarse pose)
        -> sam_camera solver (cold, or warm-started from a nearby camera)
        -> image_to_rink(ice footpoint) -> player XY on the rink (inches)

Both the interactive ``system_visualizer`` and offline training-data generation
use this. For training-data generation over the Stage-1 dataset the YOLO boxes and
a high-quality homography already exist, so pass ``detections=`` and
``prior_homography=`` and set ``fast=True``: the solver then warm-starts from the
existing camera and runs only the short fine-refine schedule (several times faster
at equal accuracy -- see :meth:`SamCameraSolverConfig.warm_start`).

The camera solver is ~85% of per-frame cost; the dominant speedup here is the
warm-started solve, with a cold-solve fallback whenever a warm fit looks poor
(scene cut / stale prior) so quality never drops below the cold baseline.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.detection import team_classification as teamcls
from deephockeyvision.detection.person_detector import DEFAULT_PERSON_MODEL as DEFAULT_YOLO_MODEL
from deephockeyvision.rink.evidence_provider import (
    GPU_SUB_BATCH,
    STAGE1_YOLO_CONF,
    STAGE1_YOLO_IMGSZ,
    STAGE1_YOLO_IOU,
    EvidenceProvider,
    EvidenceProviderConfig,
    LocalEvidenceProvider,
    make_detection,
    normalize_detections,
)
from deephockeyvision.rink.feature_seg import infer
from deephockeyvision.rink.projection import image_to_rink
from deephockeyvision.rink.sam_camera.batched import solve_frames_cold_batched, solve_frames_warm_batched
from deephockeyvision.rink.sam_camera.dataset import build_frame_input, recommended_extra_features
from deephockeyvision.rink.sam_camera.solver import (
    FrameSolution,
    QualityGate,
    SamCameraSolverConfig,
    frame_passes_gate,
    solve_frame,
)

CROWD_TEAM = "not_on_rink"
ON_RINK_MARGIN_IN = 120.0

# A warm-started fit this much worse than the cold baseline is rejected and the
# frame is re-solved cold (e.g. a scene cut where the previous camera is stale).
WARM_FALLBACK_CHAMFER_PX = 8.0
# ...but a low chamfer can hide a globally-wrong pose (the warm solve fits the visible
# features while sitting far from the pose prior). If the warm fit deviates from the prior
# by more than the quality gate would accept, treat it as poor and re-solve cold — otherwise
# whole clips (e.g. some FLA/CGY broadcasts) get stuck in a wrong warm pose and never recover.
WARM_FALLBACK_PRIOR_DEV_PX = QualityGate().max_prior_deviation_px

# Hardened game/clip shared camera-center bundle recovery: filters noisy/cutaway
# frames after Stage A, stratifies pan-diverse inliers across left/center/right
# zones, runs a second Stage-B pass when a genuine outdoor/alternate mount moves
# beyond single-pass Adam travel, and verifies large prior departures on fixed
# centers before replacing a calibrated arena prior. Production default (2026-12-16):
# HOCKEYVISION_ROBUST_GAME_CENTER=0 rolls back bit-identically.
DEFAULT_ROBUST_GAME_CENTER = True
_ROBUST_GAME_CENTER_ENV = "HOCKEYVISION_ROBUST_GAME_CENTER"

_BUNDLE_MAX_STAGE_B_FRAMES = 24
_BUNDLE_MIN_FEATURES = 3
_BUNDLE_MIN_PRIMITIVE_PTS = 30
_BUNDLE_MIN_FOV_DEG = 6.0
_BUNDLE_MAX_FOV_DEG = 39.5
_BUNDLE_MAX_ROLL_DEG = 6.0
_BUNDLE_STRICT_CHAMFER_MAX_PX = 8.0
_BUNDLE_STRICT_PRIOR_DEV_MAX_PX = 180.0
_BUNDLE_RELAXED_CHAMFER_MAX_PX = 10.0
_BUNDLE_RELAXED_PRIOR_DEV_MAX_PX = 250.0
_BUNDLE_STAGE_B_MAX_MED_CHAMFER_PX = 4.0
_BUNDLE_SECOND_PASS_MIN_DRIFT_IN = 200.0
_BUNDLE_LOW_PAN_SPAN_IN = 250.0
_BUNDLE_LOW_PAN_MAX_DRIFT_IN = 25.0
_BUNDLE_VERIFY_MIN_DRIFT_IN = 45.0
_BUNDLE_VERIFY_MIN_FRAMES = 8
_BUNDLE_VERIFY_MIN_PAN_SPAN_IN = 400.0


def robust_game_center_enabled(override: bool | None = None) -> bool:
    """Resolve whether robust shared camera-center bundle recovery is active."""
    if override is not None:
        return bool(override)
    env = os.environ.get(_ROBUST_GAME_CENTER_ENV, "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return bool(DEFAULT_ROBUST_GAME_CENTER)


def _select_pan_diverse_indices(
    indices: list[int],
    target_xs: np.ndarray,
    chamfers: np.ndarray,
    max_count: int,
) -> list[int]:
    """Select up to ``max_count`` clean frames stratified across rink X pan."""
    if len(indices) <= max_count:
        return list(indices)
    ordered = sorted(indices, key=lambda i: (float(target_xs[i]), float(chamfers[i])))
    buckets = np.array_split(np.asarray(ordered, dtype=int), max_count)
    selected: list[int] = []
    for bucket in buckets:
        if len(bucket) == 0:
            continue
        best = min((int(i) for i in bucket), key=lambda i: float(chamfers[i]))
        selected.append(best)
    return selected


class _Timer:
    """Per-stage wall-clock timer; syncs CUDA so GPU stages are measured fairly."""

    def __init__(self, device: str) -> None:
        self._cuda = str(device).startswith("cuda")
        self.ms: dict[str, float] = {}

    def _sync(self) -> None:
        if self._cuda:
            import torch

            torch.cuda.synchronize()

    @contextmanager
    def stage(self, name: str):
        self._sync()
        start = perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.ms[name] = self.ms.get(name, 0.0) + (perf_counter() - start) * 1000.0


@dataclass
class StageTimings:
    detect_ms: float = 0.0
    team_ms: float = 0.0
    seg_ms: float = 0.0
    evidence_ms: float = 0.0
    actor_service_ms: float = 0.0
    queue_wait_ms: float = 0.0
    transport_ms: float = 0.0
    build_ms: float = 0.0
    solve_ms: float = 0.0
    warm_solve_ms: float = 0.0
    retry_solve_ms: float = 0.0
    cold_solve_ms: float = 0.0
    solve_overhead_ms: float = 0.0
    xy_ms: float = 0.0
    project_ms: float = 0.0
    total_ms: float = 0.0
    solve_mode: str = "cold"  # cold | warm | warm->cold | fast | fast->cold

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameResult:
    width: int
    height: int
    masks: dict[str, np.ndarray]
    pose: tuple[float, float, float]
    solution: FrameSolution
    players: list[dict]  # x_in,y_in,u,v,bbox,conf,team,team_conf,on_rink,xy_source (+u_model,v_model,sigma_px with an xy model)
    detections: list[dict]  # every detection incl. crowd (bbox,conf,team,team_conf,u,v)
    team_counts: dict[str, int]
    crowd_removed: int
    passed_gate: bool
    num_features: int
    timings: StageTimings


class RinkCameraPipeline:
    """Frame -> camera + rink player XY. Models load lazily on first use."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        season_start: int = t_config.DEFAULT_SEASON_START,
        base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
        yolo_model: str = DEFAULT_YOLO_MODEL,
        team_classify: bool = False,
        team_model_path: str | Path = teamcls.DEFAULT_PLAYER_TYPE_MODEL,
        team_backend: str = "none",
        solver_cfg: SamCameraSolverConfig | None = None,
        warm_cfg: SamCameraSolverConfig | None = None,
        center_inches: tuple[float, float, float] | None = None,
        xy_model_path: str | Path | None = None,
        evidence_provider: EvidenceProvider | None = None,
        viewport: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.device = device
        self.yolo_model_name = yolo_model
        self.yolo_cache_dir = t_config.temporal_intermediate_dir(season_start, base_directory) / "model_cache" / "yolo"
        self.team_classify = team_classify
        self.team_model_path = team_model_path
        self.team_backend = team_backend
        self.cfg = solver_cfg or SamCameraSolverConfig()
        self.warm_cfg = warm_cfg or SamCameraSolverConfig.warm_start()
        # PRODUCTION CONTRACT for ``center_inches`` — read this before adding a solve entry point.
        # A single-frame solve only weakly observes camera position, so it leans on this prior.
        # The fallback below is ONE global constant for every arena and is wrong by 28-450in
        # depending on the building; that error propagates into pose-head disagreement (r=0.914)
        # and the quality gate then vetoes good cameras (it rejected ~100% of them in FLA/CGY).
        # So any entry point that solves real footage must supply a centre, from either:
        #   * ``rink.arena_centers.center_for_clip(clip_or_game_id, season, base_dir)`` — the
        #     committed per-arena/season calibration (see data/arena_centers/), or
        #   * ``solve_shared_center(...)`` below — bundle adjustment over several frames, which
        #     derives the mount from the footage itself (uncalibrated arenas, non-NHL video).
        # ``rink.batch_process`` and ``rink.game_batch`` do both, by default.
        self.center_inches = tuple(center_inches) if center_inches else infer.canonical_center_inches()
        self.rink_geometry = t_config.rink_geometry()
        self.xy_model_path = str(xy_model_path) if xy_model_path else None
        self.evidence_provider = evidence_provider or LocalEvidenceProvider(
            EvidenceProviderConfig(
                model_path=self.model_path,
                device=self.device,
                yolo_model=self.yolo_model_name,
                yolo_cache_dir=str(self.yolo_cache_dir),
                team_classify=self.team_classify,
                team_model_path=str(self.team_model_path),
                team_backend=self.team_backend,
                sub_batch=GPU_SUB_BATCH,
            )
        )
        self.evidence_topology = self.evidence_provider.topology
        self.evidence_config_fingerprint = self.evidence_provider.config_fingerprint
        self.viewport: tuple[int, int, int, int] | None = (
            tuple(int(v) for v in viewport) if viewport is not None else None
        )
        self._xy_refiner = None

    def _viewport_for_shape(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        if self.viewport is None:
            return None
        from deephockeyvision.tracking.viewport_crop import AGREE_H, AGREE_W, scale_viewport

        return scale_viewport(self.viewport, AGREE_W, AGREE_H, int(width), int(height))

    # -- lazy loaders -------------------------------------------------------
    def _get_xy_refiner(self):
        if self._xy_refiner is None and self.xy_model_path:
            from deephockeyvision.playerxy.infer import XyPointRefiner

            self._xy_refiner = XyPointRefiner(self.xy_model_path, device=self.device)
        return self._xy_refiner

    @staticmethod
    def _make_det(bbox: Iterable[float], *, conf: float | None = None, team: str | None = None) -> dict:
        return make_detection(bbox, conf=conf, team=team)

    @classmethod
    def _normalize_detections(cls, detections: Iterable[Mapping]) -> list[dict]:
        """Accept precomputed detections (Stage-1 ``bbox_xyxy`` schema or our own)."""
        return normalize_detections(detections)

    @staticmethod
    def _occluder_mask(
        dets: list[dict],
        shape: tuple[int, int],
        *,
        viewport: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray:
        h, w = shape
        mask = np.zeros((h, w), dtype=bool)
        if viewport is not None:
            x0, y0, x1, y1 = (int(v) for v in viewport)
            if y0 > 0:
                mask[:y0, :] = True
            if y1 < h:
                mask[y1:, :] = True
            if x0 > 0:
                mask[:, :x0] = True
            if x1 < w:
                mask[:, x1:] = True
        for det in dets:
            x1, y1, x2, y2 = det["bbox"]
            xi1, yi1 = max(0, int(x1)), max(0, int(y1))
            xi2, yi2 = min(w, int(round(x2))), min(h, int(round(y2)))
            if xi2 > xi1 and yi2 > yi1:
                mask[yi1:yi2, xi1:xi2] = True
        return mask

    # -- shared-centre calibration ------------------------------------------
    def solve_shared_center(
        self,
        frames: Sequence[np.ndarray],
        *,
        center_init: tuple[float, float, float] | None = None,
        timings_ms: dict[str, float] | None = None,
        detections_per_frame: Sequence[Iterable[Mapping]] | None = None,
        center_is_prior: bool = False,
        require_pan_diversity: bool = False,
        robust: bool | None = None,
    ) -> tuple[float, float, float] | None:
        """Bundle-solve ONE camera centre from several frames of the same clip.

        A single-frame solve only weakly observes the camera position (see
        ``solver.solve_frame``), so per-frame solving lets the centre wander and lets a
        sparse frame settle into a wrong-but-low-chamfer alias. The mount is physically
        fixed, so ``solve_bundle`` recovers one shared centre from all the frames' evidence
        at once. Feed the result back as ``center_inches`` and the per-frame solves are then
        only fitting pan/tilt/zoom, which single frames *do* constrain well.

        Returns None when there is too little evidence to trust the bundle.
        """
        from deephockeyvision.rink.sam_camera.batched import solve_bundle_stage_b_batched
        from deephockeyvision.rink.sam_camera.solver import solve_bundle

        use_robust = robust_game_center_enabled(robust)
        center = tuple(float(c) for c in (center_init if center_init else self.center_inches))
        frames = list(frames)
        # One provider request for all calibration frames.  The shared topology
        # keeps this on the same model process as per-frame inference; an empty
        # detection list deliberately skips YOLO/team for bundle calibration.
        total_started = perf_counter()
        vp_frame = (
            self._viewport_for_shape(frames[0].shape[1], frames[0].shape[0])
            if frames
            else None
        )
        infer_kwargs: dict[str, Any] = {
            "detections_per_frame": [[] for _ in frames],
            "classify_teams": False,
            "single_frame": False,
        }
        if vp_frame is not None:
            infer_kwargs["viewport"] = vp_frame
        evidence = self.evidence_provider.infer(frames, **infer_kwargs)
        build_started = perf_counter()

        def _record_timings(build_ms_val: float, solve_ms_val: float) -> None:
            if timings_ms is not None:
                timings_ms.update(
                    total=(perf_counter() - total_started) * 1000.0,
                    build=build_ms_val,
                    solve=solve_ms_val,
                    **{name: float(evidence.timings_ms.get(name, 0.0)) for name in (
                        "detect", "team", "seg", "roundtrip", "actor_service",
                        "queue_wait", "transport",
                    )},
                )

        if not use_robust:
            inputs = []
            vp_occluder = (
                self._occluder_mask([], (frames[0].shape[0], frames[0].shape[1]), viewport=vp_frame)
                if (vp_frame is not None and frames)
                else None
            )
            for prediction in evidence.predictions:
                if not prediction.get("masks"):
                    continue
                pred_use = prediction
                if vp_frame is not None:
                    from deephockeyvision.tracking.viewport_crop import map_viewport_pose_to_full_frame

                    pred_use = dict(prediction)
                    pred_use["pose"] = map_viewport_pose_to_full_frame(
                        prediction["pose"], center, vp_frame, prediction["width"], prediction["height"]
                    )
                inputs.append(
                    infer.build_solver_input(pred_use, center_inches=center, occluder_mask=vp_occluder)
                )
            build_ms = (perf_counter() - build_started) * 1000.0
            if len(inputs) < 2:
                _record_timings(build_ms, 0.0)
                return None
            solve_started = perf_counter()
            bundle = solve_bundle(inputs, center_init=center, cfg=self.cfg)
            solve_ms = (perf_counter() - solve_started) * 1000.0
            _record_timings(build_ms, solve_ms)
            if not bundle.success:
                return None
            return tuple(float(c) for c in bundle.center_inches)

        # -- Robust shared-center recovery ----------------------------------
        supplied_dets = list(detections_per_frame) if detections_per_frame is not None else None
        vp_occluder = (
            self._occluder_mask([], (frames[0].shape[0], frames[0].shape[1]), viewport=vp_frame)
            if (vp_frame is not None and frames)
            else None
        )
        inputs = []
        for idx, prediction in enumerate(evidence.predictions):
            if not prediction.get("masks"):
                continue
            frame_dets = (
                self._normalize_detections(supplied_dets[idx])
                if (supplied_dets is not None and idx < len(supplied_dets) and supplied_dets[idx])
                else []
            )
            if frame_dets:
                occluder = self._occluder_mask(
                    frame_dets, (prediction["height"], prediction["width"]), viewport=vp_frame
                )
            else:
                occluder = vp_occluder
            pred_use = prediction
            if vp_frame is not None:
                from deephockeyvision.tracking.viewport_crop import map_viewport_pose_to_full_frame

                pred_use = dict(prediction)
                pred_use["pose"] = map_viewport_pose_to_full_frame(
                    prediction["pose"], center, vp_frame, prediction["width"], prediction["height"]
                )
            finput = infer.build_solver_input(pred_use, center_inches=center, occluder_mask=occluder)
            if len(finput.has_evidence) >= 2:
                inputs.append(finput)
        build_ms = (perf_counter() - build_started) * 1000.0
        min_keep = 4 if len(frames) >= 12 else 2
        if len(inputs) < min_keep:
            _record_timings(build_ms, 0.0)
            return None

        solve_started = perf_counter()
        cfg = self.cfg
        cfg_a = replace(cfg, iters_per_stage=cfg.stage_a_iters_per_stage)
        stage_a = solve_frames_cold_batched(inputs, cfg_a, center_inits=[center] * len(inputs))

        chams = np.array([float(s.median_residual_px) for s in stage_a], dtype=float)
        pdevs = np.array([float(s.prior_deviation_px) for s in stage_a], dtype=float)
        nfeats = np.array([len(fr.has_evidence) for fr in inputs], dtype=int)
        npts = np.array([int(s.num_primitive_points) for s in stage_a], dtype=int)
        fovs = np.array([float(s.fov_deg) for s in stage_a], dtype=float)
        rolls = np.array([abs(float(s.roll_deg)) for s in stage_a], dtype=float)
        txs = np.array([float(s.target_xy_inches[0]) for s in stage_a], dtype=float)

        base_mask = (
            (nfeats >= _BUNDLE_MIN_FEATURES)
            & (npts >= _BUNDLE_MIN_PRIMITIVE_PTS)
            & np.isfinite(chams)
            & (fovs >= _BUNDLE_MIN_FOV_DEG)
            & (fovs <= _BUNDLE_MAX_FOV_DEG)
            & (rolls <= _BUNDLE_MAX_ROLL_DEG)
        )
        ref_chams = chams[base_mask]
        med_ch_ref = float(np.median(ref_chams)) if len(ref_chams) else _BUNDLE_STRICT_CHAMFER_MAX_PX
        strict_ch_cap = min(_BUNDLE_STRICT_CHAMFER_MAX_PX, max(3.0, med_ch_ref * 2.5))
        keep_mask = (
            base_mask
            & (chams <= strict_ch_cap)
            & (~np.isfinite(pdevs) | (pdevs <= _BUNDLE_STRICT_PRIOR_DEV_MAX_PX))
        )
        if int(keep_mask.sum()) < min_keep:
            # Relaxed fallback for uncalibrated/outdoor mounts far from the initial prior.
            keep_mask = (
                base_mask
                & (chams <= _BUNDLE_RELAXED_CHAMFER_MAX_PX)
                & (~np.isfinite(pdevs) | (pdevs <= _BUNDLE_RELAXED_PRIOR_DEV_MAX_PX))
            )
        kept_idx = [int(i) for i in np.flatnonzero(keep_mask)]
        if len(kept_idx) < min_keep:
            _record_timings(build_ms, (perf_counter() - solve_started) * 1000.0)
            return None

        sel_idx = _select_pan_diverse_indices(kept_idx, txs, chams, _BUNDLE_MAX_STAGE_B_FRAMES)
        in_sel = [inputs[i] for i in sel_idx]
        warm_sel = [
            (
                (float(stage_a[i].target_xy_inches[0]), float(stage_a[i].target_xy_inches[1])),
                math.radians(stage_a[i].roll_deg),
                math.radians(stage_a[i].fov_deg),
            )
            for i in sel_idx
        ]
        sel_txs = np.array([float(stage_a[i].target_xy_inches[0]) for i in sel_idx], dtype=float)
        tx_span = (
            float(np.percentile(sel_txs, 90) - np.percentile(sel_txs, 10))
            if len(sel_txs) >= 2
            else 0.0
        )
        med_cham_a = float(np.nanmedian([float(stage_a[i].median_residual_px) for i in sel_idx]))

        sols_b, c_bundle = solve_bundle_stage_b_batched(in_sel, center, warm_sel, cfg)
        chams_b = np.array([float(s.median_residual_px) for s in sols_b], dtype=float)
        med_cham_b = float(np.nanmedian(chams_b)) if np.any(np.isfinite(chams_b)) else float("inf")
        p75_cham_b = float(np.nanpercentile(chams_b[np.isfinite(chams_b)], 75)) if np.any(np.isfinite(chams_b)) else float("inf")
        drift = float(np.linalg.norm(np.asarray(c_bundle, dtype=float) - np.asarray(center, dtype=float)))

        # Second Stage-B pass when a genuine alternate/outdoor mount moves beyond
        # single-pass Adam travel (e.g. outdoor stadium press box ~1,000 in away).
        if (
            drift >= _BUNDLE_SECOND_PASS_MIN_DRIFT_IN
            and len(in_sel) >= _BUNDLE_VERIFY_MIN_FRAMES
            and tx_span >= _BUNDLE_VERIFY_MIN_PAN_SPAN_IN
            and math.isfinite(med_cham_b)
            and med_cham_b <= med_cham_a + 0.5
        ):
            warm_b = [
                (
                    (float(s.target_xy_inches[0]), float(s.target_xy_inches[1])),
                    math.radians(s.roll_deg),
                    math.radians(s.fov_deg),
                )
                for s in sols_b
            ]
            sols_b2, c_bundle2 = solve_bundle_stage_b_batched(in_sel, c_bundle, warm_b, cfg)
            chams_b2 = np.array([float(s.median_residual_px) for s in sols_b2], dtype=float)
            med_cham_b2 = float(np.nanmedian(chams_b2)) if np.any(np.isfinite(chams_b2)) else float("inf")
            p75_cham_b2 = float(np.nanpercentile(chams_b2[np.isfinite(chams_b2)], 75)) if np.any(np.isfinite(chams_b2)) else float("inf")
            if (
                all(math.isfinite(v) for v in c_bundle2)
                and c_bundle2[2] <= -cfg.min_height_inches + 1e-3
                and med_cham_b2 <= med_cham_b + 0.15
                and p75_cham_b2 <= p75_cham_b + 0.25
            ):
                sols_b, c_bundle, med_cham_b = sols_b2, c_bundle2, med_cham_b2
                drift = float(np.linalg.norm(np.asarray(c_bundle, dtype=float) - np.asarray(center, dtype=float)))

        accept = (
            all(math.isfinite(v) for v in c_bundle)
            and c_bundle[2] <= -cfg.min_height_inches + 1e-3
            and math.isfinite(med_cham_b)
            and med_cham_b <= _BUNDLE_STAGE_B_MAX_MED_CHAMFER_PX
        )
        if accept and center_is_prior:
            if require_pan_diversity and tx_span < _BUNDLE_LOW_PAN_SPAN_IN and drift > _BUNDLE_LOW_PAN_MAX_DRIFT_IN:
                accept = False
            elif drift > _BUNDLE_VERIFY_MIN_DRIFT_IN:
                if len(in_sel) < _BUNDLE_VERIFY_MIN_FRAMES or (
                    require_pan_diversity and tx_span < _BUNDLE_VERIFY_MIN_PAN_SPAN_IN
                ):
                    accept = False
                else:
                    # Full coarse-to-fine fixed-center verification so large outdoor/alt-deck
                    # FOV shifts converge fairly without warm-start bias (only runs when drift > 45 in).
                    cfg_verify = replace(
                        cfg,
                        lr_center_inches=0.0,
                        single_frame_center_prior_weight=1e6,
                    )
                    sols_prior = solve_frames_cold_batched(in_sel, cfg_verify, center_inits=[center] * len(in_sel))
                    sols_cand = solve_frames_cold_batched(in_sel, cfg_verify, center_inits=[c_bundle] * len(in_sel))
                    prior_p50 = float(np.nanmedian([float(s.median_residual_px) for s in sols_prior]))
                    cand_p50 = float(np.nanmedian([float(s.median_residual_px) for s in sols_cand]))
                    prior_p90 = float(np.nanmedian([float(s.p90_residual_px) for s in sols_prior]))
                    cand_p90 = float(np.nanmedian([float(s.p90_residual_px) for s in sols_cand]))
                    clearly_better = (
                        math.isfinite(cand_p50)
                        and math.isfinite(cand_p90)
                        and (
                            (cand_p50 <= prior_p50 - 0.25 and cand_p90 <= prior_p90 + 1.0)
                            or (cand_p90 <= prior_p90 - 4.0 and cand_p50 <= prior_p50 + 0.10)
                        )
                    )
                    if not clearly_better:
                        accept = False

        _record_timings(build_ms, (perf_counter() - solve_started) * 1000.0)
        if not accept:
            return None
        return tuple(float(c) for c in c_bundle)

    # -- solve --------------------------------------------------------------
    def _build_finput(
        self,
        prediction: dict,
        occluder: np.ndarray,
        prior_homography,
        shape: tuple[int, int],
        *,
        viewport: tuple[int, int, int, int] | None = None,
    ):
        h, w = shape
        pred_use = prediction
        if viewport is not None:
            from deephockeyvision.tracking.viewport_crop import map_viewport_pose_to_full_frame

            pred_use = dict(prediction)
            pred_use["pose"] = map_viewport_pose_to_full_frame(
                prediction["pose"], self.center_inches, viewport, w, h
            )
        if prior_homography is None:
            return infer.build_solver_input(pred_use, center_inches=self.center_inches, occluder_mask=occluder)
        masks = dict(pred_use["masks"])
        return build_frame_input(
            feature_masks=masks,
            occluder_mask=occluder,
            prior_homography=np.asarray(prior_homography, dtype=float),
            width=w,
            height=h,
            init_fov_deg=pred_use["pose"][2],
            extra_features=recommended_extra_features(masks),
        )

    def _solve(
        self, finput, warm_from: FrameSolution | None, fast: bool
    ) -> tuple[FrameSolution, str, dict[str, float]]:
        breakdown = {"warm": 0.0, "retry": 0.0, "cold": 0.0}

        def timed(category: str, cfg, init=None):
            started = perf_counter()
            solution = solve_frame(finput, cfg=cfg, init=init)
            breakdown[category] += (perf_counter() - started) * 1000.0
            return solution

        if warm_from is not None:
            solution = timed("warm", self.warm_cfg, warm_from)
            if self._fit_ok(solution):
                return solution, "warm", breakdown
            return timed("cold", self.cfg), "warm->cold", breakdown
        if fast:
            solution = timed("warm", self.warm_cfg)
            if self._fit_ok(solution):
                return solution, "fast", breakdown
            return timed("cold", self.cfg), "fast->cold", breakdown
        return timed("cold", self.cfg), "cold", breakdown

    @staticmethod
    def _fit_ok(solution: FrameSolution) -> bool:
        median = solution.median_residual_px
        if not (median == median and median <= WARM_FALLBACK_CHAMFER_PX):
            return False
        # A finite, large prior deviation means the warm solve fit the features into a
        # wrong global pose (chamfer stays low) -> reject so the cold solve runs.
        prior_dev = solution.prior_deviation_px
        return not (prior_dev == prior_dev and prior_dev > WARM_FALLBACK_PRIOR_DEV_PX)

    def _players_from(
        self, frame_bgr: np.ndarray, on_ice: list[dict], solution: FrameSolution, *, xy_prerefined: bool = False
    ) -> tuple[list[dict], dict[str, int]]:
        """XY-refine + project the on-ice detections through a solved camera."""
        length = float(t_config.RINK_LENGTH_INCHES)
        width_in = float(t_config.RINK_WIDTH_INCHES)
        h_img_to_rink = solution.homography_image_to_rink
        refiner = self._get_xy_refiner()
        if refiner is not None and not xy_prerefined:
            refiner.refine(frame_bgr, on_ice, solution.homography_rink_to_image, h_img_to_rink)
        players: list[dict] = []
        team_counts = {"home": 0, "away": 0, "ref": 0, "unknown": 0}
        for det in on_ice:
            # x_in/y_in come from the xy model's point when available; "u"/"v"
            # stay the raw bottom-center footpoint for consumers that want it.
            point_u = det.get("u_model", det["u"])
            point_v = det.get("v_model", det["v"])
            x_in, y_in = image_to_rink(h_img_to_rink, point_u, point_v)
            on_rink = (
                -ON_RINK_MARGIN_IN <= x_in <= length + ON_RINK_MARGIN_IN
                and -ON_RINK_MARGIN_IN <= y_in <= width_in + ON_RINK_MARGIN_IN
            )
            team = det.get("team") or "unknown"
            player = {
                "x_in": float(x_in),
                "y_in": float(y_in),
                "u": det["u"],
                "v": det["v"],
                "bbox": det["bbox"],
                "conf": det["conf"],
                "team": team,
                "team_conf": det.get("team_conf"),
                "on_rink": bool(on_rink),
                "xy_source": "model" if "u_model" in det else "foot",
            }
            if "u_model" in det:
                player["u_model"] = det["u_model"]
                player["v_model"] = det["v_model"]
                player["sigma_px"] = det["sigma_px"]
                foot_x, foot_y = image_to_rink(h_img_to_rink, det["u"], det["v"])
                player["x_foot_in"] = float(foot_x)
                player["y_foot_in"] = float(foot_y)
            players.append(player)
            if on_rink:
                team_counts[team if team in team_counts else "unknown"] += 1
        return players, team_counts

    # -- public API ---------------------------------------------------------
    def process(
        self,
        frame_bgr: np.ndarray,
        *,
        detections: Iterable[Mapping] | None = None,
        prior_homography=None,
        warm_from: FrameSolution | None = None,
        fast: bool = False,
    ) -> FrameResult:
        """Run the pipeline on one BGR frame.

        ``detections``: precomputed person boxes (skip YOLO) -- Stage-1 ``bbox_xyxy``
        records or our own ``bbox`` dicts; a ``team`` already on a record is kept.
        ``prior_homography``: rink->image prior to seed the solver (e.g. a Stage-1
        label homography); without it the model's pose head supplies the prior.
        ``warm_from``: a previous :class:`FrameSolution` to warm-start from.
        ``fast``: with a good ``prior_homography`` but no ``warm_from``, use the
        short warm-start schedule from the prior (cold-solve fallback if poor).
        """
        # A shared provider runs CUDA in its actor.  Synchronizing CUDA here
        # would create a CUDA context in every otherwise-CPU solver worker.
        timer = _Timer(self.device if self.evidence_topology == "local" else "cpu")
        total0 = perf_counter()
        h0, w0 = frame_bgr.shape[:2]

        supplied = [self._normalize_detections(detections)] if detections is not None else None
        vp_frame = self._viewport_for_shape(w0, h0)
        infer_kwargs: dict[str, Any] = {
            "detections_per_frame": supplied,
            "classify_teams": self.team_classify,
            "single_frame": True,
        }
        if vp_frame is not None:
            infer_kwargs["viewport"] = vp_frame
        evidence = self.evidence_provider.infer([frame_bgr], **infer_kwargs)
        dets = evidence.detections[0]
        prediction = evidence.predictions[0]
        timer.ms["detect"] = float(evidence.timings_ms.get("detect", 0.0))
        timer.ms["team"] = float(evidence.timings_ms.get("team", 0.0))
        timer.ms["seg"] = float(evidence.timings_ms.get("seg", 0.0))
        timer.ms["evidence"] = float(evidence.timings_ms.get("roundtrip", 0.0))
        timer.ms["actor_service"] = float(evidence.timings_ms.get("actor_service", 0.0))
        timer.ms["queue_wait"] = float(evidence.timings_ms.get("queue_wait", 0.0))
        timer.ms["transport"] = float(evidence.timings_ms.get("transport", 0.0))

        on_ice = [det for det in dets if det.get("team") != CROWD_TEAM]
        crowd_removed = len(dets) - len(on_ice)
        occluder = self._occluder_mask(on_ice, (h0, w0), viewport=vp_frame)

        with timer.stage("build"):
            finput = self._build_finput(
                prediction, occluder, prior_homography, (h0, w0), viewport=vp_frame
            )
        with timer.stage("solve"):
            solution, solve_mode, solve_breakdown = self._solve(finput, warm_from, fast)

        with timer.stage("project"):
            players, team_counts = self._players_from(frame_bgr, on_ice, solution)

        timings = StageTimings(
            detect_ms=round(timer.ms.get("detect", 0.0), 1),
            team_ms=round(timer.ms.get("team", 0.0), 1),
            seg_ms=round(timer.ms.get("seg", 0.0), 1),
            evidence_ms=round(timer.ms.get("evidence", 0.0), 1),
            actor_service_ms=round(timer.ms.get("actor_service", 0.0), 1),
            queue_wait_ms=round(timer.ms.get("queue_wait", 0.0), 1),
            transport_ms=round(timer.ms.get("transport", 0.0), 1),
            build_ms=round(timer.ms.get("build", 0.0), 1),
            solve_ms=round(timer.ms.get("solve", 0.0), 1),
            warm_solve_ms=round(solve_breakdown["warm"], 1),
            retry_solve_ms=round(solve_breakdown["retry"], 1),
            cold_solve_ms=round(solve_breakdown["cold"], 1),
            solve_overhead_ms=round(
                max(0.0, timer.ms.get("solve", 0.0) - sum(solve_breakdown.values())), 1
            ),
            xy_ms=round(timer.ms.get("xy", 0.0), 1),
            project_ms=round(timer.ms.get("project", 0.0), 1),
            total_ms=round((perf_counter() - total0) * 1000.0, 1),
            solve_mode=solve_mode,
        )
        return FrameResult(
            width=w0,
            height=h0,
            masks=prediction["masks"],
            pose=prediction["pose"],
            solution=solution,
            players=players,
            detections=dets,
            team_counts=team_counts,
            crowd_removed=crowd_removed,
            passed_gate=bool(frame_passes_gate(solution, len(finput.has_evidence))),
            num_features=len(finput.has_evidence),
            timings=timings,
        )

    # -- chunked processing (the fast batch path) ---------------------------
    # Per-step target-velocity cap for the extrapolated warm init: a real fast
    # broadcast pan sweeps ~1000 in/s (~17 in per 60fps frame, ~67 in per
    # stride-4 step); beyond ~2x that the velocity estimate is more likely a
    # glitch than a pan, and a bad extrapolation costs a cold re-solve.
    _EXTRAP_MAX_TARGET_IN_PER_STEP = 120.0
    _EXTRAP_MAX_FOV_DEG_PER_STEP = 0.6

    def _extrapolated_inits(
        self,
        prev: FrameSolution,
        prev_prev: FrameSolution | None,
        n: int,
    ) -> list[tuple[tuple[float, float], float, float]]:
        """Per-frame warm inits: linear target/fov extrapolation off the last two solves.

        The sequential path warm-starts each frame from its immediate neighbour;
        a chunk's later frames start several steps away, so a constant init would
        sit far behind a fast pan. Velocities are capped and roll stays constant;
        the per-frame pose priors and the cold fallback bound any bad guess.
        """
        from math import radians

        t1 = np.asarray(prev.target_xy_inches, dtype=float)
        f1 = float(prev.fov_deg)
        r1 = radians(float(prev.roll_deg))
        v_t = np.zeros(2)
        v_f = 0.0
        if prev_prev is not None:
            v_t = t1 - np.asarray(prev_prev.target_xy_inches, dtype=float)
            speed = float(np.hypot(*v_t))
            if speed > self._EXTRAP_MAX_TARGET_IN_PER_STEP:
                v_t = v_t * (self._EXTRAP_MAX_TARGET_IN_PER_STEP / speed)
            v_f = float(np.clip(f1 - float(prev_prev.fov_deg), -self._EXTRAP_MAX_FOV_DEG_PER_STEP, self._EXTRAP_MAX_FOV_DEG_PER_STEP))
        inits = []
        for step in range(1, n + 1):
            t = t1 + v_t * step
            inits.append(((float(t[0]), float(t[1])), r1, radians(f1 + v_f * step)))
        return inits

    def _solve_chunk_frames(
        self,
        finputs: list,
        solutions: list,
        modes: list[str],
        warm_from: FrameSolution | None,
        warm_from_prev: FrameSolution | None,
    ) -> dict[str, float]:
        """Solve a chunk's frames in as few batched programs as possible.

        Structure (mirrors the sequential warm/cold semantics, restructured for
        batching):

        1. Batched warm solve of everything left, inits extrapolated off the
           chain. Frames whose fit passes are accepted -- the acceptance test is
           identical to the sequential path's; only the warm-init source differs.
        2. A run of failures reaching the end of the round (every later frame
           failed too) is the SCENE-CUT pattern: cold-solve the first failed
           frame solo and loop -- the frames after it warm from that cold
           anchor, exactly like the sequential warm->cold chain. Bounded to a
           few rounds.
        3. Isolated failures with passing frames after them are boundary noise,
           not a cut: they retry once, warm from their nearest accepted
           neighbour (the closest available stand-in for the sequential
           chain init). Whatever still fails gets the cold fallback, batched.
        """
        breakdown = {"warm": 0.0, "retry": 0.0, "cold": 0.0}

        def timed(category: str, call):
            started = perf_counter()
            result = call()
            breakdown[category] += (perf_counter() - started) * 1000.0
            return result

        k = len(finputs)
        pos = 0
        cut_rounds = 0
        while pos < k:
            if warm_from is None:
                solutions[pos] = timed("cold", lambda: solve_frame(finputs[pos], cfg=self.cfg))
                modes[pos] = "cold" if pos == 0 and cut_rounds == 0 else "chunk->cold"
                warm_from = solutions[pos]
                warm_from_prev = None
                pos += 1
                continue
            idxs = list(range(pos, k))
            inits = self._extrapolated_inits(warm_from, warm_from_prev, len(idxs))
            sols = timed(
                "warm",
                lambda: solve_frames_warm_batched(
                    [finputs[i] for i in idxs], [warm_from.center_inches] * len(idxs), inits, self.warm_cfg
                ),
            )
            ok = [self._fit_ok(s) for s in sols]
            # Accept the passing prefix, advancing the chain.
            j = 0
            while j < len(idxs) and ok[j]:
                i = idxs[j]
                solutions[i] = sols[j]
                modes[i] = "chunk"
                warm_from_prev = warm_from
                warm_from = sols[j]
                j += 1
            if j >= len(idxs):
                return breakdown
            if not any(ok[j:]):
                # Cut pattern: everything from here failed. Cold-anchor and loop.
                cut_rounds += 1
                if cut_rounds >= 3:
                    rest = idxs[j:]
                    cold = timed(
                        "cold",
                        lambda: solve_frames_cold_batched([finputs[i] for i in rest], self.cfg),
                    )
                    for i, sol in zip(rest, cold):
                        solutions[i] = sol
                        modes[i] = "chunk->cold"
                    return breakdown
                warm_from = None  # next loop iteration cold-solves idxs[j]
                pos = idxs[j]
                continue
            # Boundary noise: accept every passer, retry the failures from their
            # nearest accepted neighbour, cold-fallback (batched) what remains.
            for jj in range(j, len(idxs)):
                if ok[jj]:
                    i = idxs[jj]
                    solutions[i] = sols[jj]
                    modes[i] = "chunk"
            failed = [i for i in idxs[j:] if solutions[i] is None]
            retry_inits = []
            retry_centers = []
            from math import radians as _rad

            for i in failed:
                src = self._nearest_solved(solutions, i) or warm_from
                retry_inits.append(
                    ((float(src.target_xy_inches[0]), float(src.target_xy_inches[1])),
                     _rad(float(src.roll_deg)), _rad(float(src.fov_deg)))
                )
                retry_centers.append(src.center_inches)
            retry = timed(
                "retry",
                lambda: solve_frames_warm_batched(
                    [finputs[i] for i in failed], retry_centers, retry_inits, self.warm_cfg
                ),
            )
            still_failed = []
            for i, sol in zip(failed, retry):
                if self._fit_ok(sol):
                    solutions[i] = sol
                    modes[i] = "chunk"
                else:
                    still_failed.append(i)
            if still_failed:
                cold = timed(
                    "cold",
                    lambda: solve_frames_cold_batched([finputs[i] for i in still_failed], self.cfg),
                )
                for i, sol in zip(still_failed, cold):
                    solutions[i] = sol
                    modes[i] = "chunk->cold"
            return breakdown
        return breakdown

    @staticmethod
    def _nearest_solved(solutions: list, i: int):
        """The solved solution nearest to index ``i`` (ties toward the left)."""
        best = None
        best_d = None
        for j, sol in enumerate(solutions):
            if sol is None or j == i:
                continue
            d = abs(j - i)
            if best_d is None or d < best_d or (d == best_d and j < i):
                best = sol
                best_d = d
        return best

    def process_chunk(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        warm_from: FrameSolution | None = None,
        warm_from_prev: FrameSolution | None = None,
        detections_per_frame=None,
    ) -> list[FrameResult]:
        """Run the pipeline over K consecutive frames with batched GPU + solver stages.

        Same per-frame outputs as :meth:`process` in a warm chain, restructured so
        the launch-bound stages amortize: one YOLO batch, one feature-seg forward,
        and ONE vectorized warm solve for all K frames (see
        ``sam_camera.batched``). Frames whose batched fit fails fall back to a
        cold re-solve and the frames after them re-solve warm from it, exactly
        mirroring the sequential warm->cold semantics.

        ``warm_from`` / ``warm_from_prev`` are the last two accepted solutions
        before this chunk (order: ``warm_from`` is the newest); pass
        ``warm_from_prev=None`` after a cold fallback or stride change so the
        velocity extrapolation resets.
        """
        frames_bgr = list(frames_bgr)
        if not frames_bgr:
            return []
        k = len(frames_bgr)
        timer = _Timer(self.device if self.evidence_topology == "local" else "cpu")
        total0 = perf_counter()
        h0, w0 = frames_bgr[0].shape[:2]

        vp_frame = self._viewport_for_shape(w0, h0)
        infer_kwargs: dict[str, Any] = {
            "detections_per_frame": (
                [self._normalize_detections(d) for d in detections_per_frame]
                if detections_per_frame is not None
                else None
            ),
            "classify_teams": self.team_classify,
            "single_frame": False,
        }
        if vp_frame is not None:
            infer_kwargs["viewport"] = vp_frame
        evidence = self.evidence_provider.infer(frames_bgr, **infer_kwargs)
        dets_per_frame = evidence.detections
        predictions = evidence.predictions
        timer.ms["detect"] = float(evidence.timings_ms.get("detect", 0.0))
        timer.ms["team"] = float(evidence.timings_ms.get("team", 0.0))
        timer.ms["seg"] = float(evidence.timings_ms.get("seg", 0.0))
        timer.ms["evidence"] = float(evidence.timings_ms.get("roundtrip", 0.0))
        timer.ms["actor_service"] = float(evidence.timings_ms.get("actor_service", 0.0))
        timer.ms["queue_wait"] = float(evidence.timings_ms.get("queue_wait", 0.0))
        timer.ms["transport"] = float(evidence.timings_ms.get("transport", 0.0))
        on_ice_per_frame = [[d for d in dets if d.get("team") != CROWD_TEAM] for dets in dets_per_frame]
        with timer.stage("build"):
            finputs = []
            for frame, prediction, on_ice in zip(frames_bgr, predictions, on_ice_per_frame):
                occluder = self._occluder_mask(on_ice, (h0, w0), viewport=vp_frame)
                finputs.append(
                    self._build_finput(prediction, occluder, None, (h0, w0), viewport=vp_frame)
                )

        solutions: list[FrameSolution | None] = [None] * k
        modes = [""] * k
        with timer.stage("solve"):
            solve_breakdown = self._solve_chunk_frames(
                finputs, solutions, modes, warm_from, warm_from_prev
            )

        # XY refinement: prepare per frame, ONE batched forward for the chunk
        # (the tiny net is launch-bound; the refiner API is built for this).
        refiner = self._get_xy_refiner()
        with timer.stage("xy"):
            if refiner is not None:
                all_images: list = []
                all_scalars: list = []
                all_dets: list[dict] = []
                for i, frame in enumerate(frames_bgr):
                    prep = refiner.prepare(
                        frame, on_ice_per_frame[i], solutions[i].homography_rink_to_image,
                        solutions[i].homography_image_to_rink,
                    )
                    if prep is not None:
                        images, scalars, eligible = prep
                        all_images.extend(images)
                        all_scalars.extend(scalars)
                        all_dets.extend(eligible)
                if all_dets:
                    refiner.infer_prepared(all_images, all_scalars, all_dets)

        projected: list[tuple[list[dict], dict[str, int]]] = []
        with timer.stage("project"):
            for frame, on_ice, solution in zip(frames_bgr, on_ice_per_frame, solutions):
                projected.append(
                    self._players_from(
                        frame, on_ice, solution, xy_prerefined=refiner is not None
                    )
                )

        results: list[FrameResult] = []
        per_frame_ms = {
            name: timer.ms.get(name, 0.0) / k
            for name in (
                "detect", "team", "seg", "evidence", "actor_service",
                "queue_wait", "transport", "build", "solve", "xy", "project",
            )
        }
        per_frame_solve = {name: value / k for name, value in solve_breakdown.items()}
        solve_overhead_ms = max(0.0, timer.ms.get("solve", 0.0) - sum(solve_breakdown.values())) / k
        total_ms = (perf_counter() - total0) * 1000.0
        for i, frame in enumerate(frames_bgr):
            solution = solutions[i]
            finput = finputs[i]
            dets = dets_per_frame[i]
            on_ice = on_ice_per_frame[i]
            players, team_counts = projected[i]
            timings = StageTimings(
                detect_ms=round(per_frame_ms["detect"], 1),
                team_ms=round(per_frame_ms["team"], 1),
                seg_ms=round(per_frame_ms["seg"], 1),
                evidence_ms=round(per_frame_ms["evidence"], 1),
                actor_service_ms=round(per_frame_ms["actor_service"], 1),
                queue_wait_ms=round(per_frame_ms["queue_wait"], 1),
                transport_ms=round(per_frame_ms["transport"], 1),
                build_ms=round(per_frame_ms["build"], 1),
                solve_ms=round(per_frame_ms["solve"], 1),
                warm_solve_ms=round(per_frame_solve["warm"], 1),
                retry_solve_ms=round(per_frame_solve["retry"], 1),
                cold_solve_ms=round(per_frame_solve["cold"], 1),
                solve_overhead_ms=round(solve_overhead_ms, 1),
                xy_ms=round(per_frame_ms["xy"], 1),
                project_ms=round(per_frame_ms["project"], 1),
                total_ms=round(total_ms / k, 1),
                solve_mode=modes[i],
            )
            results.append(
                FrameResult(
                    width=w0,
                    height=h0,
                    masks=predictions[i]["masks"],
                    pose=predictions[i]["pose"],
                    solution=solution,
                    players=players,
                    detections=dets,
                    team_counts=team_counts,
                    crowd_removed=len(dets) - len(on_ice),
                    passed_gate=bool(frame_passes_gate(solution, len(finput.has_evidence))),
                    num_features=len(finput.has_evidence),
                    timings=timings,
                )
            )
        return results

    # Compatibility export; the evidence provider now owns this batching
    # contract (including the final partial batch).
    _GPU_SUB_BATCH = GPU_SUB_BATCH
