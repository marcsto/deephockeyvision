"""Load filtered SAM frames into solver inputs.

Bridges the on-disk ``sam_feature_filter`` artifacts (per-frame ``*_features.npz``
mask stacks + the Stage-2 label that carries the template homography prior) into
the in-memory :class:`FrameInput` the solver consumes. Occluders are decoded
straight from the source SAM sidecar (``person`` / ``hockey stick`` prompts) so the
chamfer can ignore hidden paint. Pure builders (``build_frame_fields`` /
``build_frame_input``) take in-memory masks so the solver is testable without the
data drive.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from scipy.optimize import least_squares

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json
from deephockeyvision.rink.camera_recovery import decompose_plane_homography, robust_mean_center
from deephockeyvision.rink.projection import (
    aim_point_on_ice,
    invert_homography,
    look_at_homography,
    project_world_points,
)
from deephockeyvision.rink.sam_camera.objective import (
    FrameFields,
    LazyFieldDict,
    build_boundary_field,
    build_centroid_field,
    build_distance_field,
    build_skeleton_field,
    fast_sam_camera_enabled,
    usable_weight_map,
)
from deephockeyvision.rink.sam_camera.rink_primitives import (
    FEATURE_BLUE_LINE,
    FEATURE_BOARD_TOP,
    FEATURE_CENTER_RED_LINE,
    FEATURE_CREASE_FILL,
    FEATURE_FACEOFF_DOT,
    FEATURE_ICE_SURFACE,
    FEATURE_KICKPLATE,
    FOCUS_FEATURES,
    OPTIONAL_FEATURES,
    focus_primitives,
    optional_feature_primitive,
)

# Line features whose painted band can be collapsed to its centerline; dots use a
# centroid field. Which features actually get this treatment is controlled by the
# ``centerline_features`` set (a dot centroid is a clean target; line skeletons can
# be wiggly, so the default centerlines only the dots).
_LINE_FIELD_FEATURES = frozenset({FEATURE_KICKPLATE, FEATURE_BLUE_LINE, FEATURE_CENTER_RED_LINE})
DEFAULT_CENTERLINE_FEATURES = frozenset({FEATURE_FACEOFF_DOT})
from deephockeyvision.rink.sam_camera.solver import FrameInput
from deephockeyvision.rink.mask_records import OCCLUDER_PROMPTS, decode_sam_mask_record

_DEFAULT_FOV_DEG = 18.0


def fit_lookat_camera(
    homography: np.ndarray,
    width: int,
    height: int,
    *,
    fov_hint_deg: float = _DEFAULT_FOV_DEG,
    geometry: Mapping | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float], float, float]:
    """Fit a metric look-at camera ``(center, target, fov)`` to a prior homography.

    The Stage-2 prior is a 4-point projective homography, not a metric pinhole, so
    a decomposition does not reproduce it. Fitting the look-at model to the prior's
    own rink->image mapping recovers a physically-consistent camera that
    reproduces the prior to sub-pixel accuracy, giving the chamfer solver an init
    whose projected rink primitives already land on the SAM evidence.

    The camera sits at negative ``z`` (the project/Unity convention: elevation is
    negative, up is ``(0, 0, -1)``); this is the branch that reproduces the prior.
    Returns ``(center_inches, target_xy_inches, fov_deg, reproj_err_px)``.
    """
    geometry = geometry or t_config.rink_geometry()
    h = np.asarray(homography, dtype=float)
    length, rink_w = float(geometry["length"]), float(geometry["width"])
    gx, gy = np.meshgrid(np.linspace(0.0, length, 25), np.linspace(0.0, rink_w, 13))
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
    px = project_world_points(h, grid)
    inb = (
        (px[:, 0] > -0.3 * width) & (px[:, 0] < 1.3 * width)
        & (px[:, 1] > -0.3 * height) & (px[:, 1] < 1.3 * height)
    )
    grid, px = grid[inb], px[inb]
    if len(grid) < 6:
        grid, px = np.stack([gx.ravel(), gy.ravel()], axis=1), project_world_points(h, np.stack([gx.ravel(), gy.ravel()], axis=1))

    target0 = aim_point_on_ice(invert_homography(h), width, height)
    try:
        c = decompose_plane_homography(h, fov_hint_deg, width, height).center_inches
        center0 = (float(c[0]), float(c[1]), -abs(float(c[2])))
    except np.linalg.LinAlgError:
        center0 = (length / 2.0, rink_w / 2.0, -480.0)
    p0 = np.asarray([center0[0], center0[1], center0[2], target0[0], target0[1], fov_hint_deg])
    lo = np.asarray([-1e4, -1e4, -6000.0, -1e4, -1e4, 5.0])
    hi = np.asarray([1e4, 1e4, -100.0, 1e4, 1e4, 40.0])

    def resid(p: np.ndarray) -> np.ndarray:
        proj = project_world_points(look_at_homography(p[:3], (p[3], p[4]), p[5], width, height), grid)
        return (proj - px).ravel()

    result = least_squares(resid, np.clip(p0, lo, hi), bounds=(lo, hi), max_nfev=400)
    x = result.x
    fitted = look_at_homography(x[:3], (x[3], x[4]), x[5], width, height)
    err = float(np.median(np.linalg.norm(project_world_points(fitted, grid) - px, axis=1)))
    return (float(x[0]), float(x[1]), float(x[2])), (float(x[3]), float(x[4])), float(x[5]), err


def build_frame_fields(
    feature_masks: Mapping[str, np.ndarray],
    occluder_mask: np.ndarray | None,
    *,
    device: torch.device | str = "cpu",
    ice_exclude_border_px: int = 3,
    centerline_features: frozenset[str] = frozenset(),
    dtype: torch.dtype = torch.float32,
) -> FrameFields:
    """Distance fields for the focus features + an occlusion weight map.

    Features in ``centerline_features`` target a thin center (dot -> centroid,
    line -> medial axis) instead of anywhere on the filled mask; everything else
    uses the filled-mask distance transform (ice is always its boundary).
    """
    sample = next(iter(feature_masks.values()))
    height, width = sample.shape[:2]
    if occluder_mask is None:
        occluder_mask = np.zeros((height, width), dtype=bool)
    fields: dict[str, torch.Tensor] = {}
    for feature in FOCUS_FEATURES:
        mask = np.asarray(feature_masks.get(feature, np.zeros((height, width), bool)), dtype=bool)
        if feature == FEATURE_ICE_SURFACE:
            arr = build_boundary_field(mask, exclude_border_px=ice_exclude_border_px)
        elif feature == FEATURE_CREASE_FILL:
            # Filled blue crease -> its outline (the crease line we sample the arc of).
            arr = build_boundary_field(mask, exclude_border_px=0)
        elif feature in centerline_features and feature == FEATURE_FACEOFF_DOT:
            arr = build_centroid_field(mask)
        elif feature in centerline_features and feature in _LINE_FIELD_FEATURES:
            arr = build_skeleton_field(mask)
        else:
            arr = build_distance_field(mask)
        fields[feature] = torch.as_tensor(arr, dtype=dtype, device=device)
    usable = torch.as_tensor(usable_weight_map(occluder_mask), dtype=dtype, device=device)
    return FrameFields(width=int(width), height=int(height), fields=fields, usable=usable)


def recommended_extra_features(
    feature_masks: Mapping[str, np.ndarray],
    *,
    include_board_top_fallback: bool = False,
) -> tuple[str, ...]:
    """The validated opt-in feature policy for a frame's evidence.

    From a 32-frame combination sweep
    (``data/solver_feature_combo_sweep_v001.json``): goal line + goal posts help
    broadly (mean -9.7px, 1 small regression >5px), so they are always on.

    ``board_top`` duplicates the kickplate's 3D boards constraint: net-harmful
    when kickplate evidence exists, but it rescued the one SAM-missed-kickplate
    frame by -124px. The feature-seg student predicts the kickplate on that very
    frame, so with model-sourced features the fallback has no role and stays off
    by default; ``include_board_top_fallback=True`` re-enables it for
    SAM-sourced features with no kickplate evidence (that guarded policy scored
    best on the sweep, mean -11.4px).
    """
    from deephockeyvision.rink.features import FEATURE_GOAL_POST, FEATURE_RED_GOAL_LINE

    extras = [FEATURE_RED_GOAL_LINE, FEATURE_GOAL_POST]
    if include_board_top_fallback:
        kickplate = np.asarray(feature_masks.get(FEATURE_KICKPLATE, np.zeros(1)), dtype=bool)
        if not kickplate.any():
            extras.append(FEATURE_BOARD_TOP)
    return tuple(extras)


def _optional_feature_fields(feature: str, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(coarse, fine) distance fields for one opt-in solver feature.

    ``board_top`` masks are already a thin top-edge band, so both stages target
    the skeleton; the goal line / posts use the usual wide-capture-then-centerline
    annealing.
    """
    if feature == FEATURE_BOARD_TOP:
        skeleton = build_skeleton_field(mask)
        return skeleton, skeleton
    return build_distance_field(mask), build_skeleton_field(mask)


_EMPTY_TENSOR_CACHE: dict[tuple[int, int, torch.dtype, str], torch.Tensor] = {}


def _empty_field_tensor(height: int, width: int, dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    key = (int(height), int(width), dtype, str(torch.device(device)))
    cached = _EMPTY_TENSOR_CACHE.get(key)
    if cached is None:
        cached = torch.full((int(height), int(width)), float(max(height, width)), dtype=dtype, device=device)
        if len(_EMPTY_TENSOR_CACHE) < 16:
            _EMPTY_TENSOR_CACHE[key] = cached
    return cached


def _build_frame_input_fast(
    *,
    feature_masks: Mapping[str, np.ndarray],
    occluder_mask: np.ndarray | None,
    prior_h: np.ndarray,
    width: int,
    height: int,
    init_fov_deg: float,
    device: torch.device | str,
    geometry: Mapping | None,
    centerline_features: frozenset[str] | None,
    dtype: torch.dtype,
    clip_id: str | None,
    frame_index: int | None,
    video_time_sec: float | None,
    extra_features: Sequence[str],
    init_lookat: tuple[tuple[float, float, float], tuple[float, float], float] | None,
) -> FrameInput:
    """Fast exact ``build_frame_input``: lazy coarse fields + zero-copy contiguous fine slab."""
    dev = torch.device(device)
    is_cpu_f32 = dev.type == "cpu" and dtype == torch.float32
    centerline = centerline_features or frozenset()
    if occluder_mask is None:
        usable_np = np.ones((height, width), dtype=np.float32)
    else:
        usable_np = usable_weight_map(occluder_mask, fast=True)
    usable_t = torch.from_numpy(usable_np) if is_cpu_f32 else torch.as_tensor(usable_np, dtype=dtype, device=dev)

    # Validate extra features and inspect nonempty masks once.
    focus_masks: dict[str, np.ndarray | None] = {}
    evidence: set[str] = set()
    for feature in FOCUS_FEATURES:
        raw = feature_masks.get(feature)
        if raw is None:
            focus_masks[feature] = None
            continue
        m = np.asarray(raw, dtype=bool)
        if m.any():
            focus_masks[feature] = m
            evidence.add(feature)
        else:
            focus_masks[feature] = None

    extra_masks: list[tuple[str, np.ndarray]] = []
    for feature in extra_features:
        if feature not in OPTIONAL_FEATURES:
            raise ValueError(f"Unknown extra feature: {feature!r} (expected one of {OPTIONAL_FEATURES})")
        raw = feature_masks.get(feature)
        if raw is None:
            continue
        m = np.asarray(raw, dtype=bool)
        if m.any():
            extra_masks.append((feature, m))
            evidence.add(feature)

    # Allocate ONE contiguous [F_nonempty, H, W] float32 slab for fine fields on CPU
    # so distanceTransform writes directly into it and the solver reads it with 0 copy!
    nonempty_order = [f for f in FOCUS_FEATURES if focus_masks[f] is not None] + [f for f, _ in extra_masks]
    slab = np.empty((len(nonempty_order), height, width), dtype=np.float32) if (is_cpu_f32 and nonempty_order) else None
    slab_idx = {f: i for i, f in enumerate(nonempty_order)} if slab is not None else None

    coarse_dict = LazyFieldDict()
    fine_dict: dict[str, torch.Tensor] | None = {} if centerline else None
    empty_t = _empty_field_tensor(height, width, dtype, dev)

    def _make_lazy_dist(mask_arr: np.ndarray):
        def _factory() -> torch.Tensor:
            arr = build_distance_field(mask_arr, fast=True)
            return torch.from_numpy(arr) if is_cpu_f32 else torch.as_tensor(arr, dtype=dtype, device=dev)
        return _factory

    for feature in FOCUS_FEATURES:
        m = focus_masks[feature]
        if m is None:
            coarse_dict[feature] = empty_t
            if fine_dict is not None:
                fine_dict[feature] = empty_t
            continue

        dst_arr = slab[slab_idx[feature]] if slab is not None else None
        is_centerline = feature in centerline and (
            feature == FEATURE_FACEOFF_DOT or feature in _LINE_FIELD_FEATURES
        )
        if is_centerline:
            # Fine target (centroid / skeleton) goes directly into the contiguous fine slab;
            # coarse filled-mask field is LAZY so warm-solved frames (~85%) never build it!
            if feature == FEATURE_FACEOFF_DOT:
                arr = build_centroid_field(m, fast=True, dst=dst_arr)
            else:
                arr = build_skeleton_field(m, fast=True, dst=dst_arr)
            t_fine = torch.from_numpy(arr) if is_cpu_f32 else torch.as_tensor(arr, dtype=dtype, device=dev)
            assert fine_dict is not None
            fine_dict[feature] = t_fine
            coarse_dict.set_lazy(feature, _make_lazy_dist(m))
        else:
            if feature == FEATURE_ICE_SURFACE:
                arr = build_boundary_field(m, exclude_border_px=3, fast=True, dst=dst_arr)
            elif feature == FEATURE_CREASE_FILL:
                arr = build_boundary_field(m, exclude_border_px=0, fast=True, dst=dst_arr)
            else:
                arr = build_distance_field(m, fast=True, dst=dst_arr)
            t = torch.from_numpy(arr) if is_cpu_f32 else torch.as_tensor(arr, dtype=dtype, device=dev)
            coarse_dict[feature] = t
            if fine_dict is not None:
                fine_dict[feature] = t

    prims_np = focus_primitives(prior_h, geometry=geometry)
    primitives = {k: torch.as_tensor(v, dtype=dtype, device=dev) for k, v in prims_np.items()}

    for feature, m in extra_masks:
        world = optional_feature_primitive(feature, prior_h, geometry=geometry, feature_mask=m)
        primitives[feature] = torch.as_tensor(world, dtype=dtype, device=dev)
        dst_arr = slab[slab_idx[feature]] if slab is not None else None
        if feature == FEATURE_BOARD_TOP:
            arr = build_skeleton_field(m, fast=True, dst=dst_arr)
            t_skel = torch.from_numpy(arr) if is_cpu_f32 else torch.as_tensor(arr, dtype=dtype, device=dev)
            coarse_dict[feature] = t_skel
            if fine_dict is not None:
                fine_dict[feature] = t_skel
        else:
            if fine_dict is not None:
                arr = build_skeleton_field(m, fast=True, dst=dst_arr)
                fine_dict[feature] = torch.from_numpy(arr) if is_cpu_f32 else torch.as_tensor(arr, dtype=dtype, device=dev)
                coarse_dict.set_lazy(feature, _make_lazy_dist(m))
            else:
                arr = build_distance_field(m, fast=True, dst=dst_arr)
                coarse_dict[feature] = torch.from_numpy(arr) if is_cpu_f32 else torch.as_tensor(arr, dtype=dtype, device=dev)

    fields = FrameFields(
        width=int(width),
        height=int(height),
        fields=coarse_dict,
        usable=usable_t,
        _contig_buf=slab if fine_dict is None else None,
        _contig_index=slab_idx if fine_dict is None else None,
    )
    fields_fine = (
        FrameFields(
            width=int(width),
            height=int(height),
            fields=fine_dict,
            usable=usable_t,
            _contig_buf=slab,
            _contig_index=slab_idx,
        )
        if fine_dict is not None
        else None
    )
    has_evidence = frozenset(evidence)
    if init_lookat is not None:
        center, target, fov = (tuple(init_lookat[0]), tuple(init_lookat[1]), float(init_lookat[2]))
    else:
        center, target, fov, _err = fit_lookat_camera(
            prior_h, width, height, fov_hint_deg=float(init_fov_deg), geometry=geometry
        )
    return FrameInput(
        width=int(width),
        height=int(height),
        fields=fields,
        primitives=primitives,
        has_evidence=has_evidence,
        init_center=center,
        init_target_xy=target,
        init_fov_deg=fov,
        prior_homography=prior_h,
        fields_fine=fields_fine,
        clip_id=clip_id,
        frame_index=frame_index,
        video_time_sec=video_time_sec,
    )


def build_frame_input(
    *,
    feature_masks: Mapping[str, np.ndarray],
    occluder_mask: np.ndarray | None,
    prior_homography: np.ndarray,
    width: int,
    height: int,
    init_fov_deg: float,
    device: torch.device | str = "cpu",
    geometry: Mapping | None = None,
    centerline_features: frozenset[str] | None = DEFAULT_CENTERLINE_FEATURES,
    dtype: torch.dtype = torch.float32,
    clip_id: str | None = None,
    frame_index: int | None = None,
    video_time_sec: float | None = None,
    extra_features: Sequence[str] = (),
    init_lookat: tuple[tuple[float, float, float], tuple[float, float], float] | None = None,
    fast: bool | None = None,
) -> FrameInput:
    """Assemble a :class:`FrameInput` from in-memory masks + a prior homography.

    ``extra_features`` opts in :data:`OPTIONAL_FEATURES` entries (goal line,
    goal posts, board top): each one with a nonempty mask in ``feature_masks``
    gets a primitive + distance fields and joins ``has_evidence``. The default
    solve (no extras) is unchanged.

    ``init_lookat`` supplies ``(center, target_xy, fov_deg)`` directly when the
    caller already knows the metric camera behind ``prior_homography`` (the
    production pose-head path builds the prior FROM those values), skipping the
    scipy re-fit that would only recover them again.
    """
    prior_h = np.asarray(prior_homography, dtype=float)
    if fast_sam_camera_enabled(fast):
        return _build_frame_input_fast(
            feature_masks=feature_masks,
            occluder_mask=occluder_mask,
            prior_h=prior_h,
            width=width,
            height=height,
            init_fov_deg=init_fov_deg,
            device=device,
            geometry=geometry,
            centerline_features=centerline_features,
            dtype=dtype,
            clip_id=clip_id,
            frame_index=frame_index,
            video_time_sec=video_time_sec,
            extra_features=extra_features,
            init_lookat=init_lookat,
        )
    # Filled-mask fields serve the coarse stages AND every non-centerline fine
    # target, so they are built ONCE and shared; the fine variant only swaps in
    # the centroid/skeleton fields for the few features that use them.
    fields = build_frame_fields(feature_masks, occluder_mask, device=device, centerline_features=frozenset(), dtype=dtype)
    fields_fine = None
    if centerline_features:
        fine_dict = dict(fields.fields)
        for feature in centerline_features:
            mask = np.asarray(feature_masks.get(feature, np.zeros((height, width), bool)), dtype=bool)
            if feature == FEATURE_FACEOFF_DOT:
                fine_dict[feature] = torch.as_tensor(build_centroid_field(mask), dtype=dtype, device=device)
            elif feature in _LINE_FIELD_FEATURES:
                fine_dict[feature] = torch.as_tensor(build_skeleton_field(mask), dtype=dtype, device=device)
        fields_fine = FrameFields(width=fields.width, height=fields.height, fields=fine_dict, usable=fields.usable)
    prims_np = focus_primitives(prior_h, geometry=geometry)
    primitives = {k: torch.as_tensor(v, dtype=dtype, device=device) for k, v in prims_np.items()}
    evidence = {f for f in FOCUS_FEATURES if np.asarray(feature_masks.get(f, np.zeros(1)), bool).any()}
    for feature in extra_features:
        if feature not in OPTIONAL_FEATURES:
            raise ValueError(f"Unknown extra feature: {feature!r} (expected one of {OPTIONAL_FEATURES})")
        mask = np.asarray(feature_masks.get(feature, np.zeros((height, width), bool)), dtype=bool)
        if not mask.any():
            continue
        world = optional_feature_primitive(feature, prior_h, geometry=geometry, feature_mask=mask)
        primitives[feature] = torch.as_tensor(world, dtype=dtype, device=device)
        coarse, fine = _optional_feature_fields(feature, mask)
        fields.fields[feature] = torch.as_tensor(coarse, dtype=dtype, device=device)
        if fields_fine is not None:
            fields_fine.fields[feature] = torch.as_tensor(fine, dtype=dtype, device=device)
        evidence.add(feature)
    has_evidence = frozenset(evidence)
    if init_lookat is not None:
        center, target, fov = (tuple(init_lookat[0]), tuple(init_lookat[1]), float(init_lookat[2]))
    else:
        center, target, fov, _err = fit_lookat_camera(
            prior_h, width, height, fov_hint_deg=float(init_fov_deg), geometry=geometry
        )
    return FrameInput(
        width=int(width),
        height=int(height),
        fields=fields,
        primitives=primitives,
        has_evidence=has_evidence,
        init_center=center,
        init_target_xy=target,
        init_fov_deg=fov,
        prior_homography=prior_h,
        fields_fine=fields_fine,
        clip_id=clip_id,
        frame_index=frame_index,
        video_time_sec=video_time_sec,
    )


# --- on-disk filtered SAM frames --------------------------------------------


@dataclass
class FrameSample:
    """Raw per-frame inputs loaded from a filtered SAM label root."""

    clip_id: str
    frame_index: int | None
    video_time_sec: float | None
    width: int
    height: int
    image_path: str | None
    prior_homography: np.ndarray
    prior_fov_deg: float
    feature_masks: dict[str, np.ndarray]
    occluder_mask: np.ndarray

    def to_input(
        self,
        *,
        device: torch.device | str = "cpu",
        geometry: Mapping | None = None,
        centerline_features: frozenset[str] | None = DEFAULT_CENTERLINE_FEATURES,
        extra_features: Sequence[str] = (),
    ) -> FrameInput:
        return build_frame_input(
            feature_masks=self.feature_masks,
            occluder_mask=self.occluder_mask,
            prior_homography=self.prior_homography,
            width=self.width,
            height=self.height,
            init_fov_deg=self.prior_fov_deg,
            device=device,
            geometry=geometry,
            centerline_features=centerline_features,
            clip_id=self.clip_id,
            frame_index=self.frame_index,
            video_time_sec=self.video_time_sec,
            extra_features=extra_features,
        )


def _load_feature_masks(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as npz:
        names = [str(n) for n in npz["feature_names"]]
        masks = npz["masks"]
    return {name: masks[i].astype(bool) for i, name in enumerate(names)}


def _decode_occluders(feature_json_path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Union of SAM ``person`` / ``hockey stick`` masks for this frame."""
    occ = np.zeros(shape, dtype=bool)
    feature_json = read_json(feature_json_path)
    sam_path = feature_json.get("source_sam_path")
    if not sam_path or not Path(sam_path).exists():
        return occ
    sam_root = Path(sam_path).parents[2]
    sam_json = read_json(sam_path)
    for record in sam_json.get("masks") or []:
        if str(record.get("text") or "").strip() not in OCCLUDER_PROMPTS:
            continue
        try:
            mask = decode_sam_mask_record(sam_json, record, sam_root)
        except (ValueError, KeyError, OSError):
            continue
        if mask.shape == shape:
            occ |= mask
    return occ


def load_frame_sample(label_path: str | Path) -> FrameSample:
    """Load one filtered SAM frame (masks + occluders + prior) from disk."""
    label_path = Path(label_path)
    label = read_json(label_path)
    clip_dir = label_path.parent.parent
    block = label.get("sam_feature_filter") or {}
    npz_rel = block.get("feature_mask_npz_path")
    json_rel = block.get("feature_sidecar_path")
    if not npz_rel or not json_rel:
        raise ValueError(f"{label_path} is missing sam_feature_filter sidecar paths")
    width = int(label["image_width"])
    height = int(label["image_height"])
    feature_masks = _load_feature_masks(clip_dir / npz_rel)
    occluder_mask = _decode_occluders(clip_dir / json_rel, (height, width))
    camera = label.get("camera") or {}
    fov = camera.get("fov_deg")
    return FrameSample(
        clip_id=str(label.get("clip_id") or clip_dir.name),
        frame_index=label.get("frame_index"),
        video_time_sec=label.get("video_time_sec"),
        width=width,
        height=height,
        image_path=label.get("image_path"),
        prior_homography=np.asarray(label["homography_rink_to_image"], dtype=float),
        prior_fov_deg=float(fov) if fov else _DEFAULT_FOV_DEG,
        feature_masks=feature_masks,
        occluder_mask=occluder_mask,
    )


def discover_clip_label_paths(features_root: str | Path, clip_id: str) -> list[Path]:
    """All filtered frame-label JSONs for one clip, time-ordered."""
    frames_dir = Path(features_root) / clip_id / "frames"
    paths = sorted(frames_dir.glob("*.json")) if frames_dir.exists() else []
    return paths


def recover_center_init(samples: Sequence[FrameSample], width: int, height: int) -> tuple[float, float, float]:
    """Robust shared camera center (inches) from the frames' prior homographies."""
    centers = []
    for sample in samples:
        try:
            pose = decompose_plane_homography(sample.prior_homography, sample.prior_fov_deg, width, height)
        except np.linalg.LinAlgError:
            continue
        centers.append(pose.center_inches)
    if not centers:
        raise ValueError("Could not recover any camera center from the priors")
    return robust_mean_center(centers)
