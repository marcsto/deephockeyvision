"""Inference for the feature-seg student + bridge to the camera solver.

``predict_frame`` runs the model on one broadcast frame and returns per-feature
masks + the coarse pose. ``build_solver_input`` turns that into the
``rink.sam_camera`` solver's :class:`FrameInput`, synthesizing the prior
homography from the pose head -- i.e. the runtime path that replaces
``SAM -> sam_feature_filter`` and the template matcher:

    frame -> RinkFeatureSegNet -> {masks, pose} -> sam_camera solver -> camera

The shared mount ``center`` is a per-shot constant (the solver bundle refines
it). Pass a canonical NHL hard-cam center, or recover one per shot; the pose
head only needs to land the solver in its coarse capture basin.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.feature_seg.model import IMAGENET_MEAN, IMAGENET_STD, load_model
from deephockeyvision.rink.feature_seg.spec import FEATURE_NAMES, denormalize_pose
from deephockeyvision.device import default_device, pascal_native_fp32_enabled

# Native training resolution.
TRAIN_W, TRAIN_H = 1280, 720
_MEAN = np.asarray(IMAGENET_MEAN, np.float32).reshape(3, 1, 1)
_STD = np.asarray(IMAGENET_STD, np.float32).reshape(3, 1, 1)

# Fast-path switch (promoted 2026-12-12, Tier A auto-promote;
# HOCKEYVISION_FAST_FEATURE_SEG=0 rolls back to legacy bf16 + full-frame CCL).
DEFAULT_FAST_INFER = True
_FAST_INFER_ENV = "HOCKEYVISION_FAST_FEATURE_SEG"
_NORM_TENSOR_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def fast_infer_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether fast feature-seg inference optimizations are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_INFER_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_INFER)


def select_autocast_dtype(device: str, *, fast: bool | None = None) -> tuple[torch.dtype, bool]:
    """Select ``(dtype, enabled)`` for ``torch.autocast`` on ``device``.

    When ``fast`` is disabled, preserves the legacy ``bfloat16`` path on all
    accelerators. When ``fast`` is enabled:
    - CUDA SM >= 7.0 (Volta/Turing/Ampere/Ada/Blackwell): ``float16`` (faster
      than ``bfloat16`` on HRNet convs and closer to fp32).
    - CUDA SM < 7.0 (Pascal, 1/64 fp16 throughput): ``bfloat16`` (matches fp32
      speed while avoiding fp16 slowdown).
    - Apple Silicon ``mps``: ``float16`` (native fast fp16 path).
    - ``cpu``: disabled (``float32``).
    """
    dev_type = str(device).split(":")[0]
    if dev_type == "cpu":
        return torch.float32, False
    if not fast_infer_enabled(fast):
        return torch.bfloat16, True
    if dev_type == "cuda":
        try:
            major, _minor = torch.cuda.get_device_capability(torch.device(device))
            if major >= 7:
                return torch.float16, True
            if pascal_native_fp32_enabled():
                return torch.float32, False
            return torch.bfloat16, True
        except Exception:  # noqa: BLE001 — fallback when mocked or no CUDA query
            if pascal_native_fp32_enabled():
                return torch.float32, False
            if hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
                return torch.float16, True
            return torch.float16, True
    if dev_type == "mps":
        return torch.float16, True
    return torch.bfloat16, True


def _norm_tensors(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _NORM_TENSOR_CACHE.get(key)
    if cached is None:
        mean = torch.as_tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std = torch.as_tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        cached = (mean, std)
        _NORM_TENSOR_CACHE[key] = cached
    return cached


# Drop per-feature connected components smaller than this fraction of the
# feature's largest component. The model (unlike sam_feature_filter) has no
# prior-gating, so its raw masks carry small spurious blobs; those become false
# attractors in the solver's chamfer (esp. for the multi-ring faceoff_circle)
# and tip sparse-frame solves into wrong basins.
DEFAULT_MIN_COMPONENT_FRAC = 0.15


def clean_masks(
    masks: dict,
    *,
    min_frac: float = DEFAULT_MIN_COMPONENT_FRAC,
    fast: bool | None = None,
) -> dict:
    """Drop spurious small components per feature (the model's analog of the SAM
    filter's prior-gating). Keeps components >= ``min_frac`` of that feature's
    largest component."""
    use_fast = fast_infer_enabled(fast)
    out = {}
    for name, mask in masks.items():
        m = np.asarray(mask, dtype=bool)
        if use_fast:
            rows = m.any(axis=1)
            if not rows.any():
                out[name] = m
                continue
            r_idx = np.flatnonzero(rows)
            y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
            c_idx = np.flatnonzero(m[y0:y1].any(axis=0))
            x0, x1 = int(c_idx[0]), int(c_idx[-1]) + 1
            sub = np.ascontiguousarray(m[y0:y1, x0:x1]).view(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
                sub, connectivity=8, ltype=cv2.CV_16U, ccltype=cv2.CCL_BBDT
            )
            if n >= 65535:
                n, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
            if n <= 2:
                out[name] = m
                continue
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_area = int(areas.max())
            keep_mask = areas >= (min_frac * max_area)
            if keep_mask.all() or not keep_mask.any():
                out[name] = m
                continue
            kept_ids = np.flatnonzero(keep_mask) + 1
            res = np.zeros_like(m)
            if len(kept_ids) == 1:
                res[y0:y1, x0:x1] = labels == int(kept_ids[0])
            else:
                lut = np.zeros(n, dtype=bool)
                lut[kept_ids] = True
                res[y0:y1, x0:x1] = lut[labels]
            out[name] = res
            continue

        if not m.any():
            out[name] = m
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n <= 2:  # background + 1 component
            out[name] = m
            continue
        max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_frac * max_area]
        if keep:
            lut = np.zeros(n, dtype=bool)
            lut[keep] = True
            out[name] = lut[labels]
        else:
            out[name] = m
    return out


def canonical_center_inches() -> tuple[float, float, float]:
    """A reasonable default broadcast hard-cam mount (centre ice, far side, elevated).

    In the project's negative-z look-at branch: above the ice is negative z, and
    the far long board is at +y. Tune per arena; the solver bundle refines it.
    """
    geom = t_config.rink_geometry()
    return (float(geom["length"]) / 2.0, float(geom["width"]) + 900.0, -520.0)


@torch.no_grad()
def predict_frames(
    model,
    images_bgr: list[np.ndarray],
    *,
    device: str | None = None,
    thr: float = 0.5,
    clean: bool = True,
    return_prob: bool = False,
    sub_batch: int = 4,
) -> list[dict]:
    """Batched :func:`predict_frame`: one forward pass per ``sub_batch`` frames.

    The single-frame path is GPU-launch-bound (HRNet is ~440 small convs), so
    batching frames through one forward amortizes the launch cost. ``sub_batch``
    caps the activation working set: batch 8 reserves ~4.8 GB/process, which
    with 10+ solver workers sharing one card crosses the ~80% WDDM VRAM cliff
    (6x slowdown); batch 4 is ~2.4 GB at nearly the same amortization (25 vs 15
    ms/frame). Preprocessing (normalize) and postprocessing (sigmoid +
    threshold) run on the GPU; only the boolean masks come back. Returns one
    ``predict_frame``-shaped dict per input frame (without ``"prob"`` unless
    ``return_prob``, sparing the K x C float transfer).
    """
    device = device or default_device()
    if not images_bgr:
        return []
    if sub_batch and len(images_bgr) > sub_batch:
        out: list[dict] = []
        for s in range(0, len(images_bgr), sub_batch):
            out.extend(
                predict_frames(
                    model,
                    images_bgr[s : s + sub_batch],
                    device=device,
                    thr=thr,
                    clean=clean,
                    return_prob=return_prob,
                    sub_batch=0,
                )
            )
        return out
    model.eval()
    h0, w0 = images_bgr[0].shape[:2]
    dev_type = str(device).split(":")[0]
    if dev_type != "cpu" and (h0, w0) != (TRAIN_H, TRAIN_W):
        batch_np = np.empty((len(images_bgr), h0, w0, 3), dtype=np.uint8)
        for i, img in enumerate(images_bgr):
            if img.shape[:2] != (h0, w0):
                raise ValueError("predict_frames requires equally-sized frames")
            batch_np[i] = img
        x = torch.from_numpy(batch_np).to(device)
        x = x.flip(-1).permute(0, 3, 1, 2).float().div_(255.0)
        x = torch.nn.functional.interpolate(x, size=(TRAIN_H, TRAIN_W), mode="bilinear", align_corners=False)
    else:
        batch_np = np.empty((len(images_bgr), TRAIN_H, TRAIN_W, 3), dtype=np.uint8)
        for i, img in enumerate(images_bgr):
            if img.shape[:2] != (h0, w0):
                raise ValueError("predict_frames requires equally-sized frames")
            if (h0, w0) != (TRAIN_H, TRAIN_W):
                batch_np[i] = cv2.resize(img, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_LINEAR)
            else:
                batch_np[i] = img
        x = torch.from_numpy(batch_np).to(device)
        # BGR -> RGB, HWC -> CHW, [0,1] normalize with the ImageNet stats -- the same
        # arithmetic the single-frame path does on CPU, moved to the GPU.
        x = x.flip(-1).permute(0, 3, 1, 2).float().div_(255.0)
    mean, std = _norm_tensors(x.device)
    x = (x - mean) / std
    use_fast = fast_infer_enabled()
    amp_dtype, amp_enabled = select_autocast_dtype(device, fast=use_fast)
    with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
        out = model(x)
    pose_np = out["pose"].float().cpu().numpy()
    native = (h0, w0) == (TRAIN_H, TRAIN_W)
    if native and not return_prob:
        # sigmoid(x) > 0.5 <=> x > 0: threshold on-device, transfer bools only.
        raw_logits = out["feature_logits"]
        if use_fast and thr == 0.5:
            masks_np = (raw_logits > 0.0).cpu().numpy()
        else:
            logits = raw_logits.float()
            masks_np = (logits > 0.0 if thr == 0.5 else torch.sigmoid(logits) > thr).cpu().numpy()
        prob_np = None
    elif not return_prob:
        # Resize probabilities on-device and transfer bools only to avoid heavy
        # float32 GPU->CPU transfers and serial CPU resizing for non-native sizes.
        logits = out["feature_logits"].float()
        prob_resized = torch.nn.functional.interpolate(
            torch.sigmoid(logits), size=(h0, w0), mode="bilinear", align_corners=False
        )
        masks_np = (prob_resized > thr).cpu().numpy()
        prob_np = None
    else:
        # When float probabilities are explicitly requested, return native probs.
        logits = out["feature_logits"].float()
        prob_np = torch.sigmoid(logits).cpu().numpy()
        masks_np = None

    names = FEATURE_NAMES[: (masks_np if masks_np is not None else prob_np).shape[1]]
    results = []
    for i in range(len(images_bgr)):
        masks = {}
        for c, name in enumerate(names):
            if masks_np is not None:
                masks[name] = masks_np[i, c]
            else:
                m = prob_np[i, c]
                if not native:
                    m = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR)
                masks[name] = m > thr
        if clean:
            masks = clean_masks(masks)
        tx, ty, fov = denormalize_pose(pose_np[i])
        rec = {
            "masks": masks,
            "feature_names": list(names),
            "pose": (float(tx), float(ty), float(fov)),
            "width": w0,
            "height": h0,
        }
        if return_prob:
            rec["prob"] = prob_np[i]
        results.append(rec)
    return results


@torch.no_grad()
def predict_frame(model, image_bgr: np.ndarray, *, device: str | None = None, thr: float = 0.5, clean: bool = True) -> dict:
    """Predict the feature masks + pose for one BGR frame (any size).

    The number of channels is taken from the model's own output, so this runs
    both the 7-channel v1 model and the 9-channel v2 model (which adds
    ``red_goal_line`` + ``goal_post``); ``masks`` is keyed by the first N
    :data:`FEATURE_NAMES`, which share a prefix order across versions.

    ``clean`` drops spurious small mask components (see :func:`clean_masks`)
    before returning; on by default since the solver needs gated evidence.
    """
    device = device or default_device()
    h0, w0 = image_bgr.shape[:2]
    resized = cv2.resize(image_bgr, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
    x = torch.from_numpy((rgb - _MEAN) / _STD)[None].to(device)
    model.eval()
    amp_dtype, amp_enabled = select_autocast_dtype(device)
    with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_enabled):
        out = model(x)
    prob = torch.sigmoid(out["feature_logits"].float())[0].cpu().numpy()  # [C, TRAIN_H, TRAIN_W]
    pose_n = out["pose"].float()[0].cpu().numpy()
    tx, ty, fov = denormalize_pose(pose_n)

    # Resize masks back to the source resolution. Bound the name list by the
    # model's channel count so v1 (7ch) and v2 (9ch) checkpoints both work.
    names = FEATURE_NAMES[: prob.shape[0]]
    masks = {}
    for i, name in enumerate(names):
        m = cv2.resize(prob[i], (w0, h0), interpolation=cv2.INTER_LINEAR)
        masks[name] = m > thr
    if clean:
        masks = clean_masks(masks)
    return {
        "masks": masks,
        "prob": prob,
        "feature_names": list(names),
        "pose": (float(tx), float(ty), float(fov)),
        "width": w0,
        "height": h0,
    }


def pose_to_prior_homography(pose: tuple[float, float, float], center, width: int, height: int) -> np.ndarray:
    """Synthesize a rink->image prior homography from the pose head + a center."""
    from deephockeyvision.rink.projection import look_at_homography

    tx, ty, fov = pose
    return look_at_homography(tuple(center), (tx, ty), float(fov), width, height)


def build_solver_input(
    prediction: dict,
    *,
    center_inches: tuple[float, float, float] | None = None,
    occluder_mask: np.ndarray | None = None,
):
    """Bridge a prediction to a ``rink.sam_camera`` solver :class:`FrameInput`.

    ``occluder_mask`` (e.g. from the person detector) is optional; without it the
    solver simply trusts all predicted evidence.
    """
    from deephockeyvision.rink.sam_camera.dataset import build_frame_input, recommended_extra_features

    center = center_inches or canonical_center_inches()
    w, h = prediction["width"], prediction["height"]
    tx, ty, fov = prediction["pose"]
    prior_h = pose_to_prior_homography(prediction["pose"], center, w, h)
    masks = dict(prediction["masks"])
    if occluder_mask is None:
        occluder_mask = np.zeros((h, w), dtype=bool)
    # Feed the model's opt-in end-zone channels (goal line / goal posts) to the
    # solver. A 7-channel v1 model has no such masks, so this is a no-op there
    # (build_frame_input skips empty/absent extras).
    return build_frame_input(
        feature_masks=masks,
        occluder_mask=occluder_mask,
        prior_homography=prior_h,
        width=w,
        height=h,
        init_fov_deg=fov,
        extra_features=recommended_extra_features(masks),
        # The prior homography was synthesized FROM this exact look-at camera two
        # lines up, so hand the solver those values instead of scipy-refitting
        # the homography to recover them.
        init_lookat=((float(center[0]), float(center[1]), float(center[2])), (float(tx), float(ty)), float(fov)),
    )


def load(path: str | Path, device: str | None = None):
    device = device or default_device()
    return load_model(path, device=device, pretrained=False)
