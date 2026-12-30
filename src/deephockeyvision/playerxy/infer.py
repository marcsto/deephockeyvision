"""Batch inference for the XY point net.

``predict_records`` runs the net over label-style records (anything with
``bbox``, ``foot_uv``, ``image_path``/image, ``px_per_ft``) and returns, per
record, the corrected image point ``point_uv = foot_uv + Δ·bbox_h`` plus
per-axis σ in pixels. Projection to rink XY stays with the caller's camera —
by design the model's output is a pixel.

The production integration (rink_pipeline: crops from live frames instead of
records) lands in P3; this API is what the eval harness and the audit overlay
use meanwhile.
"""

from __future__ import annotations

import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from deephockeyvision.playerxy.dataset import XyCropDataset, XyDatasetConfig
from deephockeyvision.playerxy.geometry import FrameGeometryContext, SCALAR_VERSION_V1, SCALAR_VERSION_V2
from deephockeyvision.playerxy.model import XyPointNet, load_checkpoint
from deephockeyvision.device import default_device

# Fixed-size CUDA padding for XyPointRefiner (promoted 2026-12-12, Tier A
# auto-promote; HOCKEYVISION_XY_FIXED_BATCH=0 rolls back). Avoids per-shape
# cuDNN plan stalls on dynamic crop counts while keeping outputs within ~5e-5
# bbox-height units.
DEFAULT_FIXED_PAD_BATCH = True
_FIXED_PAD_ENV = "HOCKEYVISION_XY_FIXED_BATCH"
DEFAULT_PAD_CHUNK_SIZE = 256


def fixed_pad_batch_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FIXED_PAD_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FIXED_PAD_BATCH)


@torch.no_grad()
def predict_records(
    model: XyPointNet,
    records: list[dict],
    *,
    device: str | None = None,
    batch_size: int = 256,
    num_workers: int = 4,
    cfg: XyDatasetConfig | None = None,
) -> list[dict]:
    """Predictions aligned to the *usable* subset of ``records`` (returned rows carry the record)."""
    device = device or default_device()
    model_scalar_version = str(getattr(model, "scalar_version", SCALAR_VERSION_V1))
    if cfg is None:
        cfg = XyDatasetConfig(scalar_version=model_scalar_version)
    elif cfg.scalar_version != model_scalar_version:
        from dataclasses import replace

        cfg = replace(cfg, scalar_version=model_scalar_version)
    dataset = XyCropDataset(records, cfg, train=False)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    model.eval().to(device)
    out: list[dict] = []
    index = 0
    for batch in loader:
        prediction = model(batch["image"].to(device), batch["scalars"].to(device))
        delta = prediction["delta"].cpu().numpy()
        sigma = np.exp(prediction["log_sigma"].cpu().numpy())
        bbox_h = batch["bbox_height_px"].numpy()
        for row in range(delta.shape[0]):
            record = dataset.records[index]
            foot_u, foot_v = record["foot_uv"]
            out.append(
                {
                    "record": record,
                    "point_uv": [
                        float(foot_u + delta[row, 0] * bbox_h[row]),
                        float(foot_v + delta[row, 1] * bbox_h[row]),
                    ],
                    "sigma_px": [float(sigma[row, 0] * bbox_h[row]), float(sigma[row, 1] * bbox_h[row])],
                    "delta_norm": [float(delta[row, 0]), float(delta[row, 1])],
                }
            )
            index += 1
    return out


def load_model(checkpoint_path, *, device: str | None = None) -> XyPointNet:
    device = device or default_device()
    model, _ = load_checkpoint(checkpoint_path, device=device)
    return model


class XyPointRefiner:
    """Per-detection point refinement for the runtime pipeline.

    One batched forward per frame over the on-ice detections. Mutates each
    detection dict, adding ``u_model``/``v_model`` (the standard ice-point pixel)
    and ``sigma_px``. Inputs are built by the same `dataset` code the model
    trained on; the local ground scale is evaluated at the detection's
    footpoint (at training it was the labelled point — the difference is
    sub-percent, the two are inches apart on a smoothly varying scale).
    """

    def __init__(self, checkpoint_path, *, device: str | None = None, cfg: XyDatasetConfig | None = None):
        device = device or default_device()
        self.model, self.checkpoint_extra = load_checkpoint(checkpoint_path, device=device)
        self.device = device
        self.cfg = cfg or XyDatasetConfig()
        self._pad_img: torch.Tensor | None = None
        self._pad_scal: torch.Tensor | None = None
        self._pad_size: int = 0

    @torch.no_grad()
    def refine(
        self,
        frame_bgr: np.ndarray,
        dets: list[dict],
        h_rink_to_image: np.ndarray,
        h_image_to_rink: np.ndarray,
    ) -> None:
        prepared = self.prepare(frame_bgr, dets, h_rink_to_image, h_image_to_rink)
        if prepared is not None:
            images, scalars, eligible = prepared
            self.infer_prepared(images, scalars, eligible)

    def prepare(
        self,
        frame_bgr: np.ndarray,
        dets: list[dict],
        h_rink_to_image: np.ndarray,
        h_image_to_rink: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[dict]] | None:
        """CPU half of :meth:`refine`: crop tensors + scalars for eligible dets.

        Callers touching many frames (eval_e2e's one-decode pass) concatenate
        several frames' outputs and make ONE :meth:`infer_prepared` call —
        per-frame forwards on this tiny net are launch-bound, not compute-bound.
        Returns ``(images, scalars, eligible_dets)``, or ``None`` if no det
        clears ``min_bbox_height_px``.
        """
        from deephockeyvision.playerxy.dataset import build_input_tensor, build_scalars
        from deephockeyvision.rink.projection import ground_px_per_inch, image_to_rink

        img_h, img_w = frame_bgr.shape[:2]
        eligible = []
        for det in dets:
            x1, y1, x2, y2 = det["bbox"]
            if (y2 - y1) >= self.cfg.min_bbox_height_px:
                eligible.append(det)
        if not eligible:
            return None
        images, scalars = [], []
        scalar_version = str(getattr(self.model, "scalar_version", SCALAR_VERSION_V1))
        if scalar_version == SCALAR_VERSION_V2:
            geom_ctx = FrameGeometryContext(h_rink_to_image, h_image_to_rink, img_w, img_h)
            for det in eligible:
                images.append(build_input_tensor(frame_bgr, det["bbox"], self.cfg))
                scalars.append(geom_ctx.build_scalars_v2(det["bbox"], foot_uv=(det["u"], det["v"])))
        else:
            for det in eligible:
                foot_x, foot_y = image_to_rink(h_image_to_rink, det["u"], det["v"])
                px_per_ft = 12.0 * ground_px_per_inch(h_rink_to_image, foot_x, foot_y)
                images.append(build_input_tensor(frame_bgr, det["bbox"], self.cfg))
                scalars.append(build_scalars(det["bbox"], img_w, img_h, px_per_ft))
        return images, scalars, eligible

    @torch.no_grad()
    def infer_prepared(
        self,
        images: list[np.ndarray],
        scalars: list[np.ndarray],
        dets: list[dict],
        *,
        chunk_size: int = 512,
        pad_batch_size: int | None = None,
    ) -> None:
        """GPU half of :meth:`refine`: chunked batched forward over prepared inputs.

        Mutates each det (``u_model``/``v_model``/``sigma_px``), positionally
        aligned with ``images``/``scalars``. ``chunk_size`` bounds peak GPU memory
        when a whole clip's samples are batched at once. When ``pad_batch_size``
        is enabled on CUDA (via argument, ``HOCKEYVISION_XY_FIXED_BATCH``, or
        ``DEFAULT_FIXED_PAD_BATCH``), dynamic batches are zero-padded into a
        reusable fixed-shape device buffer so the depthwise backbone avoids
        per-shape cuDNN plan stalls.
        """
        if not dets:
            return
        use_pad = (
            str(self.device).startswith("cuda")
            and (
                (pad_batch_size is not None and pad_batch_size > 0)
                or (pad_batch_size is None and fixed_pad_batch_enabled())
            )
        )
        if use_pad:
            pad_n = int(pad_batch_size or DEFAULT_PAD_CHUNK_SIZE)
            step = pad_n
            sample_shape = images[0].shape
            scal_shape = scalars[0].shape
            if (
                self._pad_img is None
                or self._pad_scal is None
                or self._pad_size != pad_n
                or tuple(self._pad_img.shape[1:]) != sample_shape
                or tuple(self._pad_scal.shape[1:]) != scal_shape
            ):
                self._pad_img = torch.zeros(
                    (pad_n, *sample_shape), dtype=torch.float32, device=self.device
                )
                self._pad_scal = torch.zeros(
                    (pad_n, *scal_shape), dtype=torch.float32, device=self.device
                )
                self._pad_size = pad_n
            assert self._pad_img is not None and self._pad_scal is not None
            for start in range(0, len(dets), step):
                chunk_dets = dets[start : start + step]
                n = len(chunk_dets)
                img_np = np.stack(images[start : start + n])
                scal_np = np.stack(scalars[start : start + n])
                self._pad_img[:n].copy_(torch.from_numpy(img_np), non_blocking=False)
                self._pad_scal[:n].copy_(torch.from_numpy(scal_np), non_blocking=False)
                if n < pad_n:
                    self._pad_img[n:].zero_()
                    self._pad_scal[n:].zero_()
                prediction = self.model(self._pad_img, self._pad_scal)
                delta = prediction["delta"][:n].cpu().numpy()
                sigma = np.exp(prediction["log_sigma"][:n].cpu().numpy())
                for row, det in enumerate(chunk_dets):
                    bbox_h = det["bbox"][3] - det["bbox"][1]
                    det["u_model"] = float(det["u"] + delta[row, 0] * bbox_h)
                    det["v_model"] = float(det["v"] + delta[row, 1] * bbox_h)
                    det["sigma_px"] = [float(sigma[row, 0] * bbox_h), float(sigma[row, 1] * bbox_h)]
            return

        for start in range(0, len(dets), chunk_size):
            chunk_dets = dets[start : start + chunk_size]
            prediction = self.model(
                torch.from_numpy(np.stack(images[start : start + chunk_size])).to(self.device),
                torch.from_numpy(np.stack(scalars[start : start + chunk_size])).to(self.device),
            )
            delta = prediction["delta"].cpu().numpy()
            sigma = np.exp(prediction["log_sigma"].cpu().numpy())
            for row, det in enumerate(chunk_dets):
                bbox_h = det["bbox"][3] - det["bbox"][1]
                det["u_model"] = float(det["u"] + delta[row, 0] * bbox_h)
                det["v_model"] = float(det["v"] + delta[row, 1] * bbox_h)
                det["sigma_px"] = [float(sigma[row, 0] * bbox_h), float(sigma[row, 1] * bbox_h)]
