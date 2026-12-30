"""Measurement- and process-noise models for the rink-coordinate tracker.

Stage B (association) and Stage C (per-track smoothing) both need, per
detection, a measurement standard deviation *in rink inches* — the plane where
the tracking happens. A player's footpoint noise is roughly constant in pixels
but the metric error grows with distance from the camera: one pixel spans far
more ice at the far boards than near the camera. So the model is:

    sigma_in = (pixel footpoint noise) x (inches per pixel at that footpoint)
               x inflation for degraded boxes (border / bottom-clipped / low
               confidence / scrum overlap).

When the XY head has run, its learned per-detection ``sigma_px`` is the
pixel noise (already calibrated on held-out residuals); otherwise a base pixel
noise stands in. The local metric scale comes from the (smoothed) camera
homography's area Jacobian, so it needs no hand tuning.

The process-noise PSD ``q`` (how violently a skater may accelerate) is a single
default here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deephockeyvision.tracking.camera_geometry import apply_homography_points

# Hockey acceleration is violent (~15 ft/s^2 = 180 in/s^2 bursts). As a white-
# noise-acceleration PSD (in^2/s^3) that is ~sqrt(q) in/s of velocity change per
# second; 3e4 lets ~170 in/s through in a second..
DEFAULT_Q_IN2_S3 = 3.0e4

# Pixel std for raw YOLO footpoints (no learned sigma available at all) — the
# rink_track_rows / run_engine path. See MeasurementNoiseConfig.base_pixel_std.
RAW_ROWS_PIXEL_STD = 8.0


@dataclass(frozen=True)
class MeasurementNoiseConfig:
    # Footpoint pixel noise when no learned sigma is available. NOTE: on raw
    # detection rows (no learned sigma anywhere) 3 px is far too optimistic —
    # the sigma head itself measures ~10-30 px — and made the association gate
    # reject real continuations (the run_engine A/B collapse);
    # ``rink_track_rows`` overrides this to RAW_ROWS_PIXEL_STD. Batch payloads
    # carry the learned sigma on most detections, so the fallback there stays
    # tight (loosening it measurably worsened payload-path association).
    base_pixel_std: float = 3.0
    border_inflation: float = 3.0  # bbox clipped by the frame edge (biased footpoint)
    bottom_clip_inflation: float = 3.0  # implied metric height << plausible (foot cut off)
    low_conf_inflation: float = 2.0  # detector confidence below low_conf_ref
    low_conf_ref: float = 0.5
    overlap_inflation: float = 2.0  # box shares the frame with a close rival (scrum)
    min_sigma_in: float = 2.0  # a floor so a perfect near-camera box is not overtrusted
    max_sigma_in: float = 400.0
    # Bottom-clip test: a standing player's box is ~2.4x taller than wide; a box
    # markedly squatter than that has its feet cut off by the frame bottom.
    min_height_over_width: float = 1.4


def inches_per_pixel(h_image_to_rink: np.ndarray, u: float, v: float) -> float:
    """Isotropic metric scale at image point ``(u, v)``: inches of ice per pixel.

    ``sqrt`` of the area Jacobian of the image->rink map — one number that
    captures how much ice a pixel covers there (small near the camera, large at
    the far boards). Computed by finite differences on the homography.
    """
    h = np.asarray(h_image_to_rink, dtype=float)
    base = apply_homography_points(h, np.array([[u, v]]))[0]
    du = apply_homography_points(h, np.array([[u + 1.0, v]]))[0] - base
    dv = apply_homography_points(h, np.array([[u, v + 1.0]]))[0] - base
    area = abs(du[0] * dv[1] - du[1] * dv[0])  # |det J| = rink in^2 per image px^2
    return float(np.sqrt(area))


def _box_flags(det: dict, width: int, height: int, cfg: MeasurementNoiseConfig) -> tuple[bool, bool]:
    """(border, bottom_clipped) from the bbox and frame size."""
    x1, y1, x2, y2 = det["bbox"]
    border = bool(det.get("border")) or x1 <= 1.0 or y1 <= 1.0 or x2 >= width - 2.0 or y2 >= height - 2.0
    box_w = max(x2 - x1, 1e-6)
    box_h = max(y2 - y1, 1e-6)
    bottom_clipped = bool(det.get("bottom_clipped")) or (
        y2 >= height - 2.0 and box_h / box_w < cfg.min_height_over_width
    )
    return border, bottom_clipped


def measurement_sigma_in(
    det: dict,
    h_image_to_rink: np.ndarray,
    width: int,
    height: int,
    *,
    overlap: bool = False,
    config: MeasurementNoiseConfig | None = None,
) -> float:
    """Per-detection measurement std in rink inches (see module docstring).

    Uses the learned ``sigma_px`` (mean of its per-axis values, taken at the
    model footpoint ``u_model/v_model``) when present, else ``base_pixel_std``
    at the raw footpoint. Inflated multiplicatively by the degraded-box flags.
    """
    cfg = config or MeasurementNoiseConfig()
    sigma_px_field = det.get("sigma_px")
    if sigma_px_field is not None:
        pixel_std = float(np.mean(np.asarray(sigma_px_field, dtype=float)))
        u = float(det.get("u_model", det["u"]))
        v = float(det.get("v_model", det["v"]))
    else:
        pixel_std = cfg.base_pixel_std
        u, v = float(det["u"]), float(det["v"])

    scale = inches_per_pixel(h_image_to_rink, u, v)
    sigma = pixel_std * scale

    border, bottom_clipped = _box_flags(det, width, height, cfg)
    if border:
        sigma *= cfg.border_inflation
    if bottom_clipped:
        sigma *= cfg.bottom_clip_inflation
    conf = det.get("conf")
    if conf is not None and float(conf) < cfg.low_conf_ref:
        sigma *= cfg.low_conf_inflation
    if overlap:
        sigma *= cfg.overlap_inflation
    return float(np.clip(sigma, cfg.min_sigma_in, cfg.max_sigma_in))
