"""Monocular 3D airborne puck recovery along calibrated pinhole camera rays.

Because broadcast cameras view the ice at shallow elevation angles (~15-22 deg),
even modest puck elevation above the z=0 ice plane shifts the flat-plane
projection horizontally away from the camera by ~3-4x its height:

    P_xy(h) = P_xy(0) + (h / H_cam) * (C_xy - P_xy(0))

where ``C = (C_x, C_y, C_z)`` is the solved camera center (``H_cam = |C_z|``).

This module provides two strictly ray-constrained physical stages:
  1. ``prelift_candidates_3d``: zero-parameter base-height + rink-boundary ray
     clamping applied to 30 Hz raw puck candidates before entity-guided tracking.
  2. ``AirborneHeightNet`` + ``apply_airborne_height_3d``: lightweight uniform-30 Hz
     dilated temporal CNN predicting non-negative residual height ``dh(t) >= 0``
     strictly along each frame's calibrated pinhole camera ray from multi-scale
     along-ray gravity kinematics, ray-sampled 2D+Time puck density profiles,
     and player-stick ray intersections.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deephockeyvision.tracking.puck_track import PuckCandidateObs, PuckTrackFrame, PuckTrackResult

G_GRAVITY_IN = 386.1
RINK_L_IN = 2400.0
RINK_W_IN = 1020.0
RINK_CORNER_R_IN = 336.0
FREE_GRID_H = 34
FREE_GRID_W = 80
FREE_GRID_CELL_IN = 30.0

DEFAULT_PRELIFT_H_IN = 1.8
DEFAULT_RINK_MARGIN_IN = 4.0
AIRBORNE_FEAT_DIM = 42
H_RAY_SAMPLE_IN: tuple[float, ...] = (0.0, 4.0, 8.0, 14.0, 22.0, 32.0, 46.0, 64.0)


@dataclass(frozen=True)
class AirborneModelConfig:
    in_dim: int = AIRBORNE_FEAT_DIM
    hidden: int = 64
    dropout: float = 0.15
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    max_dh_in: float = 72.0
    prelift_h_in: float = DEFAULT_PRELIFT_H_IN
    rink_margin_in: float = DEFAULT_RINK_MARGIN_IN

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dilations"] = list(self.dilations)
        return d


def min_h_inside_rink(
    x0: float,
    y0: float,
    cx: float,
    cy: float,
    h_cam: float,
    *,
    margin: float = DEFAULT_RINK_MARGIN_IN,
    max_h: float = 96.0,
) -> float:
    """Minimum physical height ``h >= 0`` along the camera ray such that
    ``P_xy(h)`` lies within the 2400x1020 rounded-corner rink boundary."""
    if h_cam < 10.0:
        return 0.0
    vx = cx - x0
    vy = cy - y0
    a_lo = 0.0
    if x0 < margin and vx > 1e-3:
        a_lo = max(a_lo, (margin - x0) / vx)
    elif x0 > RINK_L_IN - margin and vx < -1e-3:
        a_lo = max(a_lo, (RINK_L_IN - margin - x0) / vx)
    if y0 < margin and vy > 1e-3:
        a_lo = max(a_lo, (margin - y0) / vy)
    elif y0 > RINK_W_IN - margin and vy < -1e-3:
        a_lo = max(a_lo, (RINK_W_IN - margin - y0) / vy)

    rad = RINK_CORNER_R_IN - margin
    px = x0 + a_lo * vx
    py = y0 + a_lo * vy
    cx_c = (
        RINK_CORNER_R_IN
        if px < RINK_CORNER_R_IN
        else (RINK_L_IN - RINK_CORNER_R_IN if px > RINK_L_IN - RINK_CORNER_R_IN else None)
    )
    cy_c = (
        RINK_CORNER_R_IN
        if py < RINK_CORNER_R_IN
        else (RINK_W_IN - RINK_CORNER_R_IN if py > RINK_W_IN - RINK_CORNER_R_IN else None)
    )
    if cx_c is not None and cy_c is not None:
        if (px - cx_c) ** 2 + (py - cy_c) ** 2 > rad * rad:
            dx0 = x0 - cx_c
            dy0 = y0 - cy_c
            qa = vx * vx + vy * vy
            qb = 2.0 * (dx0 * vx + dy0 * vy)
            qc = dx0 * dx0 + dy0 * dy0 - rad * rad
            disc = qb * qb - 4.0 * qa * qc
            if disc >= 0.0 and qa > 1e-6:
                sq = math.sqrt(disc)
                r1 = (-qb - sq) / (2.0 * qa)
                r2 = (-qb + sq) / (2.0 * qa)
                cands = [r for r in (r1, r2) if a_lo <= r <= 0.25]
                if cands:
                    a_lo = min(cands)
    return min(max_h, max(0.0, a_lo * h_cam))


def prelift_candidates_3d(
    candidates_per_frame: Sequence[tuple[int, float, Sequence[PuckCandidateObs]]],
    camera_centers_by_fi: Mapping[int, tuple[float, float, float]],
    *,
    h_base: float = DEFAULT_PRELIFT_H_IN,
    margin: float = DEFAULT_RINK_MARGIN_IN,
) -> list[tuple[int, float, list[PuckCandidateObs]]]:
    """Lift raw 30 Hz z=0 candidates along their exact pinhole rays to
    ``max(h_base, min_h_inside_rink(...))`` before entity-guided tracking."""
    out: list[tuple[int, float, list[PuckCandidateObs]]] = []
    for fi, t_sec, cands in candidates_per_frame:
        cam = camera_centers_by_fi.get(int(fi))
        if cam is None or not cands:
            out.append((int(fi), float(t_sec), list(cands)))
            continue
        cx, cy, h_cam = float(cam[0]), float(cam[1]), float(cam[2])
        if h_cam < 10.0:
            out.append((int(fi), float(t_sec), list(cands)))
            continue
        lifted: list[PuckCandidateObs] = []
        for c in cands:
            hr = min_h_inside_rink(c.x_in, c.y_in, cx, cy, h_cam, margin=margin)
            h_use = max(h_base, hr)
            if h_use > 0.0:
                a = h_use / h_cam
                lifted.append(
                    replace(
                        c,
                        x_in=float(c.x_in + a * (cx - c.x_in)),
                        y_in=float(c.y_in + a * (cy - c.y_in)),
                    )
                )
            else:
                lifted.append(c)
        out.append((int(fi), float(t_sec), lifted))
    return out


def extract_camera_centers(
    cam_source: Any,
    frame_indices: Sequence[int],
    *,
    frame_width: int = 1280,
    frame_height: int = 720,
) -> dict[int, tuple[float, float, float]]:
    """Query ``(C_x, C_y, |C_z|)`` from a ``BatchCameraSource`` for each frame index."""
    centers: dict[int, tuple[float, float, float]] = {}
    if cam_source is None:
        return centers
    for fi in frame_indices:
        cf = cam_source.camera_at_frame(int(fi), frame_width, frame_height)
        if cf is not None:
            cx, cy, cz = cf.camera.center_xyz
            h_cam = abs(float(cz))
            if h_cam >= 10.0:
                centers[int(fi)] = (float(cx), float(cy), h_cam)
    return centers


def _sample_grid_bilinear(grid: np.ndarray, x: float, y: float) -> float:
    gx = min(float(FREE_GRID_W - 1) - 1e-4, max(0.0, x / FREE_GRID_CELL_IN - 0.5))
    gy = min(float(FREE_GRID_H - 1) - 1e-4, max(0.0, y / FREE_GRID_CELL_IN - 0.5))
    x0 = int(gx)
    y0 = int(gy)
    fx = gx - x0
    fy = gy - y0
    x1 = min(FREE_GRID_W - 1, x0 + 1)
    y1 = min(FREE_GRID_H - 1, y0 + 1)
    return float(
        (1.0 - fx) * (1.0 - fy) * grid[y0, x0]
        + fx * (1.0 - fy) * grid[y0, x1]
        + (1.0 - fx) * fy * grid[y1, x0]
        + fx * fy * grid[y1, x1]
    )


class AirborneHeightNet(nn.Module):
    """Uniform-30 Hz dilated temporal CNN predicting residual airborne height
    ``dh(t) >= 0`` (inches) along each frame's calibrated camera ray."""

    def __init__(self, cfg: AirborneModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AirborneModelConfig()
        hidden = int(self.cfg.hidden)
        self.stem = nn.Sequential(
            nn.Conv1d(int(self.cfg.in_dim), hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(hidden, hidden, kernel_size=5, padding=2 * int(d), dilation=int(d)),
                    nn.GroupNorm(8, hidden),
                    nn.GELU(),
                    nn.Dropout(float(self.cfg.dropout)),
                    nn.Conv1d(hidden, hidden, kernel_size=1),
                    nn.GroupNorm(8, hidden),
                )
                for d in self.cfg.dilations
            ]
        )
        self.head = nn.Conv1d(hidden, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, -3.5)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L), mask: (B, 1, L)
        h = self.stem(x) * mask
        for blk in self.blocks:
            h = F.gelu(h + blk(h)) * mask
        raw = self.head(h).squeeze(1)
        return (F.softplus(raw) * 24.0).clamp(max=float(self.cfg.max_dh_in))


def extract_airborne_features_30hz(
    frame_times: Sequence[tuple[int, float]],
    track_frames: Sequence[PuckTrackFrame],
    camera_centers_by_fi: Mapping[int, tuple[float, float, float]],
    video_times_10hz: np.ndarray,
    free_grid_probs: np.ndarray,
    own_probs: np.ndarray | None = None,
    stick_off: np.ndarray | None = None,
    player_xy: np.ndarray | None = None,
    player_present: np.ndarray | None = None,
    *,
    sticks_per_frame_10hz: Sequence[Sequence[tuple[float, float, float]]] | None = None,
    prelift_h: float = DEFAULT_PRELIFT_H_IN,
    margin: float = DEFAULT_RINK_MARGIN_IN,
) -> dict[str, np.ndarray]:
    """Build uniform-30 Hz physics and ray-sampled scene features for ``AirborneHeightNet``."""
    L = len(frame_times)
    T10 = len(video_times_10hz)
    fmap = {int(f.frame_index): f for f in track_frames}

    x_arr = np.zeros(L, dtype=np.float32)
    y_arr = np.zeros(L, dtype=np.float32)
    t_arr = np.zeros(L, dtype=np.float32)
    fi_arr = np.zeros(L, dtype=np.int32)
    cx_arr = np.zeros(L, dtype=np.float32)
    cy_arr = np.zeros(L, dtype=np.float32)
    hc_eff = np.full(L, 500.0, dtype=np.float32)
    em_mask = np.zeros(L, dtype=bool)
    trk_mask = np.zeros(L, dtype=bool)
    sc_arr = np.zeros(L, dtype=np.float32)

    for j, (fi, t_vid) in enumerate(frame_times):
        fi_i = int(fi)
        fi_arr[j] = fi_i
        t_arr[j] = float(t_vid)
        fr = fmap.get(fi_i)
        cam = camera_centers_by_fi.get(fi_i)
        if fr is not None and fr.x_in is not None and fr.y_in is not None and cam is not None:
            em_mask[j] = True
            trk_mask[j] = fr.state == "tracked"
            x_arr[j] = float(fr.x_in)
            y_arr[j] = float(fr.y_in)
            sc_arr[j] = float(getattr(fr, "score", 0.0) or 0.0)
            cx_arr[j] = float(cam[0])
            cy_arr[j] = float(cam[1])
            hc_eff[j] = max(20.0, float(cam[2]) - prelift_h)

    rx = np.where(em_mask, cx_arr - x_arr, 0.0)
    ry = np.where(em_mask, cy_arr - y_arr, 0.0)
    r_norm = np.maximum(1.0, np.hypot(rx, ry))
    ux = np.where(em_mask, rx / r_norm, 0.0)
    uy = np.where(em_mask, ry / r_norm, 0.0)
    ray_scale = np.where(em_mask, r_norm / hc_eff, 0.0)

    # Multi-scale along-ray & cross-ray kinematics (dt = 2, 4, 7 frames)
    ms_feats = np.zeros((L, 15), dtype=np.float32)
    for si, step in enumerate((2, 4, 7)):
        for j in range(L):
            if not em_mask[j]:
                continue
            jp = j - step
            jn = j + step
            ok_p = jp >= 0 and em_mask[jp]
            ok_n = jn < L and em_mask[jn]
            if ok_p and ok_n:
                dtp = max(1e-3, float(t_arr[j] - t_arr[jp]))
                dtn = max(1e-3, float(t_arr[jn] - t_arr[j]))
                dt2 = dtp + dtn
                vx_j = (x_arr[jn] - x_arr[jp]) / dt2
                vy_j = (y_arr[jn] - y_arr[jp]) / dt2
                ax_j = ((x_arr[jn] - x_arr[j]) / dtn - (x_arr[j] - x_arr[jp]) / dtp) / (0.5 * dt2)
                ay_j = ((y_arr[jn] - y_arr[j]) / dtn - (y_arr[j] - y_arr[jp]) / dtp) / (0.5 * dt2)
                va = vx_j * ux[j] + vy_j * uy[j]
                vc = -vx_j * uy[j] + vy_j * ux[j]
                aa = ax_j * ux[j] + ay_j * uy[j]
                ac = -ax_j * uy[j] + ay_j * ux[j]
                ag = aa - G_GRAVITY_IN * ray_scale[j]
                ms_feats[j, 5 * si + 0] = np.clip(va / 500.0, -4.0, 4.0)
                ms_feats[j, 5 * si + 1] = np.clip(vc / 500.0, -4.0, 4.0)
                ms_feats[j, 5 * si + 2] = np.clip(aa / 1500.0, -4.0, 4.0)
                ms_feats[j, 5 * si + 3] = np.clip(ac / 1500.0, -4.0, 4.0)
                ms_feats[j, 5 * si + 4] = np.clip(ag / 1500.0, -4.0, 4.0)
            elif ok_n:
                dtn = max(1e-3, float(t_arr[jn] - t_arr[j]))
                vx_j = (x_arr[jn] - x_arr[j]) / dtn
                vy_j = (y_arr[jn] - y_arr[j]) / dtn
                ms_feats[j, 5 * si + 0] = np.clip((vx_j * ux[j] + vy_j * uy[j]) / 500.0, -4.0, 4.0)
                ms_feats[j, 5 * si + 1] = np.clip((-vx_j * uy[j] + vy_j * ux[j]) / 500.0, -4.0, 4.0)
            elif ok_p:
                dtp = max(1e-3, float(t_arr[j] - t_arr[jp]))
                vx_j = (x_arr[j] - x_arr[jp]) / dtp
                vy_j = (y_arr[j] - y_arr[jp]) / dtp
                ms_feats[j, 5 * si + 0] = np.clip((vx_j * ux[j] + vy_j * uy[j]) / 500.0, -4.0, 4.0)
                ms_feats[j, 5 * si + 1] = np.clip((-vx_j * uy[j] + vy_j * ux[j]) / 500.0, -4.0, 4.0)

    feats = np.zeros((L, AIRBORNE_FEAT_DIM), dtype=np.float32)
    if T10 == 0 or L == 0:
        return {
            "feats": feats,
            "em_mask": em_mask,
            "fi": fi_arr,
            "x0": x_arr,
            "y0": y_arr,
            "rx": rx,
            "ry": ry,
            "hc_eff": hc_eff,
        }

    flat_idx = np.argmax(free_grid_probs.reshape(T10, -1), axis=-1)
    fg_pk_x10 = ((flat_idx % FREE_GRID_W) + 0.5) * FREE_GRID_CELL_IN
    fg_pk_y10 = ((flat_idx // FREE_GRID_W) + 0.5) * FREE_GRID_CELL_IN
    fg_pk_p10 = free_grid_probs.reshape(T10, -1).max(axis=-1)
    n_slots = int(player_present.shape[1]) if player_present is not None else 0

    for j in range(L):
        if not em_mask[j]:
            continue
        tv = float(t_arr[j])
        k10 = int(np.clip(np.searchsorted(video_times_10hz, tv), 0, T10 - 1))
        if k10 > 0 and abs(float(video_times_10hz[k10 - 1]) - tv) < abs(float(video_times_10hz[k10]) - tv):
            k10 -= 1

        d_board = min(x_arr[j], RINK_L_IN - x_arr[j], y_arr[j], RINK_W_IN - y_arr[j])
        h_rink_rem = min_h_inside_rink(
            float(x_arr[j]), float(y_arr[j]), float(cx_arr[j]), float(cy_arr[j]), float(hc_eff[j]), margin=margin
        )
        feats[j, 0] = 1.0
        feats[j, 1] = x_arr[j] / RINK_L_IN
        feats[j, 2] = y_arr[j] / RINK_W_IN
        feats[j, 3] = d_board / 300.0
        feats[j, 4] = ray_scale[j] / 5.0
        feats[j, 5] = h_rink_rem / 36.0
        feats[j, 6] = 1.0 if trk_mask[j] else 0.0
        feats[j, 7] = math.log(max(float(sc_arr[j]), 1e-3)) / 5.0
        feats[j, 8:23] = ms_feats[j]

        fg_m = free_grid_probs[k10]
        best_p_ray = -1.0
        best_h_ray = 0.0
        p0_ray = 1e-6
        for hi, dh in enumerate(H_RAY_SAMPLE_IN):
            ah = dh / float(hc_eff[j])
            xh = float(x_arr[j]) + ah * float(rx[j])
            yh = float(y_arr[j]) + ah * float(ry[j])
            pv = _sample_grid_bilinear(fg_m, xh, yh)
            feats[j, 23 + hi] = math.log(pv * float(FREE_GRID_H * FREE_GRID_W) + 1e-3) / 6.0
            if hi == 0:
                p0_ray = max(pv, 1e-6)
            if pv > best_p_ray:
                best_p_ray = pv
                best_h_ray = dh

        feats[j, 31] = best_h_ray / 36.0
        feats[j, 32] = math.log(max(best_p_ray, 1e-6) / p0_ray) / 5.0
        dx_fg = float(fg_pk_x10[k10]) - float(x_arr[j])
        dy_fg = float(fg_pk_y10[k10]) - float(y_arr[j])
        al_fg = dx_fg * float(ux[j]) + dy_fg * float(uy[j])
        perp_fg = abs(-dx_fg * float(uy[j]) + dy_fg * float(ux[j]))
        feats[j, 33] = np.clip((al_fg / max(0.5, float(ray_scale[j]))) / 36.0, -2.0, 3.0)
        feats[j, 34] = math.exp(-perp_fg / 36.0)
        feats[j, 35] = float(fg_pk_p10[k10])

        if sticks_per_frame_10hz is not None:
            st_list = sticks_per_frame_10hz[k10] if k10 < len(sticks_per_frame_10hz) else ()
            if st_list:
                best_own, best_sx, best_sy = max(st_list, key=lambda item: item[0])
                feats[j, 36] = float(best_own)
                dx_s = float(best_sx) - float(x_arr[j])
                dy_s = float(best_sy) - float(y_arr[j])
                al_s = dx_s * float(ux[j]) + dy_s * float(uy[j])
                perp_s = abs(-dx_s * float(uy[j]) + dy_s * float(ux[j]))
                feats[j, 37] = np.clip((al_s / max(0.5, float(ray_scale[j]))) / 36.0, -2.0, 3.0)
                feats[j, 38] = math.exp(-perp_s / 36.0)
                feats[j, 39] = math.exp(-math.hypot(dx_s, dy_s) / 48.0)

                best_perp_any = 1e9
                best_h_any = 0.0
                for _op, sx_i, sy_i in st_list:
                    dx_a = float(sx_i) - float(x_arr[j])
                    dy_a = float(sy_i) - float(y_arr[j])
                    al_a = dx_a * float(ux[j]) + dy_a * float(uy[j])
                    h_a = al_a / max(0.5, float(ray_scale[j]))
                    if -6.0 <= h_a <= 60.0:
                        perp_a = abs(-dx_a * float(uy[j]) + dy_a * float(ux[j]))
                        if perp_a < best_perp_any:
                            best_perp_any = perp_a
                            best_h_any = h_a
                if best_perp_any < 1e8:
                    feats[j, 40] = np.clip(best_h_any / 36.0, -1.0, 2.5)
                    feats[j, 41] = math.exp(-best_perp_any / 36.0)
        elif (
            own_probs is not None
            and stick_off is not None
            and player_xy is not None
            and player_present is not None
            and n_slots > 0
        ):
            own_k = own_probs[k10, 1 : 1 + n_slots]
            bk = int(np.argmax(own_k))
            feats[j, 36] = float(own_k[bk])
            if bool(player_present[k10, bk]):
                sx = float(player_xy[k10, bk, 0] + stick_off[k10, bk, 0])
                sy = float(player_xy[k10, bk, 1] + stick_off[k10, bk, 1])
                dx_s = sx - float(x_arr[j])
                dy_s = sy - float(y_arr[j])
                al_s = dx_s * float(ux[j]) + dy_s * float(uy[j])
                perp_s = abs(-dx_s * float(uy[j]) + dy_s * float(ux[j]))
                feats[j, 37] = np.clip((al_s / max(0.5, float(ray_scale[j]))) / 36.0, -2.0, 3.0)
                feats[j, 38] = math.exp(-perp_s / 36.0)
                feats[j, 39] = math.exp(-math.hypot(dx_s, dy_s) / 48.0)

            best_perp_any = 1e9
            best_h_any = 0.0
            for kk in range(n_slots):
                if not bool(player_present[k10, kk]):
                    continue
                sx = float(player_xy[k10, kk, 0] + stick_off[k10, kk, 0])
                sy = float(player_xy[k10, kk, 1] + stick_off[k10, kk, 1])
                dx_s = sx - float(x_arr[j])
                dy_s = sy - float(y_arr[j])
                al_s = dx_s * float(ux[j]) + dy_s * float(uy[j])
                h_s = al_s / max(0.5, float(ray_scale[j]))
                if -6.0 <= h_s <= 60.0:
                    perp_s = abs(-dx_s * float(uy[j]) + dy_s * float(ux[j]))
                    if perp_s < best_perp_any:
                        best_perp_any = perp_s
                        best_h_any = h_s
            if best_perp_any < 1e8:
                feats[j, 40] = np.clip(best_h_any / 36.0, -1.0, 2.5)
                feats[j, 41] = math.exp(-best_perp_any / 36.0)

    return {
        "feats": feats,
        "em_mask": em_mask,
        "fi": fi_arr,
        "x0": x_arr,
        "y0": y_arr,
        "rx": rx,
        "ry": ry,
        "hc_eff": hc_eff,
    }


def load_airborne_models(
    checkpoints: Sequence[Path],
    device: str | torch.device = "cpu",
) -> list[tuple[AirborneHeightNet, np.ndarray, np.ndarray]]:
    """Load one or more ``AirborneHeightNet`` checkpoints with feature normalization stats."""
    from deephockeyvision.model_io import load_checkpoint

    dev = torch.device(device)
    loaded: list[tuple[AirborneHeightNet, np.ndarray, np.ndarray]] = []
    for p in checkpoints:
        ck = load_checkpoint(p, map_location=dev)
        cfg_d = dict(ck["config"])
        if "dilations" in cfg_d:
            cfg_d["dilations"] = tuple(cfg_d["dilations"])
        cfg = AirborneModelConfig(**cfg_d)
        m = AirborneHeightNet(cfg).to(dev)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()
        mu = np.asarray(ck["feat_mean"], dtype=np.float32).reshape(1, -1)
        sd = np.asarray(ck["feat_std"], dtype=np.float32).reshape(1, -1)
        loaded.append((m, mu, sd))
    return loaded


@torch.no_grad()
def apply_airborne_height_3d(
    track_result: PuckTrackResult,
    frame_times: Sequence[tuple[int, float]],
    camera_centers_by_fi: Mapping[int, tuple[float, float, float]],
    video_times_10hz: np.ndarray,
    free_grid_probs: np.ndarray,
    own_probs: np.ndarray | None = None,
    stick_off: np.ndarray | None = None,
    player_xy: np.ndarray | None = None,
    player_present: np.ndarray | None = None,
    models: Sequence[tuple[AirborneHeightNet, np.ndarray, np.ndarray]] = (),
    *,
    sticks_per_frame_10hz: Sequence[Sequence[tuple[float, float, float]]] | None = None,
    device: str | torch.device = "cpu",
    prelift_h: float = DEFAULT_PRELIFT_H_IN,
) -> tuple[PuckTrackResult, dict[int, float]]:
    """Refine 30 Hz pre-lifted ``PuckTrackResult`` coordinates strictly along each
    frame's calibrated pinhole camera ray using an ``AirborneHeightNet`` ensemble.

    Returns ``(updated_result, dh_by_frame_index)``.
    """
    if not models or not frame_times or not camera_centers_by_fi:
        return track_result, {}

    pack = extract_airborne_features_30hz(
        frame_times,
        track_result.frames,
        camera_centers_by_fi,
        video_times_10hz,
        free_grid_probs,
        own_probs,
        stick_off,
        player_xy,
        player_present,
        sticks_per_frame_10hz=sticks_per_frame_10hz,
        prelift_h=prelift_h,
    )
    feats = pack["feats"]
    em_mask = pack["em_mask"]
    L = len(em_mask)
    if L == 0 or not bool(em_mask.any()):
        return track_result, {}

    dev = torch.device(device)
    dh_sum = np.zeros(L, dtype=np.float32)
    mask_t = torch.ones((1, 1, L), dtype=torch.float32, device=dev)
    for model, mu, sd in models:
        f_norm = np.where(em_mask[:, None], (feats - mu) / sd, 0.0)
        xt = torch.from_numpy(f_norm.T[None, ...]).to(dev)
        dh_sum += model(xt, mask_t)[0].detach().cpu().numpy()
    dh_pred = dh_sum / float(len(models))

    fi_arr = pack["fi"]
    x0 = pack["x0"]
    y0 = pack["y0"]
    rx = pack["rx"]
    ry = pack["ry"]
    hc_eff = pack["hc_eff"]

    new_xy_by_fi: dict[int, tuple[float, float]] = {}
    dh_by_fi: dict[int, float] = {}
    for j in range(L):
        if not em_mask[j]:
            continue
        dh_j = float(dh_pred[j])
        fi_j = int(fi_arr[j])
        dh_by_fi[fi_j] = dh_j
        if dh_j > 1e-4:
            a = dh_j / float(hc_eff[j])
            new_xy_by_fi[fi_j] = (float(x0[j] + a * rx[j]), float(y0[j] + a * ry[j]))

    new_frames: list[PuckTrackFrame] = []
    for f in track_result.frames:
        upd = new_xy_by_fi.get(int(f.frame_index))
        if upd is not None and f.x_in is not None and f.y_in is not None:
            new_frames.append(replace(f, x_in=upd[0], y_in=upd[1]))
        else:
            new_frames.append(f)
    return replace(track_result, frames=new_frames), dh_by_fi
