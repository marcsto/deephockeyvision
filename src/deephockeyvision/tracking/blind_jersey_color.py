"""Self-supervised per-game jersey-color classifier for color-vs-color (blind) games.

When both teams wear dark/colored jerseys (~7% of games), the appearance-based
``npclf_v1`` classifier maps nearly all skaters to a single side (``home`` or
``away``), so downstream tracking, chimera splitting, identity joining, and
unnamed-track team attribution lose team separation.

This module recovers team separation strictly from the game's own high-confidence
roster-named skaters with zero external labels and zero extra model weights:

1. Extract compact 27-D CIE-Lab + HSV upper-torso jersey descriptors from clean,
   non-overlapping detections of high-confidence named non-goalie skaters.
2. Fit a class- and player-balanced L2 logistic regression model and validate it
   with 5-fold **player-ID-disjoint** cross-validation (plus OOF temperature
   calibration).
3. Fail closed: activate ONLY when both classes have sufficient distinct players
   and crops AND player-disjoint CV balanced accuracy >= ``min_cv_balanced_acc``.
4. When active, re-score skater detections in one sequential video pass,
   preserving ``npclf_v1`` ``ref`` / ``not_on_ice`` probabilities intact while
   splitting the skater probability mass into calibrated ``home`` / ``away``.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DESCRIPTOR_DIM = 27
_CLF_CLASSES = ("home", "away", "ref", "not_on_ice")
_TWO_PI_OVER_180 = float(2.0 * math.pi / 180.0)


@dataclass(frozen=True)
class BlindJerseyColorConfig:
    """Configuration for per-game self-supervised jersey-color recovery."""

    min_assign_conf: float = 0.85
    min_join_purity: float = 0.85
    min_box_height_px: float = 24.0
    min_box_width_px: float = 10.0
    torso_y_range: tuple[float, float] = (0.18, 0.55)
    torso_x_range: tuple[float, float] = (0.22, 0.78)
    patch_size: int = 12
    max_overlap_iou: float = 0.15
    calib_sample_stride_frames: int = 12
    calib_max_segments: int = 18
    calib_max_frames_per_seg: int = 60
    max_crops_per_player: int = 220
    max_total_calib_crops: int = 4000
    min_players_per_class: int = 5
    min_crops_per_class: int = 100
    min_cv_balanced_acc: float = 0.85
    cv_folds: int = 5
    l2_reg: float = 1.0
    video_decode_threads: int = 8
    max_score_prob: float = 0.985


DEFAULT_BLIND_COLOR_CONFIG = BlindJerseyColorConfig()


@dataclass(frozen=True)
class BlindJerseyColorModel:
    """Fitted standardized L2 logistic regression with OOF-calibrated temperature."""

    mean: np.ndarray  # (D,) float32
    std: np.ndarray  # (D,) float32
    weights: np.ndarray  # (D,) float32
    bias: float
    temperature: float = 1.0
    max_prob: float = 0.985

    def predict_logits(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        z = ((x - self.mean) / self.std) @ self.weights + self.bias
        return z / max(float(self.temperature), 1e-3)

    def predict_home_proba(self, features: np.ndarray) -> np.ndarray:
        z = np.clip(self.predict_logits(features), -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        hi = float(self.max_prob)
        lo = 1.0 - hi
        return np.clip(p, lo, hi).astype(np.float32, copy=False)


@dataclass
class BlindJerseyColorFit:
    """Calibration and cross-validation summary (fail-closed if ``activated`` is False)."""

    activated: bool
    reason: str
    cv_balanced_acc: float | None = None
    cv_player_balanced_acc: float | None = None
    n_home_players: int = 0
    n_away_players: int = 0
    n_home_crops: int = 0
    n_away_crops: int = 0
    temperature: float = 1.0
    calib_wall_s: float = 0.0
    model: BlindJerseyColorModel | None = field(default=None, repr=False)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "activated": bool(self.activated),
            "reason": self.reason,
            "cv_balanced_acc": round(float(self.cv_balanced_acc), 4) if self.cv_balanced_acc is not None else None,
            "cv_player_balanced_acc": (
                round(float(self.cv_player_balanced_acc), 4) if self.cv_player_balanced_acc is not None else None
            ),
            "n_home_players": int(self.n_home_players),
            "n_away_players": int(self.n_away_players),
            "n_home_crops": int(self.n_home_crops),
            "n_away_crops": int(self.n_away_crops),
            "temperature": round(float(self.temperature), 3),
            "calib_wall_s": round(float(self.calib_wall_s), 3),
        }


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(area, 1e-9)


def crop_upper_torso(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    cfg: BlindJerseyColorConfig = DEFAULT_BLIND_COLOR_CONFIG,
) -> np.ndarray | None:
    """Slice upper-torso jersey patch from ``frame_bgr`` in native pixel coordinates."""
    if bbox is None or len(bbox) != 4:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    x1 = float(bbox[0]) * scale_x
    y1 = float(bbox[1]) * scale_y
    x2 = float(bbox[2]) * scale_x
    y2 = float(bbox[3]) * scale_y
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return None
    tx1 = max(0, min(w_img - 1, int(round(x1 + cfg.torso_x_range[0] * bw))))
    tx2 = max(tx1 + 1, min(w_img, int(round(x1 + cfg.torso_x_range[1] * bw))))
    ty1 = max(0, min(h_img - 1, int(round(y1 + cfg.torso_y_range[0] * bh))))
    ty2 = max(ty1 + 1, min(h_img, int(round(y1 + cfg.torso_y_range[1] * bh))))
    if tx2 - tx1 < 2 or ty2 - ty1 < 2:
        return None
    return frame_bgr[ty1:ty2, tx1:tx2]


def resize_torso_patch(
    patch_bgr: np.ndarray,
    patch_size: int = DEFAULT_BLIND_COLOR_CONFIG.patch_size,
) -> np.ndarray | None:
    """Resize one upper-torso BGR crop to ``(patch_size, patch_size, 3)`` uint8."""
    if patch_bgr is None or patch_bgr.size == 0 or patch_bgr.ndim != 3 or patch_bgr.shape[2] != 3:
        return None
    ph, pw = patch_bgr.shape[:2]
    if ph < 2 or pw < 2:
        return None
    interp = cv2.INTER_AREA if (ph >= patch_size and pw >= patch_size) else cv2.INTER_LINEAR
    return cv2.resize(patch_bgr, (patch_size, patch_size), interpolation=interp)


def extract_jersey_descriptors_batch(
    resized_patches_bgr: Sequence[np.ndarray] | np.ndarray,
    *,
    patch_size: int = DEFAULT_BLIND_COLOR_CONFIG.patch_size,
) -> np.ndarray:
    """Vectorized 27-D lighting-robust CIE-Lab + HSV descriptor extraction over a batch of patches.

    Accepts either a stacked ``(B, P, P, 3)`` uint8 array or a list of ``(P, P, 3)`` uint8 arrays.
    """
    if isinstance(resized_patches_bgr, np.ndarray):
        arr = resized_patches_bgr
    else:
        if not resized_patches_bgr:
            return np.zeros((0, DESCRIPTOR_DIM), dtype=np.float32)
        arr = np.stack(resized_patches_bgr, axis=0)
    if arr.size == 0:
        return np.zeros((0, DESCRIPTOR_DIM), dtype=np.float32)

    B = int(arr.shape[0])
    P = int(arr.shape[1])
    N = P * int(arr.shape[2])
    flat_img = np.ascontiguousarray(arr.reshape(B * P, int(arr.shape[2]), 3))

    lab = cv2.cvtColor(flat_img, cv2.COLOR_BGR2LAB).reshape(B, N, 3).astype(np.float32)
    hsv = cv2.cvtColor(flat_img, cv2.COLOR_BGR2HSV).reshape(B, N, 3).astype(np.float32)

    L = lab[:, :, 0] * (1.0 / 255.0)
    a = lab[:, :, 1] * (1.0 / 255.0)
    b = lab[:, :, 2] * (1.0 / 255.0)
    H = hsv[:, :, 0]  # [0, 179]
    S = hsv[:, :, 1] * (1.0 / 255.0)

    bright_white = (L > 0.80) & (S < 0.14)
    dark_px = L < 0.22
    sat_px = S >= 0.24

    fg = ~bright_white
    fg_cnt = fg.sum(axis=1)
    min_fg = max(12, int(0.15 * N))
    fallback_rows = fg_cnt < min_fg
    if np.any(fallback_rows):
        fg[fallback_rows] = True
        fg_cnt = fg.sum(axis=1)

    fg_f = fg.astype(np.float32)
    inv_fg = 1.0 / np.maximum(fg_cnt.astype(np.float32), 1.0)

    L_mean = (L * fg_f).sum(axis=1) * inv_fg
    a_mean = (a * fg_f).sum(axis=1) * inv_fg
    b_mean = (b * fg_f).sum(axis=1) * inv_fg

    L_std = np.sqrt(np.maximum(((L - L_mean[:, None]) ** 2 * fg_f).sum(axis=1) * inv_fg, 0.0))
    a_std = np.sqrt(np.maximum(((a - a_mean[:, None]) ** 2 * fg_f).sum(axis=1) * inv_fg, 0.0))
    b_std = np.sqrt(np.maximum(((b - b_mean[:, None]) ** 2 * fg_f).sum(axis=1) * inv_fg, 0.0))

    theta = H * _TWO_PI_OVER_180
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    w_fg = (S + 1e-3) * fg_f
    w_fg_inv = 1.0 / np.maximum(w_fg.sum(axis=1), 1e-4)
    cos_fg = (w_fg * cos_t).sum(axis=1) * w_fg_inv
    sin_fg = (w_fg * sin_t).sum(axis=1) * w_fg_inv

    S_mean = (S * fg_f).sum(axis=1) * inv_fg
    S_std = np.sqrt(np.maximum(((S - S_mean[:, None]) ** 2 * fg_f).sum(axis=1) * inv_fg, 0.0))

    # Upper-half saturation pixels (fabric color signal, ignoring white stripes/numbers & shadows)
    s_all_mean = S.mean(axis=1, keepdims=True)
    top_s = S >= s_all_mean
    top_f = top_s.astype(np.float32)
    inv_top = 1.0 / np.maximum(top_f.sum(axis=1), 1.0)
    L_top = (L * top_f).sum(axis=1) * inv_top
    a_top = (a * top_f).sum(axis=1) * inv_top
    b_top = (b * top_f).sum(axis=1) * inv_top
    cos_top = (cos_t * top_f).sum(axis=1) * inv_top
    sin_top = (sin_t * top_f).sum(axis=1) * inv_top

    # Vectorized 6-bin saturation-weighted hue histogram + 3-bin lightness histogram
    h_bin = np.minimum((H * (1.0 / 30.0)).astype(np.int32), 5)
    s_sum = np.maximum(S.sum(axis=1), 1e-4)
    h_hist = np.empty((B, 6), dtype=np.float32)
    for k in range(6):
        h_hist[:, k] = (S * (h_bin == k)).sum(axis=1) / s_sum

    l_bin = np.minimum((L * 3.0).astype(np.int32), 2)
    inv_n = 1.0 / float(N)
    l_hist = np.empty((B, 3), dtype=np.float32)
    for k in range(3):
        l_hist[:, k] = (l_bin == k).sum(axis=1).astype(np.float32) * inv_n

    feats = np.empty((B, DESCRIPTOR_DIM), dtype=np.float32)
    feats[:, 0] = L_mean
    feats[:, 1] = a_mean
    feats[:, 2] = b_mean
    feats[:, 3] = L_std
    feats[:, 4] = a_std
    feats[:, 5] = b_std
    feats[:, 6] = cos_fg
    feats[:, 7] = sin_fg
    feats[:, 8] = S_mean
    feats[:, 9] = S_std
    feats[:, 10] = bright_white.mean(axis=1)
    feats[:, 11] = dark_px.mean(axis=1)
    feats[:, 12] = sat_px.mean(axis=1)
    feats[:, 13] = L_top
    feats[:, 14] = a_top
    feats[:, 15] = b_top
    feats[:, 16] = cos_top
    feats[:, 17] = sin_top
    feats[:, 18:24] = h_hist
    feats[:, 24:27] = l_hist
    return feats


def extract_jersey_descriptor(
    patch_bgr: np.ndarray,
    *,
    patch_size: int = DEFAULT_BLIND_COLOR_CONFIG.patch_size,
) -> np.ndarray | None:
    """Extract a 27-D lighting-robust CIE-Lab + HSV jersey descriptor for one patch."""
    small = resize_torso_patch(patch_bgr, patch_size=patch_size)
    if small is None:
        return None
    return extract_jersey_descriptors_batch(small[None, :, :, :], patch_size=patch_size)[0]


def _balanced_player_weights(y: np.ndarray, player_ids: np.ndarray) -> np.ndarray:
    """Equalize total weight per player within each class, and 0.5 per class."""
    w = np.zeros(len(y), dtype=np.float64)
    for cls in (0, 1):
        cls_mask = y == cls
        pids = np.unique(player_ids[cls_mask])
        if len(pids) == 0:
            continue
        per_player_total = 0.5 / float(len(pids))
        for pid in pids:
            pmask = cls_mask & (player_ids == pid)
            cnt = int(pmask.sum())
            if cnt > 0:
                w[pmask] = per_player_total / float(cnt)
    s = float(w.sum())
    if s > 0.0:
        w *= float(len(y)) / s
    return w


def _fit_weighted_l2_logreg(
    X_std: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray,
    *,
    l2_reg: float = 1.0,
    max_iter: int = 25,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression via damped Newton-Raphson (IRLS)."""
    n, d = X_std.shape
    X_aug = np.empty((n, d + 1), dtype=np.float64)
    X_aug[:, :d] = X_std
    X_aug[:, d] = 1.0
    yf = y.astype(np.float64)
    sw = sample_weights.astype(np.float64)

    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.full(d + 1, float(l2_reg), dtype=np.float64)
    reg[d] = 1e-6  # unpenalized intercept (tiny ridge for numerical stability)
    reg_mat = np.diag(reg)

    for _ in range(max_iter):
        z = np.clip(X_aug @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X_aug.T @ (sw * (p - yf)) + reg * theta
        r = sw * np.maximum(p * (1.0 - p), 1e-6)
        hess = (X_aug.T * r) @ X_aug + reg_mat
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        theta -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return theta[:d].astype(np.float32), float(theta[d])


def _calibrate_temperature(oof_logits: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    """Choose scalar temperature T in [0.5, 4.0] minimizing weighted OOF NLL."""
    z = np.asarray(oof_logits, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)

    def _nll(temp: float) -> float:
        zt = np.clip(z / temp, -30.0, 30.0)
        loss = np.logaddexp(0.0, zt) - yf * zt
        return float(np.dot(w, loss))

    best_t = 1.0
    best_loss = _nll(1.0)
    for t in np.linspace(0.5, 4.0, 36):
        val = _nll(float(t))
        if val < best_loss:
            best_loss = val
            best_t = float(t)
    lo = max(0.5, best_t - 0.15)
    hi = min(4.0, best_t + 0.15)
    for t in np.linspace(lo, hi, 31):
        val = _nll(float(t))
        if val < best_loss:
            best_loss = val
            best_t = float(t)
    return best_t


def fit_blind_jersey_color_model(
    features: np.ndarray,
    labels: np.ndarray,
    player_ids: np.ndarray,
    *,
    cfg: BlindJerseyColorConfig = DEFAULT_BLIND_COLOR_CONFIG,
) -> BlindJerseyColorFit:
    """Validate via player-ID-disjoint CV and fit the per-game jersey-color model."""
    t0 = time.perf_counter()
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    pids = np.asarray(player_ids)

    if X.ndim != 2 or len(X) == 0 or len(X) != len(y) or len(X) != len(pids):
        return BlindJerseyColorFit(
            activated=False,
            reason="empty_or_malformed_calibration_data",
            calib_wall_s=time.perf_counter() - t0,
        )

    valid = np.all(np.isfinite(X), axis=1)
    if not np.all(valid):
        X, y, pids = X[valid], y[valid], pids[valid]

    home_mask = y == 1
    away_mask = y == 0
    home_pids = sorted({str(p) for p in pids[home_mask]})
    away_pids = sorted({str(p) for p in pids[away_mask]})
    n_home_crops = int(home_mask.sum())
    n_away_crops = int(away_mask.sum())

    if (
        len(home_pids) < cfg.min_players_per_class
        or len(away_pids) < cfg.min_players_per_class
        or n_home_crops < cfg.min_crops_per_class
        or n_away_crops < cfg.min_crops_per_class
    ):
        return BlindJerseyColorFit(
            activated=False,
            reason="insufficient_calibration_data",
            n_home_players=len(home_pids),
            n_away_players=len(away_pids),
            n_home_crops=n_home_crops,
            n_away_crops=n_away_crops,
            calib_wall_s=time.perf_counter() - t0,
        )

    n_folds = min(int(cfg.cv_folds), len(home_pids), len(away_pids))
    fold_of_pid: dict[str, int] = {}
    for idx, pid in enumerate(home_pids):
        fold_of_pid[pid] = idx % n_folds
    for idx, pid in enumerate(away_pids):
        fold_of_pid[pid] = idx % n_folds
    sample_folds = np.asarray([fold_of_pid[str(p)] for p in pids], dtype=np.int32)

    oof_logits = np.zeros(len(y), dtype=np.float64)
    for fold in range(n_folds):
        val_mask = sample_folds == fold
        tr_mask = ~val_mask
        X_tr, y_tr, p_tr = X[tr_mask], y[tr_mask], pids[tr_mask]
        mean_f = X_tr.mean(axis=0)
        std_f = np.maximum(X_tr.std(axis=0), 1e-4)
        X_tr_s = (X_tr - mean_f) / std_f
        sw_tr = _balanced_player_weights(y_tr, p_tr)
        w_f, b_f = _fit_weighted_l2_logreg(X_tr_s, y_tr, sw_tr, l2_reg=cfg.l2_reg)
        X_val_s = (X[val_mask] - mean_f) / std_f
        oof_logits[val_mask] = X_val_s @ w_f + b_f

    preds = (oof_logits >= 0.0).astype(np.int32)
    tpr = float(np.mean(preds[home_mask] == 1))
    tnr = float(np.mean(preds[away_mask] == 0))
    cv_bal_acc = 0.5 * (tpr + tnr)

    # Player-level OOF balanced accuracy
    pid_correct = {0: 0, 1: 0}
    pid_total = {0: 0, 1: 0}
    for cls, cls_pids in ((1, home_pids), (0, away_pids)):
        for pid in cls_pids:
            pmask = (y == cls) & (pids.astype(str) == pid)
            if not np.any(pmask):
                continue
            pid_total[cls] += 1
            pred_cls = 1 if float(np.mean(oof_logits[pmask])) >= 0.0 else 0
            if pred_cls == cls:
                pid_correct[cls] += 1
    cv_player_bal_acc = 0.5 * (
        pid_correct[1] / max(pid_total[1], 1) + pid_correct[0] / max(pid_total[0], 1)
    )

    if cv_bal_acc < cfg.min_cv_balanced_acc:
        return BlindJerseyColorFit(
            activated=False,
            reason=f"cv_below_threshold ({cv_bal_acc:.3f} < {cfg.min_cv_balanced_acc:.3f})",
            cv_balanced_acc=cv_bal_acc,
            cv_player_balanced_acc=cv_player_bal_acc,
            n_home_players=len(home_pids),
            n_away_players=len(away_pids),
            n_home_crops=n_home_crops,
            n_away_crops=n_away_crops,
            calib_wall_s=time.perf_counter() - t0,
        )

    sw_all = _balanced_player_weights(y, pids)
    temperature = _calibrate_temperature(oof_logits, y, sw_all)

    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)
    X_all_s = (X - mean_all) / std_all
    w_all, b_all = _fit_weighted_l2_logreg(X_all_s, y, sw_all, l2_reg=cfg.l2_reg)
    model = BlindJerseyColorModel(
        mean=mean_all,
        std=std_all,
        weights=w_all,
        bias=b_all,
        temperature=temperature,
        max_prob=cfg.max_score_prob,
    )
    return BlindJerseyColorFit(
        activated=True,
        reason="ok",
        cv_balanced_acc=cv_bal_acc,
        cv_player_balanced_acc=cv_player_bal_acc,
        n_home_players=len(home_pids),
        n_away_players=len(away_pids),
        n_home_crops=n_home_crops,
        n_away_crops=n_away_crops,
        temperature=temperature,
        calib_wall_s=time.perf_counter() - t0,
        model=model,
    )


TRANSIENT_DESC_KEY = "_jdesc_idx"


class JerseyDescriptorStore:
    """In-memory transient store of 27-D jersey descriptors extracted during ``npclf_v1``.

    Avoids decoding the broadcast video a second time on blind games: descriptors
    are computed from the already-decoded crops on the ``npclf_v1`` pass, indexed
    by a compact integer key on each detection dict, and cleared/stripped before
    writing JSON outputs.
    """

    def __init__(self, patch_size: int = DEFAULT_BLIND_COLOR_CONFIG.patch_size) -> None:
        self.patch_size = int(patch_size)
        self._chunks: list[np.ndarray] = []
        self._count: int = 0

    def __len__(self) -> int:
        return self._count

    def add_batch(
        self,
        players: Sequence[dict[str, Any]],
        resized_patches: Sequence[np.ndarray],
    ) -> int:
        if not players or not resized_patches:
            return 0
        feats = extract_jersey_descriptors_batch(resized_patches, patch_size=self.patch_size)
        chunk_id = len(self._chunks)
        self._chunks.append(feats)
        for row_idx, player in enumerate(players):
            player[TRANSIENT_DESC_KEY] = (chunk_id, row_idx)
        self._count += len(players)
        return len(players)

    def get(self, idx: tuple[int, int] | None) -> np.ndarray | None:
        if idx is None:
            return None
        chunk_id, row_idx = idx
        if chunk_id < 0 or chunk_id >= len(self._chunks):
            return None
        chunk = self._chunks[chunk_id]
        if row_idx < 0 or row_idx >= len(chunk):
            return None
        return chunk[row_idx]

    def clear(self) -> None:
        self._chunks.clear()
        self._count = 0


def strip_transient_jersey_keys(payloads: Mapping[str, dict[str, Any]]) -> None:
    """Remove transient descriptor indices before JSON serialization."""
    for payload in payloads.values():
        for fr in payload.get("frames") or ():
            for p in fr.get("players") or ():
                p.pop(TRANSIENT_DESC_KEY, None)


def calibrate_blind_jersey_color_from_store(
    store: JerseyDescriptorStore,
    results: Mapping[str, dict[str, Any]],
    identity_segs: Mapping[str, dict[str, Any]],
    *,
    join_cfg,
    goalie_ids: frozenset[str] = frozenset(),
    cfg: BlindJerseyColorConfig = DEFAULT_BLIND_COLOR_CONFIG,
) -> BlindJerseyColorFit:
    """Calibrate and cross-validate the jersey-color model directly from ``store`` (zero video decode)."""
    from deephockeyvision.tracking.game_tracks import _passes_join_gate, join_candidates

    t0 = time.perf_counter()
    if len(store) == 0:
        return BlindJerseyColorFit(
            activated=False,
            reason="empty_descriptor_store",
            calib_wall_s=time.perf_counter() - t0,
        )

    by_player: dict[str, list[tuple[int, np.ndarray, int, str]]] = defaultdict(list)
    all_seg_ids = [sid for sid in sorted(results) if sid in identity_segs]
    if len(all_seg_ids) > cfg.calib_max_segments:
        idxs = np.linspace(0, len(all_seg_ids) - 1, cfg.calib_max_segments, dtype=int)
        chosen_seg_ids = [all_seg_ids[int(k)] for k in sorted(set(idxs.tolist()))]
    else:
        chosen_seg_ids = all_seg_ids

    for seg_id in chosen_seg_ids:
        payload = results[seg_id]
        seg = identity_segs.get(seg_id)
        if seg is None:
            continue
        width = float(seg.get("identity_frame_width") or 1920.0)
        raw = join_candidates(payload, seg, join_cfg.iou, width)
        veto_tracks = {
            int(tr["track_id"])
            for tr in payload.get("tracks") or ()
            if tr.get("camera_persistence") or (tr.get("clf") or {}).get("pred") in ("ref", "not_on_ice")
        }
        best_for_track: dict[int, tuple[float, int, str]] = {}
        for (tid, pid), m in raw.items():
            if int(tid) in veto_tracks or str(pid) in goalie_ids:
                continue
            side = m["meta"][3]
            if side not in ("home", "away"):
                continue
            if not _passes_join_gate(m, join_cfg):
                continue
            if float(m["conf"]) < cfg.min_assign_conf or float(m["pur"]) < cfg.min_join_purity:
                continue
            score = float(m["n"]) * float(m["conf"])
            prev = best_for_track.get(int(tid))
            if prev is None or score > prev[0]:
                best_for_track[int(tid)] = (score, int(pid), str(side))
        if not best_for_track:
            continue

        last_fi_by_pid: dict[str, int] = {}
        for fr in payload.get("frames") or ():
            if fr.get("passed_gate") is False:
                continue
            fi = int(fr["frame_index"])
            players = fr.get("players") or ()
            bboxes = [p.get("bbox") for p in players]
            for i, p in enumerate(players):
                tid = p.get("track_id")
                if tid is None:
                    continue
                chosen = best_for_track.get(int(tid))
                if chosen is None:
                    continue
                if p.get("clf") in ("ref", "not_on_ice") or p.get("team") in ("ref", "not_on_rink"):
                    continue
                desc = store.get(p.get(TRANSIENT_DESC_KEY))
                if desc is None:
                    continue
                bbox = bboxes[i]
                if not bbox or len(bbox) != 4:
                    continue
                bw = float(bbox[2]) - float(bbox[0])
                bh = float(bbox[3]) - float(bbox[1])
                if bh < cfg.min_box_height_px or bw < cfg.min_box_width_px:
                    continue
                pid_str = str(chosen[1])
                prev_fi = last_fi_by_pid.get(pid_str)
                if prev_fi is not None and (fi - prev_fi) < cfg.calib_sample_stride_frames:
                    continue
                overlapped = False
                for j, other in enumerate(bboxes):
                    if j == i or not other or len(other) != 4:
                        continue
                    if _box_iou(bbox, other) > cfg.max_overlap_iou:
                        overlapped = True
                        break
                if overlapped:
                    continue
                last_fi_by_pid[pid_str] = fi
                label_int = 1 if chosen[2] == "home" else 0
                by_player[pid_str].append((fi, desc, label_int, pid_str))

    selected_by_cls: dict[int, list[tuple[int, np.ndarray, int, str]]] = {0: [], 1: []}
    for pid_str in sorted(by_player):
        rows = sorted(by_player[pid_str], key=lambda r: r[0])
        if len(rows) > cfg.max_crops_per_player:
            idxs = np.linspace(0, len(rows) - 1, cfg.max_crops_per_player, dtype=int)
            rows = [rows[int(k)] for k in idxs]
        selected_by_cls[rows[0][2]].extend(rows)

    half_cap = max(cfg.min_crops_per_class, cfg.max_total_calib_crops // 2)
    feats: list[np.ndarray] = []
    labels: list[int] = []
    pids: list[str] = []
    for cls in (0, 1):
        rows = sorted(selected_by_cls[cls], key=lambda r: r[0])
        if len(rows) > half_cap:
            idxs = np.linspace(0, len(rows) - 1, half_cap, dtype=int)
            rows = [rows[int(k)] for k in idxs]
        for _fi, desc, label_int, pid_str in rows:
            feats.append(desc)
            labels.append(label_int)
            pids.append(pid_str)

    if not feats:
        return BlindJerseyColorFit(
            activated=False,
            reason="no_store_calibration_samples",
            calib_wall_s=time.perf_counter() - t0,
        )

    fit = fit_blind_jersey_color_model(
        np.stack(feats, axis=0),
        np.asarray(labels, dtype=np.int32),
        np.asarray(pids, dtype=object),
        cfg=cfg,
    )
    fit.calib_wall_s = time.perf_counter() - t0
    return fit


def score_payloads_from_store(
    store: JerseyDescriptorStore,
    payloads: Mapping[str, dict[str, Any]],
    model: BlindJerseyColorModel,
) -> dict[str, Any]:
    """Re-score every skater detection in ``payloads`` from ``store`` (zero video decode)."""
    t0 = time.perf_counter()
    players: list[dict[str, Any]] = []
    feats: list[np.ndarray] = []
    for seg_id in sorted(payloads):
        payload = payloads[seg_id]
        for fr in payload.get("frames") or ():
            if fr.get("passed_gate") is False:
                continue
            for p in fr.get("players") or ():
                if not _is_skater_detection(p):
                    continue
                desc = store.get(p.get(TRANSIENT_DESC_KEY))
                if desc is None:
                    continue
                players.append(p)
                feats.append(desc)
    if not players:
        return {"wall_s": round(time.perf_counter() - t0, 3), "decoded_frames": 0, "scored_crops": 0, "mode": "in_pass_store"}

    X = np.stack(feats, axis=0)
    p_homes = model.predict_home_proba(X)
    for p, p_h_val in zip(players, p_homes):
        p_h = float(p_h_val)
        p_a = 1.0 - p_h
        label = "home" if p_h >= 0.5 else "away"
        raw_probs = p.get("player_type_probs")
        if isinstance(raw_probs, list) and len(raw_probs) == 4:
            p_skater = max(0.0, float(raw_probs[0]) + float(raw_probs[1]))
            p["player_type_probs"] = [
                p_skater * p_h,
                p_skater * p_a,
                float(raw_probs[2]),
                float(raw_probs[3]),
            ]
            p["clf"] = label
            p["team"] = label
            p["team_conf"] = float(p_skater * max(p_h, p_a))
        else:
            p["clf"] = label
            p["team"] = label
            p["team_conf"] = round(float(max(p_h, p_a)), 4)

    return {
        "wall_s": round(time.perf_counter() - t0, 3),
        "decoded_frames": 0,
        "scored_crops": len(players),
        "mode": "in_pass_store",
    }


def _open_video(video_path: str | Path, threads: int = 8) -> cv2.VideoCapture:
    if hasattr(cv2, "CAP_PROP_N_THREADS") and hasattr(cv2, "CAP_FFMPEG"):
        cap = cv2.VideoCapture(
            str(video_path),
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_N_THREADS, int(threads)],
        )
        if cap.isOpened():
            return cap
        cap.release()
    cap = cv2.VideoCapture(str(video_path))
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        cap.set(cv2.CAP_PROP_N_THREADS, float(threads))
    return cap


def collect_calibration_samples(
    results: Mapping[str, dict[str, Any]],
    identity_segs: Mapping[str, dict[str, Any]],
    *,
    join_cfg,
    goalie_ids: frozenset[str] = frozenset(),
    cfg: BlindJerseyColorConfig = DEFAULT_BLIND_COLOR_CONFIG,
) -> dict[int, list[tuple[str, tuple[int, int], Sequence[float], int, str]]]:
    """Select stratified clean calibration boxes keyed by global video ``frame_index``.

    Returns ``{frame_index: [(seg_id, frame_size, bbox, label_int, player_id_str), ...]}``.
    """
    from deephockeyvision.tracking.game_tracks import _passes_join_gate, join_candidates

    # Per-player pool: (frame_index, seg_id, frame_size, bbox, label_int, pid_str)
    by_player: dict[str, list[tuple[int, str, tuple[int, int], Sequence[float], int, str]]] = defaultdict(list)

    # Pick evenly spaced segments across the game so calibration covers all periods
    # and all skaters while requiring only ~calib_max_segments sequential video seeks.
    all_seg_ids = [sid for sid in sorted(results) if sid in identity_segs]
    if len(all_seg_ids) > cfg.calib_max_segments:
        idxs = np.linspace(0, len(all_seg_ids) - 1, cfg.calib_max_segments, dtype=int)
        chosen_seg_ids = [all_seg_ids[int(k)] for k in sorted(set(idxs.tolist()))]
    else:
        chosen_seg_ids = all_seg_ids

    for seg_id in chosen_seg_ids:
        payload = results[seg_id]
        seg = identity_segs.get(seg_id)
        if seg is None:
            continue
        fs = payload.get("frame_size")
        if not fs or len(fs) != 2:
            continue
        frame_size = (int(fs[0]), int(fs[1]))
        width = float(seg.get("identity_frame_width") or 1920.0)
        raw = join_candidates(payload, seg, join_cfg.iou, width)

        veto_tracks = {
            int(tr["track_id"])
            for tr in payload.get("tracks") or ()
            if tr.get("camera_persistence") or (tr.get("clf") or {}).get("pred") in ("ref", "not_on_ice")
        }

        # Pick strongest unambiguous high-confidence non-goalie candidate per track
        best_for_track: dict[int, tuple[float, int, str]] = {}
        for (tid, pid), m in raw.items():
            if int(tid) in veto_tracks:
                continue
            if str(pid) in goalie_ids:
                continue
            side = m["meta"][3]
            if side not in ("home", "away"):
                continue
            if not _passes_join_gate(m, join_cfg):
                continue
            if float(m["conf"]) < cfg.min_assign_conf or float(m["pur"]) < cfg.min_join_purity:
                continue
            score = float(m["n"]) * float(m["conf"])
            prev = best_for_track.get(int(tid))
            if prev is None or score > prev[0]:
                best_for_track[int(tid)] = (score, int(pid), str(side))

        if not best_for_track:
            continue

        seg_frames = [fr for fr in (payload.get("frames") or ()) if fr.get("passed_gate") is not False]
        if not seg_frames:
            continue
        # Compact contiguous burst from the middle of each segment so video-fallback
        # calibration uses one sequential read per segment instead of random seeks.
        if len(seg_frames) > cfg.calib_max_frames_per_seg:
            mid = len(seg_frames) // 2
            half = cfg.calib_max_frames_per_seg // 2
            seg_frames = seg_frames[max(0, mid - half) : mid - half + cfg.calib_max_frames_per_seg]

        last_fi_by_pid: dict[str, int] = {}
        for fr in seg_frames:
            fi = int(fr["frame_index"])
            players = fr.get("players") or ()
            bboxes = [p.get("bbox") for p in players]
            for i, p in enumerate(players):
                tid = p.get("track_id")
                if tid is None:
                    continue
                chosen = best_for_track.get(int(tid))
                if chosen is None:
                    continue
                if p.get("clf") in ("ref", "not_on_ice") or p.get("team") in ("ref", "not_on_rink"):
                    continue
                bbox = bboxes[i]
                if not bbox or len(bbox) != 4:
                    continue
                bw = float(bbox[2]) - float(bbox[0])
                bh = float(bbox[3]) - float(bbox[1])
                if bh < cfg.min_box_height_px or bw < cfg.min_box_width_px:
                    continue
                pid_str = str(chosen[1])
                prev_fi = last_fi_by_pid.get(pid_str)
                if prev_fi is not None and (fi - prev_fi) < cfg.calib_sample_stride_frames:
                    continue
                # Exclude crowded/overlapping boxes so calibration jerseys are clean
                overlapped = False
                for j, other in enumerate(bboxes):
                    if j == i or not other or len(other) != 4:
                        continue
                    if _box_iou(bbox, other) > cfg.max_overlap_iou:
                        overlapped = True
                        break
                if overlapped:
                    continue
                last_fi_by_pid[pid_str] = fi
                label_int = 1 if chosen[2] == "home" else 0
                by_player[pid_str].append((fi, seg_id, frame_size, bbox, label_int, pid_str))

    # Stratify per player evenly across the game and cap total budget balanced by class
    selected_by_cls: dict[int, list[tuple[int, str, tuple[int, int], Sequence[float], int, str]]] = {0: [], 1: []}
    for pid_str in sorted(by_player):
        rows = sorted(by_player[pid_str], key=lambda r: r[0])
        if len(rows) > cfg.max_crops_per_player:
            idxs = np.linspace(0, len(rows) - 1, cfg.max_crops_per_player, dtype=int)
            rows = [rows[k] for k in idxs]
        selected_by_cls[rows[0][4]].extend(rows)

    half_cap = max(cfg.min_crops_per_class, cfg.max_total_calib_crops // 2)
    by_frame: dict[int, list[tuple[str, tuple[int, int], Sequence[float], int, str]]] = defaultdict(list)
    for cls in (0, 1):
        rows = sorted(selected_by_cls[cls], key=lambda r: r[0])
        if len(rows) > half_cap:
            idxs = np.linspace(0, len(rows) - 1, half_cap, dtype=int)
            rows = [rows[k] for k in idxs]
        for fi, seg_id, fs, bbox, label_int, pid_str in rows:
            by_frame[fi].append((seg_id, fs, bbox, label_int, pid_str))
    return by_frame


def calibrate_blind_jersey_color(
    video_path: str | Path,
    results: Mapping[str, dict[str, Any]],
    identity_segs: Mapping[str, dict[str, Any]],
    *,
    join_cfg,
    goalie_ids: frozenset[str] = frozenset(),
    cfg: BlindJerseyColorConfig = DEFAULT_BLIND_COLOR_CONFIG,
) -> BlindJerseyColorFit:
    """Decode sampled calibration frames from ``video_path`` and fit/validate the model."""
    t0 = time.perf_counter()
    vpath = Path(video_path)
    if not vpath.exists():
        return BlindJerseyColorFit(
            activated=False,
            reason="video_missing",
            calib_wall_s=time.perf_counter() - t0,
        )
    by_frame = collect_calibration_samples(
        results,
        identity_segs,
        join_cfg=join_cfg,
        goalie_ids=goalie_ids,
        cfg=cfg,
    )
    if not by_frame:
        return BlindJerseyColorFit(
            activated=False,
            reason="no_calibration_samples",
            calib_wall_s=time.perf_counter() - t0,
        )

    cap = _open_video(vpath, threads=cfg.video_decode_threads)
    if not cap.isOpened():
        cap.release()
        return BlindJerseyColorFit(
            activated=False,
            reason="video_open_failed",
            calib_wall_s=time.perf_counter() - t0,
        )

    patches: list[np.ndarray] = []
    labels: list[int] = []
    pids: list[str] = []
    try:
        ordered_fis = sorted(by_frame)
        cur_fi = -1
        for fi in ordered_fis:
            if cur_fi < 0 or fi < cur_fi or (fi - cur_fi) > 300:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                cur_fi = fi
            else:
                while cur_fi < fi:
                    if not cap.grab():
                        break
                    cur_fi += 1
            ok, img = cap.read()
            cur_fi += 1
            if not ok or img is None:
                continue
            h_img, w_img = img.shape[:2]
            for _seg_id, (pw, ph), bbox, label_int, pid_str in by_frame[fi]:
                patch = crop_upper_torso(
                    img,
                    bbox,
                    scale_x=float(w_img) / max(float(pw), 1.0),
                    scale_y=float(h_img) / max(float(ph), 1.0),
                    cfg=cfg,
                )
                if patch is None:
                    continue
                small = resize_torso_patch(patch, patch_size=cfg.patch_size)
                if small is not None:
                    patches.append(small)
                    labels.append(label_int)
                    pids.append(pid_str)
    finally:
        cap.release()

    if not patches:
        return BlindJerseyColorFit(
            activated=False,
            reason="no_decoded_calibration_crops",
            calib_wall_s=time.perf_counter() - t0,
        )

    X_calib = extract_jersey_descriptors_batch(patches, patch_size=cfg.patch_size)
    fit = fit_blind_jersey_color_model(
        X_calib,
        np.asarray(labels, dtype=np.int32),
        np.asarray(pids, dtype=object),
        cfg=cfg,
    )
    fit.calib_wall_s = time.perf_counter() - t0
    return fit


def _is_skater_detection(player: Mapping[str, Any]) -> bool:
    clf = player.get("clf")
    team = player.get("team")
    if clf in ("ref", "not_on_ice") or team in ("ref", "not_on_rink"):
        return False
    raw_probs = player.get("player_type_probs")
    if isinstance(raw_probs, list) and len(raw_probs) == 4:
        p_skater = float(raw_probs[0]) + float(raw_probs[1])
        if p_skater < max(float(raw_probs[2]), float(raw_probs[3])):
            return False
    return True


def score_payloads_with_jersey_model(
    video_path: str | Path,
    payloads: Mapping[str, dict[str, Any]],
    model: BlindJerseyColorModel,
    *,
    cfg: BlindJerseyColorConfig = DEFAULT_BLIND_COLOR_CONFIG,
    chunk_crops: int = 4096,
) -> dict[str, Any]:
    """Re-score skater detections' ``home``/``away`` split across all payloads in one video pass.

    Preserves ``npclf_v1`` ``ref`` / ``not_on_ice`` probabilities intact (never
    flips a skater into ``ref`` / ``not_on_ice``). Mutates ``payloads`` in place.
    """
    t0 = time.perf_counter()
    # Map global frame_index -> list of (frame_size, [player_dicts])
    frame_tasks: dict[int, list[tuple[tuple[int, int], list[dict[str, Any]]]]] = defaultdict(list)
    for seg_id in sorted(payloads):
        payload = payloads[seg_id]
        fs = payload.get("frame_size")
        if not fs or len(fs) != 2:
            continue
        frame_size = (int(fs[0]), int(fs[1]))
        for fr in payload.get("frames") or ():
            if fr.get("passed_gate") is False:
                continue
            skaters = [
                p
                for p in (fr.get("players") or ())
                if _is_skater_detection(p) and p.get("bbox") and len(p["bbox"]) == 4
            ]
            if skaters:
                frame_tasks[int(fr["frame_index"])].append((frame_size, skaters))

    if not frame_tasks:
        return {"wall_s": time.perf_counter() - t0, "decoded_frames": 0, "scored_crops": 0}

    cap = _open_video(video_path, threads=cfg.video_decode_threads)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"blind_jersey_color could not open video: {video_path}")

    pending_players: list[dict[str, Any]] = []
    pending_patches: list[np.ndarray] = []
    scored_crops = 0
    decoded_frames = 0

    def _flush() -> None:
        nonlocal scored_crops
        if not pending_players:
            return
        X = extract_jersey_descriptors_batch(pending_patches, patch_size=cfg.patch_size)
        p_homes = model.predict_home_proba(X)
        for p, p_h_val in zip(pending_players, p_homes):
            p_h = float(p_h_val)
            p_a = 1.0 - p_h
            label = "home" if p_h >= 0.5 else "away"
            raw_probs = p.get("player_type_probs")
            if isinstance(raw_probs, list) and len(raw_probs) == 4:
                p_skater = max(0.0, float(raw_probs[0]) + float(raw_probs[1]))
                p["player_type_probs"] = [
                    p_skater * p_h,
                    p_skater * p_a,
                    float(raw_probs[2]),
                    float(raw_probs[3]),
                ]
                p["clf"] = label
                p["team"] = label
                p["team_conf"] = float(p_skater * max(p_h, p_a))
            else:
                p["clf"] = label
                p["team"] = label
                p["team_conf"] = round(float(max(p_h, p_a)), 4)
            scored_crops += 1
        pending_players.clear()
        pending_patches.clear()

    try:
        ordered_fis = sorted(frame_tasks)
        cur_fi = -1
        for fi in ordered_fis:
            if cur_fi < 0 or fi < cur_fi or (fi - cur_fi) > 300:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                cur_fi = fi
            else:
                while cur_fi < fi:
                    if not cap.grab():
                        break
                    cur_fi += 1
            ok, img = cap.read()
            cur_fi += 1
            if not ok or img is None:
                continue
            decoded_frames += 1
            h_img, w_img = img.shape[:2]
            for (pw, ph), skaters in frame_tasks[fi]:
                sx = float(w_img) / max(float(pw), 1.0)
                sy = float(h_img) / max(float(ph), 1.0)
                for p in skaters:
                    patch = crop_upper_torso(img, p["bbox"], scale_x=sx, scale_y=sy, cfg=cfg)
                    if patch is None:
                        continue
                    small = resize_torso_patch(patch, patch_size=cfg.patch_size)
                    if small is None:
                        continue
                    pending_players.append(p)
                    pending_patches.append(small)
            if len(pending_players) >= chunk_crops:
                _flush()
        _flush()
    finally:
        cap.release()

    return {
        "wall_s": round(time.perf_counter() - t0, 3),
        "decoded_frames": decoded_frames,
        "scored_crops": scored_crops,
    }
