"""The ONE canonical selector feature builder.

Both the offline dump path (union K-dumps on J:) and the runtime overlay
MUST build proposals and features through this module — never a private
copy — so the frozen selector model's inputs are bit-identical across
surfaces (codex P3 r1 f4). The dump instrumentation rounds candidate XY to
0.1 in and scores to 4 dp (track_funnel row_sink); this builder applies the
same quantization to raw inputs, which is idempotent on already-rounded
dump values.

Proposal sources per frame (in this order):
1. detector candidates, rank order, first ``K_CANDIDATES``;
2. up to ``K_MODES`` rink-NMS modes (x, y, weight), zero-padded rows skipped;
3. the causal coast point (2-point velocity extrapolation of the last two
   baseline emissions), if any history exists.

The model artifact must carry ``manifest()`` verbatim; loaders fail closed
on any mismatch (see ``check_manifest``).
"""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np

SELECTOR_FEATURE_VERSION = "selector_features_v1"
K_CANDIDATES = 20
K_MODES = 5
XY_QUANT_IN = 0.1
SCORE_DECIMALS = 4
NO_VALUE = 999.0
COAST_AGE_NO_VALUE = 99.0
RANK_NO_VALUE = 25

FEATURE_NAMES = (
    "score", "rank", "is_candidate", "is_mode", "is_coast",
    "x_norm", "y_norm", "centre_dist_norm",
    "min_mode_dist", "mode1_dist", "mode1_weight",
    "coast_dist", "coast_age", "emit_dist",
    "nearest_other_dist", "n_proposals",
)


class Proposal(NamedTuple):
    x: float
    y: float
    score: float
    rank: int          # candidate rank, -1 for modes/coast
    is_candidate: int
    is_mode: int
    is_coast: int


def quantize_xy(v: float) -> float:
    """The dump's 0.1-inch rounding (round-half-even like Python round)."""
    return round(float(v), 1)


def quantize_score(s: float) -> float:
    return round(float(s), SCORE_DECIMALS)


def coast_from_history(history: Sequence[tuple[float, tuple[float, float]]],
                       t: float) -> tuple[tuple[float, float] | None, float]:
    """Causal coast point at time ``t`` from baseline emissions strictly
    before ``t``: 2-point velocity extrapolation of the last two, or a hold
    of the single last one. Returns (xy or None, age_sec or nan)."""
    if not history:
        return None, float("nan")
    t1, p1 = history[-1]
    if len(history) >= 2:
        t0, p0 = history[-2]
        dt = max(t1 - t0, 1e-3)
        v = ((p1[0] - p0[0]) / dt, (p1[1] - p0[1]) / dt)
    else:
        v = (0.0, 0.0)
    age = t - t1
    return (p1[0] + v[0] * age, p1[1] + v[1] * age), age


def build_proposals(candidates_xy: Sequence[Sequence[float]],
                    modes: np.ndarray,
                    coast_xy: tuple[float, float] | None) -> list[Proposal]:
    """Assemble the per-frame proposal list. ``candidates_xy`` is the raw
    (x, y, score) list in detector rank order (quantized here); ``modes`` is
    the (K_MODES, 3) rink-NMS array with zero rows as padding."""
    props: list[Proposal] = []
    for rank, c in enumerate(candidates_xy[:K_CANDIDATES]):
        props.append(Proposal(quantize_xy(c[0]), quantize_xy(c[1]),
                              quantize_score(c[2]), rank, 1, 0, 0))
    for m in np.asarray(modes)[:K_MODES]:
        if m[0] != 0 or m[2] != 0:
            props.append(Proposal(float(m[0]), float(m[1]), float(m[2]),
                                  -1, 0, 1, 0))
    if coast_xy is not None:
        props.append(Proposal(float(coast_xy[0]), float(coast_xy[1]), 0.0,
                              -1, 0, 0, 1))
    return props


def featurize_frame(props: Sequence[Proposal], modes: np.ndarray,
                    coast_xy: tuple[float, float] | None, coast_age: float,
                    emit_xy: tuple[float, float] | None) -> np.ndarray:
    """(n_proposals, 16) float32 feature matrix, column order FEATURE_NAMES."""
    modes = np.asarray(modes)
    mode1 = modes[0]
    live_modes = [m for m in modes[:K_MODES] if m[0] != 0 or m[2] != 0]
    X = np.empty((len(props), len(FEATURE_NAMES)), np.float32)
    for j, p in enumerate(props):
        d_modes = [math.hypot(p.x - float(m[0]), p.y - float(m[1]))
                   for m in live_modes]
        d_others = [math.hypot(p.x - q.x, p.y - q.y) for q in props
                    if q.x != p.x or q.y != p.y]
        X[j] = (
            p.score,
            p.rank if p.rank >= 0 else RANK_NO_VALUE,
            p.is_candidate, p.is_mode, p.is_coast,
            p.x / 2400.0, p.y / 1020.0, abs(p.x - 1200) / 1200.0,
            min(d_modes) if d_modes else NO_VALUE,
            math.hypot(p.x - float(mode1[0]), p.y - float(mode1[1]))
            if (mode1[0] != 0 or mode1[2] != 0) else NO_VALUE,
            float(mode1[2]),
            math.hypot(p.x - coast_xy[0], p.y - coast_xy[1])
            if coast_xy is not None else NO_VALUE,
            coast_age if math.isfinite(coast_age) else COAST_AGE_NO_VALUE,
            math.hypot(p.x - emit_xy[0], p.y - emit_xy[1])
            if emit_xy is not None else NO_VALUE,
            min(d_others) if d_others else NO_VALUE,
            float(len(props)),
        )
    return X


def manifest() -> dict:
    return {
        "version": SELECTOR_FEATURE_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "k_candidates": K_CANDIDATES,
        "k_modes": K_MODES,
        "xy_quant_in": XY_QUANT_IN,
        "score_decimals": SCORE_DECIMALS,
        "no_value": NO_VALUE,
        "dtype": "float32",
    }


def check_manifest(saved: dict) -> None:
    """Fail closed if a stored model's feature contract differs (f4)."""
    current = manifest()
    if saved != current:
        diff = {k: (saved.get(k), current[k]) for k in current
                if saved.get(k) != current[k]}
        raise RuntimeError(
            f"selector feature-contract mismatch (stored vs runtime): {diff}")
