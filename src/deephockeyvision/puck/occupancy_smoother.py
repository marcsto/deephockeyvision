"""Occupancy smoother for the puck when the tracker is silent.

The algorithm behind the ``occupancy_inferred`` sidecar stage of
``production_goal_run`` (default on since 2026-11-14). It never changes the
puck track.

The state is a probability map of the puck over the rink (``cell_in``-inch
cells). It is carried through a clip on a fixed time lattice with a
forward-backward pass, so every frame's answer uses the evidence before AND
after it. Each lattice step multiplies the map by one *factor*:

- a tracked / coasted frame contributes a bump at the tracker's output plus a
  floor (the tracker is sometimes wrong, more so when coasting). The floor is
  a likelihood ratio per cell, so one isolated tracker frame does not pin the
  map on its own; a run of them does;
- a silent frame with a camera contributes the per-frame evidence of a pixel
  model resampled onto the rink grid (:func:`evidence_factor`): cells in clear
  view are scaled by ``miss + gain * evidence``, cells in the strip the
  near-side boards hide keep the evidence but are never penalised for showing
  nothing, and cells outside the picture are left alone;
- a silent frame without a camera contributes nothing, so the map just moves
  on and that frame still gets a rink-coordinate answer.

Between steps the map is blurred by a two-scale motion kernel (mostly a tight
Gaussian — a carried puck — plus a small share of a wide one — a pass — and a
trace of uniform). The blur reflects at the boards, which makes the operator
symmetric and mass-conserving, so the backward pass is exact.

The estimate for a frame is the posterior's maximum (locally refined) and its
confidence is the posterior mass within ``confidence_radius_in`` of it.

Everything here is geometry and arithmetic on arrays: no model, no reference data, no
file formats. The evidence adapters and the pass that writes a lane live in
separate modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

RINK_LENGTH_IN = 2400.0
RINK_WIDTH_IN = 1020.0
BOARD_HEIGHT_IN = 42.0


@dataclass(frozen=True)
class OccupancyConfig:
    """Settings of the smoother. Defaults are the values written down
    before the first read; a 30-setting sweep on the tuning set moved the
    headline by about a point either way."""

    cell_in: float = 12.0
    sigma_slow_in: float = 30.0      # per lattice step (0.1 s)
    sigma_fast_in: float = 120.0
    w_fast: float = 0.10
    teleport: float = 1e-4
    anchor_sigma_tracked_in: float = 18.0
    anchor_floor_tracked: float = 0.02
    anchor_sigma_coasted_in: float = 40.0
    anchor_floor_coasted: float = 0.08
    refine_cells: int = 3
    confidence_radius_in: float = 72.0

    def __post_init__(self) -> None:
        if self.cell_in <= 0:
            raise ValueError("cell_in must be positive")
        if not 0.0 <= self.w_fast <= 1.0:
            raise ValueError("w_fast must be in [0, 1]")
        if not 0.0 <= self.teleport <= 1.0:
            raise ValueError("teleport must be in [0, 1]")
        if min(self.sigma_slow_in, self.sigma_fast_in) <= 0:
            raise ValueError("motion sigmas must be positive")


@dataclass(frozen=True)
class EvidenceConfig:
    """How one evidence source enters the map (see :func:`evidence_factor`)."""

    gain: float = 100.0
    miss: float = 0.5
    miss_strip: float = 1.0


@dataclass(frozen=True)
class RinkGrid:
    """Cell-centre coordinates of the rink grid, in rink inches."""

    cell_in: float
    x_in: np.ndarray  # (rows, cols)
    y_in: np.ndarray

    @classmethod
    def build(cls, cell_in: float = 12.0, length_in: float = RINK_LENGTH_IN,
              width_in: float = RINK_WIDTH_IN) -> "RinkGrid":
        cols, rows = int(round(length_in / cell_in)), int(round(width_in / cell_in))
        x, y = np.meshgrid((np.arange(cols) + 0.5) * cell_in,
                           (np.arange(rows) + 0.5) * cell_in)
        return cls(cell_in=float(cell_in), x_in=x, y_in=y)

    @property
    def shape(self) -> tuple[int, int]:
        return self.x_in.shape


@dataclass(frozen=True)
class OccupancyEstimate:
    x_in: float
    y_in: float
    confidence: float


def sightline_clearance_in(camera_center_xyz: Sequence[float], x_in: np.ndarray,
                           y_in: np.ndarray, width_in: float = RINK_WIDTH_IN) -> np.ndarray:
    """Height (inches) at which the camera's sight line to each ice point
    crosses the plane of the near-side boards.

    A value below the board height means the boards hide that point. The
    camera's height is the magnitude of its z (the solver's z axis points
    down); the near side is the one the camera stands behind.
    """
    cx, cy, cz = (float(v) for v in camera_center_xyz)
    board_y = width_in if cy > width_in / 2.0 else 0.0
    return abs(cz) * np.abs(board_y - y_in) / np.maximum(np.abs(cy - y_in), 1e-6)


def anchor_factor(grid: RinkGrid, x_in: float, y_in: float, *, coasted: bool,
                  config: OccupancyConfig) -> np.ndarray:
    """Factor of a frame on which the tracker reported the puck at (x, y)."""
    sigma = config.anchor_sigma_coasted_in if coasted else config.anchor_sigma_tracked_in
    floor = config.anchor_floor_coasted if coasted else config.anchor_floor_tracked
    d2 = (grid.x_in - x_in) ** 2 + (grid.y_in - y_in) ** 2
    return np.exp(-d2 / (2.0 * sigma ** 2)) + floor


def evidence_factor(evidence: np.ndarray, clear_view: np.ndarray, board_strip: np.ndarray,
                    config: EvidenceConfig) -> np.ndarray:
    """Factor of a silent frame from one pixel model's evidence on the rink grid.

    ``clear_view`` marks cells that are in the picture with an unobstructed
    sight line, ``board_strip`` cells that are in the picture but behind the
    near-side boards; every other cell is outside the picture and gets 1.
    """
    if evidence.shape != clear_view.shape or evidence.shape != board_strip.shape:
        raise ValueError("evidence and masks must share a shape")
    scaled = config.gain * evidence.astype(np.float64)
    return np.where(clear_view, config.miss + scaled,
                    np.where(board_strip, config.miss_strip + scaled, 1.0))


def _move(prob: np.ndarray, config: OccupancyConfig) -> np.ndarray:
    slow = gaussian_filter(prob, config.sigma_slow_in / config.cell_in, mode="reflect")
    fast = gaussian_filter(prob, config.sigma_fast_in / config.cell_in, mode="reflect")
    mixed = (1.0 - config.w_fast) * slow + config.w_fast * fast
    return (1.0 - config.teleport) * mixed + config.teleport * prob.sum() / prob.size


def _normalise(values: np.ndarray) -> np.ndarray:
    total = values.sum()
    if not np.isfinite(total) or total <= 0.0:
        return np.full_like(values, 1.0 / values.size)
    return values / total


def smooth(factors: Sequence[np.ndarray | None], config: OccupancyConfig,
           shape: tuple[int, int]) -> list[np.ndarray]:
    """Posterior map for every lattice step.

    ``factors[i]`` is the factor of step ``i`` (``None`` = no information at
    that step). Steps are equally spaced; the prior at the first step is
    uniform.
    """
    n = len(factors)
    forward: list[np.ndarray] = []
    current = np.full(shape, 1.0 / (shape[0] * shape[1]))
    for i in range(n):
        if i:
            current = _move(current, config)
        if factors[i] is not None:
            current = current * factors[i]
        current = _normalise(current)
        forward.append(current)
    posterior: list[np.ndarray] = [None] * n  # type: ignore[list-item]
    backward = np.ones(shape)
    for i in range(n - 1, -1, -1):
        posterior[i] = _normalise(forward[i] * backward)
        if i:
            carried = backward if factors[i] is None else backward * factors[i]
            backward = _normalise(_move(carried, config))
    return posterior


def estimate(posterior: np.ndarray, grid: RinkGrid, config: OccupancyConfig) -> OccupancyEstimate:
    """Point estimate (maximum, refined by the local centroid) and confidence."""
    rows, cols = posterior.shape
    peak = int(posterior.argmax())
    cy, cx = divmod(peak, cols)
    r = config.refine_cells
    ys, xs = slice(max(cy - r, 0), min(cy + r + 1, rows)), slice(max(cx - r, 0), min(cx + r + 1, cols))
    weights = posterior[ys, xs]
    total = weights.sum()
    x = float((weights * grid.x_in[ys, xs]).sum() / total)
    y = float((weights * grid.y_in[ys, xs]).sum() / total)
    near = np.hypot(grid.x_in - x, grid.y_in - y) <= config.confidence_radius_in
    return OccupancyEstimate(x_in=x, y_in=y, confidence=float(posterior[near].sum()))
