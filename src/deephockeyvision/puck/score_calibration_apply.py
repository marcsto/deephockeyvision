"""Applying the puck detector's stored score calibration at inference.

Moved verbatim from ``deephockeyvision.puck.score_calibration`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np


CALIBRATION_VERSION = "puck_score_calibration_v1"


CHECKPOINT_KEY = "score_calibration"


@dataclass(frozen=True)
class ScoreCalibration:
    """Piecewise-linear, monotone non-decreasing map on ``[x[0], x[-1]]``."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        x = np.asarray(self.x, dtype=float)
        y = np.asarray(self.y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape or len(x) < 2:
            raise ValueError("score calibration needs matching 1-D knot arrays of length >= 2")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("score calibration knots must be finite")
        if np.any(np.diff(x) <= 0):
            raise ValueError("score calibration x knots must be strictly increasing")
        if np.any(np.diff(y) < 0):
            raise ValueError("score calibration must be monotone non-decreasing (ranking-preserving)")
        if y.min() < 0.0 or y.max() > 1.0:
            raise ValueError("calibrated scores must stay in [0, 1]")

    def apply(self, score: float) -> float:
        return float(np.interp(score, self.x, self.y))

    def apply_array(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(scores, dtype=float), self.x, self.y)

    def digest(self) -> str:
        """Identity of the map itself (knots only) — for run fingerprints."""
        body = json.dumps({"x": [round(v, 6) for v in self.x], "y": [round(v, 6) for v in self.y]})
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]

    def to_payload(self) -> dict:
        return {"version": CALIBRATION_VERSION, "kind": "piecewise_linear",
                "x": list(self.x), "y": list(self.y), **({"meta": self.meta} if self.meta else {})}

    @classmethod
    def from_payload(cls, payload: dict) -> "ScoreCalibration":
        if payload.get("version") != CALIBRATION_VERSION or payload.get("kind") != "piecewise_linear":
            raise ValueError(f"unsupported score calibration payload: "
                             f"{payload.get('version')!r}/{payload.get('kind')!r}")
        return cls(tuple(float(v) for v in payload["x"]), tuple(float(v) for v in payload["y"]),
                   dict(payload.get("meta") or {}))


def calibrate_peaks(peaks: list[list[dict]], calibration: ScoreCalibration | None) -> list[list[dict]]:
    """Rewrite peak scores in place to tracker units, keeping ``raw_score``.

    A no-op (and bit-identical output) when the checkpoint carries no map.
    """
    if calibration is None:
        return peaks
    for rows in peaks:
        for row in rows:
            row["raw_score"] = row["score"]
            row["score"] = calibration.apply(row["score"])
    return peaks
