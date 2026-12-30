"""Per-frame cameras for dense puck mining.

Dense candidate frames (15 fps over the clock window) fall between stage2
anchors. Two camera sources, in order of preference:

* **Smoothed batch cameras** (:class:`BatchCameraSource`) — per-frame look-at
  cameras from ``rink_batch/*_smoothed_p1`` payloads (refit +
  smoothing; val40 A/B −2.3 in vs anchors). This is the production-quality
  source and the default wherever a batch dir covers the clip.
* **Gated-anchor interpolation** (:class:`AnchorCameraInterpolator`) —
  linear interpolation of ``CameraParams`` between bracketing gated
  ``sam_camera`` anchors. **Measured and rejected as a primary source**
  (``--calibrate``, 2026-07-11, 300-clip sample): gated-anchor bracket gaps
  are p50 3.0 s on the mining corpus and leave-one-out error at those gaps
  is ~77 in p50 (sub-1 s gaps: ~14 in, rare). Kept for exact-anchor snapping
  and as documentation of why the batch source is required.

No extrapolation, ever: frames outside the covered span get no camera and
contribute no supervision (the label-extrapolation leak lesson).

Run::

    python -m deephockeyvision.puck.camera_interp --calibrate --limit-clips 200
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import write_json
from deephockeyvision.puck import config as p_config
from deephockeyvision.puck.candidates import CameraParams, PuckAnchor, load_puck_anchors
from deephockeyvision.rink.projection import (
    invert_homography,
    look_at_homography,
    project_world_points,
)

DEFAULT_MAX_GAP_SEC = 2.0
CALIBRATION_FILENAME = "camera_interp_calibration.json"


@dataclass(frozen=True)
class InterpCamera:
    """A camera synthesized for one dense frame."""

    camera: CameraParams
    h_rink_to_image: np.ndarray
    h_image_to_rink: np.ndarray
    camera_source: str  # "sam_camera" (exact anchor hit) | "interp"
    bracket_gap_sec: float  # gap between the bracketing anchors (0 at an anchor)
    dt_to_anchor_sec: float  # distance to the nearest bracketing anchor


def gated_anchors(anchors: list[PuckAnchor]) -> list[PuckAnchor]:
    """Anchors whose camera came from a gated sam_camera solve, time-sorted."""
    return [a for a in anchors if a.camera_source == "sam_camera" and a.camera is not None]


def _lerp_camera(c0: CameraParams, c1: CameraParams, s: float) -> CameraParams:
    lerp = lambda a, b: float(a) + (float(b) - float(a)) * s  # noqa: E731
    return CameraParams(
        center_xyz=tuple(lerp(a, b) for a, b in zip(c0.center_xyz, c1.center_xyz)),
        target_xy=tuple(lerp(a, b) for a, b in zip(c0.target_xy, c1.target_xy)),
        roll_deg=lerp(c0.roll_deg, c1.roll_deg),
        fov_deg=lerp(c0.fov_deg, c1.fov_deg),
    )


def _camera_context(camera: CameraParams, width: int, height: int, source: str,
                    bracket_gap: float, dt_anchor: float) -> InterpCamera:
    h_r2i = look_at_homography(
        camera.center_xyz, camera.target_xy, camera.fov_deg, width, height, roll_deg=camera.roll_deg
    )
    return InterpCamera(
        camera=camera,
        h_rink_to_image=h_r2i,
        h_image_to_rink=invert_homography(h_r2i),
        camera_source=source,
        bracket_gap_sec=bracket_gap,
        dt_to_anchor_sec=dt_anchor,
    )


class AnchorCameraInterpolator:
    """Per-clip camera lookup for arbitrary times inside the gated-anchor span."""

    def __init__(
        self,
        anchors: list[PuckAnchor],
        *,
        max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
        anchor_snap_sec: float = 1.0 / 120.0,
    ) -> None:
        self._gated = gated_anchors(anchors)
        self._times = np.asarray([a.video_time_sec for a in self._gated], dtype=float)
        self.max_gap_sec = max_gap_sec
        self.anchor_snap_sec = anchor_snap_sec

    @property
    def n_gated(self) -> int:
        return len(self._gated)

    def camera_at(self, video_time_sec: float, width: int, height: int) -> InterpCamera | None:
        """Interpolated camera at ``video_time_sec`` or None (never extrapolates)."""
        if len(self._gated) < 1:
            return None
        t = float(video_time_sec)
        idx = int(np.searchsorted(self._times, t))
        # exact-anchor snap: reuse the solved camera (and its exact homographies)
        for j in (idx - 1, idx):
            if 0 <= j < len(self._gated) and abs(self._times[j] - t) <= self.anchor_snap_sec:
                a = self._gated[j]
                return InterpCamera(
                    camera=a.camera,
                    h_rink_to_image=a.h_rink_to_image,
                    h_image_to_rink=a.h_image_to_rink,
                    camera_source="sam_camera",
                    bracket_gap_sec=0.0,
                    dt_to_anchor_sec=abs(float(self._times[j]) - t),
                )
        if idx == 0 or idx >= len(self._gated):
            return None  # outside the gated span: no extrapolation
        a0, a1 = self._gated[idx - 1], self._gated[idx]
        t0, t1 = float(self._times[idx - 1]), float(self._times[idx])
        gap = t1 - t0
        if gap > self.max_gap_sec or gap <= 0:
            return None
        s = (t - t0) / gap
        camera = _lerp_camera(a0.camera, a1.camera, s)
        return _camera_context(camera, width, height, "interp", gap, min(t - t0, t1 - t))


# ---------------------------------------------------------------------------
# Smoothed batch cameras (the primary dense-mining source)
# ---------------------------------------------------------------------------


class BatchCameraSource:
    """Per-frame cameras from a ``rink.batch_process`` (smoothed) payload.

    Serves the camera nearest to a requested native frame index, within the
    payload's stride, and only where the smoothing gate trusted the frame
    (``passed_gate``). Homographies are built at the payload's solve
    ``frame_size`` and rescaled if the caller decodes at another resolution.
    """

    def __init__(self, payload: dict, *, require_gate: bool = True) -> None:
        from deephockeyvision.tracking.camera_geometry import CameraParams as BatchParams
        from deephockeyvision.tracking.camera_validity import CameraValidity

        self.validity = CameraValidity(payload)
        self.require_gate = require_gate
        self.clip_id = payload.get("clip_id")
        self.stride = int(payload.get("stride") or 1)
        w, h = payload.get("frame_size") or (1280, 720)
        self.solve_width, self.solve_height = int(w), int(h)
        self._by_index: dict[int, tuple[BatchParams, float]] = {}
        for frame in payload.get("frames", []):
            if require_gate and not frame.get("passed_gate"):
                continue
            camera = frame.get("camera")
            if not isinstance(camera, dict) or camera.get("center_inches") is None:
                continue
            self._by_index[int(frame["frame_index"])] = (
                BatchParams.from_record(camera),
                float(frame.get("video_time_sec") or 0.0),
            )
        self._indices = np.asarray(sorted(self._by_index), dtype=int)

    @classmethod
    def load(cls, batch_dir: Path, clip_id: str, *, require_gate: bool = True) -> "BatchCameraSource | None":
        from deephockeyvision.alignment.temporal.data_models import read_json

        path = Path(batch_dir) / f"{clip_id}.json"
        if not path.exists():
            return None
        return cls(read_json(path), require_gate=require_gate)

    @property
    def n_frames(self) -> int:
        return len(self._by_index)

    def camera_at_frame(self, frame_index: int, width: int, height: int) -> InterpCamera | None:
        """Camera for the batch frame nearest ``frame_index`` (within stride)."""
        if self.require_gate and self.validity.blocked_at_frame(frame_index):
            return None
        if not len(self._indices):
            return None
        pos = int(np.searchsorted(self._indices, frame_index))
        best = None
        for j in (pos - 1, pos):
            if 0 <= j < len(self._indices):
                idx = int(self._indices[j])
                gap = abs(idx - int(frame_index))
                if best is None or gap < best[0]:
                    best = (gap, idx)
        if best is None or best[0] > self.stride:
            return None
        params, _t = self._by_index[best[1]]
        h_r2i = params.rink_to_image(self.solve_width, self.solve_height)
        if (width, height) != (self.solve_width, self.solve_height):
            scale = np.diag([width / self.solve_width, height / self.solve_height, 1.0])
            h_r2i = scale @ h_r2i
            h_r2i = h_r2i / h_r2i[2, 2]
        camera = CameraParams(
            center_xyz=params.center, target_xy=params.target,
            roll_deg=params.roll_deg, fov_deg=params.fov_deg,
        )
        return InterpCamera(
            camera=camera,
            h_rink_to_image=h_r2i,
            h_image_to_rink=invert_homography(h_r2i),
            camera_source="batch",
            bracket_gap_sec=0.0,
            dt_to_anchor_sec=best[0] / 60.0,  # frames -> seconds at broadcast rate
        )


# ---------------------------------------------------------------------------
# Calibration: leave-one-out over gated-anchor triples
# ---------------------------------------------------------------------------


def _probe_points_in_view(anchor: PuckAnchor, n_grid: int = 9) -> np.ndarray:
    """Rink points (inches) whose true projection lands inside the frame.

    A coarse image grid pulled back through the anchor's own image->rink
    homography — probe points live exactly where pucks can appear.
    """
    us = np.linspace(0.15, 0.85, n_grid) * anchor.image_width
    vs = np.linspace(0.35, 0.9, max(3, n_grid // 2)) * anchor.image_height  # ice occupies the lower frame
    uv = np.stack(np.meshgrid(us, vs), axis=-1).reshape(-1, 2)
    ones = np.ones((len(uv), 1))
    rink = (np.hstack([uv, ones]) @ anchor.h_image_to_rink.T)
    rink = rink[:, :2] / rink[:, 2:3]
    return rink


def calibrate_clip(anchors: list[PuckAnchor], *, max_gap_sec: float = DEFAULT_MAX_GAP_SEC) -> list[dict]:
    """Leave-one-out interp error (inches) for each interior gated anchor."""
    gated = gated_anchors(anchors)
    rows: list[dict] = []
    for i in range(1, len(gated) - 1):
        a0, mid, a1 = gated[i - 1], gated[i], gated[i + 1]
        gap = a1.video_time_sec - a0.video_time_sec
        if gap <= 0 or gap > 2 * max_gap_sec:
            continue
        s = (mid.video_time_sec - a0.video_time_sec) / gap
        cam = _lerp_camera(a0.camera, a1.camera, s)
        ctx = _camera_context(cam, mid.image_width, mid.image_height, "interp", gap, 0.0)

        rink_pts = _probe_points_in_view(mid)
        own_px = project_world_points(mid.h_rink_to_image, rink_pts)
        interp_px = project_world_points(ctx.h_rink_to_image, rink_pts)
        err_px = np.hypot(*(own_px - interp_px).T)
        # local px-per-inch at each probe from the anchor's own homography
        step = project_world_points(mid.h_rink_to_image, rink_pts + np.asarray([1.0, 0.0]))
        px_per_in = np.maximum(np.hypot(*(step - own_px).T), 1e-3)
        err_in = err_px / px_per_in
        rows.append(
            {
                "video_time_sec": round(mid.video_time_sec, 3),
                "bracket_gap_sec": round(gap, 3),
                "err_in_p50": round(float(np.median(err_in)), 2),
                "err_in_p90": round(float(np.percentile(err_in, 90)), 2),
                "err_px_p50": round(float(np.median(err_px)), 2),
            }
        )
    return rows


def calibrate_corpus(
    clip_ids: list[str],
    *,
    season_start: int,
    base_directory: str | Path,
    sam_root: Path,
    max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
) -> dict:
    per_anchor: list[dict] = []
    n_clips_used = 0
    for clip_id in clip_ids:
        anchors = load_puck_anchors(clip_id, sam_root=sam_root)
        rows = calibrate_clip(anchors, max_gap_sec=max_gap_sec)
        if rows:
            n_clips_used += 1
            per_anchor.extend(rows)
    if not per_anchor:
        return {"n_clips": 0, "n_triples": 0}
    p50s = np.asarray([r["err_in_p50"] for r in per_anchor])
    gaps = np.asarray([r["bracket_gap_sec"] for r in per_anchor])
    report = {
        "n_clips": n_clips_used,
        "n_triples": len(per_anchor),
        "err_in_p50": round(float(np.median(p50s)), 2),
        "err_in_p68": round(float(np.percentile(p50s, 68)), 2),
        "err_in_p90": round(float(np.percentile(p50s, 90)), 2),
        "bracket_gap_sec_p50": round(float(np.median(gaps)), 3),
        "bracket_gap_sec_p90": round(float(np.percentile(gaps, 90)), 3),
        "by_gap": {},
    }
    for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0)):
        sel = (gaps >= lo) & (gaps < hi)
        if sel.any():
            report["by_gap"][f"{lo}-{hi}s"] = {
                "n": int(sel.sum()),
                "err_in_p50": round(float(np.median(p50s[sel])), 2),
                "err_in_p90": round(float(np.percentile(p50s[sel], 90)), 2),
            }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--clips", default=None, help="Comma-separated clip ids (default: all sam-root clips).")
    parser.add_argument("--limit-clips", type=int, default=None)
    parser.add_argument("--season-start", type=int, default=t_config.DEFAULT_SEASON_START)
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--sam-root", default=None)
    parser.add_argument("--max-gap-sec", type=float, default=DEFAULT_MAX_GAP_SEC)
    parser.add_argument("--out", default=None, help="Report path (default: puck intermediate dir).")
    args = parser.parse_args(argv)
    if not args.calibrate:
        raise SystemExit("only --calibrate is implemented as a CLI action")

    sam_root = Path(args.sam_root) if args.sam_root else p_config.default_sam_root(args.season_start, args.base_directory)
    if args.clips:
        clip_ids = [c.strip() for c in args.clips.split(",") if c.strip()]
    else:
        clip_ids = sorted(p.name for p in sam_root.iterdir() if p.is_dir())
    if args.limit_clips:
        clip_ids = clip_ids[: args.limit_clips]

    report = calibrate_corpus(
        clip_ids,
        season_start=args.season_start,
        base_directory=args.base_directory,
        sam_root=sam_root,
        max_gap_sec=args.max_gap_sec,
    )
    out = Path(args.out) if args.out else (
        p_config.puck_intermediate_dir(args.season_start, args.base_directory) / CALIBRATION_FILENAME
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    print(f"[camera_interp] triples: {report.get('n_triples', 0)} over {report.get('n_clips', 0)} clips")
    if report.get("n_triples"):
        print(
            f"[camera_interp] err_in p50/p68/p90: {report['err_in_p50']}/{report['err_in_p68']}/{report['err_in_p90']}"
            f"  bracket gap p50 {report['bracket_gap_sec_p50']}s"
        )
        for k, v in report["by_gap"].items():
            print(f"[camera_interp]   gap {k}: n={v['n']} p50 {v['err_in_p50']} p90 {v['err_in_p90']}")
    print(f"[camera_interp] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
