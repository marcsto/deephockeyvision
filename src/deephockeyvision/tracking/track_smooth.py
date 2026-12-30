"""Stage C: per-track trajectory smoothing.

Each rink-coordinate track from Stage B is a sequence of noisy footpoint
measurements with gaps (missed detections, stitched fragments). This runs the
shared robust smoother (``robust_smoother.smooth``, a constant-velocity Kalman +
RTS pass with an IRLS/Huber outer loop) over the track's ``(x, y)`` series to
produce a smooth trajectory with velocities and per-frame uncertainty:

  * measurement noise ``R`` per frame is the Stage-B ``sigma_in`` (the
    learned σ when the XY head ran, else the heuristic noise model);
  * process noise ``q`` bounds acceleration (``noise_model.DEFAULT_Q``);
  * gaps are smoothed through and flagged ``interpolated`` (the smoother coasts
    with growing covariance — no hallucinated players beyond the track ends);
  * gross outliers (footpoint glitches) are down-weighted, not deleted.

Output is produced on the clip's frame grid over the track's span, so a
consumer gets one row per frame per track — including the coasted/stitched
frames the tracker itself left empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from deephockeyvision.tracking.noise_model import DEFAULT_Q_IN2_S3
from deephockeyvision.tracking.robust_smoother import smooth
from deephockeyvision.tracking.tracker import RinkTrack


@dataclass(frozen=True)
class TrackSmoothConfig:
    q_in2_s3: float = DEFAULT_Q_IN2_S3
    huber_delta: float = 2.5
    iterations: int = 3
    init_rate_std: float = 500.0  # in/s; a skater tops out ~480


@dataclass
class SmoothedFrame:
    frame_index: int
    video_time_sec: float
    x: float
    y: float
    vx: float
    vy: float
    speed: float
    pos_std: float
    interpolated: bool
    ambiguous: bool = False
    border: bool = False
    x_raw: float = float("nan")  # the measurement (NaN on interpolated frames)
    y_raw: float = float("nan")


@dataclass
class SmoothedTrack:
    track_id: int
    frames: list[SmoothedFrame] = field(default_factory=list)
    team: str | None = None
    exited: bool = False


def smooth_track(
    track: RinkTrack,
    frame_grid: list[tuple[int, float]],
    config: TrackSmoothConfig | None = None,
) -> SmoothedTrack:
    """Smooth one track onto ``frame_grid`` (sorted ``(frame_index, time)``)."""
    cfg = config or TrackSmoothConfig()
    obs_by_frame = {o.frame_index: o for o in track.real_obs}
    span = [(fi, t) for fi, t in frame_grid if track.start_index <= fi <= track.end_index]
    if not span:
        span = [(o.frame_index, o.video_time_sec) for o in track.real_obs]

    times = np.array([t for _, t in span], dtype=float)
    values = np.full((len(span), 2), np.nan)
    sigmas = np.full(len(span), 0.0)
    default_sigma = float(np.median([o.sigma_in for o in track.real_obs]))
    flags: list[tuple[bool, bool]] = []  # (ambiguous, border) per frame
    for k, (fi, _) in enumerate(span):
        o = obs_by_frame.get(fi)
        if o is not None:
            values[k] = (o.x, o.y)
            sigmas[k] = o.sigma_in
            flags.append((o.ambiguous, o.border))
        else:
            sigmas[k] = default_sigma  # unused (NaN row) but keeps the array finite
            flags.append((False, False))

    result = smooth(
        times,
        values,
        sigmas,
        cfg.q_in2_s3,
        huber_delta=cfg.huber_delta,
        iterations=cfg.iterations,
        init_rate_std=cfg.init_rate_std,
    )

    frames: list[SmoothedFrame] = []
    for k, (fi, t) in enumerate(span):
        vx, vy = float(result.rate[k, 0]), float(result.rate[k, 1])
        amb, border = flags[k]
        frames.append(
            SmoothedFrame(
                frame_index=fi,
                video_time_sec=t,
                x=round(float(result.value[k, 0]), 1),
                y=round(float(result.value[k, 1]), 1),
                vx=round(vx, 1),
                vy=round(vy, 1),
                speed=round(float(np.hypot(vx, vy)), 1),
                pos_std=round(float(np.hypot(result.value_std[k, 0], result.value_std[k, 1])), 1),
                interpolated=not bool(result.observed[k]),
                ambiguous=amb,
                border=border,
                x_raw=round(float(values[k, 0]), 1) if result.observed[k] else float("nan"),
                y_raw=round(float(values[k, 1]), 1) if result.observed[k] else float("nan"),
            )
        )
    return SmoothedTrack(track_id=track.track_id, frames=frames, team=track.team_vote(), exited=track.exited)


def smooth_tracks(
    tracks: list[RinkTrack],
    frame_grid: list[tuple[int, float]],
    config: TrackSmoothConfig | None = None,
) -> list[SmoothedTrack]:
    return [smooth_track(t, frame_grid, config) for t in tracks]


def frame_grid_from_payload(payload: dict) -> list[tuple[int, float]]:
    """Sorted ``(frame_index, video_time_sec)`` over the payload's frames."""
    grid = [(int(f["frame_index"]), float(f["video_time_sec"])) for f in payload["frames"]]
    return sorted(grid)
