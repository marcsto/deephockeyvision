"""Whose puck is it when the tracker is silent — read from the occupancy map.

The occupancy smoother keeps a probability map of the puck on every
frame (``puck.occupancy_inferred_pass`` stores it beside its sidecar). One
point taken from that map answers *where*; possession asks *whose*, and a
point is the wrong summary for that: a tight blob between two players names
one of them by coin flip, while a blob smeared along one skater's path names
nobody although every bit of it is his. So this module asks the map itself.

For a possession-grid frame on which the tracker has no puck, the map is
split among the players the decoder sees: each rink cell goes to its nearest
player if he is within the decoder's reach, and the rest is free ice. Then:

- **one player holds most of the map** (``min_share``) → a puck sample at the
  centroid of his share. A player's share is a convex region (the cells
  nearer to him than to anyone else, within reach), so that sample is nearest
  to him and in reach by construction — the unchanged decoder reads it as his;
- unless the tracker's own neighbouring sightings say the puck cannot be on
  his stick: getting there from the last sighting, or from there to the next
  one, would take more than ``max_speed_in_s`` (a puck already released, or
  not yet received);
- and not before the tracker's first sighting of the clip
  (``require_prior_sighting``): there the map is extrapolating backward only,
  and its claims measured clearly worse;
- **otherwise nothing is added** and the frame is decoded exactly as today.

``min_free`` is an optional extra, off in the adopted operating point: when
most of the map is free ice (within reach of nobody), add a sample at the peak
of the free mass, which the decoder reads as loose or in flight. On the
development sample it turned no-calls into loose calls that were right less
than half the time.

Tracker frames are never touched, and neither are frames inside a
non-broadcast camera interval. The decoder and the gap-filler are unchanged;
only their puck input gains samples, marked ``puck_state: "inferred"``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from deephockeyvision.possession.heuristic import V0

RULE_VERSION = "occupancy_who_v001"
INFERRED_STATE = "inferred"


@dataclass(frozen=True)
class WhoConfig:
    """Operating point of the rule. Chosen on the development sample
    (possdev250, 250 clips / 135 games of 2025-26), never on a read sample:
    0.8 is the knee — below it right-call stops growing while the precision
    of control, of the named player and of turnovers keeps falling."""

    min_share: float = 0.8          # one player's share of the map
    min_free: float | None = None   # share within reach of nobody (None: never call free ice)
    max_speed_in_s: float = 700.0   # implied puck speed to/from tracker sightings
    require_prior_sighting: bool = True   # no player claim before the tracker's first sighting
    speed_slack_s: float = 0.1      # the grid's sampling tolerance
    reach_in: float = V0.reach_in   # the decoder's own control radius
    map_tol_s: float = 0.06         # a map step this close to the frame's instant

    def manifest(self) -> dict:
        return {"version": RULE_VERSION, **asdict(self)}


WHO_V1 = WhoConfig()


@dataclass(frozen=True)
class PlayerSplit:
    """A probability map divided among players."""

    shares: np.ndarray       # (n_players,) mass nearest to and within reach of each
    centroids: np.ndarray    # (n_players, 2) centroid of each share (the player if empty)
    free: float              # mass within reach of nobody
    free_xy: tuple[float, float]   # peak of the free mass


def split_among_players(post: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray,
                        players_xy: np.ndarray, reach_in: float) -> PlayerSplit:
    """Split ``post`` (sums to 1) among players at ``players_xy`` (n, 2)."""
    players_xy = np.asarray(players_xy, dtype=np.float64).reshape(-1, 2)
    post = np.asarray(post, dtype=np.float64)
    n = len(players_xy)
    if n == 0:
        peak = int(post.argmax())
        row, col = divmod(peak, post.shape[1])
        return PlayerSplit(np.zeros(0), np.zeros((0, 2)), float(post.sum()),
                           (float(grid_x[row, col]), float(grid_y[row, col])))
    dist = np.hypot(grid_x[..., None] - players_xy[:, 0], grid_y[..., None] - players_xy[:, 1])
    nearest = dist.argmin(axis=-1)
    in_reach = dist.min(axis=-1) <= reach_in
    shares = np.bincount(nearest[in_reach], weights=post[in_reach], minlength=n)
    sum_x = np.bincount(nearest[in_reach], weights=(post * grid_x)[in_reach], minlength=n)
    sum_y = np.bincount(nearest[in_reach], weights=(post * grid_y)[in_reach], minlength=n)
    held = shares > 0
    centroids = players_xy.copy()
    centroids[held, 0] = sum_x[held] / shares[held]
    centroids[held, 1] = sum_y[held] / shares[held]
    free_map = np.where(in_reach, 0.0, post)
    row, col = divmod(int(free_map.argmax()), post.shape[1])
    return PlayerSplit(shares, centroids, float(free_map.sum()),
                       (float(grid_x[row, col]), float(grid_y[row, col])))


class ClipMaps:
    """The stored occupancy maps of one clip, looked up by video time."""

    def __init__(self, fi: np.ndarray, t: np.ndarray, valid: np.ndarray, maps: np.ndarray):
        from deephockeyvision.puck.occupancy_smoother import RINK_LENGTH_IN, RinkGrid

        self.fi, self.t, self.valid, self.maps = fi, np.asarray(t, dtype=np.float64), valid, maps
        if maps.ndim != 3 or len(maps) != len(self.t):
            raise ValueError("Occupancy maps and their step times disagree")
        grid = RinkGrid.build(RINK_LENGTH_IN / maps.shape[2])
        if grid.shape != maps.shape[1:]:
            raise ValueError(f"Occupancy maps of shape {maps.shape[1:]} do not cover the rink grid")
        self.grid = grid
        self.grid_x, self.grid_y = grid.x_in, grid.y_in

    @classmethod
    def load(cls, path: str | Path) -> "ClipMaps | None":
        from deephockeyvision.puck.occupancy_inferred_pass import load_maps

        loaded = load_maps(path)
        return cls(*loaded) if loaded is not None else None

    def at(self, t_video: float, tol_s: float) -> np.ndarray | None:
        """The map of the usable step nearest to ``t_video`` (``None`` if none is within ``tol_s``)."""
        if not len(self.t):
            return None
        k = int(np.abs(self.t - t_video).argmin())
        if abs(float(self.t[k]) - t_video) > tol_s or not bool(self.valid[k]):
            return None
        return self.maps[k]


def _puck(frame: dict) -> dict | None:
    return next((e for e in frame.get("entities") or [] if e.get("type") == "puck"), None)


def add_inferred_puck(frames: Sequence[dict], video_times: Sequence[float], maps: ClipMaps | None,
                      config: WhoConfig = WHO_V1) -> tuple[list[dict], Counter]:
    """``frames`` with puck samples added where the map says whose puck it is.

    ``frames`` are possession-grid frames in the decoder's input shape
    (``time_sec`` + ``entities``); ``video_times`` gives each frame's
    instant on the clip's video clock, the clock the maps are stored on. The
    input is not mutated. The counter tallies what was added (``player``,
    ``free``) and what the speed check refused (``too_fast``).

    Every tracker-silent frame that has a usable map also comes back with an
    ``occupancy`` block — ``shares`` (player id → his share of the map),
    ``free`` and ``point`` (the map's own estimate and its 72-in confidence) —
    whether or not the rule added a sample: the map-aware gap-filler
    (``gapfill.MAP_FEATURES``) reads it. The decoder ignores it.
    """
    from deephockeyvision.puck.occupancy_smoother import OccupancyConfig, estimate

    estimate_config = OccupancyConfig()
    counts: Counter = Counter()
    if maps is None:
        return list(frames), counts
    if len(frames) != len(video_times):
        raise ValueError("One video time per frame is required")
    sightings = [(i, float(f["time_sec"]), float(p["x"]), float(p["y"]))
                 for i, f in enumerate(frames) if (p := _puck(f)) is not None]
    seen_at = [s[0] for s in sightings]
    out: list[dict] = []
    for i, frame in enumerate(frames):
        out.append(frame)
        if frame.get("camera_trust") == "non_broadcast" or _puck(frame) is not None:
            continue
        skaters = [e for e in frame.get("entities") or []
                   if e.get("type") == "skater" and e.get("player_id") is not None]
        if not skaters:
            continue
        post = maps.at(float(video_times[i]), config.map_tol_s)
        if post is None:
            continue
        split = split_among_players(post, maps.grid_x, maps.grid_y,
                                    np.array([[e["x"], e["y"]] for e in skaters]), config.reach_in)
        est = estimate(post.astype(np.float64), maps.grid, estimate_config)
        frame = {**frame, "occupancy": {
            "shares": {str(e["player_id"]): round(float(share), 4)
                       for e, share in zip(skaters, split.shares)},
            "free": round(split.free, 4),
            "point": (round(est.x_in, 1), round(est.y_in, 1), round(est.confidence, 4)),
        }}
        out[-1] = frame
        top = int(split.shares.argmax())
        point = kind = None
        if split.shares[top] >= config.min_share:
            x, y = (float(v) for v in split.centroids[top])
            k = int(np.searchsorted(seen_at, i))
            neighbours = ([sightings[k - 1]] if k > 0 else []) + ([sightings[k]] if k < len(sightings) else [])
            t_here = float(frame["time_sec"])
            if config.require_prior_sighting and k == 0:
                counts["no_prior_sighting"] += 1
            elif any(math.hypot(sx - x, sy - y) / (abs(st - t_here) + config.speed_slack_s)
                     > config.max_speed_in_s for _j, st, sx, sy in neighbours):
                counts["too_fast"] += 1
            else:
                point, kind = (x, y), "player"
        if point is None and config.min_free is not None and split.free >= config.min_free:
            point, kind = split.free_xy, "free"
        if point is None:
            continue
        counts[kind] += 1
        out[-1] = {**frame, "entities": [*frame["entities"],
                                         {"type": "puck", "x": round(point[0], 1), "y": round(point[1], 1),
                                          "puck_state": INFERRED_STATE, "vx": 0.0, "vy": 0.0}]}
    return out, counts
