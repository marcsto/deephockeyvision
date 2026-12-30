"""Offline, identity-aware multi-hypothesis association over rink observations.

This is the non-neural existence proof between the current causal tracker/join
and a learned track-query model.  The current product commits detections to
anonymous tracks using motion and only attaches identity later.  Here the state
is a *roster player* from the beginning, and motion, team, and delayed identity
evidence participate in one window-level search.

The solver is intentionally an experimental parallel arm:

* it consumes existing camera payload detections and identity-segment evidence;
* a bounded beam retains several frame-assignment hypotheses through contact;
* an observation can expose capacity >1, representing one merged box shared by
  multiple latent players (``graph_capacity``/``merge_capacity``);
* missed/occluded states are explicit assignment columns;
* later number/ReID evidence can select a hypothesis whose earlier assignments
  differ from the locally cheapest choice;
* output is a normal ``tracks`` payload tagged ``identity_graph_v001``.

Saved identity segments currently contain confident player assignments rather
than raw per-crop number/ReID distributions.  The payload adapter uses those
claims as unary evidence.  Callers running closer to the identity network can
put a ``player_scores`` mapping on detections to supply richer number/ReID
posteriors without changing the solver.

This module does not replace ``tracking.tracker`` by default.  Run one segment::

    python -m deephockeyvision.tracking.identity_graph \
      --payload segment.json --identity identity_segment.json --out graph.json
"""

from __future__ import annotations

import argparse
import copy
import heapq
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from deephockeyvision.tracking.build_tracks import _track_to_dict
from deephockeyvision.tracking.camera_geometry import CameraParams
from deephockeyvision.tracking.dedup import DedupConfig
from deephockeyvision.tracking.noise_model import MeasurementNoiseConfig
from deephockeyvision.tracking.track_smooth import frame_grid_from_payload, smooth_tracks
from deephockeyvision.tracking.tracker import RinkTrack, TrackFrameObs, _extract_frame_detections


GRAPH_VERSION = "identity_graph_v001"
_INF = 1.0e9


@dataclass(frozen=True)
class GraphConfig:
    """Association costs are dimensionless negative-log-like penalties."""

    beam_width: int = 32
    assignments_per_hypothesis: int = 6
    identity_weight: float = 8.0
    identity_floor: float = 0.01
    # No evidence is less informative than a decisive match, but preferable to
    # an explicit conflicting claim. Without this middle cost, the optimizer
    # would avoid labelled observations because -log(.99) is slightly > 0
    # while an anonymous observation incorrectly cost exactly zero.
    unknown_identity_cost: float = 2.0
    team_mismatch_cost: float = 8.0
    team_conf_min: float = 0.70
    motion_sigma_floor_in: float = 24.0
    motion_cost_cap: float = 24.0
    max_speed_in_s: float = 480.0
    speed_gate_slack_sigma: float = 3.0
    spawn_cost: float = 1.5
    # A roster token is not proof the player is visible. Before its first
    # number/ReID anchor, spawning on an anonymous same-team detection is a
    # hallucination; staying dormant must be cheaper.
    unanchored_spawn_cost: float = 10.0
    unborn_miss_cost: float = 1.0
    # Deliberately above a plausible one-frame motion residual: abstention is
    # allowed, but the graph must not improve apparent purity by silently
    # dropping a visible named player at every difficult turn.
    miss_cost: float = 8.0
    miss_growth: float = 0.20
    detection_conf_weight: float = 0.25
    merged_extra_use_cost: float = 0.75
    velocity_update: float = 0.65
    identity_iou_min: float = 0.25
    max_identity_frame_offset: int = 1
    min_real_observations: int = 2
    max_component_players: int = 6
    output_min_identity_anchor: float = 0.40

    def validate(self) -> None:
        if self.beam_width < 1 or self.assignments_per_hypothesis < 1:
            raise ValueError("beam widths must be positive")
        if not 0 < self.identity_floor < 1:
            raise ValueError("identity_floor must be in (0, 1)")
        if not 0 <= self.velocity_update <= 1:
            raise ValueError("velocity_update must be in [0, 1]")
        if self.max_component_players < 1:
            raise ValueError("max_component_players must be positive")
        if not 0 <= self.output_min_identity_anchor <= 1:
            raise ValueError("output_min_identity_anchor must be in [0, 1]")


@dataclass(frozen=True)
class GraphPlayer:
    player_id: str
    name: str | None = None
    team: str | None = None
    sweater: int | None = None


@dataclass
class GraphObservation:
    observation_id: int
    frame_index: int
    video_time_sec: float
    x: float
    y: float
    sigma_in: float
    bbox: tuple[float, float, float, float]
    u: float
    v: float
    conf: float = 1.0
    team: str | None = None
    team_conf: float = 0.0
    capacity: int = 1
    identity_scores: dict[str, float] = field(default_factory=dict)
    border: bool = False
    source: dict | None = field(default=None, repr=False)


@dataclass(frozen=True)
class GraphFrame:
    frame_index: int
    video_time_sec: float
    observations: tuple[GraphObservation, ...]


@dataclass(frozen=True)
class _PlayerState:
    seen: bool = False
    last_x: float = 0.0
    last_y: float = 0.0
    last_t: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    misses: int = 0


@dataclass(frozen=True)
class _Hypothesis:
    score: float
    states: tuple[_PlayerState, ...]
    # One observation id (or None) per player, per processed frame.
    paths: tuple[tuple[int | None, ...], ...]


@dataclass
class GraphResult:
    tracks: list[RinkTrack]
    players_by_track: dict[int, GraphPlayer]
    score: float
    assignments: list[dict]
    diagnostics: dict


def _path_sort_key(paths: tuple[tuple[int | None, ...], ...]) -> tuple[tuple[int, ...], ...]:
    """Comparable deterministic form (Python cannot order ``None`` vs int)."""
    return tuple(tuple(-1 if value is None else int(value) for value in path) for path in paths)


def _iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _solve_assignment(
    cost: np.ndarray,
    forbidden: frozenset[tuple[int, int]],
    fixed: tuple[tuple[int, int], ...] = (),
) -> tuple[float, tuple[int, ...]] | None:
    work = np.asarray(cost, dtype=float).copy()
    for row, col in forbidden:
        work[row, col] = _INF
    fixed_cols = set()
    for row, col in fixed:
        if col in fixed_cols or (row, col) in forbidden or cost[row, col] >= _INF / 2:
            return None
        fixed_cols.add(col)
        work[row, :] = _INF
        work[:, col] = _INF
        work[row, col] = cost[row, col]
    rows, cols = linear_sum_assignment(work)
    if len(rows) != work.shape[0]:
        return None
    chosen = np.full(work.shape[0], -1, dtype=int)
    chosen[rows] = cols
    vals = work[rows, cols]
    if np.any(vals >= _INF / 2):
        return None
    return float(vals.sum()), tuple(int(v) for v in chosen)


def k_best_assignments(cost: np.ndarray, k: int) -> list[tuple[float, tuple[int, ...]]]:
    """Return up to ``k`` low-cost unique assignments.

    Murty's disjoint partition is used instead of committing to the single
    Hungarian solution. Each popped assignment creates at most ``n_players``
    children by fixing its prefix and forbidding the next chosen edge. This is
    exact for the requested K and, critically, avoids the duplicate constraint
    explosion of a naive forbidden-edge search.
    """
    if cost.ndim != 2 or cost.shape[0] > cost.shape[1]:
        raise ValueError("cost must be a rectangular matrix with rows <= columns")
    start_forbidden = frozenset()
    start_fixed: tuple[tuple[int, int], ...] = ()
    solved = _solve_assignment(cost, start_forbidden, start_fixed)
    if solved is None:
        return []
    # score, assignment, serial, fixed-prefix, forbidden edges
    heap: list[
        tuple[float, tuple[int, ...], int, tuple[tuple[int, int], ...], frozenset[tuple[int, int]]]
    ] = [(solved[0], solved[1], 0, start_fixed, start_forbidden)]
    seen_nodes = {(start_fixed, start_forbidden)}
    out: list[tuple[float, tuple[int, ...]]] = []
    serial = 1
    while heap and len(out) < k:
        score, assignment, _, fixed, forbidden = heapq.heappop(heap)
        out.append((score, assignment))
        prefix_len = len(fixed)
        for split_row in range(prefix_len, cost.shape[0]):
            child_fixed = fixed + tuple((row, assignment[row]) for row in range(prefix_len, split_row))
            child_forbidden = forbidden | {(split_row, assignment[split_row])}
            node_key = (child_fixed, child_forbidden)
            if node_key in seen_nodes:
                continue
            seen_nodes.add(node_key)
            result = _solve_assignment(cost, child_forbidden, child_fixed)
            if result is None:
                continue
            heapq.heappush(heap, (result[0], result[1], serial, child_fixed, child_forbidden))
            serial += 1
    return out


def _observation_cost(player: GraphPlayer, state: _PlayerState, obs: GraphObservation, cfg: GraphConfig) -> float:
    if state.seen:
        dt = max(obs.video_time_sec - state.last_t, 1.0 / 120.0)
        px, py = state.last_x + state.vx * dt, state.last_y + state.vy * dt
        dist = math.hypot(obs.x - px, obs.y - py)
        sigma = max(cfg.motion_sigma_floor_in, float(obs.sigma_in))
        hard_gate = cfg.max_speed_in_s * dt + cfg.speed_gate_slack_sigma * sigma
        if dist > hard_gate:
            return _INF
        z = dist / sigma
        cost = min(0.5 * z * z, cfg.motion_cost_cap)
    else:
        cost = cfg.spawn_cost
        if float(obs.identity_scores.get(player.player_id, 0.0)) < cfg.output_min_identity_anchor:
            cost += cfg.unanchored_spawn_cost

    if obs.identity_scores:
        p = max(cfg.identity_floor, min(1.0, float(obs.identity_scores.get(player.player_id, cfg.identity_floor))))
        cost += cfg.identity_weight * -math.log(p)
    else:
        cost += cfg.unknown_identity_cost
    if (
        player.team in {"home", "away"}
        and obs.team in {"home", "away"}
        and player.team != obs.team
        and obs.team_conf >= cfg.team_conf_min
    ):
        cost += cfg.team_mismatch_cost * obs.team_conf
    conf = max(0.01, min(1.0, float(obs.conf)))
    cost += cfg.detection_conf_weight * -math.log(conf)
    return cost


def _cost_matrix(
    players: tuple[GraphPlayer, ...], states: tuple[_PlayerState, ...], frame: GraphFrame, cfg: GraphConfig
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    slots: list[tuple[int, int]] = []
    for oi, obs in enumerate(frame.observations):
        for use in range(max(1, int(obs.capacity))):
            slots.append((oi, use))
    n_players = len(players)
    cost = np.full((n_players, len(slots) + n_players), _INF, dtype=float)
    for pi, (player, state) in enumerate(zip(players, states)):
        for col, (oi, use) in enumerate(slots):
            value = _observation_cost(player, state, frame.observations[oi], cfg)
            if value < _INF / 2:
                cost[pi, col] = value + use * cfg.merged_extra_use_cost
        # A dedicated miss column prevents the Hungarian solver from assigning
        # one player's miss token to another player.
        miss = (cfg.miss_cost + cfg.miss_growth * state.misses) if state.seen else cfg.unborn_miss_cost
        # A decisive number/ReID observation is also evidence that the player
        # is visible.  Penalize choosing "miss" in that case; otherwise unary
        # NLL would distinguish observations but could never beat abstention.
        visible_evidence = max((o.identity_scores.get(player.player_id, 0.0) for o in frame.observations), default=0.0)
        if visible_evidence > cfg.identity_floor:
            miss += cfg.identity_weight * -math.log(max(cfg.identity_floor, 1.0 - visible_evidence))
        cost[pi, len(slots) + pi] = miss
    return cost, slots


def _advance(
    hyp: _Hypothesis,
    frame: GraphFrame,
    assignment: tuple[int, ...],
    assignment_cost: float,
    slots: list[tuple[int, int]],
    cfg: GraphConfig,
) -> _Hypothesis:
    new_states: list[_PlayerState] = []
    paths: list[tuple[int | None, ...]] = []
    for pi, (state, col) in enumerate(zip(hyp.states, assignment)):
        history = hyp.paths[pi]
        if col >= len(slots):
            new_states.append(
                _PlayerState(
                    seen=state.seen,
                    last_x=state.last_x,
                    last_y=state.last_y,
                    last_t=state.last_t,
                    vx=state.vx,
                    vy=state.vy,
                    misses=state.misses + 1,
                )
            )
            paths.append(history + (None,))
            continue
        oi, _use = slots[col]
        obs = frame.observations[oi]
        if state.seen:
            dt = max(obs.video_time_sec - state.last_t, 1.0 / 120.0)
            measured_vx = (obs.x - state.last_x) / dt
            measured_vy = (obs.y - state.last_y) / dt
            alpha = cfg.velocity_update
            vx = alpha * measured_vx + (1.0 - alpha) * state.vx
            vy = alpha * measured_vy + (1.0 - alpha) * state.vy
        else:
            vx = vy = 0.0
        new_states.append(_PlayerState(True, obs.x, obs.y, obs.video_time_sec, vx, vy, 0))
        paths.append(history + (obs.observation_id,))
    return _Hypothesis(hyp.score + assignment_cost, tuple(new_states), tuple(paths))


def solve_identity_graph(
    frames: Iterable[GraphFrame], players: Iterable[GraphPlayer], config: GraphConfig | None = None
) -> GraphResult:
    """Associate a small ambiguity component over a complete offline window."""
    cfg = config or GraphConfig()
    cfg.validate()
    frames_t = tuple(sorted(frames, key=lambda f: (f.frame_index, f.video_time_sec)))
    players_t = tuple(players)
    if not frames_t:
        raise ValueError("identity graph needs at least one frame")
    if not players_t:
        raise ValueError("identity graph needs at least one roster player")
    if len({p.player_id for p in players_t}) != len(players_t):
        raise ValueError("player_id values must be unique")
    if len(players_t) > cfg.max_component_players:
        raise ValueError(
            f"identity graph received {len(players_t)} players; isolate an ambiguity component of at most "
            f"{cfg.max_component_players} players"
        )
    obs_by_id = {o.observation_id: o for frame in frames_t for o in frame.observations}
    if len(obs_by_id) != sum(len(f.observations) for f in frames_t):
        raise ValueError("observation_id values must be globally unique")

    initial = _Hypothesis(
        score=0.0,
        states=tuple(_PlayerState() for _ in players_t),
        paths=tuple(() for _ in players_t),
    )
    beam = [initial]
    expanded = 0
    for frame in frames_t:
        candidates: list[_Hypothesis] = []
        for hyp in beam:
            cost, slots = _cost_matrix(players_t, hyp.states, frame, cfg)
            alternatives = k_best_assignments(cost, cfg.assignments_per_hypothesis)
            for local_score, assignment in alternatives:
                candidates.append(_advance(hyp, frame, assignment, local_score, slots, cfg))
                expanded += 1
        if not candidates:
            raise RuntimeError(f"identity graph has no feasible hypothesis at frame {frame.frame_index}")
        candidates.sort(key=lambda h: (h.score, _path_sort_key(h.paths)))
        # Two constraint searches can yield the same history; do not spend beam
        # width on duplicates.
        unique: list[_Hypothesis] = []
        signatures = set()
        for hyp in candidates:
            if hyp.paths in signatures:
                continue
            signatures.add(hyp.paths)
            unique.append(hyp)
            if len(unique) >= cfg.beam_width:
                break
        beam = unique

    best = min(beam, key=lambda h: (h.score, _path_sort_key(h.paths)))
    tracks: list[RinkTrack] = []
    players_by_track: dict[int, GraphPlayer] = {}
    assignments: list[dict] = []
    for pi, (player, path) in enumerate(zip(players_t, best.paths)):
        real_indices = [i for i, oid in enumerate(path) if oid is not None]
        if len(real_indices) < cfg.min_real_observations:
            continue
        first, last = min(real_indices), max(real_indices)
        obs_rows: list[TrackFrameObs] = []
        last_real: GraphObservation | None = None
        for frame_i in range(first, last + 1):
            frame = frames_t[frame_i]
            oid = path[frame_i]
            if oid is None:
                if last_real is None:
                    continue
                obs_rows.append(
                    TrackFrameObs(
                        frame.frame_index,
                        frame.video_time_sec,
                        math.nan,
                        math.nan,
                        last_real.sigma_in,
                        last_real.bbox,
                        last_real.u,
                        last_real.v,
                        interpolated=True,
                        ambiguous=True,
                        team=player.team,
                    )
                )
                continue
            obs = obs_by_id[oid]
            last_real = obs
            obs_rows.append(
                TrackFrameObs(
                    frame.frame_index,
                    frame.video_time_sec,
                    obs.x,
                    obs.y,
                    obs.sigma_in,
                    obs.bbox,
                    obs.u,
                    obs.v,
                    conf=obs.conf,
                    team=obs.team or player.team,
                    team_conf=obs.team_conf,
                    border=obs.border,
                    ambiguous=obs.capacity > 1,
                    detection=obs.source,
                )
            )
            assignments.append(
                {
                    "frame_index": frame.frame_index,
                    "player_id": player.player_id,
                    "observation_id": oid,
                    "shared_observation": obs.capacity > 1,
                }
            )
        track_id = len(tracks)
        tracks.append(RinkTrack(track_id, obs_rows))
        players_by_track[track_id] = player

    use_counts: dict[int, int] = {}
    for row in assignments:
        oid = int(row["observation_id"])
        use_counts[oid] = use_counts.get(oid, 0) + 1
    shared_uses = sum(v - 1 for v in use_counts.values() if v > 1)
    return GraphResult(
        tracks=tracks,
        players_by_track=players_by_track,
        score=best.score,
        assignments=assignments,
        diagnostics={
            "frames": len(frames_t),
            "players": len(players_t),
            "observations": len(obs_by_id),
            "final_beam": len(beam),
            "hypotheses_expanded": expanded,
            "shared_observation_extra_uses": shared_uses,
        },
    )


def _identity_rows(identity_segment: dict, width_scale: float) -> tuple[dict[int, list[dict]], list[GraphPlayer]]:
    by_frame: dict[int, list[dict]] = {}
    player_meta: dict[str, GraphPlayer] = {}
    for tracklet in identity_segment.get("tracklets", []):
        pid_raw = tracklet.get("player_id")
        raw_scores = {str(k): float(v) for k, v in (tracklet.get("player_scores") or {}).items()}
        if tracklet.get("status") != "player" or (pid_raw is None and not raw_scores):
            continue
        pid = None if pid_raw is None else str(pid_raw)
        if pid is not None:
            player_meta[pid] = GraphPlayer(
                player_id=pid,
                name=tracklet.get("name"),
                team=tracklet.get("team_side"),
                sweater=tracklet.get("sweater"),
            )
        confidence = max(0.0, min(1.0, float(tracklet.get("confidence") or 0.0)))
        for row in tracklet.get("frames", []):
            if len(row) > 5 and bool(row[5]):
                continue
            fi = int(row[0])
            bbox = tuple(float(row[k]) * width_scale for k in range(1, 5))
            by_frame.setdefault(fi, []).append(
                {"player_id": pid, "bbox": bbox, "confidence": confidence, "player_scores": raw_scores}
            )
    return by_frame, sorted(player_meta.values(), key=lambda p: p.player_id)


def observations_from_payload(
    payload: dict,
    identity_segment: dict,
    *,
    identity_width: float = 1920.0,
    config: GraphConfig | None = None,
    player_ids: Iterable[str | int] | None = None,
    roster_players: Iterable[GraphPlayer] | None = None,
) -> tuple[list[GraphFrame], list[GraphPlayer]]:
    """Adapt existing payload detections and identity boxes into graph inputs."""
    cfg = config or GraphConfig()
    cfg.validate()
    if not payload.get("frame_size"):
        raise KeyError("payload lacks frame_size")
    width, height = (int(v) for v in payload["frame_size"])
    identity_by_frame, players = _identity_rows(identity_segment, width / float(identity_width))
    if roster_players is not None:
        merged = {p.player_id: p for p in players}
        # Explicit roster context is authoritative and also admits players with
        # no decisive saved identity tracklet (essential for recall experiments).
        merged.update(
            {
                str(p.player_id): GraphPlayer(str(p.player_id), p.name, p.team, p.sweater)
                for p in roster_players
            }
        )
        players = sorted(merged.values(), key=lambda p: p.player_id)
    if player_ids is not None:
        wanted = {str(v) for v in player_ids}
        players = [p for p in players if p.player_id in wanted]
    player_set = {p.player_id for p in players}
    dedup_cfg = DedupConfig()
    noise_cfg = MeasurementNoiseConfig()
    frames: list[GraphFrame] = []
    next_oid = 0
    for frame in payload.get("frames", []):
        if not frame.get("passed_gate", True) or not frame.get("camera"):
            continue
        fi = int(frame["frame_index"])
        t = float(frame["video_time_sec"])
        cam = CameraParams.from_record(frame["camera"])
        h_i2r = cam.image_to_rink(width, height)
        detections = _extract_frame_detections(frame, h_i2r, width, height, dedup_cfg, noise_cfg)
        observations: list[GraphObservation] = []
        for det in detections:
            source = det.get("source") or {}
            scores = {str(k): float(v) for k, v in (source.get("player_scores") or {}).items() if str(k) in player_set}
            if not scores:
                candidates: list[dict] = []
                for offset in range(cfg.max_identity_frame_offset + 1):
                    fis = (fi,) if offset == 0 else (fi - offset, fi + offset)
                    for id_fi in fis:
                        candidates.extend(identity_by_frame.get(id_fi, []))
                    if candidates:
                        break
                for vote in candidates:
                    overlap = _iou(det["bbox"], vote["bbox"])
                    if overlap < cfg.identity_iou_min:
                        continue
                    if vote.get("player_scores"):
                        for pid, probability in vote["player_scores"].items():
                            if pid not in player_set:
                                continue
                            strength = float(probability) * overlap
                            scores[pid] = max(scores.get(pid, 0.0), strength)
                    elif vote["player_id"] in player_set:
                        strength = float(vote["confidence"]) * overlap
                        scores[vote["player_id"]] = max(scores.get(vote["player_id"], 0.0), strength)
                # Keep absolute confidence.  Normalizing a lone 0.4-confidence
                # claim to 1.0 would turn the current assignment heuristic into
                # false certainty, exactly the failure this graph must expose.
            capacity = int(source.get("graph_capacity") or source.get("merge_capacity") or 1)
            # De-merge output already contains one observation per slot; sharing
            # each of those again would double count the companion head.
            if source.get("demerge_group") is not None:
                capacity = 1
            observations.append(
                GraphObservation(
                    observation_id=next_oid,
                    frame_index=fi,
                    video_time_sec=t,
                    x=float(det["x"]),
                    y=float(det["y"]),
                    sigma_in=float(det["sigma_in"]),
                    bbox=tuple(det["bbox"]),
                    u=float(det["u"]),
                    v=float(det["v"]),
                    conf=float(det.get("conf") or 1.0),
                    team=det.get("team"),
                    team_conf=float(det.get("team_conf") or 0.0),
                    capacity=max(1, capacity),
                    identity_scores=scores,
                    border=bool(det.get("border")),
                    source=source,
                )
            )
            next_oid += 1
        frames.append(GraphFrame(fi, t, tuple(observations)))
    return frames, players


def build_identity_graph_payload(
    payload: dict,
    identity_segment: dict,
    config: GraphConfig | None = None,
    *,
    identity_width: float = 1920.0,
    player_ids: Iterable[str | int] | None = None,
    frame_range: tuple[int, int] | None = None,
    roster_players: Iterable[GraphPlayer] | None = None,
) -> dict:
    """Return a normal, separately versioned tracks payload for graph A/Bs."""
    cfg = config or GraphConfig()
    if frame_range is not None:
        lo, hi = (int(v) for v in frame_range)
        if hi < lo:
            raise ValueError("frame_range end must be >= start")
        graph_payload = dict(payload, frames=[f for f in payload.get("frames", []) if lo <= int(f["frame_index"]) <= hi])
        if not graph_payload["frames"]:
            raise ValueError(f"payload has no frames in range {lo}..{hi}")
    else:
        graph_payload = payload
    frames, players = observations_from_payload(
        graph_payload,
        identity_segment,
        identity_width=identity_width,
        config=cfg,
        player_ids=player_ids,
        roster_players=roster_players,
    )
    result = solve_identity_graph(frames, players, cfg)
    smoothed = smooth_tracks(result.tracks, frame_grid_from_payload(graph_payload))
    out = copy.deepcopy(graph_payload)
    out["tracking_version"] = GRAPH_VERSION
    out["identity_graph"] = {"config": asdict(cfg), "score": result.score, "diagnostics": result.diagnostics}
    out["tracks"] = []
    obs_by_id = {o.observation_id: o for frame in frames for o in frame.observations}
    for track, smooth in zip(result.tracks, smoothed):
        row = _track_to_dict(smooth)
        player = result.players_by_track[track.track_id]
        assignment_by_frame = {
            int(a["frame_index"]): obs_by_id[int(a["observation_id"])]
            for a in result.assignments
            if a["player_id"] == player.player_id
        }
        # Preserve the discrete association decision alongside the smoothed
        # trajectory.  Correction-layer consumers must be able to relabel the
        # production track that owned an observation without adopting this
        # experimental arm's independently smoothed coordinates.
        for frame_row in row["frames"]:
            obs = assignment_by_frame.get(int(frame_row["frame_index"]))
            if obs is None:
                continue
            frame_row["graph_observation_id"] = int(obs.observation_id)
            frame_row["graph_identity_score"] = round(float(obs.identity_scores.get(player.player_id, 0.0)), 4)
            frame_row["graph_raw_x_in"] = round(float(obs.x), 2)
            frame_row["graph_raw_y_in"] = round(float(obs.y), 2)
            source_track_id = (obs.source or {}).get("track_id")
            if source_track_id is not None:
                frame_row["graph_source_track_id"] = int(source_track_id)
            demerge_group = (obs.source or {}).get("demerge_group")
            if demerge_group is not None:
                frame_row["graph_demerge_group"] = str(demerge_group)
                frame_row["graph_demerge_presence"] = float((obs.source or {}).get("demerge_presence") or 0.0)
        anchor_scores = [
            obs_by_id[int(a["observation_id"])].identity_scores.get(player.player_id, 0.0)
            for a in result.assignments
            if a["player_id"] == player.player_id
        ]
        anchor_confidence = max(anchor_scores, default=0.0)
        named = anchor_confidence >= cfg.output_min_identity_anchor
        row["identity"] = {
            "player_id": (int(player.player_id) if player.player_id.isdigit() else player.player_id) if named else None,
            "name": player.name if named else None,
            "team_side": player.team if named else None,
            "sweater": player.sweater if named else None,
            # Strongest independent-looking anchor, not a calibrated posterior.
            # Keep the source tag so consumers cannot confuse it with the join's
            # local softmax confidence.
            "confidence": round(anchor_confidence, 3),
            "candidate_player_id": int(player.player_id) if player.player_id.isdigit() else player.player_id,
            "source": GRAPH_VERSION,
        }
        out["tracks"].append(row)
    out["n_tracks"] = len(out["tracks"])

    # Keep the source detection linkage one-to-many.  A merged box may support
    # two graph tracks, so overwriting a singular ``track_id`` would recreate
    # the one-box/one-player assumption this arm is testing.
    links: dict[tuple[int, tuple[float, ...]], list[int]] = {}
    # Assignments retain observation ids, while RinkTrack observations retain
    # the original box; build the stable JSON linkage from the latter.
    for track in result.tracks:
        for obs in track.real_obs:
            key = (obs.frame_index, tuple(round(float(v), 1) for v in obs.bbox))
            links.setdefault(key, []).append(track.track_id)
    for frame in out.get("frames", []):
        fi = int(frame["frame_index"])
        for det in frame.get("players", []):
            key = (fi, tuple(round(float(v), 1) for v in det["bbox"]))
            tids = sorted(set(links.get(key, [])))
            if tids:
                det["graph_track_ids"] = tids
    return out


def _read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--payload", required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--identity-width", type=float, default=1920.0)
    parser.add_argument("--players", default=None, help="Optional comma-separated player ids; use a small ambiguity component.")
    parser.add_argument("--roster", default=None, help="Optional JSON with players[{player_id,name,team/team_side,sweater}] for unnamed hypotheses.")
    parser.add_argument("--frame-start", type=int, default=None)
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--beam-width", type=int, default=32)
    parser.add_argument("--assignments-per-hypothesis", type=int, default=6)
    args = parser.parse_args(argv)
    cfg = GraphConfig(beam_width=args.beam_width, assignments_per_hypothesis=args.assignments_per_hypothesis)
    player_ids = [v.strip() for v in args.players.split(",") if v.strip()] if args.players else None
    roster_players = None
    if args.roster:
        roster_payload = _read(args.roster)
        roster_players = [
            GraphPlayer(
                player_id=str(row["player_id"]),
                name=row.get("name"),
                team=row.get("team_side") or row.get("team"),
                sweater=row.get("sweater"),
            )
            for row in roster_payload.get("players", [])
        ]
    if (args.frame_start is None) != (args.frame_end is None):
        parser.error("--frame-start and --frame-end must be supplied together")
    frame_range = None if args.frame_start is None else (args.frame_start, args.frame_end)
    result = build_identity_graph_payload(
        _read(args.payload),
        _read(args.identity),
        cfg,
        identity_width=args.identity_width,
        player_ids=player_ids,
        frame_range=frame_range,
        roster_players=roster_players,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"identity graph: {result['n_tracks']} named tracks, "
        f"score={result['identity_graph']['score']:.2f} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
