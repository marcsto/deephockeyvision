"""Puck tracker: raw puck_net peaks → one physical puck track.

The §1 reframing realized: the track is the unit of output, not the
detection. Per-frame top-K peaks (deliberately low-threshold, recall-first)
are mapped to rink coordinates through the smoothed batch camera and fed to
a single-target Viterbi over the candidate graph:

* node cost   — ``-score_weight · log(peak_score)`` (soft heatmap scores are
  fine; the tracker, not a threshold, decides);
* edge cost   — quadratic kinematic penalty ``(speed / typical)²`` with a
  hard cap at ``max_speed_in_s`` (~136 mph), plus ``miss_cost`` per skipped
  frame (coasting, bounded by ``coast_max_sec``);
* birth cost  — isolated firings (sticks, glass marks, graphics — the
  measured FP mass) cannot pay it back without kinematically consistent
  support, which is the plan's precision workhorse: track consistency over
  tighter points.

The selected path is smoothed by the robust core
(:func:`deephockeyvision.tracking.robust_smoother.smooth`) under a puck profile:
high process noise, per-frame σ, IRLS-Huber absorbing bounce corners,
``coasted`` frames as NaN observations (interpolated, growing σ), no
extrapolation. States: ``tracked`` / ``coasted`` / ``lost`` (``carried``
lands with the possession join, §7 P3 proper).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Sequence

import numpy as np

from deephockeyvision.tracking.robust_smoother import smooth

# Promoted 2026-12-13 (Tier A auto-promote, shared across production_game_run,
# entity_retrack, and production_goal_run): vectorized CSR transition builder +
# Viterbi DP (HOCKEYVISION_FAST_PUCK_TRACK=0 rolls back bit-identically).
DEFAULT_FAST_PUCK_TRACK = True
_FAST_PUCK_TRACK_ENV = "HOCKEYVISION_FAST_PUCK_TRACK"


def fast_puck_track_enabled(explicit: bool | None = None) -> bool:
    """Resolve fast vectorized puck-tracker mode (explicit > env > default)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_PUCK_TRACK_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_PUCK_TRACK)


@dataclass(frozen=True)
class PuckCandidateObs:
    """One rink-space candidate at one sampled frame."""

    frame_index: int
    t_sec: float
    x_in: float
    y_in: float
    score: float
    u: float | None = None
    v: float | None = None
    # Optional offline context. This is derived from production player
    # detections/tracks, never reference data, and is used only by explicitly enabled
    # candidate scorers. Older candidate caches omit it.
    nearest_player_in: float | None = None
    # Optional differential temporal-prior cost.  The raw detector score
    # remains authoritative for every existing score/commit/salvage gate;
    # this non-negative value affects only the Viterbi objective when the
    # explicitly experimental config switch below is enabled.
    history_cost: float = 0.0
    # Camera-only board visibility annotation.  It is deliberately carried
    # beside the candidate rather than folded into ``score`` or any tracker
    # objective: the post-track policy may hide an emitted point, but must not
    # redirect the selected path.  ``available`` distinguishes a provenanced
    # off-rink projection (height=None) from an unannotated candidate.
    board_entry_height_in: float | None = None
    board_entry_height_available: bool = False
    # Two-member structured player-context veto annotation.  Like board
    # geometry, this is forbidden from entering selection or smoothing.
    context_vetoed: bool = False
    context_veto_available: bool = False


@dataclass(frozen=True)
class PuckTrackConfig:
    max_speed_in_s: float = 2400.0  # ~136 mph: hard kinematic cap
    typical_speed_in_s: float = 700.0  # soft transition scale (~40 mph)
    score_weight: float = 3.0
    # calibrated on real v2 scores (2026-07-12 3-clip sweep): correct peaks
    # sit at ~0.15-0.25, so the synthetic-era bars (ref .15/birth 9/mean .2)
    # rejected most true chains (6.9% coverage); the static-chain suppressor
    # now carries the lookalike defence instead of blanket tightness
    score_ref: float = 0.12  # likelihood-ratio reference: above = reward, below = penalty
    # v3-calibrated frontier winner (2026-07-12 16-clip sweep): permissive
    # reward reference + EXPENSIVE birth + the mean-score bar — 15.9%
    # coverage at far 0.8% vs 13.1%/2.0% for the v2-era defaults. (On v2's
    # mushier scores ref 0.12 percolated; birth 7 + mean 0.15 hold the line
    # on v3. Retune per checkpoint.)
    birth_cost: float = 7.0
    miss_cost: float = 0.4  # per skipped sampled frame while coasting
    dt_ref_sec: float = 1.0 / 30.0  # kinematic penalty scales with dt/dt_ref:
    # consecutive-frame motion is cheap; long unobserved leaps (which is how a
    # static lookalike subsidizes a bridge through a real loss) are not
    coast_max_sec: float = 1.5
    # Coasting is useful through short, well-constrained gaps but
    # carries most of the residual far-error mass once the detector goes
    # quiet.  This post-smoother policy is deliberately emission-only: it
    # never changes selected observations or the fitted trajectory.  A
    # coasted frame is suppressed only when BOTH its smoother uncertainty and
    # its displacement from the nearest detector-backed observation are high.
    # Thresholds are the locked dev winner; the switch remains off in
    # the base dataclass so rollback/experimental factories stay historical.
    coast_emission_enabled: bool = False
    coast_emission_max_sigma_in: float = 50.0
    coast_emission_max_travel_in: float = 105.0
    # Static-segment emission policy: a *completed* segment that never leaves a
    # small disc for seconds of advancing-clock play is a lock onto a fixed
    # mark (board seam, logo, glass reflection), not a puck.  The per-candidate
    # static suppressor below keys on PATH travel, which frame-to-frame jitter
    # inflates past its threshold; the radius about the segment's own median is
    # immune to both jitter and round trips.  Emission-only, like the coast
    # policy above; constants are inherited from ``static_*`` rather than fitted.
    static_segment_emission_enabled: bool = False
    static_segment_min_sec: float = 2.0
    static_segment_max_radius_in: float = 36.0
    min_support: int = 4  # segments with fewer selected frames are dropped
    min_mean_score: float = 0.15  # a chain of weak firings never qualifies, however long (sweep-confirmed)
    sigma_meas_in: float = 10.0
    q_accel: float = 3.0e5  # high process noise: pucks deflect
    huber_delta: float = 2.5
    min_score: float = 0.02  # decode floor; real selection is the DP's job
    # Experimental candidate-history adapter.  Kept default-off so production
    # behavior and all historical presets remain unchanged.  Costs are
    # generated from matched history/history-off selectors and are separate
    # from ``score`` to avoid silently moving the many score-based gates.
    history_cost_enabled: bool = False
    # Safer temporal adapter: freeze the exact observation-frame support and
    # accepted segment boundaries produced by the history-disabled tracker,
    # then use history cost only to choose among candidates on those frames.
    # This prevents a small accumulated cost from changing births, deaths,
    # coasting support, or segment admission.
    history_cost_fixed_support: bool = False
    # static-chain suppressor: a chain that barely travels for a long time is
    # a mark (glass/board/graphic), not a puck — unless its scores are strong
    # (faceoff pucks hold briefly and then move; marks hold forever). The
    # per-game static map is the mature replacement.
    static_travel_in: float = 36.0
    static_min_sec: float = 0.8
    static_score_pass: float = 0.3
    # P1.0a: the legacy fallback split rejected paths at min_mean_score and
    # handed the fragments to _accept without recomputing birth/transition
    # cost. Production uses guarded objective-aware salvage; "profitable"
    # remains the strict ablation and "legacy" is the rollback path.
    salvage_mode: str = "guarded"  # profitable | guarded | legacy | off
    # A small positive standalone cost is not automatically a false path:
    # the legacy audit found short, coherent four-to-six observation puck
    # runs whose birth charge was not fully amortized. "guarded" permits
    # those only below both a total-cost and maximum-gap ceiling. The two
    # ceilings are independently necessary: the named f629 false suffix is
    # both more expensive and more remote than the useful dev rescues.
    salvage_guarded_max_cost: float = 7.0
    salvage_guarded_max_gap_sec: float = 0.35
    # At the minimum four-observation support, a positive-cost rescue needs
    # two independently moderate peaks. This blocks the named "one strong
    # firing plus weak tail" suffix without penalizing longer runs of
    # consistently weak but coherent puck observations.
    salvage_guarded_strong_score: float = 0.20
    salvage_guarded_min_strong_at_min_support: int = 2
    salvage_guarded_dominant_score: float = 0.30
    # P1.0b: a weak candidate after a gap may not redirect the preceding
    # coast unless its velocity agrees with the incoming path or it receives
    # prompt forward confirmation. The gate is deliberately conjunctive:
    # ordinary low-score observations and genuine deflections with immediate
    # support remain available.
    weak_gap_enabled: bool = True
    weak_gap_min_sec: float = 0.25
    weak_gap_max_score: float = 0.15
    weak_gap_max_velocity_change_ratio: float = 0.35
    weak_gap_forward_support_sec: float = 0.25
    weak_gap_forward_velocity_ratio: float = 0.45
    weak_gap_min_kinematic_cost: float = 0.025
    # P1.1a: penalize a locally persistent board/ice-margin cell only when it
    # is also isolated from every player. This is a score, not a confidence
    # threshold. Disabled until its cached-candidate A/B clears the
    # pooled guardrails.
    local_static_enabled: bool = False
    local_static_radius_in: float = 18.0
    local_static_window_sec: float = 0.35
    local_static_min_sec: float = 0.20
    local_static_min_support: int = 6
    local_static_board_margin_in: float = 48.0
    local_static_min_player_in: float = 120.0
    local_static_node_penalty: float = 3.0
    # P1.1b: short (3–8 observation) velocity-consistent tracklets discount
    # the absolute-speed edge charge. This remains independently switchable
    # so the local-static and tracklet effects can be attributed separately.
    tracklet_enabled: bool = True
    tracklet_max_gap_sec: float = 0.25
    tracklet_max_velocity_change_ratio: float = 0.35
    tracklet_max_support: int = 8
    tracklet_kinematic_discount: float = 0.75


def p1_candidate_config(*, local_static: bool = False) -> PuckTrackConfig:
    """Promoted P1 stack; retained as a compatibility helper."""
    return replace(PuckTrackConfig(), local_static_enabled=local_static)


def legacy_tracker_config() -> PuckTrackConfig:
    """Earlier production behavior for paired replay and rollback."""
    return replace(
        PuckTrackConfig(),
        salvage_mode="legacy",
        weak_gap_enabled=False,
        local_static_enabled=False,
        tracklet_enabled=False,
    )


@dataclass
class PuckTrackFrame:
    frame_index: int
    t_sec: float
    x_in: float
    y_in: float
    vx_in_s: float
    vy_in_s: float
    sigma_in: float
    state: str  # tracked | coasted
    score: float | None
    u: float | None = None  # source model-peak image coords (tracked frames);
    v: float | None = None  # None on coasted frames. Needed by P4 self-training.
    # Which tracker segment emitted this frame. The tracker cuts segments at
    # long gaps AND kinematic breaks (see track_clip); serialization used to
    # flatten them to a bare n_segments, so downstream crossing detection
    # could join samples the tracker itself refused to link. None only on payloads written before 2026-08-02.
    segment_id: int | None = None
    # Copied only from a detector-backed selected observation.  Coasts resolve
    # visibility from the nearest such anchor inside their tracker segment.
    board_entry_height_in: float | None = None
    board_entry_height_available: bool = False
    context_vetoed: bool = False
    context_veto_available: bool = False


@dataclass(frozen=True)
class PuckBoardEmissionConfig:
    """Optional final-output board mask, separate from tracker provenance.

    Keeping this out of :class:`PuckTrackConfig` is important: an experiment
    that is absent must not change the production tracker-config fingerprint.
    """

    max_entry_height_in: float = 30.0
    scope: str = "tracked_only"  # tracked_only | nearest_anchor


@dataclass(frozen=True)
class PuckContextVetoSegmentEmissionConfig:
    """Locked whole-segment visibility rule over selected context vetoes."""

    min_vetoed_anchors: int = 2
    min_vetoed_fraction: float = 0.25


@dataclass
class PuckTrackResult:
    frames: list[PuckTrackFrame] = field(default_factory=list)
    n_segments: int = 0
    n_candidates: int = 0
    dp_cost: float = float("nan")
    decision_ledger: dict[str, Any] = field(default_factory=dict)


RINK_X_IN, RINK_Y_IN = 2400.0, 1020.0


@dataclass
class _TransitionMetrics:
    """Observable-only cost components for one candidate-to-candidate edge."""

    dt_sec: float
    distance_in: float
    speed_in_s: float
    skipped_frames: int
    kinematic_cost: float
    miss_cost: float
    tracklet_length: int = 2
    tracklet_velocity_change_ratio: float | None = None
    tracklet_discount: float = 0.0

    @property
    def total_cost(self) -> float:
        return self.kinematic_cost + self.miss_cost - self.tracklet_discount


def _candidate_board_distance(candidate: PuckCandidateObs) -> float:
    return float(min(candidate.x_in, RINK_X_IN - candidate.x_in,
                     candidate.y_in, RINK_Y_IN - candidate.y_in))


def _local_static_features(
    nodes: Sequence[PuckCandidateObs],
    cfg: PuckTrackConfig,
) -> tuple[np.ndarray, list[dict[str, Any] | None]]:
    """Per-node local persistent-cell penalty and diagnostics.

    A stationary puck is legitimate. The penalty therefore binds only when
    three independently observable conditions agree: a temporally persistent
    cell, proximity to the rink/board margin, and isolation from players.
    Missing player context disables the penalty rather than treating
    "unknown" as "far".
    """
    penalties = np.zeros(len(nodes), dtype=float)
    features: list[dict[str, Any] | None] = [None] * len(nodes)
    if not cfg.local_static_enabled or not nodes:
        return penalties, features

    times = np.asarray([c.t_sec for c in nodes], dtype=float)
    for i, candidate in enumerate(nodes):
        if candidate.nearest_player_in is None:
            continue
        lo = int(np.searchsorted(times, candidate.t_sec - cfg.local_static_window_sec))
        hi = int(np.searchsorted(times, candidate.t_sec + cfg.local_static_window_sec, side="right"))
        nearby = [
            j for j in range(lo, hi)
            if float(np.hypot(nodes[j].x_in - candidate.x_in,
                              nodes[j].y_in - candidate.y_in)) <= cfg.local_static_radius_in
        ]
        unique_frames = {nodes[j].frame_index for j in nearby}
        if len(unique_frames) < cfg.local_static_min_support:
            continue
        span = max(nodes[j].t_sec for j in nearby) - min(nodes[j].t_sec for j in nearby)
        if span < cfg.local_static_min_sec:
            continue
        player_dists = [nodes[j].nearest_player_in for j in nearby
                        if nodes[j].nearest_player_in is not None]
        if not player_dists:
            continue
        nearest_player = float(min(player_dists))
        board_distance = _candidate_board_distance(candidate)
        if (nearest_player < cfg.local_static_min_player_in
                or board_distance > cfg.local_static_board_margin_in):
            continue
        penalties[i] = cfg.local_static_node_penalty
        features[i] = {
            "span_sec": round(float(span), 4),
            "support": len(unique_frames),
            "radius_in": cfg.local_static_radius_in,
            "board_distance_in": round(board_distance, 2),
            "nearest_player_in": round(nearest_player, 2),
            "penalty": cfg.local_static_node_penalty,
        }
    return penalties, features


def _build_transitions(
    nodes: Sequence[PuckCandidateObs],
    frame_times: np.ndarray,
    cfg: PuckTrackConfig,
    local_static_penalty: np.ndarray | None = None,
) -> tuple[list[list[int]], dict[tuple[int, int], _TransitionMetrics]]:
    """Build valid first-order edges and optional local tracklet evidence."""
    n = len(nodes)
    times = np.asarray([c.t_sec for c in nodes], dtype=float)
    predecessors: list[list[int]] = [[] for _ in range(n)]
    transitions: dict[tuple[int, int], _TransitionMetrics] = {}
    for j, cj in enumerate(nodes):
        lo = int(np.searchsorted(times, cj.t_sec - cfg.coast_max_sec))
        for i in range(lo, j):
            ci = nodes[i]
            dt = cj.t_sec - ci.t_sec
            if dt <= 1e-9:
                continue
            dist = float(np.hypot(cj.x_in - ci.x_in, cj.y_in - ci.y_in))
            speed = dist / dt
            if speed > cfg.max_speed_in_s:
                continue
            skipped = int(
                np.searchsorted(frame_times, cj.t_sec - 1e-9, side="left")
                - np.searchsorted(frame_times, ci.t_sec + 1e-9, side="right")
            )
            rel = speed / cfg.typical_speed_in_s
            kin = rel**2 * (max(dt / cfg.dt_ref_sec, 1.0) if rel > 1.0 else 1.0)
            if kin >= cfg.birth_cost:
                continue
            transitions[(i, j)] = _TransitionMetrics(
                dt_sec=float(dt),
                distance_in=dist,
                speed_in_s=float(speed),
                skipped_frames=max(skipped, 0),
                kinematic_cost=float(kin),
                miss_cost=float(cfg.miss_cost * max(skipped, 0)),
            )
            predecessors[j].append(i)

    if not cfg.tracklet_enabled:
        return predecessors, transitions

    # A transition earns a discount only when it completes a 3–8 observation
    # local tracklet with consistent velocity. The evidence is deliberately
    # local (<= tracklet_max_gap_sec per edge) even though the main DP may
    # bridge longer coast gaps.
    for j in range(n):
        for i in predecessors[j]:
            current = transitions[(i, j)]
            if current.dt_sec > cfg.tracklet_max_gap_sec:
                continue
            if (local_static_penalty is not None
                    and (local_static_penalty[i] > 0 or local_static_penalty[j] > 0)):
                # A persistent isolated board cell must not receive a
                # velocity-tracklet discount merely because a larger path
                # enters or exits it.
                continue
            vx = (nodes[j].x_in - nodes[i].x_in) / current.dt_sec
            vy = (nodes[j].y_in - nodes[i].y_in) / current.dt_sec
            best: tuple[int, float] | None = None
            for h in predecessors[i]:
                prior = transitions[(h, i)]
                if prior.dt_sec > cfg.tracklet_max_gap_sec:
                    continue
                if local_static_penalty is not None and local_static_penalty[h] > 0:
                    continue
                pvx = (nodes[i].x_in - nodes[h].x_in) / prior.dt_sec
                pvy = (nodes[i].y_in - nodes[h].y_in) / prior.dt_sec
                ratio = float(np.hypot(vx - pvx, vy - pvy) / cfg.typical_speed_in_s)
                if ratio > cfg.tracklet_max_velocity_change_ratio:
                    continue
                length = min(prior.tracklet_length + 1, cfg.tracklet_max_support)
                if best is None or length > best[0] or (length == best[0] and ratio < best[1]):
                    best = (length, ratio)
            if best is None or best[0] < 3:
                continue
            length, ratio = best
            current.tracklet_length = length
            current.tracklet_velocity_change_ratio = ratio
            current.tracklet_discount = (
                current.kinematic_cost * cfg.tracklet_kinematic_discount
            )
    return predecessors, transitions


class _CSRTransitions:
    """Compact CSR edge storage with lazy ``_TransitionMetrics`` lookup.

    Stores all valid edges in contiguous NumPy arrays (avoiding millions of
    Python dataclass allocations and dict inserts) while exposing the exact
    ``[(i, j)]`` / ``.get((i, j))`` dict interface used by chain summaries and
    salvage.
    """

    def __init__(
        self,
        ptr: np.ndarray,
        src: np.ndarray,
        dt: np.ndarray,
        dist: np.ndarray,
        speed: np.ndarray,
        skipped: np.ndarray,
        kin: np.ndarray,
        miss: np.ndarray,
        tlen: np.ndarray,
        tratio: np.ndarray,
        tdisc: np.ndarray,
        total_cost: np.ndarray,
    ) -> None:
        self.ptr = ptr
        self.src = src
        self.dt = dt
        self.dist = dist
        self.speed = speed
        self.skipped = skipped
        self.kin = kin
        self.miss = miss
        self.tlen = tlen
        self.tratio = tratio
        self.tdisc = tdisc
        self.total_cost = total_cost

    def _arc_index(self, i: int, j: int) -> int:
        p0 = int(self.ptr[j])
        p1 = int(self.ptr[j + 1])
        if p0 >= p1:
            return -1
        row = self.src[p0:p1]
        pos = int(np.searchsorted(row, i))
        if pos < (p1 - p0) and int(row[pos]) == i:
            return p0 + pos
        return -1

    def _materialize(self, idx: int) -> _TransitionMetrics:
        r = float(self.tratio[idx])
        return _TransitionMetrics(
            dt_sec=float(self.dt[idx]),
            distance_in=float(self.dist[idx]),
            speed_in_s=float(self.speed[idx]),
            skipped_frames=int(self.skipped[idx]),
            kinematic_cost=float(self.kin[idx]),
            miss_cost=float(self.miss[idx]),
            tracklet_length=int(self.tlen[idx]),
            tracklet_velocity_change_ratio=(None if np.isnan(r) else r),
            tracklet_discount=float(self.tdisc[idx]),
        )

    def get(self, key: tuple[int, int], default=None):
        idx = self._arc_index(key[0], key[1])
        return default if idx < 0 else self._materialize(idx)

    def __getitem__(self, key: tuple[int, int]) -> _TransitionMetrics:
        idx = self._arc_index(key[0], key[1])
        if idx < 0:
            raise KeyError(key)
        return self._materialize(idx)


def _build_transitions_csr(
    nodes: Sequence[PuckCandidateObs],
    frame_times: np.ndarray,
    cfg: PuckTrackConfig,
    local_static_penalty: np.ndarray | None = None,
) -> _CSRTransitions:
    """Vectorized NumPy equivalent of :func:`_build_transitions` in CSR layout."""
    n = len(nodes)
    if n == 0:
        z_i = np.zeros(0, dtype=np.int32)
        z_f = np.zeros(0, dtype=np.float64)
        return _CSRTransitions(
            np.zeros(1, dtype=np.int64), z_i, z_f, z_f, z_f, z_i, z_f, z_f, z_i, z_f, z_f, z_f
        )

    times = np.fromiter((c.t_sec for c in nodes), dtype=np.float64, count=n)
    xs = np.fromiter((c.x_in for c in nodes), dtype=np.float64, count=n)
    ys = np.fromiter((c.y_in for c in nodes), dtype=np.float64, count=n)
    lo_arr = np.searchsorted(times, times - cfg.coast_max_sec)
    left_idx = np.searchsorted(frame_times, times - 1e-9, side="left")
    right_idx = np.searchsorted(frame_times, times + 1e-9, side="right")

    max_speed = float(cfg.max_speed_in_s)
    typ_speed = float(cfg.typical_speed_in_s)
    inv_typ = 1.0 / typ_speed
    dt_ref = float(cfg.dt_ref_sec)
    birth_cost = float(cfg.birth_cost)
    miss_cost_w = float(cfg.miss_cost)

    ptr = np.zeros(n + 1, dtype=np.int64)
    src_parts: list[np.ndarray] = []
    dt_parts: list[np.ndarray] = []
    dist_parts: list[np.ndarray] = []
    speed_parts: list[np.ndarray] = []
    skip_parts: list[np.ndarray] = []
    kin_parts: list[np.ndarray] = []

    cursor = 0
    for j in range(n):
        lo = int(lo_arr[j])
        if lo < j:
            dt = times[j] - times[lo:j]
            pos_dt = dt > 1e-9
            if pos_dt.any():
                dx = xs[j] - xs[lo:j]
                dy = ys[j] - ys[lo:j]
                dist = np.hypot(dx, dy)
                with np.errstate(divide="ignore", invalid="ignore"):
                    speed = np.where(pos_dt, dist / dt, np.inf)
                rel = speed * inv_typ
                scale = np.where(rel > 1.0, np.maximum(dt / dt_ref, 1.0), 1.0)
                kin = (rel * rel) * scale
                mask = pos_dt & (speed <= max_speed) & (kin < birth_cost)
                if mask.any():
                    idxs = np.nonzero(mask)[0]
                    i_vals = (idxs + lo).astype(np.int32)
                    dt_v = dt[idxs]
                    dist_v = dist[idxs]
                    speed_v = speed[idxs]
                    kin_v = kin[idxs]
                    sk_v = np.maximum(left_idx[j] - right_idx[i_vals], 0).astype(np.int32)
                    src_parts.append(i_vals)
                    dt_parts.append(dt_v)
                    dist_parts.append(dist_v)
                    speed_parts.append(speed_v)
                    skip_parts.append(sk_v)
                    kin_parts.append(kin_v)
                    cursor += len(idxs)
        ptr[j + 1] = cursor

    if cursor == 0:
        z_i = np.zeros(0, dtype=np.int32)
        z_f = np.zeros(0, dtype=np.float64)
        return _CSRTransitions(ptr, z_i, z_f, z_f, z_f, z_i, z_f, z_f, z_i, z_f, z_f, z_f)

    src = np.concatenate(src_parts)
    dt_all = np.concatenate(dt_parts)
    dist_all = np.concatenate(dist_parts)
    speed_all = np.concatenate(speed_parts)
    skipped_all = np.concatenate(skip_parts)
    kin_all = np.concatenate(kin_parts)
    miss_all = miss_cost_w * skipped_all
    tlen_all = np.full(cursor, 2, dtype=np.int32)
    tratio_all = np.full(cursor, np.nan, dtype=np.float64)
    tdisc_all = np.zeros(cursor, dtype=np.float64)

    if cfg.tracklet_enabled:
        max_gap = float(cfg.tracklet_max_gap_sec)
        max_vratio = float(cfg.tracklet_max_velocity_change_ratio)
        max_sup = int(cfg.tracklet_max_support)
        disc_w = float(cfg.tracklet_kinematic_discount)
        has_lsp = local_static_penalty is not None and bool(np.any(local_static_penalty > 0))
        lsp_bad = (local_static_penalty > 0) if has_lsp else None

        # Precompute destination node per edge and short-edge velocities once.
        counts = np.diff(ptr)
        dst = np.repeat(np.arange(n, dtype=np.int32), counts)
        short = dt_all <= max_gap
        if has_lsp and lsp_bad is not None:
            short = short & (~lsp_bad[src]) & (~lsp_bad[dst])

        if short.any():
            short_e = np.nonzero(short)[0]
            short_src = src[short_e]
            short_dst = dst[short_e]
            svx = (xs[short_dst] - xs[short_src]) / dt_all[short_e]
            svy = (ys[short_dst] - ys[short_src]) / dt_all[short_e]

            # Build per-node CSR of incoming short edges (already sorted by dst).
            s_counts = np.bincount(short_dst, minlength=n)
            s_ptr = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(s_counts, out=s_ptr[1:])

            for j in range(n):
                e0 = int(s_ptr[j])
                e1 = int(s_ptr[j + 1])
                if e0 >= e1:
                    continue
                for k in range(e0, e1):
                    i = int(short_src[k])
                    p0 = int(s_ptr[i])
                    p1 = int(s_ptr[i + 1])
                    if p0 >= p1:
                        continue
                    ratios = np.hypot(svx[k] - svx[p0:p1], svy[k] - svy[p0:p1]) * inv_typ
                    valid = ratios <= max_vratio
                    if not valid.any():
                        continue
                    v_idxs = np.nonzero(valid)[0]
                    r_v = ratios[v_idxs]
                    prior_e = short_e[p0 + v_idxs]
                    lens = np.minimum(tlen_all[prior_e] + 1, max_sup)
                    max_l = int(lens.max())
                    if max_l < 3:
                        continue
                    best_mask = lens == max_l
                    best_r = float(r_v[best_mask].min())
                    arc_idx = int(short_e[k])
                    tlen_all[arc_idx] = max_l
                    tratio_all[arc_idx] = best_r
                    tdisc_all[arc_idx] = kin_all[arc_idx] * disc_w

    total_cost = kin_all + miss_all - tdisc_all
    return _CSRTransitions(
        ptr, src, dt_all, dist_all, speed_all, skipped_all,
        kin_all, miss_all, tlen_all, tratio_all, tdisc_all, total_cost,
    )


def _viterbi_select(
    frames: list[list[PuckCandidateObs]],
    frame_times: np.ndarray,
    cfg: PuckTrackConfig,
) -> tuple[dict[int, PuckCandidateObs], dict[str, Any]]:
    """Max-quality chains with skip (coast) transitions → {frame_index: candidate}.

    Single physical puck, but a clip may lose and re-acquire it beyond the
    coast budget — so chains are extracted greedily best-first over disjoint
    frames (a second SIMULTANEOUS track would be a second puck; sequential
    stretches are legitimate re-acquisitions).
    """
    nodes: list[PuckCandidateObs] = [c for fr in frames for c in fr if c.score >= cfg.min_score]
    nodes.sort(key=lambda c: c.t_sec)
    n = len(nodes)
    ledger: dict[str, Any] = {
        "version": "puck_chain_decision_ledger_v001",
        "config": asdict(cfg),
        "chains": [],
        "commit_gates": [],
        "selected": [],
        "overlap_paths_skipped": 0,
    }
    if n == 0:
        return {}, ledger

    # likelihood-ratio node cost: scores above score_ref are a REWARD that
    # amortizes the birth cost over a chain; below it, a penalty — so weak
    # firings need kinematic company AND decent scores to be selected
    raw_node_cost = np.asarray(
        [-cfg.score_weight * np.log(max(c.score, 1e-6) / cfg.score_ref) for c in nodes]
    )
    history_node_cost = np.zeros(n, dtype=float)
    if cfg.history_cost_enabled:
        history_node_cost = np.asarray([c.history_cost for c in nodes], dtype=float)
        if not np.isfinite(history_node_cost).all():
            raise ValueError("candidate history costs must be finite")
        if np.any(history_node_cost < 0.0):
            raise ValueError("candidate history costs must be non-negative")
    local_static_penalty, local_static_features = _local_static_features(nodes, cfg)
    node_cost = raw_node_cost + local_static_penalty
    # Avoid even an add-zero arithmetic path for the lambda=0 identity arm.
    if cfg.history_cost_enabled and np.any(history_node_cost):
        node_cost = node_cost + history_node_cost
    best = node_cost + cfg.birth_cost
    prev = np.full(n, -1, dtype=int)
    if fast_puck_track_enabled():
        csr = _build_transitions_csr(nodes, frame_times, cfg, local_static_penalty)
        transitions: Any = csr
        ptr = csr.ptr
        src = csr.src
        tot = csr.total_cost
        for j in range(n):
            p0 = int(ptr[j])
            p1 = int(ptr[j + 1])
            if p0 < p1:
                cands = best[src[p0:p1]] + node_cost[j] + tot[p0:p1]
                k_min = int(np.argmin(cands))
                c_val = float(cands[k_min])
                if c_val < float(best[j]):
                    best[j] = c_val
                    prev[j] = int(src[p0 + k_min])
    else:
        predecessors, transitions = _build_transitions(
            nodes, frame_times, cfg, local_static_penalty
        )
        for j in range(n):
            for i in predecessors[j]:
                trans = transitions[(i, j)]
                cand = best[i] + node_cost[j] + trans.total_cost
                if cand < best[j]:
                    best[j] = cand
                    prev[j] = i

    # amortized acceptance bar: a chain is kept only if its mean per-node
    # cost beats what an average isolated firing would cost — this is where
    # isolated stick/glass/graphics peaks die (they never amortize birth)
    order = np.argsort(best)
    used_frames: set[int] = set()
    used_nodes = np.zeros(n, dtype=bool)
    picked: dict[int, PuckCandidateObs] = {}

    def _chain_summary(chain: list[int]) -> dict[str, Any]:
        scores = np.asarray([nodes[k].score for k in chain], dtype=float)
        xs = np.asarray([nodes[k].x_in for k in chain], dtype=float)
        ys = np.asarray([nodes[k].y_in for k in chain], dtype=float)
        trans = [transitions[(a, b)] for a, b in zip(chain, chain[1:])]
        duration = nodes[chain[-1]].t_sec - nodes[chain[0]].t_sec if chain else 0.0
        travel = float(xs.max() - xs.min() + ys.max() - ys.min()) if len(chain) else 0.0
        nearest = [nodes[k].nearest_player_in for k in chain
                   if nodes[k].nearest_player_in is not None]
        static_rows = [
            {"frame_index": nodes[k].frame_index, **local_static_features[k]}
            for k in chain if local_static_features[k] is not None
        ]
        node_raw = float(raw_node_cost[chain].sum())
        history_cost = float(history_node_cost[chain].sum())
        static_cost = float(local_static_penalty[chain].sum())
        kin_cost = float(sum(t.kinematic_cost for t in trans))
        skip_cost = float(sum(t.miss_cost for t in trans))
        tracklet_discount = float(sum(t.tracklet_discount for t in trans))
        total = (cfg.birth_cost + node_raw + history_cost + static_cost
                 + kin_cost + skip_cost - tracklet_discount)
        return {
            "frames": [nodes[k].frame_index for k in chain],
            "scores": [round(float(s), 6) for s in scores],
            "support": len(chain),
            "mean_score": None if not len(scores) else round(float(scores.mean()), 6),
            "min_score": None if not len(scores) else round(float(scores.min()), 6),
            "duration_sec": round(float(duration), 6),
            "travel_in": round(travel, 4),
            "max_gap_sec": round(max((t.dt_sec for t in trans), default=0.0), 6),
            "birth_cost": cfg.birth_cost,
            "node_cost": round(node_raw, 6),
            "history_cost": round(history_cost, 6),
            "local_static_cost": round(static_cost, 6),
            "kinematic_cost": round(kin_cost, 6),
            "skip_cost": round(skip_cost, 6),
            "tracklet_discount": round(tracklet_discount, 6),
            "standalone_cost": round(float(total), 6),
            "tracklet_max_length": max((t.tracklet_length for t in trans), default=1),
            "local_static_windows": static_rows,
            "nearest_player_min_in": None if not nearest else round(float(min(nearest)), 2),
            "nearest_player_median_in": None if not nearest else round(float(np.median(nearest)), 2),
        }

    def _rejection_reason(chain: list[int], *, require_profit: bool) -> str | None:
        if len(chain) < cfg.min_support:
            return "min_support"
        if float(np.mean([nodes[k].score for k in chain])) < cfg.min_mean_score:
            return "min_mean_score"
        if cfg.local_static_enabled and any(
            local_static_penalty[k] > 0 for k in chain
        ):
            # A long otherwise-good chain must not subsidize a persistent
            # isolated board cell. Reject the composite; salvage below splits
            # around the flagged nodes and can retain the clean stretches.
            return "local_static_plateau"
        duration = nodes[chain[-1]].t_sec - nodes[chain[0]].t_sec
        xs = np.asarray([nodes[k].x_in for k in chain])
        ys = np.asarray([nodes[k].y_in for k in chain])
        travel = float(xs.max() - xs.min() + ys.max() - ys.min())
        if (duration > cfg.static_min_sec and travel < cfg.static_travel_in
                and float(np.mean([nodes[k].score for k in chain])) < cfg.static_score_pass):
            return "global_static"
        if any(used_nodes[k] or nodes[k].frame_index in used_frames for k in chain):
            return "already_used"
        if require_profit and _chain_summary(chain)["standalone_cost"] >= 0.0:
            return "nonprofitable"
        return None

    def _record(chain: list[int], route: str, accepted: bool, reason: str | None) -> None:
        ledger["chains"].append({
            "chain_id": len(ledger["chains"]),
            "route": route,
            "accepted": accepted,
            "reason": "accepted" if accepted else reason,
            **_chain_summary(chain),
        })

    def _commit(chain: list[int], route: str, *, require_profit: bool = True) -> bool:
        reason = _rejection_reason(chain, require_profit=require_profit)
        if reason is not None:
            _record(chain, route, False, reason)
            return False
        for k in chain:
            used_nodes[k] = True
            used_frames.add(nodes[k].frame_index)
            picked[nodes[k].frame_index] = nodes[k]
        _record(chain, route, True, None)
        return True

    def _legacy_salvage(chain: list[int]) -> None:
        run: list[int] = []
        for k in chain:
            if (nodes[k].score >= cfg.min_mean_score and not used_nodes[k]
                    and nodes[k].frame_index not in used_frames):
                run.append(k)
            else:
                if run:
                    _commit(run, "salvage_legacy", require_profit=False)
                run = []
        if run:
            _commit(run, "salvage_legacy", require_profit=False)

    def _best_salvage_subchain(
        part: list[int],
        *,
        max_cost: float,
        max_gap_sec: float | None,
    ) -> list[int] | None:
        """Lowest-cost acceptable contiguous subpath, in O(m²)."""
        best_choice: list[int] | None = None
        best_cost = max_cost
        m = len(part)
        for left in range(m):
            score_sum = node_sum = history_sum = static_sum = 0.0
            kin_sum = skip_sum = discount_sum = 0.0
            largest_gap = 0.0
            min_x = max_x = nodes[part[left]].x_in
            min_y = max_y = nodes[part[left]].y_in
            for right in range(left, m):
                idx = part[right]
                if used_nodes[idx] or nodes[idx].frame_index in used_frames:
                    break
                score_sum += nodes[idx].score
                node_sum += raw_node_cost[idx]
                history_sum += history_node_cost[idx]
                static_sum += local_static_penalty[idx]
                min_x, max_x = min(min_x, nodes[idx].x_in), max(max_x, nodes[idx].x_in)
                min_y, max_y = min(min_y, nodes[idx].y_in), max(max_y, nodes[idx].y_in)
                if right > left:
                    edge = transitions.get((part[right - 1], idx))
                    if edge is None:
                        break
                    largest_gap = max(largest_gap, edge.dt_sec)
                    if max_gap_sec is not None and largest_gap > max_gap_sec:
                        break
                    kin_sum += edge.kinematic_cost
                    skip_sum += edge.miss_cost
                    discount_sum += edge.tracklet_discount
                support = right - left + 1
                if support < cfg.min_support:
                    continue
                mean_score = score_sum / support
                if mean_score < cfg.min_mean_score:
                    continue
                duration = nodes[idx].t_sec - nodes[part[left]].t_sec
                travel = max_x - min_x + max_y - min_y
                if (duration > cfg.static_min_sec and travel < cfg.static_travel_in
                        and mean_score < cfg.static_score_pass):
                    continue
                total = (cfg.birth_cost + node_sum + history_sum + static_sum
                         + kin_sum + skip_sum - discount_sum)
                strong_support = sum(
                    nodes[part[pos]].score >= cfg.salvage_guarded_strong_score
                    for pos in range(left, right + 1)
                )
                if (
                    max_cost > 0.0
                    and total >= 0.0
                    and (
                        (
                            support == cfg.min_support
                            and strong_support
                            < cfg.salvage_guarded_min_strong_at_min_support
                        )
                        or (
                            max(
                                nodes[part[pos]].score
                                for pos in range(left, right + 1)
                            ) >= cfg.salvage_guarded_dominant_score
                            and strong_support < 2
                        )
                    )
                ):
                    continue
                if total < best_cost:
                    best_cost = float(total)
                    best_choice = part[left:right + 1]
        return best_choice

    salvage_parts_seen: set[tuple[Any, ...]] = set()

    def _unclaimed_parts(chain: list[int]) -> list[list[int]]:
        parts: list[list[int]] = []
        run: list[int] = []
        for idx in chain:
            if (used_nodes[idx] or nodes[idx].frame_index in used_frames
                    or (cfg.local_static_enabled and local_static_penalty[idx] > 0)):
                if run:
                    parts.append(run)
                    run = []
            else:
                run.append(idx)
        if run:
            parts.append(run)
        return parts

    def _objective_salvage(
        chain: list[int],
        *,
        route: str,
        max_cost: float,
        max_gap_sec: float | None,
        require_profit: bool,
    ) -> None:
        pending = _unclaimed_parts(chain)
        while pending:
            part = pending.pop()
            signature = (route, *part)
            if signature in salvage_parts_seen:
                continue
            salvage_parts_seen.add(signature)
            if len(part) < cfg.min_support:
                continue
            choice = _best_salvage_subchain(
                part,
                max_cost=max_cost,
                max_gap_sec=max_gap_sec,
            )
            if choice is None:
                _record(
                    part,
                    route,
                    False,
                    (
                        "no_profitable_acceptable_subchain"
                        if require_profit
                        else "no_guarded_acceptable_subchain"
                    ),
                )
                continue
            if not _commit(choice, route, require_profit=require_profit):
                continue
            start = part.index(choice[0])
            stop = start + len(choice)
            if start:
                pending.append(part[:start])
            if stop < len(part):
                pending.append(part[stop:])

    def _profitable_salvage(chain: list[int]) -> None:
        _objective_salvage(
            chain,
            route="salvage",
            max_cost=0.0,
            max_gap_sec=None,
            require_profit=True,
        )

    def _guarded_salvage(chain: list[int]) -> None:
        _objective_salvage(
            chain,
            route="salvage_guarded",
            max_cost=cfg.salvage_guarded_max_cost,
            max_gap_sec=cfg.salvage_guarded_max_gap_sec,
            require_profit=False,
        )

    for end in order:
        if best[end] >= 0.0:
            break  # remaining chains are unprofitable vs selecting nothing
        if used_nodes[end]:
            continue
        chain: list[int] = []
        k = int(end)
        while k >= 0:
            chain.append(k)
            k = prev[k]
        chain.reverse()
        if any(used_nodes[k] or nodes[k].frame_index in used_frames for k in chain):
            ledger["overlap_paths_skipped"] += 1
            if cfg.salvage_mode == "legacy":
                _legacy_salvage(chain)
            elif cfg.salvage_mode == "profitable":
                _profitable_salvage(chain)
            elif cfg.salvage_mode == "guarded":
                _guarded_salvage(chain)
            elif cfg.salvage_mode != "off":
                raise ValueError(f"unknown salvage_mode={cfg.salvage_mode!r}")
            continue
        if _commit(chain, "primary", require_profit=True):
            continue
        # Do not let salvage manufacture short slices of a chain that the
        # global static suppressor correctly identified as one persistent
        # mark. Salvage exists for a mixed/poisoned chain, not to evade the
        # acceptance bar by shortening a homogeneous artifact.
        if ledger["chains"][-1]["reason"] == "global_static":
            continue
        if cfg.salvage_mode == "legacy":
            _legacy_salvage(chain)
        elif cfg.salvage_mode == "profitable":
            _profitable_salvage(chain)
        elif cfg.salvage_mode == "guarded":
            _guarded_salvage(chain)
        elif cfg.salvage_mode != "off":
            raise ValueError(f"unknown salvage_mode={cfg.salvage_mode!r}")

    ledger["selected"] = [
        {
            "frame_index": c.frame_index,
            "t_sec": round(c.t_sec, 6),
            "x_in": round(c.x_in, 4),
            "y_in": round(c.y_in, 4),
            "score": round(c.score, 6),
            "history_cost": round(c.history_cost, 6),
            "nearest_player_in": (
                None if c.nearest_player_in is None else round(c.nearest_player_in, 2)
            ),
        }
        for c in sorted(picked.values(), key=lambda c: c.t_sec)
    ]
    ledger["accepted_standalone_cost"] = round(float(sum(
        row["standalone_cost"] for row in ledger["chains"] if row["accepted"]
    )), 6)
    return picked, ledger


def _weak_gap_commit_gate(
    selected: dict[int, PuckCandidateObs],
    cfg: PuckTrackConfig,
    ledger: dict[str, Any],
) -> dict[int, PuckCandidateObs]:
    """Remove unsupported weak gap-closing anchors before two-sided smoothing.

    The gate uses no reference data. It compares the velocity into a gap-closing
    candidate with the immediately preceding selected edge, then looks for a
    prompt forward observation confirming the new velocity. A low-score
    candidate is removed only when the motion change is large (or the edge is
    itself kinematically expensive) *and* forward support is absent.
    """
    if not cfg.weak_gap_enabled or len(selected) < 3:
        return selected

    original = sorted(selected.values(), key=lambda c: c.t_sec)
    kept: list[PuckCandidateObs] = []
    decisions = ledger.setdefault("commit_gates", [])
    for pos, current in enumerate(original):
        if len(kept) < 2:
            kept.append(current)
            continue
        prior2, prior = kept[-2], kept[-1]
        gap = current.t_sec - prior.t_sec
        if (gap < cfg.weak_gap_min_sec or gap > cfg.coast_max_sec
                or current.score > cfg.weak_gap_max_score):
            kept.append(current)
            continue
        prior_dt = prior.t_sec - prior2.t_sec
        if prior_dt <= 1e-9:
            kept.append(current)
            continue

        pvx = (prior.x_in - prior2.x_in) / prior_dt
        pvy = (prior.y_in - prior2.y_in) / prior_dt
        vx = (current.x_in - prior.x_in) / gap
        vy = (current.y_in - prior.y_in) / gap
        velocity_change = float(
            np.hypot(vx - pvx, vy - pvy) / max(cfg.typical_speed_in_s, 1e-9)
        )
        speed = float(np.hypot(vx, vy))
        rel = speed / cfg.typical_speed_in_s
        kin = rel**2 * (max(gap / cfg.dt_ref_sec, 1.0) if rel > 1.0 else 1.0)

        forward_supported = False
        forward_frame: int | None = None
        if pos + 1 < len(original):
            nxt = original[pos + 1]
            forward_dt = nxt.t_sec - current.t_sec
            if 1e-9 < forward_dt <= cfg.weak_gap_forward_support_sec:
                nvx = (nxt.x_in - current.x_in) / forward_dt
                nvy = (nxt.y_in - current.y_in) / forward_dt
                forward_ratio = float(
                    np.hypot(nvx - vx, nvy - vy) / max(cfg.typical_speed_in_s, 1e-9)
                )
                forward_supported = forward_ratio <= cfg.weak_gap_forward_velocity_ratio
                if forward_supported:
                    forward_frame = nxt.frame_index

        # Direction change alone is insufficient: a nearly stationary or
        # slowly redirected puck can have a large velocity-ratio change while
        # remaining an extremely cheap physical transition. Require both a
        # changed motion story and material absolute edge cost. A fast
        # velocity-consistent continuation is likewise legitimate.
        risky = (
            velocity_change > cfg.weak_gap_max_velocity_change_ratio
            and kin >= cfg.weak_gap_min_kinematic_cost
        )
        reject = risky and not forward_supported
        decisions.append({
            "frame_index": current.frame_index,
            "action": "rejected" if reject else "kept",
            "score": round(current.score, 6),
            "gap_sec": round(gap, 6),
            "kinematic_cost": round(float(kin), 6),
            "velocity_change_ratio": round(velocity_change, 6),
            "forward_supported": forward_supported,
            "forward_frame_index": forward_frame,
            "reason": (
                "weak_gap_unconfirmed_motion_change" if reject
                else "weak_gap_supported_or_consistent"
            ),
        })
        if not reject:
            kept.append(current)

    filtered = {c.frame_index: c for c in kept}
    ledger["selected_pre_commit_gate"] = ledger.get("selected", [])
    ledger["selected"] = [
        {
            "frame_index": c.frame_index,
            "t_sec": round(c.t_sec, 6),
            "x_in": round(c.x_in, 4),
            "y_in": round(c.y_in, 4),
            "score": round(c.score, 6),
            "history_cost": round(c.history_cost, 6),
            "nearest_player_in": (
                None if c.nearest_player_in is None else round(c.nearest_player_in, 2)
            ),
        }
        for c in kept
    ]
    return filtered


def _apply_coast_emission_policy(
    frames: Sequence[PuckTrackFrame],
    cfg: PuckTrackConfig,
    ledger: dict[str, Any],
) -> list[PuckTrackFrame]:
    """Suppress unreliable coasted outputs without changing the fitted path.

    The nearest detector-backed point is resolved inside the same tracker
    segment.  The policy is conjunctive by construction: useful long-distance
    motion with low uncertainty and uncertain but spatially local gaps both
    remain visible.  Evaluation data never enters this decision.
    """
    report: dict[str, Any] = {
        "version": "puck_coast_emission_v001",
        "enabled": bool(cfg.coast_emission_enabled),
        "max_sigma_in": float(cfg.coast_emission_max_sigma_in),
        "max_travel_in": float(cfg.coast_emission_max_travel_in),
        "n_considered": sum(frame.state == "coasted" for frame in frames),
        "n_suppressed": 0,
        "suppressed": [],
    }
    ledger["coast_emission"] = report
    if not cfg.coast_emission_enabled or not frames:
        return list(frames)
    if (not np.isfinite(cfg.coast_emission_max_sigma_in)
            or cfg.coast_emission_max_sigma_in < 0):
        raise ValueError("coast_emission_max_sigma_in must be finite and non-negative")
    if (not np.isfinite(cfg.coast_emission_max_travel_in)
            or cfg.coast_emission_max_travel_in < 0):
        raise ValueError("coast_emission_max_travel_in must be finite and non-negative")

    by_segment: dict[int | None, list[tuple[int, PuckTrackFrame]]] = {}
    for output_index, frame in enumerate(frames):
        by_segment.setdefault(frame.segment_id, []).append((output_index, frame))

    suppressed_indices: set[int] = set()
    suppressed_rows: list[dict[str, Any]] = []
    for segment_frames in by_segment.values():
        tracked_positions = [
            position for position, (_output_index, frame) in enumerate(segment_frames)
            if frame.state == "tracked"
        ]
        if not tracked_positions:
            continue
        for position, (output_index, frame) in enumerate(segment_frames):
            if frame.state != "coasted":
                continue
            insert_at = int(np.searchsorted(tracked_positions, position))
            neighbours = [
                tracked_positions[index]
                for index in (insert_at - 1, insert_at)
                if 0 <= index < len(tracked_positions)
            ]
            nearest_position = min(
                neighbours,
                key=lambda index: abs(
                    segment_frames[index][1].t_sec - frame.t_sec
                ),
            )
            nearest = segment_frames[nearest_position][1]
            travel_in = float(np.hypot(
                frame.x_in - nearest.x_in,
                frame.y_in - nearest.y_in,
            ))
            if (frame.sigma_in <= cfg.coast_emission_max_sigma_in
                    or travel_in <= cfg.coast_emission_max_travel_in):
                continue
            suppressed_indices.add(output_index)
            suppressed_rows.append({
                "frame_index": frame.frame_index,
                "t_sec": round(frame.t_sec, 6),
                "segment_id": frame.segment_id,
                "sigma_in": round(frame.sigma_in, 3),
                "travel_in": round(travel_in, 3),
                "nearest_tracked_frame_index": nearest.frame_index,
            })

    report["n_suppressed"] = len(suppressed_indices)
    report["suppressed"] = suppressed_rows
    return [
        frame for output_index, frame in enumerate(frames)
        if output_index not in suppressed_indices
    ]


def _apply_static_segment_emission_policy(
    frames: Sequence[PuckTrackFrame],
    cfg: PuckTrackConfig,
    ledger: dict[str, Any],
) -> list[PuckTrackFrame]:
    """Hide a completed segment that never leaves a small disc for seconds.

    Applied after the trajectory is selected, fitted and smoothed, so the
    candidate lattice, the selected observations and the segment structure are
    all unchanged; only emission is affected.  Both the duration and the radius
    are measured on the segment's own emitted frames, and no reference data enters the
    decision.
    """
    report: dict[str, Any] = {
        "version": "puck_static_segment_emission_v001",
        "enabled": bool(cfg.static_segment_emission_enabled),
        "min_sec": float(cfg.static_segment_min_sec),
        "max_radius_in": float(cfg.static_segment_max_radius_in),
        "n_segments_considered": 0,
        "n_segments_suppressed": 0,
        "n_frames_suppressed": 0,
        "suppressed": [],
    }
    ledger["static_segment_emission"] = report
    if not cfg.static_segment_emission_enabled or not frames:
        return list(frames)
    if not np.isfinite(cfg.static_segment_min_sec) or cfg.static_segment_min_sec < 0:
        raise ValueError("static_segment_min_sec must be finite and non-negative")
    if (not np.isfinite(cfg.static_segment_max_radius_in)
            or cfg.static_segment_max_radius_in < 0):
        raise ValueError("static_segment_max_radius_in must be finite and non-negative")

    by_segment: dict[int | None, list[int]] = {}
    for output_index, frame in enumerate(frames):
        by_segment.setdefault(frame.segment_id, []).append(output_index)

    suppressed_indices: set[int] = set()
    for segment_id, indices in by_segment.items():
        report["n_segments_considered"] += 1
        times = [frames[index].t_sec for index in indices]
        duration = float(max(times) - min(times))
        if duration < cfg.static_segment_min_sec:
            continue
        xs = np.asarray([frames[index].x_in for index in indices], dtype=float)
        ys = np.asarray([frames[index].y_in for index in indices], dtype=float)
        centre_x, centre_y = float(np.median(xs)), float(np.median(ys))
        radius = float(np.max(np.hypot(xs - centre_x, ys - centre_y)))
        if radius > cfg.static_segment_max_radius_in:
            continue
        suppressed_indices.update(indices)
        report["n_segments_suppressed"] += 1
        report["suppressed"].append({
            "segment_id": segment_id,
            "n_frames": len(indices),
            "duration_sec": round(duration, 4),
            "radius_in": round(radius, 3),
            "median_x_in": round(centre_x, 2),
            "median_y_in": round(centre_y, 2),
        })

    report["n_frames_suppressed"] = len(suppressed_indices)
    return [
        frame for output_index, frame in enumerate(frames)
        if output_index not in suppressed_indices
    ]


def _apply_board_emission_policy(
    frames: Sequence[PuckTrackFrame],
    policy: PuckBoardEmissionConfig | None,
    ledger: dict[str, Any],
) -> list[PuckTrackFrame]:
    """Hide board-occluded outputs after the production path is complete.

    This is intentionally an emission-only operation over an already selected
    and smoothed trajectory.  A tracked frame uses its selected candidate's
    camera-ray rink-entry height.  A coasted frame inherits the height of the
    nearest detector-backed anchor in the same tracker segment.  Ties resolve
    to the earlier anchor, matching chronological list order.

    Annotation provenance is fail-closed when enabled.  In particular,
    ``height=None, available=True`` is a valid, provenanced projection outside
    the physical rounded rink and remains visible; ``available=False`` means
    the adapter was not applied and is an error.
    """
    if policy is None:
        # Preserve the historical tracker result and decision record exactly
        # when the experiment is off.
        return list(frames)
    report: dict[str, Any] = {
        "version": "puck_board_emission_v001",
        "enabled": True,
        "max_entry_height_in": float(policy.max_entry_height_in),
        "scope": str(policy.scope),
        "n_input_emissions": len(frames),
        "n_considered": sum(
            frame.state == "tracked" or policy.scope == "nearest_anchor"
            for frame in frames
        ),
        "n_suppressed": 0,
        "n_retained": len(frames),
        "n_created": 0,
        "suppressed": [],
    }
    ledger["board_emission"] = report
    if not frames:
        return list(frames)
    if (
        not np.isfinite(policy.max_entry_height_in)
        or policy.max_entry_height_in < 0.0
    ):
        raise ValueError(
            "board_emission_max_entry_height_in must be finite and non-negative"
        )
    if policy.scope not in {"tracked_only", "nearest_anchor"}:
        raise ValueError(
            "board_emission_scope must be 'tracked_only' or 'nearest_anchor'"
        )

    by_segment: dict[int | None, list[tuple[int, PuckTrackFrame]]] = {}
    for output_index, frame in enumerate(frames):
        by_segment.setdefault(frame.segment_id, []).append((output_index, frame))

    suppressed_indices: set[int] = set()
    suppressed_rows: list[dict[str, Any]] = []
    for segment_frames in by_segment.values():
        tracked_positions = [
            position
            for position, (_output_index, frame) in enumerate(segment_frames)
            if frame.state == "tracked"
        ]
        if not tracked_positions:
            raise ValueError("board emission segment has no tracked anchor")
        for position, (output_index, frame) in enumerate(segment_frames):
            if frame.state == "tracked":
                anchor = frame
            elif policy.scope == "tracked_only":
                continue
            else:
                insert_at = int(np.searchsorted(tracked_positions, position))
                neighbours = [
                    tracked_positions[index]
                    for index in (insert_at - 1, insert_at)
                    if 0 <= index < len(tracked_positions)
                ]
                nearest_position = min(
                    neighbours,
                    key=lambda index: (
                        round(
                            abs(segment_frames[index][1].t_sec - frame.t_sec),
                            12,
                        ),
                        segment_frames[index][1].t_sec,
                    ),
                )
                anchor = segment_frames[nearest_position][1]
            if not anchor.board_entry_height_available:
                raise ValueError(
                    "board emission requires provenanced entry height for every "
                    f"selected anchor; missing at frame {anchor.frame_index}"
                )
            height = anchor.board_entry_height_in
            if height is None or height > policy.max_entry_height_in:
                continue
            suppressed_indices.add(output_index)
            suppressed_rows.append({
                "frame_index": frame.frame_index,
                "t_sec": round(frame.t_sec, 6),
                "state": frame.state,
                "segment_id": frame.segment_id,
                "anchor_frame_index": anchor.frame_index,
                "entry_height_in": round(float(height), 4),
            })

    report["n_suppressed"] = len(suppressed_indices)
    report["n_retained"] = len(frames) - len(suppressed_indices)
    report["suppressed"] = suppressed_rows
    return [
        frame
        for output_index, frame in enumerate(frames)
        if output_index not in suppressed_indices
    ]


def _apply_context_veto_segment_emission_policy(
    frames: Sequence[PuckTrackFrame],
    policy: PuckContextVetoSegmentEmissionConfig | None,
    ledger: dict[str, Any],
) -> list[PuckTrackFrame]:
    """Suppress complete finished segments; never alter their fitted path."""
    if policy is None:
        return list(frames)
    if policy.min_vetoed_anchors < 1:
        raise ValueError("min_vetoed_anchors must be positive")
    if (
        not np.isfinite(policy.min_vetoed_fraction)
        or not 0.0 <= policy.min_vetoed_fraction <= 1.0
    ):
        raise ValueError("min_vetoed_fraction must be in [0, 1]")
    groups: dict[int | None, list[PuckTrackFrame]] = {}
    for frame in frames:
        groups.setdefault(frame.segment_id, []).append(frame)
    suppressed_segments: set[int | None] = set()
    rows: list[dict[str, Any]] = []
    for segment_id, segment_frames in groups.items():
        anchors = [frame for frame in segment_frames if frame.state == "tracked"]
        if not anchors:
            raise ValueError("context-veto segment has no tracked anchor")
        if any(not frame.context_veto_available for frame in anchors):
            missing = next(
                frame.frame_index
                for frame in anchors
                if not frame.context_veto_available
            )
            raise ValueError(
                "context-veto segment emission requires provenanced flags for "
                f"every selected anchor; missing at frame {missing}"
            )
        n_vetoed = sum(frame.context_vetoed for frame in anchors)
        fraction = n_vetoed / len(anchors)
        if (
            n_vetoed >= policy.min_vetoed_anchors
            and fraction >= policy.min_vetoed_fraction
        ):
            suppressed_segments.add(segment_id)
            rows.append({
                "segment_id": segment_id,
                "selected_anchors": len(anchors),
                "vetoed_selected_anchors": n_vetoed,
                "vetoed_fraction": round(fraction, 6),
                "emitted_frames": len(segment_frames),
            })
    retained = [
        frame for frame in frames if frame.segment_id not in suppressed_segments
    ]
    ledger["context_veto_segment_emission"] = {
        "version": "puck_context_veto_segment_emission_v001",
        "min_vetoed_anchors": int(policy.min_vetoed_anchors),
        "min_vetoed_fraction": float(policy.min_vetoed_fraction),
        "n_input_segments": len(groups),
        "n_suppressed_segments": len(suppressed_segments),
        "n_input_emissions": len(frames),
        "n_suppressed_emissions": len(frames) - len(retained),
        "n_created": 0,
        "suppressed_segments": rows,
    }
    return retained


def _kinematic_break(
    a: PuckCandidateObs,
    b: PuckCandidateObs,
    cfg: PuckTrackConfig,
) -> bool:
    dt = b.t_sec - a.t_sec
    if dt <= 1e-9:
        return False
    speed = float(np.hypot(b.x_in - a.x_in, b.y_in - a.y_in)) / dt
    if speed > cfg.max_speed_in_s:
        return True
    rel = speed / cfg.typical_speed_in_s
    kin = rel**2 * (max(dt / cfg.dt_ref_sec, 1.0) if rel > 1.0 else 1.0)
    return kin >= cfg.birth_cost


def _accepted_segments(
    selected: dict[int, PuckCandidateObs],
    cfg: PuckTrackConfig,
) -> list[list[PuckCandidateObs]]:
    """Apply the production segment/parsimony rules to selected observations."""

    if not selected:
        return []
    picked = sorted(selected.values(), key=lambda candidate: candidate.t_sec)
    segments: list[list[PuckCandidateObs]] = [[picked[0]]]
    for candidate in picked[1:]:
        previous = segments[-1][-1]
        if (
            candidate.t_sec - previous.t_sec > cfg.coast_max_sec
            or _kinematic_break(previous, candidate, cfg)
        ):
            segments.append([candidate])
        else:
            segments[-1].append(candidate)

    changed = True
    while changed and len(segments) >= 3:
        changed = False
        for middle in range(1, len(segments) - 1):
            before, current, after = (
                segments[middle - 1],
                segments[middle],
                segments[middle + 1],
            )
            gap = after[0].t_sec - before[-1].t_sec
            if (
                _kinematic_break(before[-1], current[0], cfg)
                and _kinematic_break(current[-1], after[0], cfg)
                and not _kinematic_break(before[-1], after[0], cfg)
                and gap <= cfg.coast_max_sec
            ):
                segments[middle - 1 : middle + 2] = [before + after]
                changed = True
                break
    return [segment for segment in segments if len(segment) >= cfg.min_support]


def _same_candidate(a: PuckCandidateObs, b: PuckCandidateObs) -> bool:
    return (
        a.frame_index == b.frame_index
        and a.t_sec == b.t_sec
        and a.x_in == b.x_in
        and a.y_in == b.y_in
        and a.score == b.score
        and a.u == b.u
        and a.v == b.v
    )


def _fixed_support_rerank_segment(
    baseline_segment: Sequence[PuckCandidateObs],
    candidates_by_frame: dict[int, list[PuckCandidateObs]],
    frame_times: np.ndarray,
    cfg: PuckTrackConfig,
) -> tuple[list[PuckCandidateObs], dict[str, Any]]:
    """Rerank one baseline chain without changing its observation frames."""

    if not baseline_segment:
        raise ValueError("fixed-support rerank requires a non-empty baseline segment")
    groups: list[list[PuckCandidateObs]] = []
    for baseline in baseline_segment:
        frame_candidates = candidates_by_frame.get(baseline.frame_index, [])
        if any(
            candidate.frame_index != baseline.frame_index
            or candidate.t_sec != baseline.t_sec
            for candidate in frame_candidates
        ):
            raise ValueError(
                "fixed-support candidate frame/time mismatch at frame "
                f"{baseline.frame_index}"
            )
        options = [
            candidate
            for candidate in frame_candidates
            if candidate.score >= cfg.min_score
        ]
        if not any(_same_candidate(candidate, baseline) for candidate in options):
            raise ValueError(
                "fixed-support baseline candidate is missing at frame "
                f"{baseline.frame_index}"
            )
        groups.append(options)

    if not any(
        candidate.history_cost != 0.0
        for group in groups
        for candidate in group
    ):
        return list(baseline_segment), {
            "support": len(baseline_segment),
            "swaps": 0,
            "zero_cost_identity": True,
        }

    nodes = [candidate for group in groups for candidate in group]
    group_indices: list[list[int]] = []
    cursor = 0
    for group in groups:
        group_indices.append(list(range(cursor, cursor + len(group))))
        cursor += len(group)
    raw_node_cost = np.asarray(
        [-cfg.score_weight * np.log(max(c.score, 1e-6) / cfg.score_ref) for c in nodes]
    )
    history_node_cost = np.asarray([candidate.history_cost for candidate in nodes])
    if not np.isfinite(history_node_cost).all() or np.any(history_node_cost < 0.0):
        raise ValueError("candidate history costs must be finite and non-negative")
    local_static_penalty, _features = _local_static_features(nodes, cfg)
    _predecessors, transitions = _build_transitions(
        nodes, frame_times, cfg, local_static_penalty
    )
    node_cost = raw_node_cost + local_static_penalty + history_node_cost

    prior_cost = {index: float(node_cost[index]) for index in group_indices[0]}
    backpointers: list[dict[int, int]] = []
    for step in range(1, len(group_indices)):
        current_cost: dict[int, float] = {}
        current_prev: dict[int, int] = {}
        for current in group_indices[step]:
            choices = [
                (prior_cost[prior] + transitions[(prior, current)].total_cost, prior)
                for prior in group_indices[step - 1]
                if prior in prior_cost and (prior, current) in transitions
            ]
            if not choices:
                continue
            transition_cost, prior = min(choices, key=lambda item: item[0])
            current_cost[current] = float(transition_cost + node_cost[current])
            current_prev[current] = prior
        if not current_cost:
            raise ValueError(
                "fixed-support rerank has no feasible transition into frame "
                f"{baseline_segment[step].frame_index}"
            )
        prior_cost = current_cost
        backpointers.append(current_prev)

    selected_index = min(prior_cost, key=prior_cost.get)
    selected_indices = [selected_index]
    for pointers in reversed(backpointers):
        selected_index = pointers[selected_index]
        selected_indices.append(selected_index)
    selected_indices.reverse()
    selected = [nodes[index] for index in selected_indices]
    swaps = sum(
        not _same_candidate(candidate, baseline)
        for candidate, baseline in zip(selected, baseline_segment, strict=True)
    )
    return selected, {
        "support": len(selected),
        "swaps": swaps,
        "zero_cost_identity": False,
        "objective_cost": round(float(min(prior_cost.values())), 6),
    }


def _render_fixed_segments(
    result: PuckTrackResult,
    segments: Sequence[Sequence[PuckCandidateObs]],
    frame_meta: Sequence[tuple[int, float]],
    cfg: PuckTrackConfig,
    *,
    emitted_support: set[tuple[int, int | None]] | None = None,
    board_emission: PuckBoardEmissionConfig | None = None,
    context_veto_segment_emission: (
        PuckContextVetoSegmentEmissionConfig | None
    ) = None,
) -> PuckTrackResult:
    """Smooth fixed-boundary segments without re-running admission logic."""

    result.n_segments = len(segments)
    for segment_id, segment in enumerate(segments):
        t0, t1 = segment[0].t_sec, segment[-1].t_sec
        by_frame = {candidate.frame_index: candidate for candidate in segment}
        rows = [(frame_index, time) for frame_index, time in frame_meta if t0 <= time <= t1]
        times = np.asarray([time for _frame_index, time in rows])
        values = np.full((len(rows), 2), np.nan)
        for row_index, (frame_index, _time) in enumerate(rows):
            candidate = by_frame.get(frame_index)
            if candidate is not None:
                values[row_index] = (candidate.x_in, candidate.y_in)
        smoothed = smooth(
            times,
            values,
            cfg.sigma_meas_in,
            cfg.q_accel,
            huber_delta=cfg.huber_delta,
        )
        for row_index, (frame_index, time) in enumerate(rows):
            candidate = by_frame.get(frame_index)
            result.frames.append(
                PuckTrackFrame(
                    frame_index=frame_index,
                    t_sec=time,
                    x_in=float(smoothed.value[row_index, 0]),
                    y_in=float(smoothed.value[row_index, 1]),
                    vx_in_s=float(smoothed.rate[row_index, 0]),
                    vy_in_s=float(smoothed.rate[row_index, 1]),
                    sigma_in=float(np.mean(smoothed.value_std[row_index])),
                    state="tracked" if candidate is not None else "coasted",
                    score=None if candidate is None else candidate.score,
                    u=None if candidate is None else candidate.u,
                    v=None if candidate is None else candidate.v,
                    segment_id=segment_id,
                    board_entry_height_in=(
                        None
                        if candidate is None or board_emission is None
                        else candidate.board_entry_height_in
                    ),
                    board_entry_height_available=(
                        False
                        if candidate is None or board_emission is None
                        else candidate.board_entry_height_available
                    ),
                    context_vetoed=(
                        False
                        if candidate is None or context_veto_segment_emission is None
                        else candidate.context_vetoed
                    ),
                    context_veto_available=(
                        False
                        if candidate is None or context_veto_segment_emission is None
                        else candidate.context_veto_available
                    ),
                )
            )
    result.frames.sort(key=lambda frame: frame.t_sec)
    if emitted_support is None:
        result.frames = _apply_coast_emission_policy(
            result.frames,
            cfg,
            result.decision_ledger,
        )
    else:
        before = list(result.frames)
        result.frames = [
            frame
            for frame in before
            if (frame.frame_index, frame.segment_id) in emitted_support
        ]
        result.decision_ledger["coast_emission"] = {
            "version": "puck_coast_emission_fixed_support_v001",
            "policy": "freeze_exact_baseline_emitted_support",
            "n_considered": sum(frame.state == "coasted" for frame in before),
            "n_suppressed": len(before) - len(result.frames),
        }
    result.frames = _apply_static_segment_emission_policy(
        result.frames,
        cfg,
        result.decision_ledger,
    )
    result.frames = _apply_context_veto_segment_emission_policy(
        result.frames,
        context_veto_segment_emission,
        result.decision_ledger,
    )
    result.frames = _apply_board_emission_policy(
        result.frames,
        board_emission,
        result.decision_ledger,
    )
    return result


def track_clip(
    candidates_per_frame: Sequence[tuple[int, float, Sequence[PuckCandidateObs]]],
    cfg: PuckTrackConfig | None = None,
    *,
    board_emission: PuckBoardEmissionConfig | None = None,
    context_veto_segment_emission: (
        PuckContextVetoSegmentEmissionConfig | None
    ) = None,
    blocked_frame_indices: Sequence[int] = (),
) -> PuckTrackResult:
    """Track one clip. Input: ``(frame_index, t_sec, candidates)`` per sampled frame."""
    blocked = set(blocked_frame_indices)
    if blocked:
        # A camera cut is not an occlusion: neither the DP nor its smoother
        # may bridge it, even when the gap is shorter than coast_max_sec.
        chunks = [[]]
        for row in candidates_per_frame:
            if row[0] in blocked:
                if chunks[-1]:
                    chunks.append([])
            else:
                chunks[-1].append(row)
        result = PuckTrackResult(dp_cost=0.0, decision_ledger={
            "camera_blocked_frames": sorted(blocked), "partitions": [], "selected": []})
        for chunk in chunks:
            if not chunk:
                continue
            part = track_clip(chunk, cfg, board_emission=board_emission,
                              context_veto_segment_emission=context_veto_segment_emission)
            for f in part.frames:
                if f.segment_id is not None:
                    f.segment_id += result.n_segments
            result.frames.extend(part.frames)
            result.n_segments += part.n_segments
            result.n_candidates += part.n_candidates
            if np.isfinite(part.dp_cost):
                result.dp_cost += part.dp_cost
            result.decision_ledger["partitions"].append(part.decision_ledger)
            result.decision_ledger["selected"].extend(part.decision_ledger.get("selected", []))
        return result
    cfg = cfg or PuckTrackConfig()
    if cfg.history_cost_fixed_support and not cfg.history_cost_enabled:
        raise ValueError("fixed-support history cost requires history_cost_enabled")
    frames = [list(cands) for _fi, _t, cands in candidates_per_frame]
    frame_meta = [(fi, t) for fi, t, _c in candidates_per_frame]
    frame_times = np.asarray(sorted(t for _fi, t in frame_meta))
    if cfg.history_cost_fixed_support:
        baseline_cfg = replace(
            cfg,
            history_cost_enabled=False,
            history_cost_fixed_support=False,
        )
        sel_by_frame, ledger = _viterbi_select(frames, frame_times, baseline_cfg)
        sel_by_frame = _weak_gap_commit_gate(sel_by_frame, baseline_cfg, ledger)
        baseline_segments = _accepted_segments(sel_by_frame, baseline_cfg)
        baseline_render = _render_fixed_segments(
            PuckTrackResult(decision_ledger={}),
            baseline_segments,
            frame_meta,
            baseline_cfg,
        )
        baseline_emitted_support = {
            (frame.frame_index, frame.segment_id) for frame in baseline_render.frames
        }
        candidates_by_frame = {
            int(frame_index): list(candidates)
            for frame_index, _time, candidates in candidates_per_frame
        }
        segments = []
        segment_reports = []
        for baseline_segment in baseline_segments:
            selected_segment, segment_report = _fixed_support_rerank_segment(
                baseline_segment,
                candidates_by_frame,
                frame_times,
                cfg,
            )
            if [candidate.frame_index for candidate in selected_segment] != [
                candidate.frame_index for candidate in baseline_segment
            ]:
                raise AssertionError("fixed-support rerank changed observation frames")
            segments.append(selected_segment)
            segment_reports.append(segment_report)
        ledger["selected_baseline"] = [
            dict(row) for row in ledger.get("selected", [])
        ]
        ledger["selected"] = [
            {
                "frame_index": candidate.frame_index,
                "t_sec": round(candidate.t_sec, 6),
                "x_in": round(candidate.x_in, 4),
                "y_in": round(candidate.y_in, 4),
                "score": round(candidate.score, 6),
                "history_cost": round(candidate.history_cost, 6),
                "nearest_player_in": (
                    None
                    if candidate.nearest_player_in is None
                    else round(candidate.nearest_player_in, 2)
                ),
            }
            for segment in segments
            for candidate in segment
        ]
        ledger["history_fixed_support"] = {
            "version": "puck_history_fixed_support_v001",
            "baseline_segment_frames": [
                [candidate.frame_index for candidate in segment]
                for segment in baseline_segments
            ],
            "reranked_segment_frames": [
                [candidate.frame_index for candidate in segment]
                for segment in segments
            ],
            "segments": segment_reports,
            "swaps": sum(report["swaps"] for report in segment_reports),
            "baseline_emitted_support": [
                {"frame_index": frame_index, "segment_id": segment_id}
                for frame_index, segment_id in sorted(baseline_emitted_support)
            ],
        }
    else:
        sel_by_frame, ledger = _viterbi_select(frames, frame_times, cfg)
        sel_by_frame = _weak_gap_commit_gate(sel_by_frame, cfg, ledger)
        segments = _accepted_segments(sel_by_frame, cfg)

    result = PuckTrackResult(
        n_candidates=sum(len(f) for f in frames),
        dp_cost=float(ledger.get("accepted_standalone_cost", float("nan"))),
        decision_ledger=ledger,
    )
    if not segments:
        return result
    if cfg.history_cost_fixed_support:
        return _render_fixed_segments(
            result,
            segments,
            frame_meta,
            cfg,
            emitted_support=baseline_emitted_support,
            board_emission=board_emission,
            context_veto_segment_emission=context_veto_segment_emission,
        )

    # segment at time gaps beyond coast_max AND at kinematic breaks (mirror
    # of the DP edge rule — chains are already cut there, and re-gluing two
    # chains that the DP refused to link would smuggle the chimera back in)
    def _kin_break(a: PuckCandidateObs, b: PuckCandidateObs) -> bool:
        dt = b.t_sec - a.t_sec
        if dt <= 1e-9:
            return False
        speed = float(np.hypot(b.x_in - a.x_in, b.y_in - a.y_in)) / dt
        if speed > cfg.max_speed_in_s:
            return True
        rel = speed / cfg.typical_speed_in_s
        kin = rel**2 * (max(dt / cfg.dt_ref_sec, 1.0) if rel > 1.0 else 1.0)
        return kin >= cfg.birth_cost

    picked = sorted(sel_by_frame.values(), key=lambda c: c.t_sec)
    segments: list[list[PuckCandidateObs]] = [[picked[0]]]
    for c in picked[1:]:
        prev_c = segments[-1][-1]
        if c.t_sec - prev_c.t_sec > cfg.coast_max_sec or _kin_break(prev_c, c):
            segments.append([c])
        else:
            segments[-1].append(c)

    # parsimony: a middle segment incompatible with BOTH neighbours, where the
    # neighbours are compatible with EACH OTHER, interrupts a coherent story
    # (a lookalike burst inside a blind gap) — drop it, coast across
    changed = True
    while changed and len(segments) >= 3:
        changed = False
        for m in range(1, len(segments) - 1):
            a, b, c = segments[m - 1], segments[m], segments[m + 1]
            gap_ac = c[0].t_sec - a[-1].t_sec
            if (_kin_break(a[-1], b[0]) and _kin_break(b[-1], c[0])
                    and not _kin_break(a[-1], c[0]) and gap_ac <= cfg.coast_max_sec):
                merged = a + c
                segments[m - 1 : m + 2] = [merged]
                changed = True
                break

    segments = [s for s in segments if len(s) >= cfg.min_support]
    result.n_segments = len(segments)

    for si, seg in enumerate(segments):
        t0, t1 = seg[0].t_sec, seg[-1].t_sec
        seg_by_frame = {c.frame_index: c for c in seg}
        rows = [(fi, t) for fi, t in frame_meta if t0 <= t <= t1]
        times = np.asarray([t for _fi, t in rows])
        values = np.full((len(rows), 2), np.nan)
        for k, (fi, _t) in enumerate(rows):
            c = seg_by_frame.get(fi)
            if c is not None:
                values[k] = (c.x_in, c.y_in)
        sm = smooth(times, values, cfg.sigma_meas_in, cfg.q_accel, huber_delta=cfg.huber_delta)
        for k, (fi, t) in enumerate(rows):
            c = seg_by_frame.get(fi)
            result.frames.append(
                PuckTrackFrame(
                    frame_index=fi,
                    t_sec=t,
                    x_in=float(sm.value[k, 0]),
                    y_in=float(sm.value[k, 1]),
                    vx_in_s=float(sm.rate[k, 0]),
                    vy_in_s=float(sm.rate[k, 1]),
                    sigma_in=float(np.mean(sm.value_std[k])),
                    state="tracked" if c is not None else "coasted",
                    score=None if c is None else c.score,
                    u=None if c is None else c.u,
                    v=None if c is None else c.v,
                    segment_id=si,
                    board_entry_height_in=(
                        None
                        if c is None or board_emission is None
                        else c.board_entry_height_in
                    ),
                    board_entry_height_available=(
                        False
                        if c is None or board_emission is None
                        else c.board_entry_height_available
                    ),
                    context_vetoed=(
                        False
                        if c is None or context_veto_segment_emission is None
                        else c.context_vetoed
                    ),
                    context_veto_available=(
                        False
                        if c is None or context_veto_segment_emission is None
                        else c.context_veto_available
                    ),
                )
            )
    result.frames.sort(key=lambda r: r.t_sec)
    result.frames = _apply_coast_emission_policy(
        result.frames,
        cfg,
        result.decision_ledger,
    )
    result.frames = _apply_static_segment_emission_policy(
        result.frames,
        cfg,
        result.decision_ledger,
    )
    result.frames = _apply_context_veto_segment_emission_policy(
        result.frames,
        context_veto_segment_emission,
        result.decision_ledger,
    )
    result.frames = _apply_board_emission_policy(
        result.frames,
        board_emission,
        result.decision_ledger,
    )
    return result


# ---------------------------------------------------------------------------
# Silver eval (tracked/coasted split)
# ---------------------------------------------------------------------------


ICE_MARGIN_IN = 60.0  # peaks projecting beyond rink+margin are vetoed pre-tracker


# provenance/reference helpers shared with puck.track_oracles, puck.context_* and
# puck.eval_track_gold; the tracker itself inlines its own lookup
def _sha256_file(path) -> str:
    import hashlib
    from pathlib import Path

    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_digest(rows: Sequence[Any]) -> str:
    import hashlib
    import json

    encoded = json.dumps(list(rows), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Driver: detect -> track -> silver eval over clips
# ---------------------------------------------------------------------------


def candidate_cache_payload(
    clip_id: str,
    candidates_per_frame: Sequence[tuple[int, float, Sequence[PuckCandidateObs]]],
    *,
    checkpoint: str | None = None,
    stride: int | None = None,
    k: int | None = None,
    meta: dict | None = None,
) -> dict[str, Any]:
    """Serializable rink-space cache consumed by ``puck.track_replay``."""
    return {
        "version": "puck_track_candidates_v001",
        "clip_id": clip_id,
        "checkpoint": checkpoint,
        "stride": stride,
        "k": k,
        "meta": meta or {},
        "frames": [
            {
                "fi": frame_index,
                "t": round(float(t_sec), 8),
                "candidates": [
                    {
                        "frame_index": candidate.frame_index,
                        "t_sec": round(candidate.t_sec, 8),
                        "x_in": round(candidate.x_in, 6),
                        "y_in": round(candidate.y_in, 6),
                        "score": round(candidate.score, 8),
                        "u": None if candidate.u is None else round(candidate.u, 6),
                        "v": None if candidate.v is None else round(candidate.v, 6),
                        "nearest_player_in": (
                            None if candidate.nearest_player_in is None
                            else round(candidate.nearest_player_in, 4)
                        ),
                    }
                    for candidate in candidates
                ],
            }
            for frame_index, t_sec, candidates in candidates_per_frame
        ],
    }
