"""Offline multi-object tracker for the identity label factory.

Purity-first: the label factory would rather get three clean fragments of one
player than one tracklet that switches identity mid-way (the tracklet-to-reference
matcher stitches fragments; a contaminated tracklet poisons training crops).
So association is deliberately conservative:

- constant-velocity prediction in image space (absorbs most broadcast pan),
- IoU gate against the *predicted* box plus a size-normalized centroid gate,
- short coasting through missed detections, then the track ends.

v0 (P1 label corpus) used greedy association only. P3 adds, behind config
flags so v0 stays reproducible:

- ``association="hungarian"`` — optimal assignment over the gated pairs,
- ``two_stage=True`` — ByteTrack-style second pass: low-confidence detections
  may *extend* existing tracks (occlusion-degraded boxes) but never start one,
- ``stitch=True`` — offline pass merging fragments across short gaps when the
  constant-velocity prediction and box size agree and the link is mutually
  unambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from deephockeyvision.rink.coordinates import INCHES_PER_FOOT, RINK_LENGTH_FEET, RINK_WIDTH_FEET

RINK_LENGTH_IN = RINK_LENGTH_FEET * INCHES_PER_FOOT  # 2400
RINK_WIDTH_IN = RINK_WIDTH_FEET * INCHES_PER_FOOT  # 1020


@dataclass
class TrackerConfig:
    min_iou: float = 0.15  # against the predicted box
    max_centroid_dist_frac: float = 1.2  # of box diagonal, against prediction
    max_coast_frames: int = 6  # ~0.2 s at 30 fps
    min_track_frames: int = 5  # drop blips
    min_confidence: float = 0.25
    association: str = "greedy"  # greedy | hungarian
    two_stage: bool = False  # ByteTrack-style low-confidence rescue pass
    low_conf_floor: float = 0.1  # stage-2 detections live in [floor, min_confidence)
    stitch: bool = False  # offline fragment stitching in finish()
    stitch_max_gap_frames: int = 12  # ~0.4 s at 30 fps
    stitch_max_dist_frac: float = 0.8  # of the ending track's box diagonal
    stitch_size_ratio: float = 1.67  # max height ratio between the two ends
    # YOLO sometimes emits two boxes for one player (body, and body+stick).
    # NMS misses them (IoU below its threshold), the duplicate spawns a rival
    # tracklet, and downstream mutual exclusion hands the identity to one and
    # strands the other. When enabled, a detection that heavily overlaps a
    # box just matched this frame never starts a new track.
    suppress_duplicate_spawns: bool = False
    duplicate_spawn_iou: float = 0.55
    duplicate_spawn_containment: float = 0.75
    # Rink-space physical vetoes (image IoU stays the
    # primary association signal, rink physics act as gates). Active only when
    # detections carry ``rink_xy`` (see tracking.rink_enrich_rows); off by
    # default so labels_v001/v002 stay reproducible.
    #  * spawn gate: a NEW track may only be born from a detection whose
    #    footpoint projects onto the ice — a crowd/glass-level fan projects
    #    past the boards (the f474 fan seeded a tracklet at rink y=1060).
    #    The margin is generous for RAW footpoints (no point-model correction).
    #  * stitch cap: fragments may not be joined across a gap a skater could
    #    not physically cover (the corner->goalie cross-ice handoff class).
    rink_gates: bool = False
    rink_spawn_margin_in: float = 24.0
    rink_stitch_max_speed_in_s: float = 480.0
    rink_stitch_slack_in: float = 60.0  # noise allowance on the stitch cap


@dataclass
class TrackFrame:
    frame_index: int  # source-video frame index
    video_time_sec: float
    bbox: tuple[float, float, float, float]
    confidence: float | None
    interpolated: bool = False  # filled while coasting, not a real detection
    rink_xy: tuple[float, float] | None = None  # projected footpoint, when a camera existed


@dataclass
class Tracklet:
    tracklet_id: int
    frames: list[TrackFrame] = field(default_factory=list)

    @property
    def start_index(self) -> int:
        return self.frames[0].frame_index

    @property
    def end_index(self) -> int:
        return self.frames[-1].frame_index

    def overlaps(self, other: "Tracklet") -> bool:
        return self.start_index <= other.end_index and other.start_index <= self.end_index


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def _containment(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over the smaller box: 1.0 = one box inside the other."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(min(area_a, area_b), 1e-9)


def _off_surface(rink_xy, margin: float) -> bool:
    """True when a projected footpoint is clearly off the playing surface.

    ``rink_xy=None`` (no trusted camera) is NOT off-surface — the gates stand
    down where the projection is unknown rather than veto blindly.
    """
    if rink_xy is None:
        return False
    x, y = rink_xy
    return not (-margin <= x <= RINK_LENGTH_IN + margin and -margin <= y <= RINK_WIDTH_IN + margin)


def _center(bbox: Sequence[float]) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def _diagonal(bbox: Sequence[float]) -> float:
    return float(((bbox[2] - bbox[0]) ** 2 + (bbox[3] - bbox[1]) ** 2) ** 0.5)


class _ActiveTrack:
    def __init__(self, tracklet: Tracklet) -> None:
        self.tracklet = tracklet
        self.misses = 0
        self.pending: list[TrackFrame] = []  # coasted frames, confirmed on re-match

    @property
    def last(self) -> TrackFrame:
        return self.pending[-1] if self.pending else self.tracklet.frames[-1]

    def _last_real(self) -> TrackFrame:
        return self.tracklet.frames[-1]

    def velocity(self) -> tuple[float, float]:
        frames = self.tracklet.frames
        if len(frames) < 2:
            return 0.0, 0.0
        a, b = frames[-2], frames[-1]
        dt = b.frame_index - a.frame_index
        if dt <= 0:
            return 0.0, 0.0
        (ax, ay), (bx, by) = _center(a.bbox), _center(b.bbox)
        return (bx - ax) / dt, (by - ay) / dt

    def predicted_bbox(self, frame_index: int) -> tuple[float, float, float, float]:
        last = self._last_real()
        vx, vy = self.velocity()
        dt = frame_index - last.frame_index
        dx, dy = vx * dt, vy * dt
        x1, y1, x2, y2 = last.bbox
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


class OfflineTracker:
    """Feed frames in order via :meth:`update`; call :meth:`finish` for tracklets."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._active: list[_ActiveTrack] = []
        self._done: list[Tracklet] = []
        self._next_id = 0

    def update(
        self,
        frame_index: int,
        video_time_sec: float,
        detections: Sequence[dict],
    ) -> None:
        """``detections``: dicts with ``bbox`` (xyxy) and optional ``conf``."""
        cfg = self.config
        high = [d for d in detections if (d.get("conf") is None or d["conf"] >= cfg.min_confidence)]
        low = (
            [d for d in detections if d.get("conf") is not None and cfg.low_conf_floor <= d["conf"] < cfg.min_confidence]
            if cfg.two_stage
            else []
        )

        used_tracks: set[int] = set()
        used_high = self._associate(frame_index, video_time_sec, high, used_tracks)
        if low:
            # Stage 2: only surviving tracks may claim a low-confidence box;
            # low boxes never start tracks.
            self._associate(frame_index, video_time_sec, low, used_tracks)

        # Unmatched tracks coast (interpolated placeholder) or die.
        survivors: list[_ActiveTrack] = []
        for t_idx, track in enumerate(self._active):
            if t_idx in used_tracks:
                survivors.append(track)
                continue
            track.misses += 1
            if track.misses > cfg.max_coast_frames:
                self._retire(track)
                continue
            track.pending.append(
                TrackFrame(frame_index, video_time_sec, track.predicted_bbox(frame_index), None, interpolated=True)
            )
            survivors.append(track)
        self._active = survivors

        # Unmatched HIGH detections start new tracks.
        matched_boxes = (
            [t.tracklet.frames[-1].bbox for t in self._active if t.misses == 0 and t.tracklet.frames]
            if cfg.suppress_duplicate_spawns
            else []
        )
        for d_idx, det in enumerate(high):
            if d_idx in used_high:
                continue
            if cfg.rink_gates and _off_surface(det.get("rink_xy"), cfg.rink_spawn_margin_in):
                continue  # projects into the crowd / behind the boards: not a player
            if cfg.suppress_duplicate_spawns and any(
                _iou(det["bbox"], box) >= cfg.duplicate_spawn_iou
                or _containment(det["bbox"], box) >= cfg.duplicate_spawn_containment
                for box in matched_boxes
            ):
                continue  # duplicate box of an already-tracked player
            tracklet = Tracklet(self._next_id)
            self._next_id += 1
            tracklet.frames.append(
                TrackFrame(
                    frame_index,
                    video_time_sec,
                    tuple(float(v) for v in det["bbox"]),
                    det.get("conf"),
                    rink_xy=det.get("rink_xy"),
                )
            )
            self._active.append(_ActiveTrack(tracklet))

    def _associate(
        self,
        frame_index: int,
        video_time_sec: float,
        detections: list[dict],
        used_tracks: set[int],
    ) -> set[int]:
        """Match detections to not-yet-used active tracks; commit matches."""
        cfg = self.config
        pairs: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._active):
            if t_idx in used_tracks:
                continue
            predicted = track.predicted_bbox(frame_index)
            diag = max(_diagonal(predicted), 1e-6)
            px, py = _center(predicted)
            for d_idx, det in enumerate(detections):
                iou = _iou(predicted, det["bbox"])
                cx, cy = _center(det["bbox"])
                dist_frac = (((cx - px) ** 2 + (cy - py) ** 2) ** 0.5) / diag
                if iou < cfg.min_iou or dist_frac > cfg.max_centroid_dist_frac:
                    continue
                pairs.append((dist_frac - iou, t_idx, d_idx))

        selected = _hungarian_select(pairs) if cfg.association == "hungarian" else _greedy_select(pairs)
        used_dets: set[int] = set()
        for t_idx, d_idx in selected:
            used_tracks.add(t_idx)
            used_dets.add(d_idx)
            track = self._active[t_idx]
            det = detections[d_idx]
            # A re-match confirms any coasted frames.
            track.tracklet.frames.extend(track.pending)
            track.pending.clear()
            track.misses = 0
            track.tracklet.frames.append(
                TrackFrame(
                    frame_index,
                    video_time_sec,
                    tuple(float(v) for v in det["bbox"]),
                    det.get("conf"),
                    rink_xy=det.get("rink_xy"),
                )
            )
        return used_dets

    def _retire(self, track: _ActiveTrack) -> None:
        # Pending (coasted) tail frames were never confirmed -- discard them.
        if len(track.tracklet.frames) >= self.config.min_track_frames:
            self._done.append(track.tracklet)

    def finish(self) -> list[Tracklet]:
        for track in self._active:
            self._retire(track)
        self._active = []
        done = sorted(self._done, key=lambda t: (t.start_index, t.tracklet_id))
        self._done = []
        if self.config.stitch:
            done = stitch_fragments(done, self.config)
        return done


def _greedy_select(pairs: list[tuple[float, int, int]]) -> list[tuple[int, int]]:
    pairs = sorted(pairs)
    used_t: set[int] = set()
    used_d: set[int] = set()
    out: list[tuple[int, int]] = []
    for _, t_idx, d_idx in pairs:
        if t_idx in used_t or d_idx in used_d:
            continue
        used_t.add(t_idx)
        used_d.add(d_idx)
        out.append((t_idx, d_idx))
    return out


def _hungarian_select(pairs: list[tuple[float, int, int]]) -> list[tuple[int, int]]:
    if not pairs:
        return []
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    track_ids = sorted({t for _, t, _ in pairs})
    det_ids = sorted({d for _, _, d in pairs})
    t_map = {t: i for i, t in enumerate(track_ids)}
    d_map = {d: i for i, d in enumerate(det_ids)}
    large = 1e6
    cost = np.full((len(track_ids), len(det_ids)), large)
    for c, t_idx, d_idx in pairs:
        cost[t_map[t_idx], d_map[d_idx]] = min(cost[t_map[t_idx], d_map[d_idx]], c)
    rows, cols = linear_sum_assignment(cost)
    return [(track_ids[r], det_ids[c]) for r, c in zip(rows, cols) if cost[r, c] < large / 2]


def _tail_velocity(tracklet: Tracklet) -> tuple[float, float]:
    frames = tracklet.frames
    if len(frames) < 2:
        return 0.0, 0.0
    a, b = frames[-2], frames[-1]
    dt = b.frame_index - a.frame_index
    if dt <= 0:
        return 0.0, 0.0
    (ax, ay), (bx, by) = _center(a.bbox), _center(b.bbox)
    return (bx - ax) / dt, (by - ay) / dt


def _stitch_cost(a: Tracklet, b: Tracklet, cfg: TrackerConfig) -> float | None:
    """Cost of linking fragment ``a`` -> ``b``; None when gated out."""
    gap = b.start_index - a.end_index
    if not 0 < gap <= cfg.stitch_max_gap_frames:
        return None
    last, first = a.frames[-1], b.frames[0]
    if cfg.rink_gates and last.rink_xy is not None and first.rink_xy is not None:
        # Physical cap: a skater cannot cover more ice than max_speed allows in
        # the gap — cross-ice bridges join two different players.
        gap_sec = max(first.video_time_sec - last.video_time_sec, 1e-6)
        dist_in = (
            (first.rink_xy[0] - last.rink_xy[0]) ** 2 + (first.rink_xy[1] - last.rink_xy[1]) ** 2
        ) ** 0.5
        if dist_in > cfg.rink_stitch_max_speed_in_s * gap_sec + cfg.rink_stitch_slack_in:
            return None
    ha = max(last.bbox[3] - last.bbox[1], 1e-6)
    hb = max(first.bbox[3] - first.bbox[1], 1e-6)
    if max(ha, hb) / min(ha, hb) > cfg.stitch_size_ratio:
        return None
    vx, vy = _tail_velocity(a)
    (lx, ly) = _center(last.bbox)
    px, py = lx + vx * gap, ly + vy * gap
    cx, cy = _center(first.bbox)
    diag = max(_diagonal(last.bbox), 1e-6)
    dist_frac = (((cx - px) ** 2 + (cy - py) ** 2) ** 0.5) / diag
    if dist_frac > cfg.stitch_max_dist_frac:
        return None
    return dist_frac


def stitch_fragments(
    tracklets: list[Tracklet],
    cfg: TrackerConfig,
    *,
    ambiguity_margin: float = 0.15,
    max_passes: int = 3,
) -> list[Tracklet]:
    """Merge fragments across short gaps (offline pass, purity-guarded).

    A link is applied only when it is the unambiguous best for *both* ends
    (next-best alternative at least ``ambiguity_margin`` worse) — crossing
    players in the gap stay split, matching the purity-first philosophy.
    Bridged frames are marked ``interpolated`` so they never become crops.
    """
    tracklets = sorted(tracklets, key=lambda t: (t.start_index, t.tracklet_id))
    for _ in range(max_passes):
        candidates: list[tuple[float, int, int]] = []
        for i, a in enumerate(tracklets):
            for j, b in enumerate(tracklets):
                if i == j:
                    continue
                cost = _stitch_cost(a, b, cfg)
                if cost is not None:
                    candidates.append((cost, i, j))
        if not candidates:
            break
        best_out: dict[int, list[float]] = {}
        best_in: dict[int, list[float]] = {}
        for cost, i, j in candidates:
            best_out.setdefault(i, []).append(cost)
            best_in.setdefault(j, []).append(cost)
        for key in (*best_out, ):
            best_out[key] = sorted(best_out[key])
        for key in (*best_in, ):
            best_in[key] = sorted(best_in[key])

        def _unambiguous(cost: float, ranked: list[float]) -> bool:
            return len(ranked) == 1 or (cost == ranked[0] and ranked[1] - ranked[0] >= ambiguity_margin)

        taken_out: set[int] = set()
        taken_in: set[int] = set()
        merges: list[tuple[int, int]] = []
        for cost, i, j in sorted(candidates):
            if i in taken_out or j in taken_in:
                continue
            if not (_unambiguous(cost, best_out[i]) and _unambiguous(cost, best_in[j])):
                continue
            taken_out.add(i)
            taken_in.add(j)
            merges.append((i, j))
        if not merges:
            break

        root: dict[int, int] = {}
        consumed: set[int] = set()
        for i, j in sorted(merges, key=lambda m: tracklets[m[1]].start_index):
            target = tracklets[root.get(i, i)]
            source = tracklets[j]
            target.frames.extend(_bridge_frames(target, source))
            target.frames.extend(source.frames)
            consumed.add(j)
            root[j] = root.get(i, i)
        tracklets = [t for k, t in enumerate(tracklets) if k not in consumed]
        tracklets.sort(key=lambda t: (t.start_index, t.tracklet_id))
    return tracklets


def _bridge_frames(a: Tracklet, b: Tracklet) -> list[TrackFrame]:
    last, first = a.frames[-1], b.frames[0]
    gap = first.frame_index - last.frame_index
    if gap <= 1:
        return []
    frames: list[TrackFrame] = []
    for step in range(1, gap):
        alpha = step / gap
        bbox = tuple(
            float(lv + alpha * (fv - lv)) for lv, fv in zip(last.bbox, first.bbox)
        )
        time = last.video_time_sec + alpha * (first.video_time_sec - last.video_time_sec)
        frames.append(TrackFrame(last.frame_index + step, time, bbox, None, interpolated=True))
    return frames
