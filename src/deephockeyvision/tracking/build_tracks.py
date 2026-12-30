"""Build smoothed player tracks from a camera payload.

The full smoothing pass is two stages over a camera out-dir:

1. ``tracking.smooth_clips`` — Stage A: smooth the camera trajectory and
   re-project footpoints (writes ``<clip>.json``).
2. **this module** — Stages B+C: track the (camera-smoothed) detections in rink
   coordinates and smooth each track. ``build_clip_tracks`` returns the input
   payload plus a clip-level ``tracks[]`` array (id, span, per-frame smoothed
   x/y/vx/vy/speed/pos_std and flags, team vote) and, on each per-frame
   player, the ``track_id`` and its smoothed position.
"""

from __future__ import annotations

import copy
import os

import numpy as np

from deephockeyvision.tracking.camera_geometry import CameraParams
from deephockeyvision.tracking.track_smooth import SmoothedTrack, TrackSmoothConfig, frame_grid_from_payload, smooth_tracks
from deephockeyvision.tracking.tracker import (
    RINK_LENGTH_IN,
    RINK_WIDTH_IN,
    RinkTrack,
    TrackerConfig,
    _cam_3d_context,
    _median_small,
    _teams_compatible_for_nested,
    crease_cage_track_guard_enabled,
    is_giant_goal_cage_box,
    is_nested_partial_box,
    nested_box_guard_enabled,
    stage3_id_continuity_guard_enabled,
    track_payload,
)

TRACKING_VERSION = "v003"  # v003: corrected smoother backward gain
UNTRACKED_RINK_MARGIN_IN = 12.0
UNTRACKED_DUP_IOU = 0.50
UNTRACKED_DUP_CORROB_IOU = 0.30
UNTRACKED_DUP_CORROB_GAP_IN = 20.0
# Promoted default (2026-12-12, Tier A auto-promote).
# Set HOCKEYVISION_PRUNE_MERGED_UNTRACKED=0 to roll back to legacy pruning.
DEFAULT_PRUNE_MERGED_UNTRACKED = True
# Promoted default (2026-12-13, Tier A auto-promote; duplicate_player elimination).
# Set HOCKEYVISION_DUP_PLAYER_GUARD=0 to roll back bit-identically.
DEFAULT_DUP_PLAYER_GUARD = True
UNTRACKED_CONTAINED_IOA = 0.70
UNTRACKED_WRAP_IOA = 0.75
UNTRACKED_WRAP_MIN_IOA_U = 0.40
UNTRACKED_WRAP_MAX_GAP_IN = 48.0
UNTRACKED_MERGED_UNION_COV = 0.65
UNTRACKED_MERGED_MIN_CONTRIB = 0.15
UNTRACKED_DUP_UNTRACKED_IOU = 0.50
UNTRACKED_DUP_UNTRACKED_IOA = 0.75
UNTRACKED_DUP_UNTRACKED_NO_XY_IOA = 0.85
UNTRACKED_DUP_UNTRACKED_GAP_IN = 36.0


def prune_merged_untracked_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether merged/contained & untracked-NMS pruning is enabled."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_PRUNE_MERGED_UNTRACKED")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off", "")
    return DEFAULT_PRUNE_MERGED_UNTRACKED


def dup_player_guard_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether per-frame duplicate track/player elimination guards are enabled."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("HOCKEYVISION_DUP_PLAYER_GUARD")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off", "")
    return DEFAULT_DUP_PLAYER_GUARD


def _box_area(box) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _intersection_area(a, b) -> float:
    iw = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
    if iw <= 0.0:
        return 0.0
    ih = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    return iw * ih if ih > 0.0 else 0.0


def _rect_union_coverage(u_box, clipped_rects: list[tuple[float, float, float, float]], area_u: float) -> float:
    """Exact fraction of ``u_box`` area covered by the union of ``clipped_rects``."""
    if area_u <= 0.0 or not clipped_rects:
        return 0.0
    if len(clipped_rects) == 1:
        r = clipped_rects[0]
        return min(1.0, ((r[2] - r[0]) * (r[3] - r[1])) / area_u)
    xs = sorted({r[0] for r in clipped_rects} | {r[2] for r in clipped_rects})
    total = 0.0
    for i in range(len(xs) - 1):
        x_lo, x_hi = xs[i], xs[i + 1]
        dx = x_hi - x_lo
        if dx <= 0.0:
            continue
        ys = [(r[1], r[3]) for r in clipped_rects if r[0] <= x_lo and r[2] >= x_hi]
        if not ys:
            continue
        ys.sort()
        cur_lo, cur_hi = ys[0]
        y_len = 0.0
        for y0, y1 in ys[1:]:
            if y0 <= cur_hi:
                if y1 > cur_hi:
                    cur_hi = y1
            else:
                y_len += cur_hi - cur_lo
                cur_lo, cur_hi = y0, y1
        y_len += cur_hi - cur_lo
        total += dx * y_len
    return min(1.0, total / area_u)


def _untracked_det_score(p: dict) -> tuple[float, float]:
    conf = p.get("conf")
    if conf is None:
        conf = p.get("det_conf")
    if conf is None:
        conf = p.get("score")
    bbox = p.get("bbox")
    area = _box_area(bbox) if bbox is not None and len(bbox) == 4 else 0.0
    return (float(conf) if conf is not None else 0.0, area)


def prune_untracked_frame_players(
    payload: dict,
    *,
    rink_margin_in: float = UNTRACKED_RINK_MARGIN_IN,
    dup_iou: float = UNTRACKED_DUP_IOU,
    dup_corrob_iou: float = UNTRACKED_DUP_CORROB_IOU,
    dup_corrob_gap_in: float = UNTRACKED_DUP_CORROB_GAP_IN,
    prune_merged: bool | None = None,
    contained_ioa: float = UNTRACKED_CONTAINED_IOA,
    wrap_ioa: float = UNTRACKED_WRAP_IOA,
    wrap_min_ioa_u: float = UNTRACKED_WRAP_MIN_IOA_U,
    wrap_max_gap_in: float = UNTRACKED_WRAP_MAX_GAP_IN,
    merged_union_cov: float = UNTRACKED_MERGED_UNION_COV,
    merged_min_contrib: float = UNTRACKED_MERGED_MIN_CONTRIB,
    dup_untracked_iou: float = UNTRACKED_DUP_UNTRACKED_IOU,
    dup_untracked_ioa: float = UNTRACKED_DUP_UNTRACKED_IOA,
    dup_untracked_gap_in: float = UNTRACKED_DUP_UNTRACKED_GAP_IN,
    crease_cage_guard: bool | None = None,
) -> dict[str, int]:
    """Drop out-of-rink and duplicate/merged untracked detections from ``frames[].players``.

    Tracked detections (``track_id is not None``) are never removed. Untracked
    detections that project past the boards beyond ``rink_margin_in``, carry a
    non-ice classification, or overlap a tracked detection on the same frame
    (duplicate detector boxes already collapsed by the tracker) are pruned so
    downstream consumers and viewers do not see spectators or ghost boxes.

    When ``prune_merged`` is active (via argument, ``HOCKEYVISION_PRUNE_MERGED_UNTRACKED``,
    or ``DEFAULT_PRUNE_MERGED_UNTRACKED``), additionally suppresses:
    - partial untracked fragments contained inside a tracked box (``IoA >= contained_ioa``)
      or oversized untracked boxes tightly wrapping a tracked box;
    - merged-union untracked boxes covered ``>= merged_union_cov`` by ``>= 2`` tracked boxes;
    - lower-confidence duplicate untracked-vs-untracked boxes (NMS).
    """
    use_merged = prune_merged_untracked_enabled(prune_merged)
    use_nested = nested_box_guard_enabled()
    use_cage_guard = crease_cage_track_guard_enabled(crease_cage_guard)
    use_s3_id_guard = stage3_id_continuity_guard_enabled()
    frame_size = payload.get("frame_size")
    f_w = int(frame_size[0]) if frame_size and len(frame_size) >= 2 else 0
    f_h = int(frame_size[1]) if frame_size and len(frame_size) >= 2 else 0
    removed_oor = 0
    removed_dup = 0
    removed_not_on_ice = 0
    removed_contained = 0
    removed_merged_union = 0
    removed_dup_untracked = 0
    removed_giant_cage = 0
    removed_low_conf_untracked = 0
    for frame in payload.get("frames") or []:
        players = frame.get("players")
        if not players:
            continue
        frame_med_h: float | None = None
        frame_med_h_computed = False
        frame_cam_ctx = None
        raw_cam_rec = frame.get("camera") if (use_cage_guard and f_w > 0 and f_h > 0) else None
        frame_cam_rec = (
            raw_cam_rec
            if isinstance(raw_cam_rec, dict)
            and raw_cam_rec.get("center_inches") is not None
            and raw_cam_rec.get("target_xy_inches") is not None
            else None
        )
        tracked = [p for p in players if p.get("track_id") is not None]
        tracked_boxes: list[tuple[dict, tuple[float, float, float, float], float]] = []
        for tp in tracked:
            tb = tp.get("bbox")
            if tb is not None and len(tb) == 4:
                tb_f = (float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3]))
                tracked_boxes.append((tp, tb_f, _box_area(tb_f)))
        kept_indexed: list[tuple[int, dict]] = []
        surviving_untracked: list[tuple[int, dict, tuple[float, float, float, float] | None, float]] = []
        for idx, p in enumerate(players):
            if p.get("track_id") is not None:
                kept_indexed.append((idx, p))
                continue
            if use_s3_id_guard and p.get("low_conf_recovered"):
                # Pass-2b low-confidence [0.25, 0.50) boxes are strictly bridge-only
                # and lack npclf classification; never emit them untracked.
                removed_low_conf_untracked += 1
                continue
            if p.get("clf") == "not_on_ice" or p.get("team") == "not_on_rink":
                removed_not_on_ice += 1
                continue
            x_in, y_in = p.get("x_in"), p.get("y_in")
            if x_in is not None and y_in is not None:
                xf, yf = float(x_in), float(y_in)
                if (
                    xf < -rink_margin_in
                    or xf > RINK_LENGTH_IN + rink_margin_in
                    or yf < -rink_margin_in
                    or yf > RINK_WIDTH_IN + rink_margin_in
                ):
                    removed_oor += 1
                    continue
                if (
                    frame_cam_rec is not None
                    and (70.0 <= xf <= 152.0 or 2248.0 <= xf <= 2330.0)
                    and 455.0 <= yf <= 575.0
                ):
                    bbox_chk = p.get("bbox")
                    if bbox_chk is not None and len(bbox_chk) == 4:
                        if not frame_med_h_computed:
                            frame_med_h_computed = True
                            hs_all = [
                                float(pp["bbox"][3]) - float(pp["bbox"][1])
                                for pp in players
                                if pp.get("bbox") and len(pp["bbox"]) == 4
                            ]
                            if len(hs_all) >= 3:
                                frame_med_h = _median_small(hs_all)
                        if frame_cam_ctx is None:
                            frame_cam_ctx = _cam_3d_context(CameraParams.from_record(frame_cam_rec), f_w, f_h)
                        if is_giant_goal_cage_box(
                            bbox_chk,
                            xf,
                            yf,
                            None,
                            f_w,
                            f_h,
                            frame_median_h=frame_med_h,
                            cam_ctx=frame_cam_ctx,
                        ):
                            removed_giant_cage += 1
                            continue
            bbox = p.get("bbox")
            is_dup = False
            dup_reason = ""
            ub_f: tuple[float, float, float, float] | None = None
            area_u = 0.0
            if bbox is not None and len(bbox) == 4:
                ub_f = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                area_u = _box_area(ub_f)
                clipped_rects: list[tuple[float, float, float, float]] = []
                n_sig_contrib = 0
                is_single_wrap = False
                for tp, tb_f, area_t in tracked_boxes:
                    ix1 = max(ub_f[0], tb_f[0])
                    iy1 = max(ub_f[1], tb_f[1])
                    ix2 = min(ub_f[2], tb_f[2])
                    iy2 = min(ub_f[3], tb_f[3])
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    union = area_u + area_t - inter
                    ov = inter / max(union, 1e-9)
                    if ov >= dup_iou:
                        is_dup = True
                        dup_reason = "iou"
                        break
                    dist: float | None = None
                    if x_in is not None and y_in is not None:
                        tx, ty = tp.get("x_in"), tp.get("y_in")
                        if tx is not None and ty is not None:
                            dist = float(np.hypot(float(x_in) - float(tx), float(y_in) - float(ty)))
                    if ov >= dup_corrob_iou and dist is not None and dist <= dup_corrob_gap_in:
                        is_dup = True
                        dup_reason = "iou"
                        break
                    if use_merged and area_u > 0.0:
                        ioa_u = inter / area_u
                        if ioa_u >= contained_ioa:
                            is_dup = True
                            dup_reason = "contained"
                            break
                        if (
                            use_nested
                            and _teams_compatible_for_nested(p.get("team"), tp.get("team"))
                            and is_nested_partial_box(ub_f, tb_f)
                        ):
                            is_dup = True
                            dup_reason = "contained"
                            break
                        if (
                            area_t > 0.0
                            and (inter / area_t) >= wrap_ioa
                            and ioa_u >= wrap_min_ioa_u
                            and (dist is None or dist <= wrap_max_gap_in)
                        ):
                            is_single_wrap = True
                        clipped_rects.append((ix1, iy1, ix2, iy2))
                        if ioa_u >= merged_min_contrib:
                            n_sig_contrib += 1
                if not is_dup and use_merged and area_u > 0.0:
                    if n_sig_contrib >= 2 and _rect_union_coverage(ub_f, clipped_rects, area_u) >= merged_union_cov:
                        is_dup = True
                        dup_reason = "merged_union"
                    elif is_single_wrap:
                        is_dup = True
                        dup_reason = "contained"
            if is_dup:
                removed_dup += 1
                if dup_reason == "contained":
                    removed_contained += 1
                elif dup_reason == "merged_union":
                    removed_merged_union += 1
                continue
            if use_merged:
                surviving_untracked.append((idx, p, ub_f, area_u))
            else:
                kept_indexed.append((idx, p))

        if use_merged and surviving_untracked:
            if len(surviving_untracked) == 1:
                idx, p, _, _ = surviving_untracked[0]
                kept_indexed.append((idx, p))
            else:
                order = sorted(
                    range(len(surviving_untracked)),
                    key=lambda k: _untracked_det_score(surviving_untracked[k][1]),
                    reverse=True,
                )
                accepted_u: list[tuple[int, dict, tuple[float, float, float, float] | None, float]] = []
                for k in order:
                    cand = surviving_untracked[k]
                    c_idx, cp, cb, ca = cand
                    suppressed = False
                    if cb is not None and ca > 0.0:
                        cx, cy = cp.get("x_in"), cp.get("y_in")
                        for _, kp, kb, ka in accepted_u:
                            if kb is None or ka <= 0.0:
                                continue
                            inter = _intersection_area(cb, kb)
                            if inter <= 0.0:
                                continue
                            ov = inter / max(ca + ka - inter, 1e-9)
                            if ov >= dup_untracked_iou:
                                suppressed = True
                                break
                            min_a = min(ca, ka)
                            ioa_min = inter / min_a
                            if ioa_min >= dup_untracked_ioa:
                                kx, ky = kp.get("x_in"), kp.get("y_in")
                                if cx is not None and cy is not None and kx is not None and ky is not None:
                                    if float(np.hypot(float(cx) - float(kx), float(cy) - float(ky))) <= dup_untracked_gap_in:
                                        suppressed = True
                                        break
                                elif ioa_min >= UNTRACKED_DUP_UNTRACKED_NO_XY_IOA:
                                    suppressed = True
                                    break
                    if suppressed:
                        removed_dup += 1
                        removed_dup_untracked += 1
                    else:
                        accepted_u.append(cand)
                        kept_indexed.append((c_idx, cp))
                kept_indexed.sort(key=lambda item: item[0])

        frame["players"] = [p for _, p in kept_indexed]
    return {
        "removed_oor": removed_oor,
        "removed_dup": removed_dup,
        "removed_not_on_ice": removed_not_on_ice,
        "removed_contained": removed_contained,
        "removed_merged_union": removed_merged_union,
        "removed_dup_untracked": removed_dup_untracked,
        "removed_giant_cage": removed_giant_cage,
        "removed_low_conf_untracked": removed_low_conf_untracked,
    }


def _track_to_dict(smoothed: SmoothedTrack) -> dict:
    return {
        "track_id": smoothed.track_id,
        "team": smoothed.team,
        "exited": smoothed.exited,
        "start_frame": smoothed.frames[0].frame_index,
        "end_frame": smoothed.frames[-1].frame_index,
        "frames": [
            {
                "frame_index": f.frame_index,
                "video_time_sec": round(f.video_time_sec, 4),
                "x_in": f.x,
                "y_in": f.y,
                "vx_in_s": f.vx,
                "vy_in_s": f.vy,
                "speed_in_s": f.speed,
                "pos_std_in": f.pos_std,
                "interpolated": f.interpolated,
                "ambiguous": f.ambiguous,
                "border": f.border,
            }
            for f in smoothed.frames
        ],
    }


def build_clip_tracks(
    payload: dict,
    tracker_config: TrackerConfig | None = None,
    smooth_config: TrackSmoothConfig | None = None,
    window_sec: tuple[float, float] | None = None,
    *,
    team_signal_reliable: bool | None = None,
    copy_payload: bool = True,
    low_conf_by_frame: dict[int, list[dict]] | None = None,
) -> dict:
    """Return a copy of ``payload`` augmented with smoothed ``tracks``.

    ``window_sec`` restricts tracking to a video-time span (the live window):
    frames outside it feed no detections, so no tracks exist there.
    """
    if window_sec is not None:
        lo, hi = window_sec
        tracked_payload = dict(payload, frames=[f for f in payload["frames"] if lo <= float(f["video_time_sec"]) <= hi])
        if not tracked_payload["frames"]:
            tracked_payload = payload
            window_sec = None
    else:
        tracked_payload = payload
    resolved_tcfg = (tracker_config or TrackerConfig()).resolve()
    tracks: list[RinkTrack] = track_payload(
        tracked_payload,
        resolved_tcfg,
        team_signal_reliable=team_signal_reliable,
        low_conf_by_frame=low_conf_by_frame,
    )
    grid = frame_grid_from_payload(tracked_payload)
    smoothed = smooth_tracks(tracks, grid, smooth_config)

    out = copy.deepcopy(payload) if copy_payload else payload
    out["tracking_version"] = TRACKING_VERSION
    out["tracking_window_sec"] = list(window_sec) if window_sec is not None else None

    # Link each source detection (frame_index, bbox) to its track + smoothed pos.
    use_dup_guard = dup_player_guard_enabled()
    link: dict[tuple[int, tuple], tuple[int, object, tuple[float, float, float, float], bool, str | None, object]] = {}
    recovered_by_frame: dict[int, list[tuple[int, object, object, str | None]]] = {}
    for track, sm in zip(tracks, smoothed):
        sm_by_frame = {f.frame_index: f for f in sm.frames}
        for o in track.real_obs:
            sf = sm_by_frame.get(o.frame_index)
            if o.low_conf_recovered:
                recovered_by_frame.setdefault(int(o.frame_index), []).append((track.track_id, o, sf, sm.team))
                continue
            src_bbox = o.orig_bbox if o.orig_bbox is not None else o.bbox
            key = (o.frame_index, tuple(round(float(b), 1) for b in src_bbox))
            link[key] = (track.track_id, sf, src_bbox, bool(o.screen_contaminated), sm.team, o if o.cage_clamped else None)

    for frame in out["frames"]:
        fi = int(frame["frame_index"])
        players = frame.get("players", [])
        if not use_dup_guard:
            for p in players:
                key = (fi, tuple(round(float(b), 1) for b in p["bbox"]))
                hit = link.get(key)
                if hit is None:
                    continue
                track_id, sf, _orig_bbox, is_screen, sm_team, clamped_obs = hit
                p["track_id"] = track_id
                if clamped_obs is not None:
                    p["x_in"] = round(float(clamped_obs.x), 1)
                    p["y_in"] = round(float(clamped_obs.y), 1)
                    p["u"] = round(float(clamped_obs.u), 1)
                    p["v"] = round(float(clamped_obs.v), 1)
                    if "u_model" in p:
                        p["u_model"] = p["u"]
                    if "v_model" in p:
                        p["v_model"] = p["v"]
                    p["bbox"] = [round(float(b), 1) for b in clamped_obs.bbox]
                if is_screen and sm_team in ("home", "away"):
                    p["team"] = sm_team
                    if "clf" in p:
                        p["clf"] = sm_team
                    p.pop("player_type_probs", None)
                if sf is not None:
                    p["x_smooth_in"] = sf.x
                    p["y_smooth_in"] = sf.y
                    p["vx_in_s"] = sf.vx
                    p["vy_in_s"] = sf.vy
                    p["speed_in_s"] = sf.speed
        else:
            # Enforce 1-to-1 per-frame track_id assignment: when RT-DETR emits two
            # detections with the identical rounded bbox, dedup_frame collapsed them
            # into one tracked observation, so only the best-matching detection may
            # receive that track_id (the duplicate stays untracked and is pruned).
            by_tid: dict[int, list[tuple[tuple[int, float, int], dict, object, bool, str | None, object]]] = {}
            for idx, p in enumerate(players):
                key = (fi, tuple(round(float(b), 1) for b in p["bbox"]))
                hit = link.get(key)
                if hit is None:
                    continue
                track_id, sf, orig_bbox, is_screen, sm_team, clamped_obs = hit
                exact = int(tuple(float(b) for b in p["bbox"]) == orig_bbox)
                conf = float(p.get("conf") or 0.0)
                by_tid.setdefault(track_id, []).append(((exact, conf, -idx), p, sf, is_screen, sm_team, clamped_obs))
            for track_id, cands in by_tid.items():
                _score, p, sf, is_screen, sm_team, clamped_obs = max(cands, key=lambda item: item[0])
                p["track_id"] = track_id
                if clamped_obs is not None:
                    p["x_in"] = round(float(clamped_obs.x), 1)
                    p["y_in"] = round(float(clamped_obs.y), 1)
                    p["u"] = round(float(clamped_obs.u), 1)
                    p["v"] = round(float(clamped_obs.v), 1)
                    if "u_model" in p:
                        p["u_model"] = p["u"]
                    if "v_model" in p:
                        p["v_model"] = p["v"]
                    p["bbox"] = [round(float(b), 1) for b in clamped_obs.bbox]
                if is_screen and sm_team in ("home", "away"):
                    p["team"] = sm_team
                    if "clf" in p:
                        p["clf"] = sm_team
                    p.pop("player_type_probs", None)
                if sf is not None:
                    p["x_smooth_in"] = sf.x
                    p["y_smooth_in"] = sf.y
                    p["vx_in_s"] = sf.vx
                    p["vy_in_s"] = sf.vy
                    p["speed_in_s"] = sf.speed

        rec_items = recovered_by_frame.get(fi)
        if rec_items:
            if "players" not in frame or frame["players"] is None:
                frame["players"] = []
                players = frame["players"]
            existing_tids = {p.get("track_id") for p in players if p.get("track_id") is not None}
            for track_id, o, sf, sm_team in rec_items:
                if track_id in existing_tids:
                    continue
                rec_player: dict = {
                    "x_in": round(float(o.x), 1),
                    "y_in": round(float(o.y), 1),
                    "u": round(float(o.u), 1),
                    "v": round(float(o.v), 1),
                    "bbox": [round(float(v), 1) for v in o.bbox],
                    "conf": round(float(o.conf), 3) if o.conf is not None else None,
                    "team": sm_team or "unknown",
                    "team_conf": None,
                    "on_rink": True,
                    "xy_source": "foot",
                    "low_conf_recovered": True,
                    "track_id": track_id,
                }
                if sf is not None:
                    rec_player["x_smooth_in"] = sf.x
                    rec_player["y_smooth_in"] = sf.y
                    rec_player["vx_in_s"] = sf.vx
                    rec_player["vy_in_s"] = sf.vy
                    rec_player["speed_in_s"] = sf.speed
                players.append(rec_player)
                existing_tids.add(track_id)

    out["tracks"] = [_track_to_dict(sm) for sm in smoothed]
    out["n_tracks"] = len(smoothed)
    prune_untracked_frame_players(out, crease_cage_guard=resolved_tcfg.crease_cage_track_guard)
    from deephockeyvision.tracking.camera_validity import filter_nonbroadcast_track_frames
    filter_nonbroadcast_track_frames(out)
    return out
