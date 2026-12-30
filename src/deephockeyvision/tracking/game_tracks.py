"""Full-game product artifact: smoothed, identity-labelled player tracks.

The last join in the pipeline. Inputs, all per game:

  * ``games/<game>/camera/<seg>.json``   — ``rink.game_batch`` camera+detections
    (720p coordinates, global broadcast frame indices);
  * ``games/<game>/segments/seg_*.json`` — ``identity.game_pipeline`` tracklets
    with assigned identities (native-resolution boxes, same frame indices).

Per segment: Stage-A camera smoothing (the per-game consensus mount is
estimated over ALL segments — one physical broadcast mount per game), Stage-B/C
tracking + smoothing (``build_tracks``), then identity attachment: each
identity tracklet's boxes are IoU-matched per frame to the camera payload's
detections (scaled to the payload's resolution), and the majority ``track_id``
inherits the tracklet's (player, sweater, confidence). Output:
``games/<game>/tracks/<seg>.tracks.json`` (the §8 schema + identity fields per
track) and a ``game_tracks_summary.json``.

Run::

    python -m deephockeyvision.tracking.game_tracks --game 2025030127 --season-start 2025
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.identity import config as i_config
from deephockeyvision.rink.provenance import (
    CAMERA_SMOOTHER_CONTRACT,
    camera_output_fingerprint,
    is_valid_stamp,
)
from deephockeyvision.tracking.build_tracks import build_clip_tracks, prune_untracked_frame_players
from deephockeyvision.tracking.camera_smooth import CameraSmoothP1Config, estimate_clip_center, smooth_cameras_p1
from deephockeyvision.tracking.tracker import (
    TrackerConfig,
    nested_box_guard_enabled,
    stage3_id_continuity_guard_enabled,
)
from deephockeyvision.device import default_device


@dataclass(frozen=True)
class IdentityJoinConfig:
    """Thresholds for attaching identities to rink tracks (see attach_identities).

    Defaults are learned on the 2024-2025 goal-clip corpus by
    ``identity.join_calibrate``.
    """

    iou: float = 0.5  # per-frame box-IoU to count identity<->track evidence
    min_join_frames: int = 3
    # Coverage semantics changed in round 2 (matched / MATCHABLE instants — see
    # join_candidates) and the threshold was re-learned by join_calibrate
    # (2026-07-09): 0.50 holds player-yield 0.992 at calibration precision
    # 0.955 vs 0.957 at the old point's equivalent (~0.55-0.60) — and the
    # calibration pool lacks the product's other guards (npclf veto, team
    # guard, exclusivity), so the failure miner's end-to-end wrong_name is the
    # binding precision gate. Original 2026-07-08 calibration (old semantics):
    # 0.30 -> precision 0.982 at 0.95 yield.
    min_coverage: float = 0.50  # matched / matchable instants — the key filter:
    #   a ref/camera contributes no legit votes, so a player crossing it wins the
    #   vote at purity 1.0 but covers almost none of the track. Coverage catches it.
    min_purity: float = 0.50  # winner votes / total votes on the track
    min_confidence: float = 0.40  # the identity tracklet's own assignment confidence
    # One-player-per-instant exclusivity tolerance (failure-miner round 1,
    # 2026-07-09): at fragment handoffs two rink tracks legitimately overlap
    # for a few frames (duplicate boxes / association handover), and a hard
    # any-overlap block left the LONG track of a pair unnamed (Nelson/Pinto/
    # Borgen specimens: gate-passing cov 0.44-0.50, pur ~1.0 candidates all
    # blocked by short overlapping fragments). Overlaps up to this many
    # seconds are tolerated; the dual-label bug this exclusion was built for
    # (Matheson 618 frames = 10.3 s) stays blocked.
    overlap_tolerance_sec: float = 2.0
    # Round 5 (viewer specimens, 2026-07-10): a tolerated overlap from
    # a DIFFERENT physical location (concurrent REAL detections far apart) is
    # only credible when the claimant's evidence is near-exclusive. The dup
    # specimens are contaminated tracks (two Andersons 264 in apart, cov
    # 0.658; fan-fed duplicate Hutson 133 in, cov 0.692) — a track wrongly
    # claiming a name from across the ice always has diluted coverage, while
    # legitimate far-projected handoff fragments are purer (0.75 blocks both
    # specimens with margin while costing least named coverage — swept; a
    # plain distance gate cost 1.2 pt named coverage on the fast set).
    handoff_max_dist_in: float = 60.0
    far_claim_min_cov: float = 0.75
    # Two tracks with sustained concurrent real detections (> far_hard_overlap_sec)
    # farther apart than far_hard_dist_in are physically distinct skaters on the
    # ice and must never hold the same player_id simultaneously, even at high
    # coverage. Brief pure boundary handoffs (<= far_hard_overlap_sec) keep the
    # far_claim_min_cov allowance so far-projected handoffs do not lose naming.
    far_hard_dist_in: float = 120.0
    far_hard_overlap_sec: float = 0.25
    # Short-evidence claims need decisive engine confidence (the Point-0.489
    # specimen: a 104-frame fragment took the wrong same-team name at conf
    # 0.489). join_calibrate frontier (2026-07-11): n<15 & conf<0.8 rejects
    # 1 wrong / 0 right on the calibration pool — free precision.
    short_evidence_n: int = 15
    short_evidence_min_conf: float = 0.80
    # High-evidence coverage escape hatch: a long skater shift whose second
    # half sits in an unassigned tracklet can fall below min_coverage while
    # still holding dozens of near-pure, high-confidence identity frames.
    high_evidence_min_frames: int = 20
    high_evidence_min_coverage: float = 0.25
    high_evidence_min_purity: float = 0.85
    high_evidence_min_conf: float = 0.90
    # Identity inheritance (48 events / 6 s on val):
    # an unnamed track spawning right where a named track just died continues
    # that identity — position continuity the join otherwise wastes. Only for
    # tracks with NO gate-passing candidate of their own; exclusivity applies.
    inherit_gap_sec: float = 0.6
    inherit_dist_in: float = 60.0
    # Bridged identity-chimera splitting & partial-overlap exclusivity recovery.
    # Default True in production; set False to roll back.
    split_bridged_chimeras: bool = True
    recover_partial_overlap_exclusivity: bool = True
    partial_overlap_min_solo_real: int = 6
    partial_overlap_min_solo_votes: int = 3
    partial_overlap_p1b_defer_dist_in: float = 90.0
    # Self-supervised per-game jersey-color team classifier for color-vs-color
    # (blind) games. Default True in production; --no-blind-jersey-color rolls back.
    blind_jersey_color: bool = True
    # Default True in production (2026-12-11, Tier A auto-promote): orphan-safe
    # track-cut FK sync (remaps surviving piece detections & clears dropped /
    # out-of-span track_ids, plus post-split duplicate pruning). Set False to roll back.
    sync_split_track_ids: bool = True
    # Empirical per-period home_defending_side verification before goalie
    # plausibility filtering & crease team prior (bkl-20261214-004653-983f).
    # None resolves via HOCKEYVISION_VERIFY_DEFENDING_SIDE / DEFAULT_VERIFY_DEFENDING_SIDE.
    verify_defending_side: bool | None = None
    # Shift-aware Stage-3 identity join, line-change chimera split, high-evidence
    # team-conflict override & collapsed-team elimination recovery (Cycle 10 CPU).
    # None resolves via HOCKEYVISION_SHIFT_AWARE_JOIN / DEFAULT_SHIFT_AWARE_JOIN.
    shift_aware_join: bool | None = None


DEFAULT_JOIN = IdentityJoinConfig()

# Promoted 2026-12-14 (Tier A auto-promote): empirical per-period
# home_defending_side verification & safe crease prior (bkl-20261214-004653-983f).
# HOCKEYVISION_VERIFY_DEFENDING_SIDE=0 or --no-verify-defending-side rolls back bit-identically.
DEFAULT_VERIFY_DEFENDING_SIDE = True
_VERIFY_DEFENDING_SIDE_ENV = "HOCKEYVISION_VERIFY_DEFENDING_SIDE"

# Promoted 2026-12-22 (Tier A auto-promote, Stage-3 tracks 1.1.0, full-game-only
# exempt for production_goal_run): shift-aware Stage-3 line-change chimera split,
# off-ice vote gating, shift-verified crease-goalie / attenuated-conf / high-evidence
# team-conflict join, and collapsed-team debiased elimination recovery.
# HOCKEYVISION_SHIFT_AWARE_JOIN=0 or --no-shift-aware-join rolls back bit-identically.
DEFAULT_SHIFT_AWARE_JOIN = True
_SHIFT_AWARE_JOIN_ENV = "HOCKEYVISION_SHIFT_AWARE_JOIN"


def verify_defending_side_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether empirical per-period defending-side verification is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_VERIFY_DEFENDING_SIDE_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_VERIFY_DEFENDING_SIDE)


def shift_aware_join_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether shift-aware Stage-3 identity join and recovery are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_SHIFT_AWARE_JOIN_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_SHIFT_AWARE_JOIN)


def _load_game_shifts(game_id: str, season_start: int | None, base_directory):
    """Load ShiftChart for a game, or return None if unavailable."""
    from deephockeyvision.identity.shift_charts import ShiftChart

    if season_start is None:
        head = str(game_id)[:4]
        season_start = int(head) if head.isdigit() else t_config.DEFAULT_SEASON_START
    try:
        return ShiftChart.load(
            str(game_id),
            int(season_start),
            str(base_directory) if base_directory is not None else str(t_config.DEFAULT_BASE_DIRECTORY),
        )
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None


def _load_game_roster(game_id: str, season_start: int | None, base_directory):
    """Load GameRoster for a game, or return None if unavailable."""
    from deephockeyvision.identity.game_roster import GameRoster

    if season_start is None:
        head = str(game_id)[:4]
        season_start = int(head) if head.isdigit() else t_config.DEFAULT_SEASON_START
    try:
        return GameRoster.load(
            str(game_id),
            int(season_start),
            str(base_directory) if base_directory is not None else str(t_config.DEFAULT_BASE_DIRECTORY),
        )
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None


def _segment_elapsed_fn(identity_seg: dict | None):
    """Return ``(period, elapsed_at_video_sec)`` from a Stage-1 segment header, or None."""
    if not identity_seg:
        return None
    per = identity_seg.get("period")
    vs = identity_seg.get("video_span_sec")
    cs = identity_seg.get("game_clock_elapsed_span")
    if per is None or not vs or not cs or len(vs) != 2 or len(cs) != 2:
        return None
    try:
        per_i = int(per)
        v0, v1 = float(vs[0]), float(vs[1])
        c0, c1 = float(cs[0]), float(cs[1])
    except (TypeError, ValueError):
        return None
    dv = v1 - v0
    if per_i <= 0 or dv <= 1e-6:
        return None

    def _elapsed(vt: float) -> float:
        t_clamped = min(max(float(vt), v0), v1)
        return c0 + (t_clamped - v0) * (c1 - c0) / dv

    return per_i, _elapsed


def _infer_identity_fps(identity_seg: dict) -> float:
    """Infer frame-index rate (59.94 vs 30 fps) for a Stage-1 segment."""
    vs = identity_seg.get("video_span_sec")
    if not vs or len(vs) != 2 or float(vs[1]) <= 1.0:
        return 59.94
    max_fi = 0
    for tl in identity_seg.get("tracklets") or ():
        frames = tl.get("frames") or ()
        if frames:
            fi = int(frames[-1][0])
            if fi > max_fi:
                max_fi = fi
    if max_fi <= 0:
        return 59.94
    ratio = max_fi / float(vs[1])
    if ratio > 45.0:
        return 59.94
    if ratio > 20.0:
        return 30.0
    return 59.94


def _span_shift_outside(
    shifts,
    pid: int,
    clk,
    vt0: float,
    vt1: float,
    *,
    n_samples: int = 5,
) -> tuple[float, float, float] | None:
    """Return ``(min_outside_sec, mean_outside_sec, max_outside_sec)`` across ``[vt0, vt1]``."""
    if shifts is None or clk is None:
        return None
    per, el_fn = clk
    ts = np.linspace(float(vt0), float(vt1), n_samples)
    outs = [float(shifts.seconds_outside_shift(int(pid), per, el_fn(float(t)))) for t in ts]
    return min(outs), float(np.mean(outs)), max(outs)


def _detect_collapsed_teams(identity_segs: dict, roster) -> frozenset[str]:
    """Detect any team suffering game-wide Stage-1 confidence/naming collapse.

    Returns team side(s) (``'home'`` / ``'away'``) where >= 50 player tracklets
    exist and >= 30% are either unnamed or assigned below ``conf = 0.40``.
    """
    if roster is None or not identity_segs:
        return frozenset()
    by_pid = {int(p.player_id): p for p in roster.dressed()}
    stats = {"home": [0, 0], "away": [0, 0]}
    for seg in identity_segs.values():
        if not seg:
            continue
        for tl in seg.get("tracklets") or ():
            if tl.get("status") != "player":
                continue
            pid = tl.get("player_id")
            if pid is not None:
                sd = tl.get("team_side")
                if sd in stats:
                    stats[sd][1] += 1
                    if float(tl.get("confidence") or 0.0) < 0.40:
                        stats[sd][0] += 1
            else:
                ps = tl.get("player_scores") or {}
                if ps:
                    bp = int(max(ps.items(), key=lambda kv: kv[1])[0])
                    p = by_pid.get(bp)
                    if p is not None and p.team_side in stats:
                        stats[p.team_side][1] += 1
                        stats[p.team_side][0] += 1
    return frozenset(sd for sd, (bad, tot) in stats.items() if tot >= 50 and (bad / float(tot)) >= 0.30)


def _compute_off_ice_ps_bias(
    identity_segs: dict,
    roster,
    shifts,
    collapsed_sides: frozenset[str],
) -> dict[int, float]:
    """Estimate per-skater excess mean ``log(player_scores)`` on off-ice tracklets (>=20 s)."""
    if not collapsed_sides or roster is None or shifts is None:
        return {}
    by_pid = {int(p.player_id): p for p in roster.dressed()}
    off_logs: dict[int, list[float]] = defaultdict(list)
    for seg in identity_segs.values():
        clk = _segment_elapsed_fn(seg)
        if clk is None:
            continue
        per, el_fn = clk
        fps = _infer_identity_fps(seg)
        for tl in seg.get("tracklets") or ():
            if tl.get("status") != "player":
                continue
            ps = tl.get("player_scores") or {}
            if not ps:
                continue
            sum_h = sum(float(v) for k, v in ps.items() if by_pid.get(int(k)) and by_pid[int(k)].team_side == "home")
            sum_a = sum(float(v) for k, v in ps.items() if by_pid.get(int(k)) and by_pid[int(k)].team_side == "away")
            sd = "home" if sum_h >= sum_a else "away"
            if sd not in collapsed_sides:
                continue
            fis = [int(r[0]) for r in tl.get("frames") or () if not (len(r) > 5 and bool(r[5]))]
            if not fis:
                continue
            el_mid = el_fn(0.5 * (min(fis) + max(fis)) / fps)
            for k, v in ps.items():
                pid_i = int(k)
                p = by_pid.get(pid_i)
                if p is None or p.team_side != sd or p.is_goalie:
                    continue
                if shifts.seconds_outside_shift(pid_i, per, el_mid) >= 20.0:
                    off_logs[pid_i].append(float(np.log(max(float(v), 1e-6))))
    bias: dict[int, float] = {}
    for sd in collapsed_sides:
        sd_means = {
            int(p.player_id): float(np.mean(off_logs[int(p.player_id)]))
            for p in roster.dressed()
            if p.team_side == sd and not p.is_goalie and len(off_logs[int(p.player_id)]) >= 15
        }
        if not sd_means:
            continue
        med = float(np.median(list(sd_means.values())))
        for pid_i, mean_lp in sd_means.items():
            bias[pid_i] = mean_lp - med
    return bias


def _filter_off_ice_identity_segment(
    identity_seg: dict,
    shifts,
    *,
    collapsed_sides: frozenset[str] = frozenset(),
) -> dict:
    """Return a shallow copy of ``identity_seg`` with off-ice spurious tracklet claims cleared.

    Preserves high-confidence reads on healthy teams unless strict exclusion is
    enabled and all samples contradict a charted player's shifts. Also clears:
      * strictly 0-shift-in-period players (e.g. backup goalies who never entered);
      * low-confidence (``< 0.45``) claims whose player is off-ice (``mean >= 1.5s, max >= 3.5s``);
      * deeply off-ice claims on a collapsed team (``min >= 8.0s`` or ``mean >= 5.0s, max >= 10.0s``).
    """
    from deephockeyvision.identity.shift_charts import (
        STRICT_OUTSIDE_SEC,
        reliable_shift_clock,
        strict_shift_exclusion_enabled,
    )

    clk = _segment_elapsed_fn(identity_seg)
    if shifts is None or clk is None:
        return identity_seg
    per, _el_fn = clk
    strict = strict_shift_exclusion_enabled() and not shifts.clock_conflict and reliable_shift_clock(identity_seg)
    charted = {s.player_id for s in shifts.shifts if s.period == per} if strict else set()
    fps = _infer_identity_fps(identity_seg)
    # Check if the shift chart actually contains shifts for this period.
    has_period_shifts = any(
        getattr(sh, "period", None) == per for sh in (getattr(shifts, "shifts", None) or ())
    )
    new_tls = []
    changed = False
    for tl in identity_seg.get("tracklets") or ():
        pid = tl.get("player_id")
        if pid is not None and tl.get("status") == "player":
            fis = [int(r[0]) for r in tl.get("frames") or () if not (len(r) > 5 and bool(r[5]))]
            if fis:
                st = _span_shift_outside(shifts, int(pid), clk, min(fis) / fps, max(fis) / fps)
                if st is not None:
                    cf = float(tl.get("confidence") or 0.0)
                    sd = tl.get("team_side")
                    drop = False
                    if has_period_shifts and not np.isfinite(st[0]):
                        drop = True
                    elif int(pid) in charted and st[0] >= STRICT_OUTSIDE_SEC:
                        drop = True
                    elif cf < 0.45 and st[1] >= 1.5 and st[2] >= 3.5:
                        drop = True
                    elif sd in collapsed_sides and (st[0] >= 8.0 or (st[1] >= 5.0 and st[2] >= 10.0)):
                        drop = True
                    if drop:
                        tl = dict(tl, player_id=None, sweater=None, name=None, team_side=None)
                        changed = True
        new_tls.append(tl)
    return dict(identity_seg, tracklets=new_tls) if changed else identity_seg


def _split_shift_exit_chimeras(
    tracks_payload: dict,
    identity_seg: dict,
    shifts,
    *,
    identity_width: float = 1920.0,
    sync_splits: bool | None = None,
    raw: dict | None = None,
) -> int:
    """Split line-change chimeras where a dominant named player exits his shift mid-track."""
    clk = _segment_elapsed_fn(identity_seg)
    if shifts is None or clk is None:
        return 0
    if raw is None:
        raw = join_candidates(tracks_payload, identity_seg, DEFAULT_JOIN.iou, identity_width, record_frames=True)
    by_tid: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for (tid, pid), m in raw.items():
        if m["conf"] >= DEFAULT_JOIN.min_confidence:
            by_tid[int(tid)].append((int(pid), m))
    next_id = max((int(t["track_id"]) for t in tracks_payload.get("tracks") or ()), default=-1) + 1
    det_by_tid: dict[int, list[tuple[int, str]]] | None = None
    do_sync = DEFAULT_JOIN.sync_split_track_ids if sync_splits is None else bool(sync_splits)
    out_tracks: list[dict] = []
    n_cuts = 0
    for tr in tracks_payload.get("tracks") or ():
        tid = int(tr["track_id"])
        cands = by_tid.get(tid)
        reals = _track_real_rows(tr)
        cuts: list[int] = []
        if cands and len(reals) >= 35:
            dom_pid, dom_m = max(cands, key=lambda kv: kv[1]["n"] * kv[1]["conf"])
            fis = sorted(dom_m.get("fis") or ())
            if len(fis) >= 15 and dom_m["pur"] >= 0.75:
                v_lo, v_hi = fis[0], fis[-1]
                voted = [f for f in reals if v_lo <= int(f["frame_index"]) <= v_hi]
                if len(voted) >= 15:
                    st_v = _span_shift_outside(
                        shifts, dom_pid, clk, float(voted[0]["video_time_sec"]), float(voted[-1]["video_time_sec"])
                    )
                    if st_v is not None and st_v[0] <= 2.0:
                        tail = [f for f in reals if int(f["frame_index"]) > v_hi + 2]
                        if len(tail) >= 15:
                            st_t = _span_shift_outside(
                                shifts, dom_pid, clk, float(tail[0]["video_time_sec"]), float(tail[-1]["video_time_sec"])
                            )
                            if st_t is not None and st_t[1] >= 2.5 and st_t[2] >= 5.0:
                                cuts.append(int(tail[0]["frame_index"]))
                        head = [f for f in reals if int(f["frame_index"]) < v_lo - 2]
                        if len(head) >= 15:
                            st_h = _span_shift_outside(
                                shifts, dom_pid, clk, float(head[0]["video_time_sec"]), float(head[-1]["video_time_sec"])
                            )
                            if st_h is not None and st_h[1] >= 2.5 and st_h[2] >= 5.0:
                                cuts.append(int(voted[0]["frame_index"]))
        if not cuts:
            out_tracks.append(tr)
            continue
        cuts = sorted(set(cuts))
        if det_by_tid is None:
            det_by_tid = _det_label_seq_map(tracks_payload)
        pieces, next_id = _apply_track_cuts(
            tracks_payload, tr, cuts, next_id, det_by_tid.get(tid, []), sync_splits=do_sync
        )
        if not pieces and do_sync:
            out_tracks.append(tr)
            continue
        out_tracks.extend(pieces)
        n_cuts += len(cuts)
    tracks_payload["tracks"] = out_tracks
    tracks_payload["n_tracks"] = len(out_tracks)
    if n_cuts and do_sync:
        prune_untracked_frame_players(tracks_payload)
    return n_cuts


def _recover_collapsed_team_tracks(
    tracks_payload: dict,
    identity_seg: dict,
    roster,
    shifts,
    clk,
    *,
    identity_width: float,
    iou_thresh: float,
    goalie_ids: frozenset[str],
    home_defending_side: str | None,
    collapsed_sides: frozenset[str],
    ps_bias: dict[int, float],
    by_id: dict[int, dict],
    player_spans: dict[int, list[tuple[int, int, int]]],
    assigned_track: set[int],
    veto_tracks: set[int],
    clf_by_track: dict[int, dict],
) -> int:
    """Recover unnamed skater/goalie tracks on a collapsed team via debiased ``player_scores`` + shift elimination."""
    from collections import Counter

    if not collapsed_sides or roster is None or shifts is None or clk is None:
        return 0
    target_tracks: list[tuple[dict, list[dict]]] = []
    target_tids: set[int] = set()
    for tr in tracks_payload.get("tracks") or ():
        tid = int(tr["track_id"])
        if tid in assigned_track or tid in veto_tracks or by_id.get(tid) is not None:
            continue
        pred = (clf_by_track.get(tid) or {}).get("pred")
        if tr.get("camera_persistence") or pred in ("ref", "not_on_ice"):
            continue
        team = pred if pred in _SWAP_SIDE else tr.get("team")
        if team not in collapsed_sides:
            continue
        reals = _track_real_rows(tr)
        if len(reals) >= 15:
            target_tracks.append((tr, reals))
            target_tids.add(tid)
    if not target_tracks:
        return 0

    width = float(tracks_payload["frame_size"][0])
    scale = width / float(identity_width)
    boxes_by_frame: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for fr in tracks_payload.get("frames") or ():
        fi = int(fr["frame_index"])
        for p in fr.get("players") or ():
            tid = p.get("track_id")
            if tid is not None and int(tid) in target_tids:
                boxes_by_frame[fi].append((int(tid), p["bbox"]))

    track_ps_sum: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    track_ps_w: dict[int, float] = defaultdict(float)
    for tl in identity_seg.get("tracklets") or ():
        if tl.get("status") != "player":
            continue
        ps = tl.get("player_scores") or {}
        if not ps:
            continue
        hits: Counter = Counter()
        for row in tl.get("frames") or ():
            if len(row) > 5 and bool(row[5]):
                continue
            fi = int(row[0])
            cands = boxes_by_frame.get(fi) or boxes_by_frame.get(fi - 1) or boxes_by_frame.get(fi + 1)
            if not cands:
                continue
            sb = tuple(float(row[k]) * scale for k in range(1, 5))
            best = None
            for tid, bbox in cands:
                ov = _iou(sb, bbox)
                if ov >= iou_thresh and (best is None or ov > best[0]):
                    best = (ov, tid)
            if best is not None:
                hits[best[1]] += 1
        for tid, cnt in hits.items():
            track_ps_w[tid] += cnt
            for k, v in ps.items():
                pid_k = int(k)
                lp = float(np.log(max(float(v), 1e-6))) - float(ps_bias.get(pid_k, 0.0))
                track_ps_sum[tid][pid_k] += cnt * lp

    def _is_free(pid_i: int, lo: int, hi: int) -> bool:
        return not any(s <= hi and lo <= e for s, e, _ in player_spans[pid_i])

    dressed = roster.dressed()
    added = 0
    for _round in range(6):
        progressed = False
        # Build per-track eligible on-ice free candidates.
        elig_by_tid: dict[int, tuple[dict, list[dict], int, int, bool, list[tuple[float, object]]]] = {}
        for tr, reals in target_tracks:
            tid = int(tr["track_id"])
            if tid in assigned_track or by_id.get(tid) is not None:
                continue
            pred = (clf_by_track.get(tid) or {}).get("pred")
            team = pred if pred in _SWAP_SIDE else tr.get("team")
            if team not in collapsed_sides:
                continue
            lo, hi = int(tr["frames"][0]["frame_index"]), int(tr["frames"][-1]["frame_index"])
            vt0, vt1 = float(reals[0]["video_time_sec"]), float(reals[-1]["video_time_sec"])
            def_side = _defending_side_for_team(team, home_defending_side)
            in_crease = _is_in_defending_crease(tr, def_side)
            elig = []
            w = max(track_ps_w.get(tid, 0.0), 1.0)
            for p in dressed:
                if p.team_side != team:
                    continue
                is_g = bool(p.is_goalie or (goalie_ids and str(p.player_id) in goalie_ids))
                if is_g and not _goalie_track_plausible(tr, team, home_defending_side):
                    continue
                if (not is_g) and in_crease:
                    continue
                if not _is_free(int(p.player_id), lo, hi):
                    continue
                st = _span_shift_outside(shifts, int(p.player_id), clk, vt0, vt1)
                if st is not None and st[1] <= 0.5 and st[2] <= 2.0:
                    sc = track_ps_sum[tid].get(int(p.player_id), -10.0) / w
                    elig.append((sc, p))
            if elig:
                elig.sort(key=lambda x: x[0], reverse=True)
                elig_by_tid[tid] = (tr, reals, lo, hi, in_crease, elig)
        if not elig_by_tid:
            break

        # Phase A: Assign any track with a UNIQUE remaining on-ice free player first.
        for tid, (tr, reals, lo, hi, in_crease, elig) in sorted(
            elig_by_tid.items(), key=lambda kv: -len(kv[1][1])
        ):
            if len(elig) != 1 or tid in assigned_track or by_id.get(tid) is not None:
                continue
            p = elig[0][1]
            n_w = int(track_ps_w.get(tid, 0))
            if (n_w < 8 and not in_crease) or not _is_free(int(p.player_id), lo, hi):
                continue
            n_real = max(len(reals), 1)
            by_id[tid] = {
                "player_id": int(p.player_id),
                "sweater": int(p.sweater_number),
                "name": p.name.split()[-1],
                "team_side": p.team_side,
                "assign_confidence": 0.85,
                "join_frames": n_w,
                "join_coverage": round(min(1.0, n_w / float(n_real)), 3),
                "join_purity": 1.0,
                "shift_recovered": True,
            }
            assigned_track.add(tid)
            player_spans[int(p.player_id)].append((lo, hi, tid))
            added += 1
            progressed = True
        if progressed:
            continue

        # Phase B: Joint bipartite matching over temporally-overlapping components
        # of remaining unnamed tracks so competing tracks maximize total debiased
        # log-score instead of greedily stealing each other's best player.
        rem_tids = sorted(
            tid
            for tid, (_tr, _reals, _lo, _hi, _ic, elig) in elig_by_tid.items()
            if len(elig) >= 2 and int(track_ps_w.get(tid, 0)) >= 12
        )
        if not rem_tids:
            break
        parent = {tid: tid for tid in rem_tids}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for idx_a, ta in enumerate(rem_tids):
            la, ha = elig_by_tid[ta][2], elig_by_tid[ta][3]
            for tb in rem_tids[idx_a + 1 :]:
                lb, hb = elig_by_tid[tb][2], elig_by_tid[tb][3]
                if la <= hb and lb <= ha:
                    ra, rb = _find(ta), _find(tb)
                    if ra != rb:
                        parent[rb] = ra
        comps: dict[int, list[int]] = defaultdict(list)
        for tid in rem_tids:
            comps[_find(tid)].append(tid)

        scored_cands = []
        for comp_tids in comps.values():
            if len(comp_tids) == 1:
                tid = comp_tids[0]
                tr, reals, lo, hi, _ic, elig = elig_by_tid[tid]
                margin = elig[0][0] - elig[1][0]
                if margin >= 0.40:
                    scored_cands.append((margin, tid, tr, reals, lo, hi, elig[0][1]))
                continue
            if len(comp_tids) > 6:
                continue
            # Build exact bipartite score matrix over union of eligible players.
            union_players: dict[int, object] = {}
            for tid in comp_tids:
                for _sc, p in elig_by_tid[tid][5]:
                    union_players[int(p.player_id)] = p
            pids_list = sorted(union_players)
            if len(pids_list) < len(comp_tids):
                continue
            score_mat: dict[tuple[int, int], float] = {}
            for tid in comp_tids:
                for sc, p in elig_by_tid[tid][5]:
                    score_mat[(tid, int(p.player_id))] = sc

            def _best_matching(
                idx_pos: int,
                used_pids: set[int],
                banned_pair: tuple[int, int] | None = None,
            ) -> tuple[float, list[tuple[int, int]]] | None:
                if idx_pos == len(comp_tids):
                    return 0.0, []
                tid_cur = comp_tids[idx_pos]
                best_res: tuple[float, list[tuple[int, int]]] | None = None
                for _sc, p in elig_by_tid[tid_cur][5]:
                    pid_cur = int(p.player_id)
                    if pid_cur in used_pids:
                        continue
                    if banned_pair is not None and banned_pair == (tid_cur, pid_cur):
                        continue
                    used_pids.add(pid_cur)
                    sub = _best_matching(idx_pos + 1, used_pids, banned_pair)
                    used_pids.remove(pid_cur)
                    if sub is not None:
                        tot = score_mat[(tid_cur, pid_cur)] + sub[0]
                        if best_res is None or tot > best_res[0]:
                            best_res = (tot, [(tid_cur, pid_cur)] + sub[1])
                return best_res

            opt = _best_matching(0, set())
            if opt is None:
                continue
            opt_score, opt_pairs = opt
            for tid, pid_opt in opt_pairs:
                alt = _best_matching(0, set(), banned_pair=(tid, pid_opt))
                joint_margin = opt_score - alt[0] if alt is not None else 10.0
                if joint_margin >= 0.20:
                    tr, reals, lo, hi, _ic, _elig = elig_by_tid[tid]
                    scored_cands.append((joint_margin, tid, tr, reals, lo, hi, union_players[pid_opt]))

        if not scored_cands:
            break
        scored_cands.sort(key=lambda x: x[0], reverse=True)
        for margin, tid, tr, reals, lo, hi, p in scored_cands:
            if tid in assigned_track or by_id.get(tid) is not None:
                continue
            if not _is_free(int(p.player_id), lo, hi):
                continue
            n_w = int(track_ps_w.get(tid, 0))
            n_real = max(len(reals), 1)
            by_id[tid] = {
                "player_id": int(p.player_id),
                "sweater": int(p.sweater_number),
                "name": p.name.split()[-1],
                "team_side": p.team_side,
                "assign_confidence": round(min(0.85, 0.50 + 0.1 * margin), 3),
                "join_frames": n_w,
                "join_coverage": round(min(1.0, n_w / float(n_real)), 3),
                "join_purity": 1.0,
                "shift_recovered": True,
            }
            assigned_track.add(tid)
            player_spans[int(p.player_id)].append((lo, hi, tid))
            added += 1
            progressed = True
        if not progressed:
            break
    return added


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    return inter / max((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter, 1e-9)


def smooth_game_cameras(payloads: dict[str, dict]) -> dict[str, dict]:
    """Stage A over a game's segment payloads with ONE game-level mount lock."""
    cfg = CameraSmoothP1Config()
    rows = []
    inconsistent: set[str] = set()
    for seg_id, payload in payloads.items():
        est = estimate_clip_center(payload, cfg)
        if est is None:
            continue
        center, n_good, diag = est
        residual = diag.get("center_consensus_residual_px")
        if residual is not None and residual > cfg.mount_consistent_max_px:
            inconsistent.add(seg_id)
        else:
            rows.append((np.asarray(center, dtype=float), float(n_good)))
    override = None
    if rows:
        centers = np.stack([c for c, _ in rows])
        weights = np.asarray([w for _, w in rows], dtype=float)
        med = []
        for k in range(3):
            order = np.argsort(centers[:, k])
            cum = np.cumsum(weights[order])
            med.append(float(centers[order, k][int(np.searchsorted(cum, cum[-1] / 2.0))]))
        override = (med[0], med[1], med[2])
    out: dict[str, dict] = {}
    for seg_id, payload in payloads.items():
        result = smooth_cameras_p1(
            payload,
            cfg,
            center_override=None if seg_id in inconsistent else override,
            mount_inconsistent=seg_id in inconsistent,
        )
        out[seg_id] = result.reproject_payload(payload)
    return out


def _identity_evidence_grid(identity_seg: dict) -> range | list[int]:
    """Reconstruct the segment's identity sampling grid from non-interpolated rows."""
    id_fis = sorted(
        {
            int(row[0])
            for tl in identity_seg.get("tracklets", [])
            for row in tl.get("frames", [])
            if not (len(row) > 5 and bool(row[5]))
        }
    )
    if len(id_fis) >= 2:
        stride = int(max(1, np.median(np.diff(id_fis))))
        return range(id_fis[0], id_fis[-1] + 1, stride)
    return id_fis


def _count_matchable_in_span(
    real_fis: set[int],
    grid: range | list[int],
    lo: int,
    hi: int,
) -> int:
    """Count grid instants within [lo-1, hi+1] where ``real_fis`` has a frame within +-1."""
    if not real_fis or not grid:
        return 0
    if isinstance(grid, range):
        step = grid.step
        g_start = grid.start
        g_stop = grid.stop
        clamped_lo = max(g_start, lo - 1)
        aligned_lo = g_start + ((clamped_lo - g_start + step - 1) // step) * step
        clamped_hi = min(g_stop - 1, hi + 1)
        if aligned_lo > clamped_hi:
            return 0
        return sum(
            1
            for fi in range(aligned_lo, clamped_hi + 1, step)
            if fi in real_fis or fi - 1 in real_fis or fi + 1 in real_fis
        )
    return sum(
        1
        for fi in grid
        if (lo - 1) <= fi <= (hi + 1) and (fi in real_fis or fi - 1 in real_fis or fi + 1 in real_fis)
    )


def join_candidates(
    tracks_payload: dict,
    identity_seg: dict,
    iou_thresh: float,
    identity_width: float = 1920.0,
    record_frames: bool = False,
    min_tracklet_conf: float = 0.0,
) -> dict[tuple[int, int], dict]:
    """Raw (track_id, player) join evidence, unthresholded (for calibration).

    ``{(track_id, pid): {n, cov, pur, conf, meta}}`` — n matched frames, cov =
    n / the track's MATCHABLE instants, pur = n / total votes on the track,
    conf = the tracklet's assignment confidence, meta = (pid, sweater, name,
    team_side).

    Coverage denominator (round 2, 2026-07-09): identity evidence exists only
    on the engine's sampling grid (stride-2 frames) and only inside the engine
    window, while rink tracks run stride-1 over the wider reference window — the
    old ``n / track real frames`` denominator capped a fully-explained track
    at cov ~0.5 and structurally punished long tracks (the top residual
    unnamed cause after round 1: right name, pur .5-1.0, conf ~.99, cov
    .17-.30). Matchable = grid instants (grid rebuilt from the segment's
    evidence at its median stride) where the track has a real frame within
    +-1. A ref crossed briefly still scores ~0 because the grid spans the
    whole segment (engine segments are dense — many players every instant).

    ``identity_width`` is the pixel width the identity boxes were authored at
    (the game broadcast is 1920; run_engine on 1280 goal clips is 1280); boxes
    are scaled to the payload's resolution before IoU.
    """
    width = float(tracks_payload["frame_size"][0])
    scale = width / float(identity_width)
    boxes_by_frame: dict[int, list[tuple]] = defaultdict(list)

    grid = _identity_evidence_grid(identity_seg)
    lc_fis_by_track: dict[int, set[int]] = defaultdict(set)
    for frame in tracks_payload["frames"]:
        fi = int(frame["frame_index"])
        for p in frame.get("players", []):
            tid = p.get("track_id")
            if tid is not None:
                boxes_by_frame[fi].append((tid, p["bbox"]))
                if p.get("low_conf_recovered"):
                    lc_fis_by_track[tid].add(fi)
    track_matchable: dict[int, int] = defaultdict(int)
    for tr in tracks_payload["tracks"]:
        tid = tr["track_id"]
        lc_fis = lc_fis_by_track.get(tid)
        fis = {
            int(f["frame_index"])
            for f in tr["frames"]
            if not f["interpolated"] and (not lc_fis or int(f["frame_index"]) not in lc_fis)
        }
        track_matchable[tid] = sum(1 for fi in grid if fi in fis or fi - 1 in fis or fi + 1 in fis)

    match: dict[tuple[int, int], dict] = {}
    for tl in identity_seg.get("tracklets", []):
        pid = tl.get("player_id")
        if pid is None or tl.get("status") != "player":
            continue  # bench/ref/off-cam/unassigned tracklets never label a track
        conf = float(tl.get("confidence") or 0.0)
        if conf < min_tracklet_conf:
            continue
        meta = (pid, tl.get("sweater"), tl.get("name"), tl.get("team_side"))
        for row in tl.get("frames", []):
            if len(row) > 5 and bool(row[5]):
                continue
            fi = int(row[0])
            sb = tuple(float(row[k]) * scale for k in range(1, 5))
            cands = boxes_by_frame.get(fi) or boxes_by_frame.get(fi - 1) or boxes_by_frame.get(fi + 1) or []
            best = None
            for track_id, bbox in cands:
                iou = _iou(sb, bbox)
                if iou >= iou_thresh and (best is None or iou > best[0]):
                    best = (iou, track_id)
            if best is None:
                continue
            cur = match.setdefault((best[1], pid), {"n": 0, "conf": conf, "meta": meta})
            cur["n"] += 1
            cur["conf"] = max(cur["conf"], conf)
            if record_frames:
                cur.setdefault("fis", []).append(fi)
                if conf >= 0.80:
                    cur.setdefault("hi_fis", []).append(fi)

    total_votes: dict[int, int] = defaultdict(int)
    for (track_id, _pid), m in match.items():
        total_votes[track_id] += m["n"]
    for (track_id, _pid), m in match.items():
        m["cov"] = min(m["n"] / max(track_matchable[track_id], 1), 1.0)
        m["pur"] = m["n"] / max(total_votes[track_id], 1)
    return match


# The track classifier's home/away is an APPEARANCE label (dark sweater = home,
# the league convention). When the home team wears white the whole clip or
# segment comes out reversed, and the join's team-conflict veto then rejected
# every name (3 of 167 fresh 2025-26 goal clips ended with zero named players,
# found 2026-11-15). The identity engine's side comes from the roster of the
# player it read, so when confident track labels disagree with it wholesale
# the track labels are the ones that are reversed.
TEAM_REVERSAL_MIN_CONFLICTS = 4
TEAM_REVERSAL_RATIO = 3.0
TEAM_LABEL_MIN_PROB = 0.7
_SWAP_SIDE = {"home": "away", "away": "home"}


def _passes_join_gate(
    m: dict,
    cfg: IdentityJoinConfig,
    *,
    confirmed_skater: bool = False,
) -> bool:
    """Return True when (track, player) evidence passes coverage/purity/confidence gates."""
    if m["n"] < cfg.min_join_frames or m["pur"] < cfg.min_purity:
        return False
    if m["conf"] >= cfg.min_confidence:
        if m["cov"] >= cfg.min_coverage:
            return True
        if (
            m["n"] >= cfg.high_evidence_min_frames
            and m["cov"] >= cfg.high_evidence_min_coverage
            and m["pur"] >= cfg.high_evidence_min_purity
            and m["conf"] >= cfg.high_evidence_min_conf
        ):
            return True
    if not (confirmed_skater and stage3_id_continuity_guard_enabled()):
        return False
    # Confirmed-skater high-evidence regimes (ref/not_on_ice/camera_persistence
    # are already vetoed, and team/goalie/exclusivity gates still apply):
    # (1) Sustained shift with strong purity & moderate coverage/confidence;
    if m["n"] >= 35 and m["cov"] >= 0.30 and m["pur"] >= 0.85 and m["conf"] >= 0.60:
        return True
    # (2) Pure decisive anchor on a long shift whose remaining frames sat in an
    #     unassigned Stage-1 tracklet (zero competing player votes), bounded by
    #     a >= 0.15 coverage floor so brief anchors cannot label multi-minute chimeras;
    if m["n"] >= 20 and m["cov"] >= 0.15 and m["pur"] >= 0.95 and m["conf"] >= 0.95:
        return True
    # (3) Near-threshold coverage with high-volume high-confidence evidence;
    if m["n"] >= 25 and m["cov"] >= 0.45 and m["pur"] >= 0.75 and m["conf"] >= 0.95:
        return True
    # (4) Full-coverage pure sustained track with attenuated Stage-1 confidence
    #     (e.g., white-at-home / hard-angle shifts).
    if m["n"] >= 60 and m["cov"] >= 0.75 and m["pur"] >= 0.98 and m["conf"] >= 0.20:
        return True
    return False


def detect_team_label_reversal(tracks_payload: dict, raw: dict, cfg) -> dict | None:
    """Agreement between confident track team labels and the identity engine's
    team sides over gate-passing join candidates; ``reversed`` is True when
    conflicts outnumber agreements at least 3:1 (and there are at least 4)."""
    clf_by_track = {tr["track_id"]: (tr.get("clf") or {}) for tr in tracks_payload["tracks"]}
    agree = conflict = 0
    for (track_id, _pid), m in raw.items():
        if not _passes_join_gate(m, cfg):
            continue
        c = clf_by_track.get(track_id) or {}
        pred, probs, side = c.get("pred"), c.get("probs") or [], m["meta"][3]
        if pred not in _SWAP_SIDE or side not in _SWAP_SIDE:
            continue
        i = 0 if pred == "home" else 1
        if not (len(probs) > i and probs[i] >= TEAM_LABEL_MIN_PROB):
            continue
        if pred == side:
            agree += 1
        else:
            conflict += 1
    if agree + conflict == 0:
        return None
    return {"agree": agree, "conflict": conflict,
            "reversed": conflict >= TEAM_REVERSAL_MIN_CONFLICTS and conflict >= TEAM_REVERSAL_RATIO * agree}


# The colour labels can also go BLIND (2026-11-23). When both teams wear
# colour, npclf_v1 calls nearly every player "home" (2026020251: 92% of player
# tracks; 50% match the reference), and the team-conflict veto then refuses every
# away-team name. Under identity.team_mode's "join" rule the join reads the
# labels three ways against the identity sides: normal, reversed (swap), or
# blind (ignore them; teams come from the names). The identity sides are a fair
# judge because names come mostly from sweater numbers and the shift chart:
# on 2026020251 the crop net's own colour head was right (510 number votes
# agree, 1 disagrees) while npclf called 92% of tracks "home". 500 stored
# 2025-26 goal clips: 488 normal (raw labels match the reference, median 99.3%, min
# 71.5%), 11 reversed (0-6%), 1 blind (37.9%) - no misfire.
TEAM_BLIND_MIN_VOTES = 8
TEAM_BLIND_CONFLICT_SHARE = 0.25
TEAM_BLIND_DOMINANCE = 0.85
TEAM_BLIND_MIN_TRACKS = 20
TEAM_BLIND_MIN_TRACK_FRAMES = 20


def team_mode_rule() -> str:
    from deephockeyvision.identity import team_mode

    return team_mode.TEAM_MODE_RULE


def team_label_counts(tracks_payload: dict, raw: dict, cfg) -> dict:
    """Confident-label agreement with the identity sides, plus the label balance."""
    check = detect_team_label_reversal(tracks_payload, raw, cfg) or {"agree": 0, "conflict": 0}
    home = away = 0
    for tr in tracks_payload["tracks"]:
        if len(tr.get("frames") or []) < TEAM_BLIND_MIN_TRACK_FRAMES:
            continue
        pred = (tr.get("clf") or {}).get("pred")
        home += pred == "home"
        away += pred == "away"
    return {"agree": check["agree"], "conflict": check["conflict"], "home_tracks": home, "away_tracks": away}


def team_label_verdict(counts: dict) -> str:
    """normal / reversed / blind for the colour labels behind ``counts``."""
    agree, conflict = counts.get("agree", 0), counts.get("conflict", 0)
    if conflict >= TEAM_REVERSAL_MIN_CONFLICTS and conflict >= TEAM_REVERSAL_RATIO * agree:
        return "reversed"
    if team_mode_rule() not in ("join", "votes"):
        return "normal"
    players = counts.get("home_tracks", 0) + counts.get("away_tracks", 0)
    if players >= TEAM_BLIND_MIN_TRACKS and max(counts.get("home_tracks", 0),
                                               counts.get("away_tracks", 0)) >= TEAM_BLIND_DOMINANCE * players:
        return "blind"
    votes = agree + conflict
    if votes >= TEAM_BLIND_MIN_VOTES and conflict >= TEAM_BLIND_CONFLICT_SHARE * votes:
        return "blind"
    return "normal"


def game_team_label_verdict(pairs, cfg=None, identity_width_of=None) -> str | None:
    """One verdict for a whole game: the sweater choice does not change mid-game.

    ``pairs`` are (tracks payload, identity segment) after the identity chimera
    splits. None under the "off" rule (each payload keeps the legacy per-payload
    reversal check)."""
    if team_mode_rule() not in ("join", "votes"):
        return None
    cfg = cfg or DEFAULT_JOIN
    pooled = {"agree": 0, "conflict": 0, "home_tracks": 0, "away_tracks": 0}
    for payload, seg in pairs:
        width = float(seg.get("identity_frame_width") or 1920.0)
        counts = team_label_counts(payload, join_candidates(payload, seg, cfg.iou, width), cfg)
        for key in pooled:
            pooled[key] += counts[key]
    return team_label_verdict(pooled)


def _sync_track_team_from_clf(tr: dict) -> None:
    """Keep top-level ``tr['team']`` consistent with ``camera_persistence`` and pooled ``clf``."""
    pred = (tr.get("clf") or {}).get("pred")
    if pred == "ref":
        tr["team"] = "ref"
        return
    if tr.get("camera_persistence") or pred == "not_on_ice":
        tr["team"] = "not_on_rink"
        return
    if pred in ("home", "away"):
        tr["team"] = pred


# --- Goalie spatial/crease guards & team reconciliation -----------------------
# Rink canonical inches: x in [0, 2400] (goal lines 132 / 2268, blue lines
# 900 / 1500), y in [0, 1020] (net center 510, player benches along y <= 120).
GOALIE_DEF_ZONE_LEFT_MAX_X = 900.0
GOALIE_DEF_ZONE_RIGHT_MIN_X = 1500.0
GOALIE_DEEP_END_LEFT_MAX_X = 420.0
GOALIE_DEEP_END_RIGHT_MIN_X = 1980.0
GOALIE_CREASE_LEFT_X = (100.0, 260.0)
GOALIE_CREASE_RIGHT_X = (2140.0, 2300.0)
GOALIE_CREASE_Y = (380.0, 640.0)
GOALIE_STRICT_CREASE_LEFT_X = (115.0, 235.0)
GOALIE_STRICT_CREASE_RIGHT_X = (2165.0, 2285.0)
GOALIE_STRICT_CREASE_Y = (415.0, 605.0)
GOALIE_STRICT_CREASE_MAX_SPREAD_IN = 35.0
GOALIE_STRICT_CREASE_MAX_SPEED_IN_S = 65.0
GOALIE_BENCH_MAX_Y_IN = 140.0
GOALIE_BENCH_X_RANGE = (780.0, 1620.0)
GOALIE_MAX_PAST_BLUELINE_FRAMES = 4


def _defending_side_for_team(team_side: str | None, home_defending_side: str | None) -> str | None:
    """Physical end ('left' / 'right') defended by ``team_side`` in the segment."""
    if home_defending_side not in ("left", "right") or team_side not in ("home", "away"):
        return None
    if team_side == "home":
        return home_defending_side
    return "right" if home_defending_side == "left" else "left"


def _team_for_defending_side(physical_side: str, home_defending_side: str | None) -> str | None:
    """Team side ('home' / 'away') defending ``physical_side`` ('left' / 'right')."""
    if home_defending_side not in ("left", "right") or physical_side not in ("left", "right"):
        return None
    return "home" if physical_side == home_defending_side else "away"


def _track_real_rows(tr: dict) -> list[dict]:
    return [f for f in tr.get("frames") or () if not f.get("interpolated") and "x_in" in f and "y_in" in f]


def _looks_like_goalie_bench_pull(reals: list[dict], def_side: str) -> bool:
    """True when a trajectory moves cleanly within the defending half toward/from the bench door."""
    if len(reals) < 3:
        return False
    xs = [float(f["x_in"]) for f in reals]
    ys = [float(f["y_in"]) for f in reals]
    # A goalie pulling to the bench never enters the attacking zone.
    if def_side == "left" and max(xs) > 1560.0:
        return False
    if def_side == "right" and min(xs) < 840.0:
        return False
    end_at_bench = ys[-1] <= GOALIE_BENCH_MAX_Y_IN and (
        (def_side == "left" and xs[-1] >= 700.0) or (def_side == "right" and xs[-1] <= 1700.0)
    )
    start_at_bench = ys[0] <= GOALIE_BENCH_MAX_Y_IN and (
        (def_side == "left" and xs[0] >= 700.0) or (def_side == "right" and xs[0] <= 1700.0)
    )
    if not (end_at_bench or start_at_bench):
        return False
    # Monotonic progress toward/from the bench (no mid-ice skirmish or deep attacking loop).
    if end_at_bench and ys[-1] < ys[0] - 40.0:
        return True
    if start_at_bench and ys[0] < ys[-1] - 40.0:
        return True
    return ys[-1] <= 60.0 or ys[0] <= 60.0


def _is_in_defending_crease(tr: dict, def_side: str | None, *, strict_unnamed: bool = False) -> bool:
    """True when ``tr`` sits inside the defending goal crease on ``def_side``."""
    if def_side not in ("left", "right"):
        return False
    reals = _track_real_rows(tr)
    min_frames = 10 if strict_unnamed else 3
    if len(reals) < min_frames:
        return False
    xs = np.asarray([float(f["x_in"]) for f in reals], dtype=float)
    ys = np.asarray([float(f["y_in"]) for f in reals], dtype=float)
    mx, my = float(np.median(xs)), float(np.median(ys))
    if strict_unnamed:
        x_lo, x_hi = GOALIE_STRICT_CREASE_LEFT_X if def_side == "left" else GOALIE_STRICT_CREASE_RIGHT_X
        y_lo, y_hi = GOALIE_STRICT_CREASE_Y
        if not (x_lo <= mx <= x_hi and y_lo <= my <= y_hi):
            return False
        spread = float(np.hypot(xs.std(), ys.std()))
        if spread > GOALIE_STRICT_CREASE_MAX_SPREAD_IN:
            return False
        speeds = [float(f["speed_in_s"]) for f in reals if f.get("speed_in_s") is not None]
        if speeds and float(np.median(speeds)) > GOALIE_STRICT_CREASE_MAX_SPEED_IN_S:
            return False
        return True
    x_lo, x_hi = GOALIE_CREASE_LEFT_X if def_side == "left" else GOALIE_CREASE_RIGHT_X
    y_lo, y_hi = GOALIE_CREASE_Y
    if not (x_lo <= mx <= x_hi and y_lo <= my <= y_hi):
        return False
    pad_lo, pad_hi = (80.0, 320.0) if def_side == "left" else (2080.0, 2320.0)
    in_pad = float(np.mean((xs >= pad_lo) & (xs <= pad_hi)))
    return in_pad >= 0.70


def _goalie_track_plausible(
    tr: dict,
    team_side: str | None,
    home_defending_side: str | None,
) -> bool:
    """Reject goalie identity attachment onto mid-ice or wrong-zone skater tracks."""
    reals = _track_real_rows(tr)
    if not reals:
        return True
    xs = [float(f["x_in"]) for f in reals]
    ys = [float(f["y_in"]) for f in reals]
    mx = float(np.median(xs))
    def_side = _defending_side_for_team(team_side, home_defending_side)
    if def_side in ("left", "right"):
        bench_pull = _looks_like_goalie_bench_pull(reals, def_side)
        if def_side == "left":
            past_blue = sum(1 for x in xs if x > GOALIE_DEF_ZONE_LEFT_MAX_X)
            in_deep = sum(1 for x in xs if x <= GOALIE_DEEP_END_LEFT_MAX_X)
            outside_def_zone = mx > GOALIE_DEF_ZONE_LEFT_MAX_X
            outside_def_half = mx > 1250.0
        else:
            past_blue = sum(1 for x in xs if x < GOALIE_DEF_ZONE_RIGHT_MIN_X)
            in_deep = sum(1 for x in xs if x >= GOALIE_DEEP_END_RIGHT_MIN_X)
            outside_def_zone = mx < GOALIE_DEF_ZONE_RIGHT_MIN_X
            outside_def_half = mx < 1150.0
        if outside_def_half:
            return False
        if outside_def_zone and not (bench_pull and in_deep >= 1):
            return False
        if past_blue > GOALIE_MAX_PAST_BLUELINE_FRAMES and not bench_pull:
            return False
        need_deep = min(2, len(reals))
        if in_deep < need_deep and not bench_pull:
            return False
        return True
    # Period defending side unavailable: still reject tracks strictly in center ice.
    in_either_deep = any(x <= GOALIE_DEEP_END_LEFT_MAX_X or x >= GOALIE_DEEP_END_RIGHT_MIN_X for x in xs)
    near_bench = min(ys) <= GOALIE_BENCH_MAX_Y_IN
    if 600.0 < mx < 1800.0 and not in_either_deep and not near_bench:
        return False
    return True


def repool_track_classifications_from_frames(
    payload: dict,
    track_ids: set[int] | None = None,
) -> int:
    """Re-pool ``clf`` (``pred`` / ``probs``) and ``team`` from per-detection labels.

    Used after track merges or head/tail trimming when cached probability
    vectors are no longer present (e.g. post-continuity or rejoin). Tracks
    without per-detection ``clf`` strings are left unchanged.
    """
    from collections import Counter

    per_track: dict[int, list[str]] = defaultdict(list)
    for frame in payload.get("frames") or ():
        for p in frame.get("players") or ():
            tid = p.get("track_id")
            lab = p.get("clf")
            if tid is None or not lab:
                continue
            tid_i = int(tid)
            if track_ids is not None and tid_i not in track_ids:
                continue
            per_track[tid_i].append(str(lab))
    updated = 0
    for tr in payload.get("tracks") or ():
        tid_i = int(tr["track_id"])
        if track_ids is not None and tid_i not in track_ids:
            continue
        labels = per_track.get(tid_i)
        if not labels:
            continue
        cnt = Counter(labels)
        tr["clf"] = {
            "pred": cnt.most_common(1)[0][0],
            "probs": [round(cnt.get(c, 0) / len(labels), 3) for c in _CLF_CLASSES],
        }
        _sync_track_team_from_clf(tr)
        updated += 1
    return updated


def _reconcile_named_track_teams(payload: dict) -> int:
    """Align ``tr['team']`` (and weak home/away ``clf.pred``) with attached player identities.

    Ref, not-on-ice, and persistence-vetoed camera tracks are never overwritten.
    """
    fixed = 0
    for tr in payload.get("tracks") or ():
        clf = tr.get("clf") or {}
        if tr.get("camera_persistence") or clf.get("pred") in ("ref", "not_on_ice"):
            _sync_track_team_from_clf(tr)
            continue
        side = (tr.get("identity") or {}).get("team_side")
        if side in _SWAP_SIDE:
            changed = tr.get("team") != side or (clf.get("pred") in _SWAP_SIDE and clf.get("pred") != side)
            tr["team"] = side
            if clf.get("pred") in _SWAP_SIDE:
                clf["pred"] = side
            if changed:
                fixed += 1
    return fixed


def apply_defending_crease_team_prior(
    payload: dict,
    home_defending_side: str | None,
    goalie_ids: frozenset[str] = frozenset(),
    *,
    defending_side_verified: bool = True,
) -> int:
    """Correct team side for unnamed, crease-bound goalie tracks when white pads invert colour labels.

    Only applies when ``home_defending_side`` is known and verified, the track is
    strictly confined to a defending crease (low spread and speed), is non-vetoed,
    and no named defending goalie already overlaps its temporal span.
    """
    if not defending_side_verified or home_defending_side not in ("left", "right"):
        return 0
    tracks = payload.get("tracks") or []
    named_goalie_spans: list[tuple[str, int, int]] = []
    for tr in tracks:
        ident = tr.get("identity") or {}
        pid = ident.get("player_id")
        side = ident.get("team_side")
        is_g = bool(ident.get("is_goalie")) or (pid is not None and str(pid) in goalie_ids)
        if is_g and side in _SWAP_SIDE and tr.get("frames"):
            named_goalie_spans.append(
                (side, int(tr["frames"][0]["frame_index"]), int(tr["frames"][-1]["frame_index"]))
            )
    fixed = 0
    for tr in tracks:
        if tr.get("identity") is not None:
            continue
        clf = tr.get("clf") or {}
        if tr.get("camera_persistence") or clf.get("pred") in ("ref", "not_on_ice"):
            continue
        reals = _track_real_rows(tr)
        if len(reals) < 10:
            continue
        f0, f1 = int(reals[0]["frame_index"]), int(reals[-1]["frame_index"])
        for phys_side in ("left", "right"):
            if not _is_in_defending_crease(tr, phys_side, strict_unnamed=True):
                continue
            def_team = _team_for_defending_side(phys_side, home_defending_side)
            if def_team not in _SWAP_SIDE:
                continue
            if any(s == def_team and not (f1 < g0 or f0 > g1) for s, g0, g1 in named_goalie_spans):
                continue
            if tr.get("team") != def_team or clf.get("pred") in (_SWAP_SIDE[def_team], "unknown"):
                tr["team"] = def_team
                if clf.get("pred") in ("home", "away", "unknown"):
                    clf["pred"] = def_team
                fixed += 1
            break
    return fixed


def _swap_frame_player_team_labels(tracks_payload: dict) -> None:
    """Swap home/away on per-frame detection ``clf`` and ``team`` labels in place."""
    for frame in tracks_payload.get("frames") or []:
        for p in frame.get("players") or []:
            if p.get("clf") in _SWAP_SIDE:
                p["clf"] = _SWAP_SIDE[p["clf"]]
            if p.get("team") in _SWAP_SIDE:
                p["team"] = _SWAP_SIDE[p["team"]]


def reverse_team_labels(tracks_payload: dict) -> int:
    """Swap home/away on every track label, classifier record, and frame detection (in place)."""
    swapped = 0
    for tr in tracks_payload["tracks"]:
        c = tr.get("clf") or {}
        if tr.get("camera_persistence") or c.get("pred") in ("ref", "not_on_ice"):
            _sync_track_team_from_clf(tr)
            continue
        if c.get("pred") in _SWAP_SIDE:
            c["pred"] = _SWAP_SIDE[c["pred"]]
            probs = c.get("probs")
            if isinstance(probs, list) and len(probs) >= 2:
                probs[0], probs[1] = probs[1], probs[0]
            swapped += 1
        elif isinstance(c.get("probs"), list) and len(c["probs"]) >= 2:
            c["probs"][0], c["probs"][1] = c["probs"][1], c["probs"][0]
        if tr.get("team") in _SWAP_SIDE:
            tr["team"] = _SWAP_SIDE[tr["team"]]
    _swap_frame_player_team_labels(tracks_payload)
    tracks_payload["frame_players_team_reversed"] = not bool(tracks_payload.get("frame_players_team_reversed"))
    return swapped


def attach_identities(
    tracks_payload: dict, identity_seg: dict, config: IdentityJoinConfig | None = None, identity_width: float = 1920.0,
    team_labels: str | None = None,
    *,
    goalie_ids: frozenset[str] = frozenset(),
    home_defending_side: str | None = None,
    shifts=None,
    roster=None,
    collapsed_sides: frozenset[str] = frozenset(),
    ps_bias: dict[int, float] | None = None,
) -> dict:
    """Label rink tracks with the identity engine's assignments (global, exclusive).

    Per frame, each identity tracklet's box (native res, scaled to the payload's
    resolution) is IoU-matched to the rink tracks' detection boxes → per
    (track, player) evidence: how many of the TRACK's frames that player covers.
    Assignment is then GLOBAL and greedy:

      * a track is labelled only if a player covers >= ``min_coverage`` of its
        real frames at >= ``min_purity`` / ``min_confidence`` (a ref or on-ice
        camera has no true identity, so a crossing player wins the vote but
        covers little — coverage rejects it, as in ref/camera cases);
      * a player may own at most ONE track at any instant — two time-overlapping
        tracks can never both be Carrier ("a player on the ice twice").
    """
    cfg = config or DEFAULT_JOIN
    # A track the standalone classifier calls ref/not-on-ice, or
    # a persistence-flagged camera (P3), never earns a player identity — this is
    # what stops a real player's id leaking onto a staffer/camera rink track.
    veto_tracks = {
        tr["track_id"]
        for tr in tracks_payload["tracks"]
        if tr.get("camera_persistence") or (tr.get("clf") or {}).get("pred") in ("ref", "not_on_ice")
    }
    raw = join_candidates(
        tracks_payload,
        identity_seg,
        cfg.iou,
        identity_width,
        record_frames=bool(cfg.recover_partial_overlap_exclusivity or (shift_aware_join_enabled(cfg.shift_aware_join) and shifts is not None)),
    )  # (track,pid) -> {n,cov,pur,conf,meta[,fis]}
    if shift_aware_join_enabled(cfg.shift_aware_join) and shifts is not None:
        if _split_shift_exit_chimeras(
            tracks_payload,
            identity_seg,
            shifts,
            identity_width=identity_width,
            sync_splits=cfg.sync_split_track_ids,
            raw=raw,
        ):
            raw = join_candidates(
                tracks_payload,
                identity_seg,
                cfg.iou,
                identity_width,
                record_frames=cfg.recover_partial_overlap_exclusivity,
            )
    # The track classifier's colour labels, judged against the identity sides
    # (team_label_counts / team_label_verdict). ``team_labels`` is a verdict
    # pooled over a whole game; None decides from this payload alone.
    counts = team_label_counts(tracks_payload, raw, cfg)
    verdict = team_labels or team_label_verdict(counts)
    blind = verdict == "blind"
    if counts["agree"] + counts["conflict"] or team_labels is not None:
        check = {"agree": counts["agree"], "conflict": counts["conflict"], "reversed": verdict == "reversed"}
        if team_mode_rule() in ("join", "votes"):
            check.update({"verdict": verdict, "scope": "game" if team_labels else "payload",
                          "home_tracks": counts["home_tracks"], "away_tracks": counts["away_tracks"]})
        if verdict == "reversed":
            check["tracks_swapped"] = reverse_team_labels(tracks_payload)
        tracks_payload["team_label_check"] = check
    clf_by_track = {tr["track_id"]: (tr.get("clf") or {}) for tr in tracks_payload["tracks"]}
    track_by_id = {tr["track_id"]: tr for tr in tracks_payload["tracks"]}

    def _team_conflict(track_id: int, team_side, pid=None) -> bool:
        """A track whose pooled per-detection team is confidently one side must
        not take the other side's identity (reversed crossing labels), except
        for a defending-crease goalie whose white pads inverted colour labels."""
        if blind:
            return False  # the colour labels carry no team information here
        c = clf_by_track.get(track_id) or {}
        pred, probs = c.get("pred"), c.get("probs") or []
        if team_side not in ("home", "away") or pred not in ("home", "away") or pred == team_side:
            return False
        if (
            pid is not None
            and str(pid) in goalie_ids
            and home_defending_side in ("left", "right")
        ):
            def_side = _defending_side_for_team(team_side, home_defending_side)
            tr = track_by_id.get(track_id)
            if tr is not None and _is_in_defending_crease(tr, def_side, strict_unnamed=False):
                return False
        i = 0 if pred == "home" else 1
        return len(probs) > i and probs[i] >= 0.7

    track_span = {tr["track_id"]: (tr["frames"][0]["frame_index"], tr["frames"][-1]["frame_index"]) for tr in tracks_payload["tracks"] if tr["frames"]}
    # REAL detections only: an interpolated coast tail sits where the player
    # WAS, so interp-vs-real distance during a handoff is just coast drift.
    # Two tracks with concurrent REAL detections are two physical objects.
    track_pos = {
        tr["track_id"]: {
            int(f["frame_index"]): (f["x_in"], f["y_in"])
            for f in tr["frames"]
            if "x_in" in f and not f.get("interpolated")
        }
        for tr in tracks_payload["tracks"]
    }
    # frame-index tolerance for the exclusivity check (spans are frame indices)
    fps = float(tracks_payload.get("source_fps") or 60.0)
    tol_frames = int(round(cfg.overlap_tolerance_sec * fps))
    far_hard_tol_frames = int(round(cfg.far_hard_overlap_sec * fps))

    def _concurrent_real_dist(tid_a: int, tid_b: int, lo: int, hi: int) -> float | None:
        """Median distance between concurrent REAL detections in [lo, hi], or None."""
        pa, pb = track_pos.get(tid_a) or {}, track_pos.get(tid_b) or {}
        ds = [
            float(np.hypot(pa[fi][0] - pb[fi][0], pa[fi][1] - pb[fi][1]))
            for fi in range(lo, hi + 1)
            if fi in pa and fi in pb
        ]
        return float(np.median(ds)) if ds else None

    def _handoff_ok(tid_a: int, tid_b: int, lo: int, hi: int) -> bool:
        """True unless the two tracks have concurrent REAL detections far
        apart in [lo, hi] — that means two physical objects claiming one
        name (the two-Andersons case). Co-located concurrent reals are
        duplicate boxes of one player; no concurrent reals at all is a coast
        handoff (one object, stale tail) — both fine."""
        med = _concurrent_real_dist(tid_a, tid_b, lo, hi)
        return med is None or med <= cfg.handoff_max_dist_in
    use_shift_join = shift_aware_join_enabled(cfg.shift_aware_join) and shifts is not None
    shift_clk = _segment_elapsed_fn(identity_seg) if use_shift_join else None
    track_vt_span: dict[int, tuple[float, float]] = {}
    if use_shift_join and shift_clk is not None:
        for tr in tracks_payload["tracks"]:
            reals_t = _track_real_rows(tr)
            if reals_t:
                track_vt_span[tr["track_id"]] = (
                    float(reals_t[0].get("video_time_sec", reals_t[0]["frame_index"] / fps)),
                    float(reals_t[-1].get("video_time_sec", reals_t[-1]["frame_index"] / fps)),
                )

    candidates = []  # (strength, track_id, pid, n, cov, pur, conf, meta)
    for (track_id, pid), m in raw.items():
        if track_id in veto_tracks:
            continue
        is_goalie_cand = bool(goalie_ids and str(pid) in goalie_ids)
        tr_cand = track_by_id.get(track_id)
        if is_goalie_cand and tr_cand is not None and not _goalie_track_plausible(tr_cand, m["meta"][3], home_defending_side):
            continue
        st_cand = None
        if use_shift_join and shift_clk is not None:
            vspan = track_vt_span.get(track_id)
            if vspan is not None:
                st_cand = _span_shift_outside(shifts, int(pid), shift_clk, vspan[0], vspan[1])
            # Reject low-conf (< min_confidence) claims whose player is off-ice.
            if m["conf"] < cfg.min_confidence and st_cand is not None and st_cand[1] >= 1.5 and st_cand[2] >= 3.5:
                continue
        if _team_conflict(track_id, m["meta"][3], pid=pid):
            allow_tc_override = (
                use_shift_join
                and shift_clk is not None
                and st_cand is not None
                and st_cand[1] <= 1.0
                and st_cand[2] <= 3.0
                and m["n"] >= 15
                and m["cov"] >= 0.75
                and m["pur"] >= 0.95
                and m["conf"] >= 0.90
            )
            if not allow_tc_override:
                continue
        clf_pred = (clf_by_track.get(track_id) or {}).get("pred")
        is_confirmed_skater = blind or clf_pred in ("home", "away")
        passed_gate = _passes_join_gate(m, cfg, confirmed_skater=is_confirmed_skater)
        if not passed_gate and use_shift_join and shift_clk is not None and st_cand is not None:
            on_ice_ok = st_cand[1] <= 1.0 and st_cand[2] <= 3.0
            on_ice_strict = st_cand[1] <= 0.5 and st_cand[2] <= 2.0
            if is_goalie_cand and tr_cand is not None:
                def_side_g = _defending_side_for_team(m["meta"][3], home_defending_side)
                if (
                    on_ice_ok
                    and _is_in_defending_crease(tr_cand, def_side_g, strict_unnamed=False)
                    and m["n"] >= 15
                    and m["cov"] >= 0.50
                    and m["pur"] >= 0.80
                    and m["conf"] >= 0.15
                ):
                    passed_gate = True
            elif is_confirmed_skater and on_ice_strict:
                if (
                    (m["n"] >= 20 and m["cov"] >= 0.65 and m["pur"] >= 0.85 and m["conf"] >= 0.15)
                    or (m["n"] >= 30 and m["cov"] >= 0.25 and m["pur"] >= 0.85 and m["conf"] >= 0.60)
                ):
                    passed_gate = True
        if not passed_gate:
            continue
        if m["n"] < cfg.short_evidence_n and m["conf"] < cfg.short_evidence_min_conf:
            continue  # thin evidence + hesitant engine = the wrong-name-on-a-fragment class
        # Greedy strength = EVIDENCE VOLUME (matched frames x confidence), not
        # coverage: a short fully-covered fragment (cov ~0.9) must not out-rank
        # the long true track (cov ~0.5) it overlaps — the long track losing
        # exclusivity was the top unnamed cause (failure-miner round 1).
        # Coverage stays a GATE (it is what rejects refs/cameras).
        candidates.append((m["n"] * m["conf"], track_id, pid, m["n"], m["cov"], m["pur"], m["conf"], m["meta"]))
    candidates.sort(reverse=True)

    assigned_track: set[int] = set()
    player_spans: dict[int, list[tuple[int, int, int]]] = defaultdict(list)  # player -> owned (start, end, track)
    by_id: dict[int, dict] = {}
    blocked_best: dict[int, dict] = {}  # strongest gate-passing candidate lost to exclusivity
    labelled = 0
    for _strength, track_id, pid, n, cov, pur, conf, meta in candidates:
        if track_id in assigned_track:
            continue
        span = track_span.get(track_id)
        if span is None:
            continue
        team_side = meta[3]
        cand_pred = None if blind else (clf_by_track.get(track_id) or {}).get("pred")
        blocked = False
        for s, e, owner_tid in player_spans[pid]:
            ov_lo, ov_hi = max(span[0], s), min(span[1], e)
            ov = ov_hi - ov_lo + 1
            if ov <= 0:
                continue
            med_dist = _concurrent_real_dist(track_id, owner_tid, ov_lo, ov_hi)
            far = med_dist is not None and med_dist > cfg.handoff_max_dist_in
            hard_far = med_dist is not None and med_dist > cfg.far_hard_dist_in and ov > far_hard_tol_frames
            unmergeable_far = (
                cfg.recover_partial_overlap_exclusivity
                and med_dist is not None
                and med_dist > cfg.partial_overlap_p1b_defer_dist_in
            )
            owner_pred = None if blind else (clf_by_track.get(owner_tid) or {}).get("pred")
            opp_clf_dup = not blind and (
                (
                    team_side in ("home", "away")
                    and cand_pred in ("home", "away")
                    and cand_pred != team_side
                )
                or (
                    cand_pred in ("home", "away")
                    and owner_pred in ("home", "away")
                    and cand_pred != owner_pred
                )
            )
            if ov > tol_frames or hard_far or unmergeable_far or (far and cov < cfg.far_claim_min_cov) or opp_clf_dup:
                blocked = True  # beyond tolerance, physically distinct, or opposing-team duplicate
                break
        if blocked:
            # Additive metadata: the candidate PASSED every
            # threshold gate and lost only to exclusivity — the join refusing
            # to double-name is what turns a would-be duplicate name into an
            # unnamed sibling dot. Candidates iterate strongest-first, so the
            # first record per track is its best blocked claim.
            blocked_best.setdefault(
                track_id,
                {"player_id": pid, "name": meta[2], "n": n, "cov": round(cov, 3), "conf": round(conf, 3), "reason": "exclusivity"},
            )
            continue
        assigned_track.add(track_id)
        player_spans[pid].append((span[0], span[1], track_id))
        pid_, sweater, name, team_side = meta
        by_id[track_id] = {
            "player_id": pid_,
            "sweater": sweater,
            "name": name,
            "team_side": team_side,
            "assign_confidence": round(conf, 3),
            "join_frames": n,
            "join_coverage": round(cov, 3),
            "join_purity": round(pur, 3),
        }
        labelled += 1

    # Partial-overlap exclusivity recovery (bkl-20261211-080128-c1ca):
    # A gate-passing track blocked solely by a partial overlap with physically
    # distinct (or multi-owner) existing owner span(s) of the same player is
    # split at the overlap boundary when its clean non-overlapping solo span
    # independently passes all join, team, and goalie gates. Strictly zero
    # duplicate player_id overlap is introduced; single-owner co-located
    # duplicates (med_dist <= p1b_defer_dist_in) stay deferred to P1b.
    if cfg.recover_partial_overlap_exclusivity and blocked_best:
        from collections import Counter

        grid = _identity_evidence_grid(identity_seg)
        votes_by_track: dict[int, list[tuple[int, dict]]] = defaultdict(list)
        for (v_tid, v_pid), m_val in raw.items():
            votes_by_track[v_tid].append((v_pid, m_val))
        det_by_tid_cache: dict[int, list[tuple[int, str]]] | None = None
        next_tid = max((int(t["track_id"]) for t in tracks_payload["tracks"]), default=-1) + 1
        split_replacements: dict[int, list[dict]] = {}

        def _subtract_intervals(lo: int, hi: int, blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
            ordered = sorted((max(lo, s), min(hi, e)) for s, e in blocks if s <= hi and e >= lo)
            merged: list[tuple[int, int]] = []
            for s, e in ordered:
                if merged and s <= merged[-1][1] + 1:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            solos: list[tuple[int, int]] = []
            cur = lo
            for s, e in merged:
                if cur < s:
                    solos.append((cur, s - 1))
                cur = max(cur, e + 1)
            if cur <= hi:
                solos.append((cur, hi))
            return solos

        blocked_order = sorted(
            blocked_best.items(),
            key=lambda kv: (-(kv[1]["n"] * kv[1]["conf"]), kv[0]),
        )
        for tid, blk in blocked_order:
            if tid in assigned_track or tid in veto_tracks:
                continue
            tr = track_by_id.get(tid)
            span = track_span.get(tid)
            if tr is None or span is None:
                continue
            pid = blk["player_id"]
            m_pid = raw.get((tid, pid))
            if m_pid is None or not m_pid.get("fis"):
                continue
            ov_owners = [
                (s, e, owner_tid)
                for s, e, owner_tid in player_spans[pid]
                if s <= span[1] and span[0] <= e
            ]
            if not ov_owners:
                continue
            if len(ov_owners) == 1:
                s0, e0, otid0 = ov_owners[0]
                med_d = _concurrent_real_dist(tid, otid0, max(span[0], s0), min(span[1], e0))
                if med_d is None or med_d <= cfg.partial_overlap_p1b_defer_dist_in:
                    continue  # co-located single-owner duplicate -> defer to P1b coalescing
            solo_spans = _subtract_intervals(span[0], span[1], [(s, e) for s, e, _ in ov_owners])
            if not solo_spans:
                continue
            team_side = m_pid["meta"][3]
            tr_frames = tr.get("frames") or []
            qualifying: list[tuple[int, int, dict]] = []
            lc_fis_tid = {
                int(fr["frame_index"])
                for fr in tracks_payload.get("frames") or ()
                for p in fr.get("players") or ()
                if p.get("track_id") == tid and p.get("low_conf_recovered")
            }
            for a, b in solo_spans:
                solo_real_fis = {
                    int(f["frame_index"])
                    for f in tr_frames
                    if not f.get("interpolated") and a <= int(f["frame_index"]) <= b
                }
                if len(solo_real_fis) < cfg.partial_overlap_min_solo_real:
                    continue
                n_solo = sum(1 for fi in m_pid["fis"] if a <= fi <= b)
                if n_solo < cfg.partial_overlap_min_solo_votes:
                    continue
                tot_solo = sum(
                    sum(1 for fi in m_any.get("fis", ()) if a <= fi <= b)
                    for _p2, m_any in votes_by_track.get(tid, ())
                )
                primary_solo_fis = solo_real_fis - lc_fis_tid if lc_fis_tid else solo_real_fis
                matchable_solo = _count_matchable_in_span(primary_solo_fis, grid, a, b)
                cov_solo = min(n_solo / max(matchable_solo, 1), 1.0)
                pur_solo = n_solo / max(tot_solo, 1)
                m_solo = {
                    "n": n_solo,
                    "cov": cov_solo,
                    "pur": pur_solo,
                    "conf": m_pid["conf"],
                    "meta": m_pid["meta"],
                }
                if not _passes_join_gate(m_solo, cfg):
                    continue
                if n_solo < cfg.short_evidence_n and m_pid["conf"] < cfg.short_evidence_min_conf:
                    continue
                if det_by_tid_cache is None:
                    det_by_tid_cache = _det_label_seq_map(tracks_payload)
                solo_labs = [lab for fi, lab in det_by_tid_cache.get(tid, ()) if a <= fi <= b]
                if solo_labs:
                    solo_pred = Counter(solo_labs).most_common(1)[0][0]
                    if solo_pred in ("ref", "not_on_ice"):
                        continue
                    if (
                        not blind
                        and team_side in ("home", "away")
                        and solo_pred in ("home", "away")
                        and solo_pred != team_side
                    ):
                        allow_white_pad = False
                        if goalie_ids and str(pid) in goalie_ids and home_defending_side in ("left", "right"):
                            def_side = _defending_side_for_team(team_side, home_defending_side)
                            solo_preview_g = {"frames": [f for f in tr_frames if a <= int(f["frame_index"]) <= b]}
                            allow_white_pad = _is_in_defending_crease(solo_preview_g, def_side, strict_unnamed=False)
                        if not allow_white_pad:
                            continue
                if goalie_ids and str(pid) in goalie_ids:
                    solo_preview = {"frames": [f for f in tr_frames if a <= int(f["frame_index"]) <= b]}
                    if not _goalie_track_plausible(solo_preview, team_side, home_defending_side):
                        continue
                qualifying.append((a, b, m_solo))
            if not qualifying:
                continue
            cuts_raw: set[int] = set()
            for a, b, _ms in qualifying:
                if a > span[0]:
                    cuts_raw.add(a)
                if b < span[1]:
                    cuts_raw.add(b + 1)
            cuts = sorted(c for c in cuts_raw if span[0] < c <= span[1])
            if not cuts:
                continue
            if det_by_tid_cache is None:
                det_by_tid_cache = _det_label_seq_map(tracks_payload)
            pieces, next_tid = _apply_track_cuts(
                tracks_payload,
                tr,
                cuts,
                next_tid,
                det_by_tid_cache.get(tid, []),
                sync_splits=cfg.sync_split_track_ids,
            )
            if not pieces:
                continue
            split_replacements[tid] = pieces
            blocked_best.pop(tid, None)
            track_by_id.pop(tid, None)
            track_span.pop(tid, None)
            track_pos.pop(tid, None)
            clf_by_track.pop(tid, None)
            for pc in pieces:
                pc_tid = int(pc["track_id"])
                pc_lo = int(pc["frames"][0]["frame_index"])
                pc_hi = int(pc["frames"][-1]["frame_index"])
                track_by_id[pc_tid] = pc
                track_span[pc_tid] = (pc_lo, pc_hi)
                track_pos[pc_tid] = {
                    int(f["frame_index"]): (f["x_in"], f["y_in"])
                    for f in pc["frames"]
                    if "x_in" in f and not f.get("interpolated")
                }
                pc_clf = pc.get("clf") or {}
                clf_by_track[pc_tid] = pc_clf
                if pc.get("camera_persistence") or pc_clf.get("pred") in ("ref", "not_on_ice"):
                    veto_tracks.add(pc_tid)
                    continue
                matched_solo = next((ms for a, b, ms in qualifying if pc_lo >= a and pc_hi <= b), None)
                if matched_solo is None:
                    continue
                if any(s <= pc_hi and pc_lo <= e for s, e, _ in player_spans[pid]):
                    continue  # belt-and-suspenders: strictly zero overlap invariant
                if _team_conflict(pc_tid, team_side, pid=pid):
                    continue
                if goalie_ids and str(pid) in goalie_ids and not _goalie_track_plausible(pc, team_side, home_defending_side):
                    continue
                pid_, sweater, name, t_side = matched_solo["meta"]
                assigned_track.add(pc_tid)
                player_spans[pid].append((pc_lo, pc_hi, pc_tid))
                by_id[pc_tid] = {
                    "player_id": pid_,
                    "sweater": sweater,
                    "name": name,
                    "team_side": t_side,
                    "assign_confidence": round(matched_solo["conf"], 3),
                    "join_frames": matched_solo["n"],
                    "join_coverage": round(matched_solo["cov"], 3),
                    "join_purity": round(matched_solo["pur"], 3),
                }
                labelled += 1

        if split_replacements:
            rebuilt_tracks: list[dict] = []
            for orig_tr in tracks_payload["tracks"]:
                repl = split_replacements.get(int(orig_tr["track_id"]))
                if repl is not None:
                    rebuilt_tracks.extend(repl)
                else:
                    rebuilt_tracks.append(orig_tr)
            tracks_payload["tracks"] = rebuilt_tracks
            tracks_payload["n_tracks"] = len(rebuilt_tracks)
            if cfg.sync_split_track_ids:
                prune_untracked_frame_players(tracks_payload)

    # Inheritance post-pass: position continuity across a died-track boundary.
    use_s3_id_guard = stage3_id_continuity_guard_enabled()
    raw_by_track_inh: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    if use_s3_id_guard and cfg.inherit_gap_sec > 0:
        for (r_tid, r_pid), r_m in raw.items():
            raw_by_track_inh[int(r_tid)].append((int(r_pid), r_m))

    if cfg.inherit_gap_sec > 0:
        ends = []  # (t_end, fi_end, x, y, pid, identity)
        for tr in tracks_payload["tracks"]:
            ident = by_id.get(tr["track_id"])
            if ident is None:
                continue
            reals = [f for f in tr["frames"] if not f.get("interpolated") and "x_in" in f]
            if reals:
                f1 = reals[-1]
                t1 = float(f1.get("video_time_sec", f1["frame_index"] / fps))
                ends.append((t1, int(f1["frame_index"]), float(f1["x_in"]), float(f1["y_in"]), ident["player_id"], ident))
        clf_by = {tr["track_id"]: (tr.get("clf") or {}).get("pred") for tr in tracks_payload["tracks"]}
        for tr in tracks_payload["tracks"]:
            tid = tr["track_id"]
            if by_id.get(tid) is not None or tid in veto_tracks or tid in assigned_track:
                continue
            reals = [f for f in tr["frames"] if not f.get("interpolated") and "x_in" in f]
            if not reals:
                continue
            f0 = reals[0]
            t0 = float(f0.get("video_time_sec", f0["frame_index"] / fps))
            span = track_span.get(tid)
            my_team = None if blind else clf_by.get(tid)
            best_fwd: tuple[float, float, int, dict] | None = None
            for t1, _fi1, x1, y1, pid, ident in ends:
                dt = t0 - t1
                if not (0.0 <= dt <= cfg.inherit_gap_sec):
                    continue
                dist = float(np.hypot(float(f0["x_in"]) - x1, float(f0["y_in"]) - y1))
                if dist > cfg.inherit_dist_in:
                    continue
                their_team = ident.get("team_side")
                if my_team in ("home", "away") and their_team in ("home", "away") and my_team != their_team:
                    continue
                is_goalie_donor = bool((goalie_ids and str(pid) in goalie_ids) or ident.get("is_goalie"))
                if goalie_ids and str(pid) in goalie_ids and not _goalie_track_plausible(tr, their_team, home_defending_side):
                    continue
                if use_shift_join and shift_clk is not None:
                    t_r0 = float(reals[0].get("video_time_sec", reals[0]["frame_index"] / fps))
                    t_r1 = float(reals[-1].get("video_time_sec", reals[-1]["frame_index"] / fps))
                    st_inh = _span_shift_outside(shifts, int(pid), shift_clk, t_r0, t_r1)
                    if st_inh is not None and st_inh[1] >= 2.0 and st_inh[2] >= 4.0:
                        continue
                if use_s3_id_guard and not is_goalie_donor:
                    # Defending skaters crossing in front of a crease goalie frequently
                    # inject same-team votes onto an obscured goalie track, so plausible
                    # crease goalies are exempt from this skater contradiction veto.
                    tid_votes = raw_by_track_inh.get(int(tid), ())
                    if tid_votes:
                        same_v = sum(m_v["n"] for p_v, m_v in tid_votes if p_v == int(pid))
                        other_same_team_hi = sum(
                            m_v["n"]
                            for p_v, m_v in tid_votes
                            if p_v != int(pid)
                            and m_v["conf"] >= 0.80
                            and (their_team not in ("home", "away") or m_v["meta"][3] == their_team)
                        )
                        if same_v == 0 and other_same_team_hi >= 10:
                            continue
                if span is not None:
                    inherit_blocked = False
                    for s, e, owner_tid in player_spans[pid]:
                        ov_lo, ov_hi = max(span[0], s), min(span[1], e)
                        ov = ov_hi - ov_lo + 1
                        if ov <= 0:
                            continue
                        if ov > tol_frames or not _handoff_ok(tid, owner_tid, ov_lo, ov_hi):
                            inherit_blocked = True
                            break
                    if inherit_blocked:
                        continue  # that player already owns an overlapping/far track
                if not use_s3_id_guard:
                    by_id[tid] = dict(ident, inherited=True, join_frames=0, join_coverage=None, join_purity=None)
                    player_spans[pid].append((span[0], span[1], tid))
                    assigned_track.add(tid)
                    labelled += 1
                    break
                cand_key = (dist, dt)
                if best_fwd is None or cand_key < (best_fwd[0], best_fwd[1]):
                    best_fwd = (dist, dt, pid, ident)
            if use_s3_id_guard and best_fwd is not None and span is not None:
                _d_best, _dt_best, pid_best, ident_best = best_fwd
                by_id[tid] = dict(ident_best, inherited=True, join_frames=0, join_coverage=None, join_purity=None)
                player_spans[pid_best].append((span[0], span[1], tid))
                assigned_track.add(tid)
                labelled += 1

        # Strict adjacent-boundary backward inheritance (unnamed prefix immediately
        # preceding a named continuation of the same skater: dt <= 0.12 s,
        # dist <= 20 in, zero-overlap exclusivity).
        if use_s3_id_guard:
            starts = []  # (t_start, fi_start, x, y, pid, identity)
            for tr in tracks_payload["tracks"]:
                ident = by_id.get(tr["track_id"])
                if ident is None:
                    continue
                reals = [f for f in tr["frames"] if not f.get("interpolated") and "x_in" in f]
                if reals:
                    f0_s = reals[0]
                    t0_s = float(f0_s.get("video_time_sec", f0_s["frame_index"] / fps))
                    starts.append(
                        (t0_s, int(f0_s["frame_index"]), float(f0_s["x_in"]), float(f0_s["y_in"]), ident["player_id"], ident)
                    )
            for tr in tracks_payload["tracks"]:
                tid = tr["track_id"]
                if by_id.get(tid) is not None or tid in veto_tracks or tid in assigned_track:
                    continue
                span = track_span.get(tid)
                if span is None:
                    continue
                reals = [f for f in tr["frames"] if not f.get("interpolated") and "x_in" in f]
                if not reals:
                    continue
                f_end = reals[-1]
                t_end = float(f_end.get("video_time_sec", f_end["frame_index"] / fps))
                xe, ye = float(f_end["x_in"]), float(f_end["y_in"])
                my_team = None if blind else clf_by.get(tid)
                tid_votes = raw_by_track_inh.get(int(tid), ())
                best_bwd: tuple[float, float, int, dict] | None = None
                for t_s, _fi_s, xs, ys, pid, ident in starts:
                    dt = t_s - t_end
                    if not (0.0 <= dt <= 0.12):
                        continue
                    dist = float(np.hypot(xs - xe, ys - ye))
                    if dist > 20.0:
                        continue
                    their_team = ident.get("team_side")
                    if my_team in ("home", "away") and their_team in ("home", "away") and my_team != their_team:
                        continue
                    is_goalie_bwd = bool((goalie_ids and str(pid) in goalie_ids) or ident.get("is_goalie"))
                    if goalie_ids and str(pid) in goalie_ids and not _goalie_track_plausible(tr, their_team, home_defending_side):
                        continue
                    if use_shift_join and shift_clk is not None:
                        t_r0 = float(reals[0].get("video_time_sec", reals[0]["frame_index"] / fps))
                        t_r1 = float(reals[-1].get("video_time_sec", reals[-1]["frame_index"] / fps))
                        st_inh_b = _span_shift_outside(shifts, int(pid), shift_clk, t_r0, t_r1)
                        if st_inh_b is not None and st_inh_b[1] >= 2.0 and st_inh_b[2] >= 4.0:
                            continue
                    # Strict zero-overlap exclusivity: never introduce a duplicate player.
                    if any(s <= span[1] and span[0] <= e for s, e, _ in player_spans[pid]):
                        continue
                    if tid_votes and not is_goalie_bwd:
                        same_v = sum(m_v["n"] for p_v, m_v in tid_votes if p_v == int(pid))
                        other_same_team = sum(
                            m_v["n"]
                            for p_v, m_v in tid_votes
                            if p_v != int(pid)
                            and (their_team not in ("home", "away") or m_v["meta"][3] == their_team)
                        )
                        if same_v == 0 and other_same_team >= 3:
                            continue
                    cand_key = (dist, dt)
                    if best_bwd is None or cand_key < (best_bwd[0], best_bwd[1]):
                        best_bwd = (dist, dt, pid, ident)
                if best_bwd is not None:
                    _d_b, _dt_b, pid_b, ident_b = best_bwd
                    by_id[tid] = dict(
                        ident_b,
                        inherited=True,
                        inherited_direction="backward",
                        join_frames=0,
                        join_coverage=None,
                        join_purity=None,
                    )
                    player_spans[pid_b].append((span[0], span[1], tid))
                    assigned_track.add(tid)
                    labelled += 1

    if use_shift_join and shift_clk is not None and collapsed_sides and roster is not None:
        labelled += _recover_collapsed_team_tracks(
            tracks_payload,
            identity_seg,
            roster,
            shifts,
            shift_clk,
            identity_width=identity_width,
            iou_thresh=cfg.iou,
            goalie_ids=goalie_ids,
            home_defending_side=home_defending_side,
            collapsed_sides=collapsed_sides,
            ps_bias=ps_bias or {},
            by_id=by_id,
            player_spans=player_spans,
            assigned_track=assigned_track,
            veto_tracks=veto_tracks,
            clf_by_track=clf_by_track,
        )

    for tr in tracks_payload["tracks"]:
        tr["identity"] = by_id.get(tr["track_id"])
        if tr["identity"] is None and tr["track_id"] in blocked_best:
            tr["identity_blocked"] = blocked_best[tr["track_id"]]
        else:
            tr.pop("identity_blocked", None)
    if blind:
        tracks_payload.setdefault("team_label_check", {"verdict": "blind"})["tracks_unknown"] = label_teams_from_names(
            tracks_payload)
    else:
        _reconcile_named_track_teams(tracks_payload)
    tracks_payload["tracks_identified"] = labelled
    return tracks_payload


def label_teams_from_names(tracks_payload: dict) -> int:
    """Blind colour labels (team_label_verdict "blind"): a named track takes
    its player's team; an unnamed player track's home/away becomes "unknown",
    so team consumers (possession, entry typing) skip it rather than credit a
    coin flip. Also neutralizes raw ``home``/``away`` labels on untracked
    detections (``track_id is None``) and syncs tracked detection labels.
    Ref / not-on-ice / camera_persistence verdicts are preserved.
    Returns the unknown-track count."""
    unknown = 0
    track_team: dict[int, str] = {}
    for tr in tracks_payload["tracks"]:
        clf = tr.get("clf") or {}
        if tr.get("camera_persistence") or clf.get("pred") in ("ref", "not_on_ice"):
            _sync_track_team_from_clf(tr)
            if tr.get("track_id") is not None:
                track_team[int(tr["track_id"])] = str(tr.get("team") or "")
            continue
        side = (tr.get("identity") or {}).get("team_side")
        if side in _SWAP_SIDE:
            tr["team"] = side
            if clf.get("pred") in _SWAP_SIDE:
                clf["pred"] = side
        elif tr.get("team") in _SWAP_SIDE or clf.get("pred") in _SWAP_SIDE:
            tr["team"] = "unknown"
            if clf.get("pred") in _SWAP_SIDE:
                clf["pred"] = "unknown"
            unknown += 1
        if tr.get("track_id") is not None:
            track_team[int(tr["track_id"])] = str(tr.get("team") or "")

    for frame in tracks_payload.get("frames") or ():
        for p in frame.get("players") or ():
            tid = p.get("track_id")
            if tid is None:
                if p.get("clf") in _SWAP_SIDE:
                    p["clf"] = "unknown"
                if p.get("team") in _SWAP_SIDE:
                    p["team"] = "unknown"
            else:
                tt = track_team.get(int(tid))
                if tt in ("home", "away", "unknown"):
                    if p.get("clf") in _SWAP_SIDE:
                        p["clf"] = tt
                    if p.get("team") in _SWAP_SIDE:
                        p["team"] = tt
    return unknown


# --- P3: label-free persistence camera veto -----------------------------------
# A broadcast camera is a FIXED physical object: it produces a stationary rink
# track at the SAME (x,y) across many play segments, while a player never recurs
# at one exact spot across plays. So a stationary track whose rink cell also holds
# stationary tracks in >= PERSIST_MIN_SEGMENTS other segments is a camera. This is
# a model-free complement to the crop-net camera class: it needs no
# labels and catches cameras the net might miss (e.g. merged with a passing
# player). The crease/goal zones are excluded by geometry so a stationary goalie
# is never vetoed.
PERSIST_GRID_IN = 80.0
PERSIST_MIN_SEGMENTS = 3
PERSIST_STATIONARY_SPREAD_IN = 25.0  # rink-position std below this = fixed object
PERSIST_MIN_FRAMES = 15
PERSIST_CREASE_X = (300.0, 2100.0)  # exclude x_in outside this (goalie creases)
PERSIST_INTERIOR_Y = (60.0, 960.0)  # exclude interior ice (fixed cameras sit along the boards)
PERSIST_PLAYER_MIN_PROB = 0.70  # never veto a track confidently classified as home/away


def _track_rink_summary(track: dict) -> tuple[float, float, float, int] | None:
    """(median x_in, median y_in, position spread, n) over a track's real frames."""
    xs, ys = [], []
    for f in track.get("frames", []):
        if f.get("interpolated") or "x_in" not in f:
            continue
        xs.append(float(f["x_in"]))
        ys.append(float(f["y_in"]))
    if len(xs) < PERSIST_MIN_FRAMES:
        return None
    ax, ay = np.asarray(xs), np.asarray(ys)
    spread = float(np.hypot(ax.std(), ay.std()))
    return float(np.median(ax)), float(np.median(ay)), spread, len(xs)


def _is_confident_player_clf(track: dict) -> bool:
    clf = track.get("clf") or {}
    pred = clf.get("pred")
    probs = clf.get("probs") or []
    if pred not in ("home", "away") or len(probs) < 2:
        return False
    idx = 0 if pred == "home" else 1
    return float(probs[idx]) >= PERSIST_PLAYER_MIN_PROB


def persistence_camera_veto(results: dict[str, dict]) -> int:
    """Flag stationary perimeter tracks that recur at one spot across segments as
    cameras (``track['camera_persistence'] = True``). Mutates ``results``."""
    cell_segments: dict[tuple[int, int], set[str]] = defaultdict(set)
    cell_tracks: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
    for seg_id, payload in results.items():
        for tr in payload.get("tracks", []):
            if _is_confident_player_clf(tr):
                continue  # confident home/away player -> never a fixed broadcast camera
            summ = _track_rink_summary(tr)
            if summ is None:
                continue
            mx, my, spread, _ = summ
            if spread > PERSIST_STATIONARY_SPREAD_IN:
                continue  # moving -> a player, not a fixed object
            if not (PERSIST_CREASE_X[0] <= mx <= PERSIST_CREASE_X[1]):
                continue  # goalie crease / behind the net -> never veto
            if PERSIST_INTERIOR_Y[0] <= my <= PERSIST_INTERIOR_Y[1]:
                continue  # interior ice -> faceoff/slot/blue-line skater, not a boards camera
            cell = (round(mx / PERSIST_GRID_IN), round(my / PERSIST_GRID_IN))
            cell_segments[cell].add(seg_id)
            cell_tracks[cell].append((seg_id, tr["track_id"]))
    camera_cells = {c for c, segs in cell_segments.items() if len(segs) >= PERSIST_MIN_SEGMENTS}
    by_seg: dict[str, set[int]] = defaultdict(set)
    for cell in camera_cells:
        for seg_id, tid in cell_tracks[cell]:
            by_seg[seg_id].add(tid)
    vetoed = 0
    for seg_id, tids in by_seg.items():
        for tr in results[seg_id].get("tracks", []):
            if tr["track_id"] in tids:
                tr["camera_persistence"] = True
                _sync_track_team_from_clf(tr)
                vetoed += 1
    return vetoed


# --- standalone-classifier veto over rink tracks --------------
# The identity crop veto runs on the identity pipeline's detections; the join uses
# a SEPARATE detection set (the camera solve), so a real player's id can still leak
# onto a staffer/camera rink track. Run npclf_v1 on those camera detections BEFORE
# physical association: not-on-ice boxes disappear, home/away/ref hints protect
# team-aware tracking, and cached probabilities later supply the track-level veto.
CLF_TRACK_SAMPLES = 8
CLF_TRACK_MARGIN = 0.15
CLF_DECODE_BATCH_FRAMES = 32
CLF_INFER_BATCH = 256
CLF_PIPELINE_QUEUE_DEPTH = 2
CLF_VIDEO_DECODE_THREADS = 8

# Promoted 2026-12-12 (Tier A auto-promote): shared VideoCapture reuse,
# multi-threaded uint8 letterbox prep, GPU normalization, fixed-size CUDA batch
# padding, and hardware-aware autocast across CUDA & Apple Silicon MPS
# (HOCKEYVISION_FAST_NPCLF=0 rolls back).
DEFAULT_FAST_NPCLF = True
_FAST_NPCLF_ENV = "HOCKEYVISION_FAST_NPCLF"

# Promoted 2026-12-14 (Tier A auto-promote, Fleet Multiplier Part 5;
# HOCKEYVISION_FAST_NPCLF_DECODE=0 and HOCKEYVISION_FAST_STAGE3_CPU=0 roll back
# bit-identically). Full-game-only exempt for production_goal_run.
DEFAULT_FAST_NPCLF_DECODE = True
_FAST_NPCLF_DECODE_ENV = "HOCKEYVISION_FAST_NPCLF_DECODE"
DEFAULT_FAST_STAGE3_CPU = True
_FAST_STAGE3_CPU_ENV = "HOCKEYVISION_FAST_STAGE3_CPU"
CLF_PARALLEL_MIN_SPAN = 1200
CLF_PARALLEL_MIN_FRAMES = 300
CLF_PARALLEL_MAX_WORKERS = 4
CLF_PARALLEL_SEEK_GAP = 180
CLF_PARALLEL_DECODE_THREADS = 4


def fast_npclf_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Stage 3 npclf fast path is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_NPCLF_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_NPCLF)


def fast_npclf_decode_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether parallel chunked Stage-3 npclf video decode is active."""
    if explicit is not None:
        return bool(explicit)
    if not fast_npclf_enabled():
        return False
    raw = os.environ.get(_FAST_NPCLF_DECODE_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_NPCLF_DECODE)


def fast_stage3_cpu_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether Stage-3 CPU optimizations (zero-deepcopy graph & parallel tracking/post) are active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_STAGE3_CPU_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_STAGE3_CPU)


def _open_npclf_video(video_path: str | Path, *, n_threads: int = CLF_VIDEO_DECODE_THREADS):
    """Open FFmpeg with a bounded decoder pool instead of its core-count default."""
    if hasattr(cv2, "CAP_PROP_N_THREADS") and hasattr(cv2, "CAP_FFMPEG"):
        cap = cv2.VideoCapture(
            str(video_path),
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_N_THREADS, int(n_threads)],
        )
        if cap.isOpened():
            return cap
        cap.release()
    cap = cv2.VideoCapture(str(video_path))
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        cap.set(cv2.CAP_PROP_N_THREADS, float(n_threads))
    return cap


@lru_cache(maxsize=1)
def _npclf_preprocess_executor() -> ThreadPoolExecutor:
    """One reusable torch-preprocessing thread for the lifetime of the process.

    On Windows, entering torch CPU ops from a new short-lived thread can retain
    that thread's OpenMP team. Reusing one owner prevents a per-segment thread
    fan-out while preserving the exact historical ``torch.stack`` operation.
    """
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="npclf-preprocess")


def _cached_npclf_probs(player: dict, n_classes: int) -> np.ndarray | None:
    raw = player.get("player_type_probs")
    if player.get("player_type_source") != "npclf_v1" or raw is None:
        return None
    probs = np.asarray(raw, dtype=np.float32)
    if probs.shape != (n_classes,) or not np.isfinite(probs).all():
        return None
    return probs


def _classify_rink_detections_serial(payload: dict, clf, device: str, *, jersey_desc_store=None) -> None:
    """Run production npclf_v1 once over every payload detection.

    This seam intentionally precedes physical tracking: home/away/ref hints
    drive its team-aware split/stitch guards. Full probabilities are retained
    so track-level pooling never decodes the video or runs the model again.
    Mutates ``payload``.
    """
    from deephockeyvision.identity.nonplayer_clf import CLASSES, predict_crops

    if jersey_desc_store is not None:
        from deephockeyvision.tracking.blind_jersey_color import crop_upper_torso, resize_torso_patch

    size = tuple(int(v) for v in payload["frame_size"])
    frames = []
    for frame in payload["frames"]:
        missing = []
        for player in frame.get("players", []):
            probs = _cached_npclf_probs(player, len(CLASSES))
            if probs is None:
                missing.append(player)
                continue
            index = int(probs.argmax())
            label = CLASSES[index]
            player["clf"] = label
            player["team"] = "not_on_rink" if label == "not_on_ice" else label
            player["team_conf"] = float(probs[index])
        if missing:
            frames.append((frame, missing))
    if not frames:
        return
    cap = _open_npclf_video(payload.get("video_path"))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"npclf_v1 could not open video: {payload.get('video_path')}")
    # Sequential grab-forward over the payload frames (random m3u8 seeks are slow).
    order = sorted(range(len(frames)), key=lambda i: frames[i][0]["frame_index"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[order[0]][0]["frame_index"]))
    index = int(frames[order[0]][0]["frame_index"])
    want = {int(frames[i][0]["frame_index"]): frames[i] for i in order}
    last = int(frames[order[-1]][0]["frame_index"])
    pending: list[tuple[dict, np.ndarray]] = []
    pending_jplayers: list[dict] = []
    pending_jpatches: list[np.ndarray] = []
    decoded_since_flush = 0

    def _flush() -> None:
        if not pending:
            return
        probs = predict_crops(clf, [crop for _player, crop in pending], device)
        for (player, _crop), pr in zip(pending, probs):
            class_index = int(pr.argmax())
            label = CLASSES[class_index]
            player["clf"] = label
            player["team"] = "not_on_rink" if label == "not_on_ice" else label
            player["team_conf"] = float(pr[class_index])
            player["player_type_source"] = "npclf_v1"
            player["player_type_probs"] = [float(x) for x in pr]
        pending.clear()
        if jersey_desc_store is not None and pending_jplayers:
            jersey_desc_store.add_batch(pending_jplayers, pending_jpatches)
            pending_jplayers.clear()
            pending_jpatches.clear()

    while index <= last:
        item = want.get(index)
        if item is None:
            if not cap.grab():
                break
            index += 1
            continue
        _frame, missing = item
        ok, img = cap.read()
        if not ok:
            break
        if (img.shape[1], img.shape[0]) != size:
            img = cv2.resize(img, size)
        h, w = img.shape[:2]
        for p in missing:
            x1, y1, x2, y2 = p["bbox"]
            mx, my = (x2 - x1) * CLF_TRACK_MARGIN, (y2 - y1) * CLF_TRACK_MARGIN
            crop = img[max(0, int(y1 - my)): min(h, int(y2 + my)), max(0, int(x1 - mx)): min(w, int(x2 + mx))]
            if crop.size:
                pending.append((p, crop))
            if jersey_desc_store is not None:
                torso = crop_upper_torso(img, p["bbox"])
                small = resize_torso_patch(torso, patch_size=jersey_desc_store.patch_size) if torso is not None else None
                if small is not None:
                    pending_jplayers.append(p)
                    pending_jpatches.append(small)
        decoded_since_flush += 1
        if decoded_since_flush >= CLF_DECODE_BATCH_FRAMES:
            _flush()
            decoded_since_flush = 0
        index += 1
    _flush()
    cap.release()
    unclassified = sum(
        1
        for frame in payload["frames"]
        for player in frame.get("players", [])
        if _cached_npclf_probs(player, len(CLASSES)) is None
    )
    if unclassified:
        raise RuntimeError(f"npclf_v1 left {unclassified} camera detections unclassified")


def _pipeline_put(out: queue.Queue, value, stop: threading.Event) -> bool:
    while not stop.is_set():
        try:
            out.put(value, timeout=0.25)
            return True
        except queue.Full:
            continue
    return False


def _classify_rink_detections_parallel_decode(
    payload: dict,
    frames: list[tuple[dict, list[dict]]],
    cached: int,
    clf,
    device: str,
    *,
    started: float,
    size: tuple[int, int],
    jersey_desc_store=None,
    shared_cap_pos: list[int] | None = None,
    min_parallel_span: int = CLF_PARALLEL_MIN_SPAN,
    max_workers: int = CLF_PARALLEL_MAX_WORKERS,
) -> dict | None:
    """Parallel chunked VideoCapture decode + in-worker letterbox -> single GPU consumer.

    Returns a stats dict on complete verified classification, or ``None`` if any
    worker encounters an open failure or frame-index seek mismatch (signalling
    the caller to fail closed onto sequential pipelined decode for any remaining
    unclassified detections).
    """
    from deephockeyvision.identity.nonplayer_clf import (
        CLASSES,
        letterbox,
        predict_u8_batch,
    )

    if jersey_desc_store is not None:
        from deephockeyvision.tracking.blind_jersey_color import crop_upper_torso, resize_torso_patch

    vpath_str = str(payload.get("video_path") or "")
    ordered_frames = sorted(frames, key=lambda pair: int(pair[0]["frame_index"]))
    first_all = int(ordered_frames[0][0]["frame_index"])
    last_all = int(ordered_frames[-1][0]["frame_index"])
    span = last_all - first_all + 1

    n_workers = min(max_workers, max(2, span // max(1, int(min_parallel_span))))
    chunk_sz = (len(ordered_frames) + n_workers - 1) // n_workers
    chunks = [
        ordered_frames[i : i + chunk_sz]
        for i in range(0, len(ordered_frames), chunk_sz)
    ]
    n_workers = len(chunks)
    if n_workers < 2:
        return None

    threads_per_cap = CLF_PARALLEL_DECODE_THREADS
    prepared: queue.Queue = queue.Queue(maxsize=max(4, n_workers * 2))
    stop = threading.Event()
    fallback_ev = threading.Event()
    err_holder: list[str] = []
    err_lock = threading.Lock()
    worker_stats: list[tuple[int, float, float]] = []

    def _put_done(payload_tuple: tuple) -> None:
        while True:
            try:
                prepared.put(payload_tuple, timeout=0.25)
                return
            except queue.Full:
                if stop.is_set():
                    try:
                        prepared.get_nowait()
                    except queue.Empty:
                        pass

    def _decode_chunk(chunk_frames: list[tuple[dict, list[dict]]]) -> None:
        t_chunk_start = time.perf_counter()
        prep_s = 0.0
        decoded_frames = 0
        wcap = _open_npclf_video(vpath_str, n_threads=threads_per_cap)
        try:
            if not wcap.isOpened():
                fallback_ev.set()
                stop.set()
                return
            first_fi = int(chunk_frames[0][0]["frame_index"])
            wcap.set(cv2.CAP_PROP_POS_FRAMES, float(first_fi))
            index = first_fi

            batch_players: list[dict] = []
            batch_lbox: list[np.ndarray] = []
            batch_jplayers: list[dict] = []
            batch_jpatches: list[np.ndarray] = []

            def _emit_batch() -> bool:
                nonlocal batch_players, batch_lbox, batch_jplayers, batch_jpatches, prep_s
                if not batch_lbox:
                    return True
                t_s = time.perf_counter()
                arr_u8 = np.stack(batch_lbox, axis=0)
                prep_s += time.perf_counter() - t_s
                item = (
                    "batch_u8",
                    batch_players,
                    arr_u8,
                    batch_jplayers,
                    batch_jpatches,
                )
                batch_players = []
                batch_lbox = []
                batch_jplayers = []
                batch_jpatches = []
                return _pipeline_put(prepared, item, stop)

            for frame_dict, missing in chunk_frames:
                if stop.is_set():
                    return
                target_fi = int(frame_dict["frame_index"])
                if target_fi - index > CLF_PARALLEL_SEEK_GAP:
                    wcap.set(cv2.CAP_PROP_POS_FRAMES, float(target_fi))
                    index = target_fi
                while index < target_fi and not stop.is_set():
                    if not wcap.grab():
                        fallback_ev.set()
                        stop.set()
                        return
                    decoded_frames += 1
                    index += 1
                if stop.is_set():
                    return
                ok, img = wcap.read()
                if not ok or img is None:
                    fallback_ev.set()
                    stop.set()
                    return
                actual = int(round(wcap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
                if actual != index:
                    fallback_ev.set()
                    stop.set()
                    return
                decoded_frames += 1
                index += 1
                if (img.shape[1], img.shape[0]) != size:
                    img = cv2.resize(img, size)
                height, width = img.shape[:2]
                t_p0 = time.perf_counter()
                for player in missing:
                    x1, y1, x2, y2 = player["bbox"]
                    mx, my = (x2 - x1) * CLF_TRACK_MARGIN, (y2 - y1) * CLF_TRACK_MARGIN
                    crop = img[
                        max(0, int(y1 - my)) : min(height, int(y2 + my)),
                        max(0, int(x1 - mx)) : min(width, int(x2 + mx)),
                    ]
                    if crop.size:
                        batch_players.append(player)
                        batch_lbox.append(letterbox(crop))
                        if jersey_desc_store is not None:
                            torso = crop_upper_torso(img, player["bbox"])
                            if torso is not None:
                                batch_jplayers.append(player)
                                batch_jpatches.append(
                                    resize_torso_patch(torso, patch_size=jersey_desc_store.patch_size)
                                )
                        if len(batch_lbox) >= CLF_INFER_BATCH:
                            prep_s += time.perf_counter() - t_p0
                            if not _emit_batch():
                                return
                            t_p0 = time.perf_counter()
                prep_s += time.perf_counter() - t_p0

            _emit_batch()
        except BaseException as exc:  # noqa: BLE001
            with err_lock:
                err_holder.append(f"{type(exc).__name__}: {exc}")
            stop.set()
        finally:
            wcap.release()
            tot_s = time.perf_counter() - t_chunk_start
            decode_only_s = max(0.0, tot_s - prep_s)
            _put_done(("worker_done", decoded_frames, decode_only_s, prep_s))

    threads = [
        threading.Thread(target=_decode_chunk, args=(ch,), name=f"npclf-pdec-{i}", daemon=True)
        for i, ch in enumerate(chunks)
    ]
    for th in threads:
        th.start()

    classified = 0
    inference_work_s = 0.0
    done_workers = 0
    try:
        while done_workers < n_workers:
            kind, *parts = prepared.get()
            if kind == "worker_done":
                done_workers += 1
                worker_stats.append((int(parts[0]), float(parts[1]), float(parts[2])))
                continue
            if fallback_ev.is_set():
                continue
            players, arr_u8, jplayers, jpatches = parts
            if jersey_desc_store is not None and jplayers:
                jersey_desc_store.add_batch(jplayers, jpatches)
            infer_started = time.perf_counter()
            probs = predict_u8_batch(
                clf, arr_u8, device, pad_batch_size=CLF_INFER_BATCH, fast=True
            )
            inference_work_s += time.perf_counter() - infer_started
            for player, pr in zip(players, probs):
                class_index = int(pr.argmax())
                label = CLASSES[class_index]
                player["clf"] = label
                player["team"] = "not_on_rink" if label == "not_on_ice" else label
                player["team_conf"] = float(pr[class_index])
                player["player_type_source"] = "npclf_v1"
                player["player_type_probs"] = [float(x) for x in pr]
                classified += 1
    finally:
        stop.set()
        for th in threads:
            th.join(timeout=5.0)
        if any(th.is_alive() for th in threads):
            raise RuntimeError("npclf parallel decoder worker did not stop")

    if err_holder:
        raise RuntimeError(err_holder[0])
    if fallback_ev.is_set():
        return None
    if shared_cap_pos is not None and len(shared_cap_pos) > 0:
        shared_cap_pos[0] = -1

    unclassified = sum(
        1
        for frame in payload["frames"]
        for player in frame.get("players", [])
        if _cached_npclf_probs(player, len(CLASSES)) is None
    )
    if unclassified:
        return None
    return {
        "topology": "pipelined",
        "wall_s": time.perf_counter() - started,
        "decoded_video_frames": sum(r[0] for r in worker_stats),
        "classified_crops": classified,
        "cached_crops": cached,
        "decode_work_s": max((r[1] for r in worker_stats), default=0.0),
        "preprocess_work_s": max((r[2] for r in worker_stats), default=0.0),
        "inference_work_s": inference_work_s,
    }


def _classify_rink_detections_pipelined(
    payload: dict,
    clf,
    device: str,
    *,
    jersey_desc_store=None,
    shared_cap=None,
    shared_cap_pos: list[int] | None = None,
    fast_npclf: bool | None = None,
    fast_npclf_decode: bool | None = None,
    _min_parallel_span: int = CLF_PARALLEL_MIN_SPAN,
    _min_parallel_frames: int = CLF_PARALLEL_MIN_FRAMES,
) -> dict:
    """Overlap video decode, crop tensor preparation, and one-owner GPU inference.

    The legacy path performed all three phases serially and stopped the GPU
    while the next 32 requested frames were decoded and letterboxed.  This
    bounded three-stage pipeline preserves those exact 32-frame flushes and
    256-crop inference sub-batches, so it changes execution overlap rather than
    model semantics.  Only small crop copies cross thread boundaries; full
    broadcast frames never accumulate in the queues.
    """
    import torch

    from deephockeyvision.identity.nonplayer_clf import (
        CLASSES,
        build_letterbox_batch_u8,
        letterbox,
        predict_u8_batch,
        to_tensor,
    )

    if jersey_desc_store is not None:
        from deephockeyvision.tracking.blind_jersey_color import crop_upper_torso, resize_torso_patch

    use_fast = fast_npclf_enabled(fast_npclf)
    started = time.perf_counter()
    size = tuple(int(v) for v in payload["frame_size"])
    frames: list[tuple[dict, list[dict]]] = []
    cached = 0
    for frame in payload["frames"]:
        missing = []
        for player in frame.get("players", []):
            probs = _cached_npclf_probs(player, len(CLASSES))
            if probs is None:
                missing.append(player)
                continue
            index = int(probs.argmax())
            label = CLASSES[index]
            player["clf"] = label
            player["team"] = "not_on_rink" if label == "not_on_ice" else label
            player["team_conf"] = float(probs[index])
            cached += 1
        if missing:
            frames.append((frame, missing))
    if not frames:
        return {
            "topology": "pipelined",
            "wall_s": time.perf_counter() - started,
            "decoded_video_frames": 0,
            "classified_crops": 0,
            "cached_crops": cached,
            "decode_work_s": 0.0,
            "preprocess_work_s": 0.0,
            "inference_work_s": 0.0,
        }

    use_par_decode = (
        use_fast
        and fast_npclf_decode_enabled(fast_npclf_decode)
        and len(frames) >= _min_parallel_frames
    )
    if use_par_decode:
        vpath_raw = payload.get("video_path")
        if vpath_raw and Path(vpath_raw).is_file():
            fis_all = [int(f[0]["frame_index"]) for f in frames]
            if (max(fis_all) - min(fis_all) + 1) >= _min_parallel_span:
                par_stats = _classify_rink_detections_parallel_decode(
                    payload,
                    frames,
                    cached,
                    clf,
                    device,
                    started=started,
                    size=size,
                    jersey_desc_store=jersey_desc_store,
                    shared_cap_pos=shared_cap_pos,
                    min_parallel_span=_min_parallel_span,
                )
                if par_stats is not None:
                    return par_stats
                # Fail-closed fallback: classify any remaining unclassified detections sequentially.
                return _classify_rink_detections_pipelined(
                    payload,
                    clf,
                    device,
                    jersey_desc_store=jersey_desc_store,
                    shared_cap=shared_cap,
                    shared_cap_pos=shared_cap_pos,
                    fast_npclf=fast_npclf,
                    fast_npclf_decode=False,
                )

    raw_groups: queue.Queue = queue.Queue(maxsize=CLF_PIPELINE_QUEUE_DEPTH)
    prepared: queue.Queue = queue.Queue(maxsize=CLF_PIPELINE_QUEUE_DEPTH)
    stop = threading.Event()
    thread_stats = {
        "decoded_video_frames": 0,
        "decode_work_s": 0.0,
        "preprocess_work_s": 0.0,
    }

    def decode() -> None:
        decode_started = time.perf_counter()
        own_cap = shared_cap is None
        cap = _open_npclf_video(payload.get("video_path")) if own_cap else shared_cap
        pos = -1 if (own_cap or shared_cap_pos is None or not shared_cap_pos) else int(shared_cap_pos[0])
        try:
            if not cap.isOpened():
                raise RuntimeError(f"npclf_v1 could not open video: {payload.get('video_path')}")
            order = sorted(range(len(frames)), key=lambda i: frames[i][0]["frame_index"])
            first = int(frames[order[0]][0]["frame_index"])
            if pos < 0 or first < pos or (first - pos) > 120:
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                pos = first
            else:
                while pos < first:
                    if not cap.grab():
                        break
                    pos += 1
            index = first
            want = {int(frames[i][0]["frame_index"]): frames[i] for i in order}
            last = int(frames[order[-1]][0]["frame_index"])
            pending: list[tuple[dict, np.ndarray, np.ndarray | None]] = []
            decoded_since_flush = 0

            def flush() -> bool:
                nonlocal pending
                if not pending:
                    return True
                batch = pending
                pending = []
                return _pipeline_put(raw_groups, ("batch", batch), stop)

            while index <= last and not stop.is_set():
                item = want.get(index)
                if item is None:
                    if not cap.grab():
                        break
                    thread_stats["decoded_video_frames"] += 1
                    index += 1
                    pos = index
                    continue
                _frame, missing = item
                ok, img = cap.read()
                if not ok:
                    break
                thread_stats["decoded_video_frames"] += 1
                pos = index + 1
                if (img.shape[1], img.shape[0]) != size:
                    img = cv2.resize(img, size)
                height, width = img.shape[:2]
                for player in missing:
                    x1, y1, x2, y2 = player["bbox"]
                    mx, my = (x2 - x1) * CLF_TRACK_MARGIN, (y2 - y1) * CLF_TRACK_MARGIN
                    crop = img[
                        max(0, int(y1 - my)) : min(height, int(y2 + my)),
                        max(0, int(x1 - mx)) : min(width, int(x2 + mx)),
                    ]
                    if crop.size:
                        small = None
                        if jersey_desc_store is not None:
                            torso = crop_upper_torso(img, player["bbox"])
                            if torso is not None:
                                small = resize_torso_patch(torso, patch_size=jersey_desc_store.patch_size)
                        # A slice retains its entire 1080p parent frame. Copying
                        # the small crop keeps the bounded queue genuinely small.
                        pending.append((player, crop.copy(), small))
                decoded_since_flush += 1
                if decoded_since_flush >= CLF_DECODE_BATCH_FRAMES:
                    if not flush():
                        return
                    decoded_since_flush = 0
                index += 1
            if not flush():
                return
            _pipeline_put(raw_groups, ("done",), stop)
        except BaseException as exc:
            _pipeline_put(raw_groups, ("error", f"{type(exc).__name__}: {exc}"), stop)
        finally:
            if shared_cap_pos is not None and len(shared_cap_pos) > 0:
                shared_cap_pos[0] = pos
            if own_cap:
                cap.release()
            thread_stats["decode_work_s"] = time.perf_counter() - decode_started

    def preprocess() -> None:
        try:
            carry: list[tuple[dict, np.ndarray, np.ndarray | None]] = []

            def _emit_rows_fast(rows: list[tuple[dict, np.ndarray, np.ndarray | None]]) -> bool:
                prep_started = time.perf_counter()
                arr_u8 = build_letterbox_batch_u8([crop for _player, crop, _small in rows], threaded=True)
                if jersey_desc_store is not None:
                    jplayers = [player for player, _crop, small in rows if small is not None]
                    jpatches = [small for _player, _crop, small in rows if small is not None]
                    if jplayers:
                        jersey_desc_store.add_batch(jplayers, jpatches)
                thread_stats["preprocess_work_s"] += time.perf_counter() - prep_started
                return _pipeline_put(
                    prepared,
                    ("batch_u8", [player for player, _crop, _small in rows], arr_u8),
                    stop,
                )

            while not stop.is_set():
                try:
                    kind, *parts = raw_groups.get(timeout=0.25)
                except queue.Empty:
                    continue
                if kind == "error":
                    _pipeline_put(prepared, ("error", parts[0]), stop)
                    return
                if kind == "done":
                    if use_fast and carry:
                        if not _emit_rows_fast(carry):
                            return
                        carry.clear()
                    _pipeline_put(prepared, ("done",), stop)
                    return
                group = parts[0]
                if use_fast:
                    carry.extend(group)
                    while len(carry) >= CLF_INFER_BATCH:
                        rows = carry[:CLF_INFER_BATCH]
                        del carry[:CLF_INFER_BATCH]
                        if not _emit_rows_fast(rows):
                            return
                else:
                    for offset in range(0, len(group), CLF_INFER_BATCH):
                        rows = group[offset : offset + CLF_INFER_BATCH]
                        prep_started = time.perf_counter()
                        tensor = torch.stack(
                            [to_tensor(letterbox(crop)) for _player, crop, _small in rows]
                        )
                        if jersey_desc_store is not None:
                            jplayers = [player for player, _crop, small in rows if small is not None]
                            jpatches = [small for _player, _crop, small in rows if small is not None]
                            if jplayers:
                                jersey_desc_store.add_batch(jplayers, jpatches)
                        thread_stats["preprocess_work_s"] += time.perf_counter() - prep_started
                        if not _pipeline_put(
                            prepared,
                            ("batch", [player for player, _crop, _small in rows], tensor),
                            stop,
                        ):
                            return
        except BaseException as exc:
            _pipeline_put(prepared, ("error", f"{type(exc).__name__}: {exc}"), stop)

    decoder = threading.Thread(target=decode, name="npclf-decode", daemon=True)
    preprocess_future = _npclf_preprocess_executor().submit(preprocess)
    decoder.start()
    classified = 0
    inference_work_s = 0.0
    try:
        while True:
            kind, *parts = prepared.get()
            if kind == "error":
                raise RuntimeError(parts[0])
            if kind == "done":
                break
            players, payload_batch = parts
            infer_started = time.perf_counter()
            if kind == "batch_u8":
                probs = predict_u8_batch(
                    clf, payload_batch, device, pad_batch_size=CLF_INFER_BATCH, fast=True
                )
            else:
                tensor = payload_batch.to(device)
                with torch.no_grad(), torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
                ):
                    probs = clf(tensor).softmax(1).float().cpu().numpy()
            inference_work_s += time.perf_counter() - infer_started
            for player, pr in zip(players, probs):
                class_index = int(pr.argmax())
                label = CLASSES[class_index]
                player["clf"] = label
                player["team"] = "not_on_rink" if label == "not_on_ice" else label
                player["team_conf"] = float(pr[class_index])
                player["player_type_source"] = "npclf_v1"
                player["player_type_probs"] = [float(x) for x in pr]
                classified += 1
    finally:
        stop.set()
        decoder.join(timeout=5.0)
        try:
            preprocess_future.result(timeout=5.0)
        except FutureTimeoutError as exc:
            raise RuntimeError("npclf preprocessing worker did not stop") from exc
        if decoder.is_alive():
            raise RuntimeError("npclf decoder worker did not stop")

    unclassified = sum(
        1
        for frame in payload["frames"]
        for player in frame.get("players", [])
        if _cached_npclf_probs(player, len(CLASSES)) is None
    )
    if unclassified:
        raise RuntimeError(f"npclf_v1 left {unclassified} camera detections unclassified")
    return {
        "topology": "pipelined",
        "wall_s": time.perf_counter() - started,
        "decoded_video_frames": int(thread_stats["decoded_video_frames"]),
        "classified_crops": classified,
        "cached_crops": cached,
        "decode_work_s": float(thread_stats["decode_work_s"]),
        "preprocess_work_s": float(thread_stats["preprocess_work_s"]),
        "inference_work_s": inference_work_s,
    }


def classify_rink_detections(
    payload: dict,
    clf,
    device: str,
    *,
    topology: str = "pipelined",
    jersey_desc_store=None,
    shared_cap=None,
    shared_cap_pos: list[int] | None = None,
    fast_npclf: bool | None = None,
    fast_npclf_decode: bool | None = None,
    _min_parallel_span: int = CLF_PARALLEL_MIN_SPAN,
    _min_parallel_frames: int = CLF_PARALLEL_MIN_FRAMES,
) -> dict:
    """Classify camera detections before association, with a serial A/B escape hatch."""
    if topology == "serial":
        started = time.perf_counter()
        _classify_rink_detections_serial(payload, clf, device, jersey_desc_store=jersey_desc_store)
        return {"topology": "serial", "wall_s": time.perf_counter() - started}
    if topology != "pipelined":
        raise ValueError(f"unknown npclf topology: {topology!r}")
    return _classify_rink_detections_pipelined(
        payload,
        clf,
        device,
        jersey_desc_store=jersey_desc_store,
        shared_cap=shared_cap,
        shared_cap_pos=shared_cap_pos,
        fast_npclf=fast_npclf,
        fast_npclf_decode=fast_npclf_decode,
        _min_parallel_span=_min_parallel_span,
        _min_parallel_frames=_min_parallel_frames,
    )


def filter_not_on_ice_detections(payload: dict) -> int:
    """Drop detections vetoed by npclf_v1 before physical association."""
    removed = 0
    for frame in payload["frames"]:
        players = frame.get("players", [])
        missing = sum(1 for p in players if not p.get("clf"))
        if missing:
            raise RuntimeError(f"cannot filter {missing} detections without npclf_v1 labels")
        kept = [p for p in players if p.get("clf") != "not_on_ice"]
        removed += len(players) - len(kept)
        frame["players"] = kept
    return removed


def pool_rink_track_classifications(payload: dict) -> None:
    """Pool cached per-detection npclf_v1 probabilities onto physical tracks."""
    from deephockeyvision.identity.nonplayer_clf import CLASSES

    per_track: dict[int, list[np.ndarray]] = defaultdict(list)
    for frame in payload["frames"]:
        for player in frame.get("players", []):
            probs = _cached_npclf_probs(player, len(CLASSES))
            if probs is None:
                continue
            player["clf"] = CLASSES[int(probs.argmax())]
            if player.get("track_id") is not None:
                per_track[player["track_id"]].append(probs)
            # The vector is a transient bridge across association, not a
            # production JSON field (full games contain millions of boxes).
            player.pop("player_type_probs", None)
            player.pop("player_type_source", None)
    for tr in payload["tracks"]:
        vecs = per_track.get(tr["track_id"])
        if not vecs:
            continue
        mean = np.mean(vecs, axis=0)
        tr["clf"] = {"pred": CLASSES[int(mean.argmax())], "probs": [round(float(x), 3) for x in mean]}
        _sync_track_team_from_clf(tr)


def classify_rink_tracks(payload: dict, clf, device: str) -> None:
    """Compatibility wrapper: classify detections, then pool per track."""
    classify_rink_detections(payload, clf, device)
    pool_rink_track_classifications(payload)


# --- non-player chimera split (per-detection classifier transitions) -----------
# Track-20 specimen (seg0 f36536): a track SEEDED on the broadcast camera
# (8 dets, clf=not_on_ice) was handed to a player skating past the camera's
# on-ice projected point (193 dets, clf=home/away). No teleport — the speed
# gates rightly pass it — and the pooled verdict is honestly 'home', so the
# track-level veto rightly declines. It is a CHIMERA: mirroring the tracker's
# split_team_chimeras, a sustained per-detection non-player run adjacent to a
# sustained player run means the association crossed objects — split at the
# boundary. The non-player fragment pools to ref/not_on_ice and is vetoed (and,
# being stationary, becomes visible to the persistence veto); the player
# fragment becomes cleanly identifiable.
CHIMERA_MIN_RUN = 6  # dets on each side of a boundary to call a real transition
# home<->away needs a longer run: crossings briefly mislabel overlapping crops
# (matches the tracker's team_split_min_run). A sustained opposing-team head or
# tail of >= TEAM_ASYM_MIN_RUN paired with a >= TEAM_MIN_RUN main body also
# marks a real cross-team switch (e.g. a 6-frame opposing start/tail attached to
# a 40-130 frame track).
TEAM_MIN_RUN = 8
TEAM_ASYM_MIN_RUN = 6
# A team change straight after a blind coast is near-certain to be a different
# object (Demidov's track coasting behind the net then re-acquiring a home
# player 22 frames later) — allow the cut with only a couple of post-gap dets.
# 12 raw frames = 0.2 s: double the tracker's own flicker-bridge allowance, so
# a real 1-2 tick detector flicker never triggers it; a false cut merely costs
# a tiny unnamed fragment (identity re-attaches the main pieces).
COAST_GAP_FRAMES = 12
_PLAYER_LABELS = ("home", "away")
# Label order of identity.nonplayer_clf.CLASSES (hardcoded so the label-frequency
# re-pool below never needs the torch import on the --rejoin path).
_CLF_CLASSES = ("home", "away", "ref", "not_on_ice")


def _det_label_seq(payload: dict, tid: int) -> list[tuple[int, str]]:
    """Ordered (frame_index, per-detection clf label) for one track."""
    out = []
    for f in payload["frames"]:
        for p in f.get("players", []):
            if p.get("track_id") == tid and p.get("clf"):
                out.append((int(f["frame_index"]), p["clf"]))
    return out


def _runs(seq: list[tuple[int, object]], absorb: int = 2) -> list[list]:
    """[(frame, key)] -> [key, count, start_frame, end_frame] runs, absorbing
    <=``absorb``-length noise runs whose neighbours agree."""
    runs: list[list] = []
    for fi, key in seq:
        if runs and runs[-1][0] == key:
            runs[-1][1] += 1
            runs[-1][3] = fi
        else:
            runs.append([key, 1, fi, fi])
    changed = True
    while changed and len(runs) >= 3:
        changed = False
        for i in range(1, len(runs) - 1):
            if runs[i][1] <= absorb and runs[i - 1][0] == runs[i + 1][0] != runs[i][0]:
                runs[i - 1][1] += runs[i][1] + runs[i + 1][1]
                runs[i - 1][3] = runs[i + 1][3]
                del runs[i : i + 2]
                changed = True
                break
    return runs


def _grouped_runs(seq: list[tuple[int, str]]) -> list[list]:
    """Compress to [group, count, start_frame, end_frame] runs — groups are
    ``home`` / ``away`` / ``nonplayer`` (ref+not_on_ice) — absorbing <=2-det
    noise runs whose neighbours agree."""
    return _runs([(fi, lab if lab in _PLAYER_LABELS else "nonplayer") for fi, lab in seq])


REF_END_MAX_DETS = CHIMERA_MIN_RUN - 1
REF_END_MIN_BODY_DETS = CHIMERA_MIN_RUN
REF_END_JUMP_SPEED_IN_S = 350.0
REF_END_JUMP_DIST_IN = 36.0
REF_END_GAP_DIST_IN = 80.0


def trim_nonplayer_end_attachments(payload: dict) -> int:
    """Trim short leading/trailing ref or not-on-ice attachments separated from a skater body by an implausible jump.

    Detaches ``track_id`` and ``source_track_id`` on the trimmed detection rows,
    removes the trimmed frames (and adjacent interpolated ends) from the track,
    and re-pools ``clf`` and ``team`` over the remaining detections. Idempotent.
    """
    from collections import Counter

    fps = float(payload.get("source_fps") or 60.0)
    det_by_tid: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for f in payload.get("frames") or ():
        fi = int(f["frame_index"])
        for p in f.get("players") or ():
            tid = p.get("track_id")
            lab = p.get("clf")
            if tid is not None and lab:
                det_by_tid[int(tid)].append((fi, str(lab)))

    trimmed_tracks = 0
    detach_bounds: dict[int, tuple[int, int]] = {}  # tid -> (first_kept_fi, last_kept_fi)

    def _find_end_cut(seq: list[tuple[int, str]], pos_by_fi: dict[int, dict]) -> int:
        max_k = min(REF_END_MAX_DETS, len(seq) - REF_END_MIN_BODY_DETS)
        best_k = 0
        for k in range(1, max_k + 1):
            prefix = [c for _, c in seq[:k]]
            n_np = sum(c not in _PLAYER_LABELS for c in prefix)
            if k <= 2:
                if n_np != k:
                    continue
            else:
                if n_np < 2 or n_np <= k / 2.0:
                    continue
            body_win = [c for _, c in seq[k : k + 6]]
            if sum(c in _PLAYER_LABELS for c in body_win) < min(4, len(body_win)):
                continue
            rem_players = sum(c in _PLAYER_LABELS for _, c in seq[k:])
            if rem_players < REF_END_MIN_BODY_DETS:
                continue
            fa = pos_by_fi.get(seq[k - 1][0])
            fb = pos_by_fi.get(seq[k][0])
            if fa is None or fb is None:
                continue
            df = abs(seq[k][0] - seq[k - 1][0])
            dt = max(df / fps, 1e-6)
            dist = float(np.hypot(float(fb["x_in"]) - float(fa["x_in"]), float(fb["y_in"]) - float(fa["y_in"])))
            step_spd = dist / dt
            sm_spd = max(float(fa.get("speed_in_s") or 0.0), float(fb.get("speed_in_s") or 0.0))
            if (
                (dist >= REF_END_JUMP_DIST_IN and (step_spd >= REF_END_JUMP_SPEED_IN_S or sm_spd >= REF_END_JUMP_SPEED_IN_S))
                or (df >= COAST_GAP_FRAMES and dist >= REF_END_GAP_DIST_IN)
            ):
                best_k = k
        return best_k

    for tr in payload.get("tracks") or ():
        tid = int(tr["track_id"])
        seq = det_by_tid.get(tid)
        if not seq or len(seq) < REF_END_MIN_BODY_DETS + 1:
            continue
        pos_by_fi = {
            int(f["frame_index"]): f
            for f in tr.get("frames") or ()
            if not f.get("interpolated") and "x_in" in f and "y_in" in f
        }
        if len(pos_by_fi) < REF_END_MIN_BODY_DETS + 1:
            continue
        head_k = _find_end_cut(seq, pos_by_fi)
        rem_seq = seq[head_k:]
        tail_k = _find_end_cut(list(reversed(rem_seq)), pos_by_fi) if len(rem_seq) >= REF_END_MIN_BODY_DETS + 1 else 0
        if head_k == 0 and tail_k == 0:
            continue
        kept_seq = rem_seq[: len(rem_seq) - tail_k] if tail_k else rem_seq
        if not kept_seq:
            continue
        lo_fi, hi_fi = kept_seq[0][0], kept_seq[-1][0]
        frames = [f for f in tr["frames"] if lo_fi <= int(f["frame_index"]) <= hi_fi]
        while frames and frames[0].get("interpolated"):
            frames.pop(0)
        while frames and frames[-1].get("interpolated"):
            frames.pop()
        if not frames:
            continue
        tr["frames"] = frames
        tr["start_frame"] = int(frames[0]["frame_index"])
        tr["end_frame"] = int(frames[-1]["frame_index"])
        labels = [lab for fi, lab in kept_seq if tr["start_frame"] <= fi <= tr["end_frame"]]
        if labels:
            cnt = Counter(labels)
            tr["clf"] = {
                "pred": cnt.most_common(1)[0][0],
                "probs": [round(cnt.get(c, 0) / len(labels), 3) for c in _CLF_CLASSES],
            }
            _sync_track_team_from_clf(tr)
        detach_bounds[tid] = (tr["start_frame"], tr["end_frame"])
        trimmed_tracks += 1

    if detach_bounds:
        for f in payload.get("frames") or ():
            fi = int(f["frame_index"])
            for p in f.get("players") or ():
                tid = p.get("track_id")
                if tid is None:
                    continue
                bounds = detach_bounds.get(int(tid))
                if bounds is not None and not (bounds[0] <= fi <= bounds[1]):
                    p.pop("track_id", None)
                    p.pop("source_track_id", None)
    return trimmed_tracks


def _det_label_seq_map(payload: dict) -> dict[int, list[tuple[int, str]]]:
    """Single-pass ``{track_id: [(frame_index, clf_label), ...]}`` over payload detections."""
    out: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for f in payload.get("frames") or ():
        fi = int(f["frame_index"])
        for p in f.get("players") or ():
            tid = p.get("track_id")
            lab = p.get("clf")
            if tid is not None and lab:
                out[int(tid)].append((fi, str(lab)))
    return out


def _is_smooth_aba_team_flicker_in_payload(
    tid: int,
    run_prev: list,
    run_mid: list,
    run_next: list,
    det_rows_by_tid: dict[int, list[tuple[int, float, float, float, tuple[float, float, float, float]]]],
    dets_by_frame: dict[int, list[tuple[int | None, float, float, tuple[float, float, float, float]]]],
    *,
    max_dt_sec: float = 0.15,
    max_step_in: float = 30.0,
    min_iou: float = 0.30,
    rival_dist_in: float = 30.0,
    rival_iou: float = 0.15,
) -> bool:
    """True when an interior home<->away run in ``split_nonplayer_chimeras`` is a
    smooth unoccluded single-skater classifier flicker (no gap, jump, low-IoU
    step, or nearby competing skater at entry/exit)."""
    lo_fi = int(run_prev[3])
    hi_fi = int(run_next[2])
    rows = [r for r in det_rows_by_tid.get(tid, ()) if lo_fi <= r[0] <= hi_fi]
    if len(rows) < 3:
        return False
    for a, b in zip(rows, rows[1:]):
        dt = b[1] - a[1]
        if dt <= 0.0 or dt > max_dt_sec:
            return False
        if float(np.hypot(b[2] - a[2], b[3] - a[3])) > max_step_in:
            return False
        if _iou(a[4], b[4]) < min_iou:
            return False
    e0_lo, e0_hi = int(run_prev[3]), int(run_mid[2])
    e1_lo, e1_hi = int(run_mid[3]), int(run_next[2])
    for fi, _vt, x, y, bbox in rows:
        if not ((e0_lo <= fi <= e0_hi) or (e1_lo <= fi <= e1_hi)):
            continue
        for other_tid, ox, oy, obbox in dets_by_frame.get(fi, ()):
            if other_tid == tid:
                continue
            if float(np.hypot(ox - x, oy - y)) < rival_dist_in:
                return False
            if _iou(obbox, bbox) >= rival_iou:
                return False
    return True


def split_nonplayer_chimeras(
    payload: dict,
    min_run: int = CHIMERA_MIN_RUN,
    *,
    sync_splits: bool | None = None,
) -> int:
    """Split tracks at sustained transitions of the stored per-detection
    classifier labels. Three cut rules on runs of different groups
    (home / away / nonplayer), including transitions separated by a 1-2 frame
    bridge detection of a third class:

      * player<->nonplayer, both runs >= CHIMERA_MIN_RUN (camera/staffer merges);
      * home<->away, both runs >= TEAM_MIN_RUN (or asymmetric TEAM_ASYM_MIN_RUN vs TEAM_MIN_RUN);
      * any group change right across a >= COAST_GAP_FRAMES interpolated gap,
        with >= min_run on one side and >= 2 on the other.

    First trims short leading/trailing nonplayer jump attachments so they are
    detached cleanly instead of spawning short nonplayer stubs. Mutates
    ``payload``; returns cut + trim count. Idempotent. Works from ``p['clf']``
    label strings, so it also runs on --rejoin with no model/video."""
    from deephockeyvision.tracking.tracker import smooth_split_dup_guard_enabled

    n_cuts = trim_nonplayer_end_attachments(payload)
    det_by_tid = _det_label_seq_map(payload)
    use_smooth_aba = smooth_split_dup_guard_enabled()
    det_rows_by_tid: dict[int, list[tuple[int, float, float, float, tuple[float, float, float, float]]]] | None = None
    dets_by_frame: dict[int, list[tuple[int | None, float, float, tuple[float, float, float, float]]]] | None = None
    next_id = max((t["track_id"] for t in payload.get("tracks", [])), default=-1) + 1
    out_tracks: list[dict] = []

    def _ensure_geom_index() -> None:
        nonlocal det_rows_by_tid, dets_by_frame
        if det_rows_by_tid is not None:
            return
        det_rows_by_tid = defaultdict(list)
        dets_by_frame = defaultdict(list)
        for frame in payload.get("frames") or ():
            fi = frame.get("frame_index")
            vt = frame.get("video_time_sec")
            if fi is None or vt is None:
                continue
            fi_i = int(fi)
            vt_f = float(vt)
            for p in frame.get("players") or ():
                x = p.get("x_in")
                y = p.get("y_in")
                bb = p.get("bbox")
                if x is None or y is None or not bb or len(bb) != 4:
                    continue
                xf, yf = float(x), float(y)
                bf = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
                ptid = p.get("track_id")
                ptid_i = int(ptid) if ptid is not None else None
                if ptid_i is not None:
                    det_rows_by_tid[ptid_i].append((fi_i, vt_f, xf, yf, bf))
                if p.get("clf") not in ("ref", "not_on_ice"):
                    dets_by_frame[fi_i].append((ptid_i, xf, yf, bf))

    def _should_cut_pair(a: list, b: list) -> bool:
        if a[0] == b[0]:
            return False
        need = TEAM_MIN_RUN if "nonplayer" not in (a[0], b[0]) else min_run
        sustained = a[1] >= need and b[1] >= need
        asym_team = (
            "nonplayer" not in (a[0], b[0])
            and min(a[1], b[1]) >= TEAM_ASYM_MIN_RUN
            and max(a[1], b[1]) >= TEAM_MIN_RUN
        )
        coast_change = (
            max(a[1], b[1]) >= min_run
            and min(a[1], b[1]) >= 2
            and (b[2] - a[3]) >= COAST_GAP_FRAMES
        )
        return sustained or asym_team or coast_change

    for tr in payload.get("tracks", []):
        tid = int(tr["track_id"])
        seq = det_by_tid.get(tid, [])
        cuts: list[int] = []
        if len(seq) >= min_run + 2:
            runs = _grouped_runs(seq)
            if use_smooth_aba and len(runs) >= 3:
                has_aba = any(
                    runs[k - 1][0] in ("home", "away")
                    and runs[k + 1][0] == runs[k - 1][0]
                    and runs[k][0] in ("home", "away")
                    and runs[k][0] != runs[k - 1][0]
                    for k in range(1, len(runs) - 1)
                )
                if has_aba:
                    _ensure_geom_index()
                    assert det_rows_by_tid is not None and dets_by_frame is not None
                    k = 1
                    while k < len(runs) - 1:
                        if (
                            runs[k - 1][0] in ("home", "away")
                            and runs[k + 1][0] == runs[k - 1][0]
                            and runs[k][0] in ("home", "away")
                            and runs[k][0] != runs[k - 1][0]
                            and _is_smooth_aba_team_flicker_in_payload(
                                tid, runs[k - 1], runs[k], runs[k + 1], det_rows_by_tid, dets_by_frame
                            )
                        ):
                            merged = [
                                runs[k - 1][0],
                                runs[k - 1][1] + runs[k][1] + runs[k + 1][1],
                                runs[k - 1][2],
                                runs[k + 1][3],
                            ]
                            runs = runs[: k - 1] + [merged] + runs[k + 2 :]
                            continue
                        k += 1
            i = 0
            while i < len(runs) - 1:
                a = runs[i]
                b = runs[i + 1]
                if _should_cut_pair(a, b):
                    cuts.append(b[2])
                    i += 1
                    continue
                # A 1-2 frame bridge detection of a third class between two
                # sustained runs of different groups must not mask the transition.
                if i + 2 < len(runs) and b[1] <= 2 and _should_cut_pair(a, runs[i + 2]):
                    cuts.append(runs[i + 2][2])
                    i += 2
                    continue
                i += 1
        if not cuts:
            out_tracks.append(tr)
            continue
        n_cuts += len(cuts)
        do_sync = DEFAULT_JOIN.sync_split_track_ids if sync_splits is None else bool(sync_splits)
        pieces, next_id = _apply_track_cuts(payload, tr, cuts, next_id, seq, sync_splits=do_sync)
        if not pieces and do_sync:
            out_tracks.append(tr)
            continue
        out_tracks.extend(pieces)
    payload["tracks"] = out_tracks
    payload["n_tracks"] = len(out_tracks)
    return n_cuts


def _apply_track_cuts(
    payload: dict,
    tr: dict,
    cuts: list[int],
    next_id: int,
    label_seq: list[tuple[int, str]],
    *,
    sync_splits: bool | None = None,
) -> tuple[list[dict], int]:
    """Split one track at ``cuts`` (each = first frame of the new object).

    Reassigns per-frame detection ``track_id``s, partitions the track's
    frames, trims each fragment to REAL endpoints (a coasted bridge between
    two objects is a phantom trace), and re-pools ``clf`` from the fragment's
    per-detection labels. Shared by the clf-anchored and identity-evidence-
    anchored splitters. Returns ``(pieces, next_id)``.
    """
    import bisect
    from collections import Counter

    do_sync = DEFAULT_JOIN.sync_split_track_ids if sync_splits is None else bool(sync_splits)
    use_s3_id_guard = stage3_id_continuity_guard_enabled()
    tid = tr["track_id"]
    piece_ids = [tid] + [next_id + k for k in range(len(cuts))]
    next_id += len(cuts)
    if not do_sync:
        # Legacy path: reassign detections past each cut to the new fragment ids
        for f in payload["frames"]:
            for p in f.get("players", []):
                if p.get("track_id") == tid:
                    piece = bisect.bisect_right(cuts, int(f["frame_index"]))
                    p["track_id"] = piece_ids[piece]
    # partition the track's frames and rebuild per-fragment metadata
    piece_frames: list[list] = [[] for _ in piece_ids]
    for fr in tr["frames"]:
        piece_frames[bisect.bisect_right(cuts, int(fr["frame_index"]))].append(fr)
    piece_labels: list[list[str]] = [[] for _ in piece_ids]
    for fi, lab in label_seq:
        piece_labels[bisect.bisect_right(cuts, fi)].append(lab)
    pieces: list[dict] = []
    kept_bounds: dict[int, tuple[int, int, int]] = {}  # piece_idx -> (pid, start_frame, end_frame)
    for k, (pid, frames, labels) in enumerate(zip(piece_ids, piece_frames, piece_labels)):
        # a fragment must start and end on a REAL detection: the coasted
        # frames between two different objects are a phantom trace
        while frames and frames[0].get("interpolated"):
            frames.pop(0)
        while frames and frames[-1].get("interpolated"):
            frames.pop()
        if not frames:
            continue
        piece = dict(tr)
        piece["track_id"] = pid
        if do_sync:
            piece.pop("source_track_ids", None)
            if "source_track_id" in piece:
                piece["source_track_id"] = pid
            synced_frames = []
            for fr in frames:
                if "source_track_id" in fr:
                    fr_copy = dict(fr)
                    fr_copy["source_track_id"] = pid
                    synced_frames.append(fr_copy)
                else:
                    synced_frames.append(fr)
            frames = synced_frames
        piece["frames"] = frames
        piece["start_frame"] = int(frames[0]["frame_index"])
        piece["end_frame"] = int(frames[-1]["frame_index"])
        piece["identity"] = None
        piece["exited"] = tr.get("exited", False) if k == len(piece_ids) - 1 else False
        if labels:
            cnt = Counter(labels)
            piece["clf"] = {
                "pred": cnt.most_common(1)[0][0],
                "probs": [round(cnt.get(c, 0) / len(labels), 3) for c in _CLF_CLASSES],
            }
            _sync_track_team_from_clf(piece)
        pieces.append(piece)
        kept_bounds[k] = (int(pid), piece["start_frame"], piece["end_frame"])
    if do_sync and pieces:
        for f in payload["frames"]:
            fi = int(f["frame_index"])
            players = f.get("players", [])
            drop_indices: list[int] = []
            for p_idx, p in enumerate(players):
                if p.get("track_id") == tid:
                    piece_idx = bisect.bisect_right(cuts, fi)
                    info = kept_bounds.get(piece_idx)
                    if info is not None and info[1] <= fi <= info[2]:
                        p["track_id"] = info[0]
                        if "source_track_id" in p:
                            p["source_track_id"] = info[0]
                    elif use_s3_id_guard and p.get("low_conf_recovered"):
                        drop_indices.append(p_idx)
                    else:
                        p["track_id"] = None
                        p.pop("source_track_id", None)
            if drop_indices:
                drop_set = set(drop_indices)
                f["players"] = [p for i, p in enumerate(players) if i not in drop_set]
    return pieces, next_id


def prune_orphaned_low_conf_frame_players(payload: dict) -> int:
    """Drop Pass-2b ``low_conf_recovered`` frame players whose owning track was dropped or trimmed.

    Pass-2b low-confidence detections (``[0.25, 0.50)``, ``clf=None``) are injected
    strictly as track bridges and must never survive as untracked frame detections
    after chimera splitting or post-join continuity trims/coalescing.
    """
    if not stage3_id_continuity_guard_enabled():
        return 0
    bounds_by_tid: dict[int, tuple[int, int]] = {}
    for tr in payload.get("tracks") or ():
        tid = tr.get("track_id")
        if tid is None:
            continue
        frames = tr.get("frames") or ()
        if frames:
            bounds_by_tid[int(tid)] = (int(frames[0]["frame_index"]), int(frames[-1]["frame_index"]))
    removed = 0
    for f in payload.get("frames") or ():
        players = f.get("players")
        if not players:
            continue
        fi = int(f["frame_index"])
        kept = []
        changed = False
        for p in players:
            if p.get("low_conf_recovered"):
                tid = p.get("track_id")
                bounds = bounds_by_tid.get(int(tid)) if tid is not None else None
                if bounds is None or not (bounds[0] <= fi <= bounds[1]):
                    removed += 1
                    changed = True
                    continue
            kept.append(p)
        if changed:
            f["players"] = kept
    return removed


# --- identity-evidence chimera split (miner round 4) ----------------------------
# A track that physically crosses players carries TIME-PARTITIONED join
# evidence (Shesterkin's matched instants, then Borgen's, then Soucy's — the
# _1085 t8 specimen). The purity gate rightly refuses ONE label for such a
# track; the fix is to cut at sustained evidence transitions so each piece
# re-joins cleanly. This is the join-level slice of the
# "number-read-anchored splitting" item: the engine's own per-tracklet
# identities anchor the cut. Torch-free (evidence = the identity segment
# JSON), so it runs on --rejoin; idempotent (pieces are single-player-
# dominant, and sub-min_run residue never re-cuts).
ID_SPLIT_MIN_RUN = 12  # sustained evidence rows (~0.4 s at engine stride) per side
GOALIE_ID_SPLIT_MIN_RUN = 6
GOALIE_ID_SPLIT_GAP_MIN_RUN = 3
GOALIE_ID_SPLIT_GAP_FRAMES = 24
GOALIE_ID_SPLIT_JUMP_DIST_IN = 120.0
COAST_GAP_ID_SPLIT_MIN_RUN = 4
COAST_GAP_ID_SPLIT_GAP_FRAMES = 16
COAST_GAP_ID_SPLIT_MIN_CONF = 0.85
COAST_GAP_ID_SPLIT_MAJOR_CONF = 0.80
GOALIE_COAST_SPLIT_GAP_FRAMES = 24
GOALIE_COAST_SPLIT_DIST_IN = 200.0
GOALIE_COAST_SPLIT_SPEED_IN_S = 280.0


def split_identity_chimeras(
    tracks_payload: dict,
    identity_seg: dict,
    identity_width: float = 1920.0,
    min_run: int = ID_SPLIT_MIN_RUN,
    *,
    goalie_ids: frozenset[str] = frozenset(),
    home_defending_side: str | None = None,
    split_bridged: bool | None = None,
    blind: bool = False,
    sync_splits: bool | None = None,
    coast_gap_split: bool | None = None,
    merged_crease_guard: bool | None = None,
    crease_cage_guard: bool | None = None,
) -> int:
    """Cut tracks at sustained transitions of per-instant identity evidence,
    plus goalie<->skater transitions, goalie coast-teleport discontinuities,
    coast-gap high-confidence identity switches (when ``nested_box_guard`` is enabled),
    and (when ``blind=True``) high-confidence opposite-team identity switches.

    When ``split_bridged`` is True (defaults to ``DEFAULT_JOIN.split_bridged_chimeras``),
    two sustained runs (``>= min_run``) of different players separated by short
    (``< min_run``) third-player scrum/bridge votes are also split cleanly at the
    start of the second sustained run.

    Mutates ``tracks_payload``; returns the cut count. Run AFTER the clf
    splits and BEFORE ``attach_identities``.
    """
    if split_bridged is None:
        split_bridged = DEFAULT_JOIN.split_bridged_chimeras
    use_coast_split = nested_box_guard_enabled(coast_gap_split)
    from deephockeyvision.tracking.tracker import crease_cage_track_guard_enabled, merged_crease_guard_enabled
    use_merged_guard = merged_crease_guard_enabled(merged_crease_guard)
    use_cc_guard = crease_cage_track_guard_enabled(crease_cage_guard)
    raw = join_candidates(tracks_payload, identity_seg, DEFAULT_JOIN.iou, identity_width, record_frames=True)
    bridged_ev_by_track: dict[int, list[tuple[int, int]]] = defaultdict(list)
    if split_bridged:
        for (tid, pid), m in raw.items():
            for fi in m.get("hi_fis", ()):
                bridged_ev_by_track[tid].append((fi, pid))
    ev_by_track: dict[int, list[tuple[int, int]]] = defaultdict(list)
    dom_by_track: dict[int, tuple[int, int, str | None]] = {}  # tid -> (n, pid, team_side)
    pid_team: dict[int, str | None] = {}
    pair_conf: dict[tuple[int, int], float] = {}
    for (tid, pid), m in raw.items():
        if m["conf"] < DEFAULT_JOIN.min_confidence:
            continue  # junk assignments never anchor a cut
        pid_team[pid] = m["meta"][3]
        pair_conf[(tid, pid)] = float(m["conf"])
        for fi in m.get("fis", []):
            ev_by_track[tid].append((fi, pid))
        cur_dom = dom_by_track.get(tid)
        if cur_dom is None or m["n"] > cur_dom[0]:
            dom_by_track[tid] = (int(m["n"]), pid, m["meta"][3])

    fps = float(tracks_payload.get("source_fps") or 60.0)
    det_by_tid: dict[int, list[tuple[int, str]]] | None = None
    next_id = max((t["track_id"] for t in tracks_payload.get("tracks", [])), default=-1) + 1
    out_tracks: list[dict] = []
    n_cuts = 0

    def _pos_near(pos_by_fi: dict[int, tuple[float, float]], fi: int) -> tuple[float, float] | None:
        if fi in pos_by_fi:
            return pos_by_fi[fi]
        for delta in (1, -1, 2, -2, 3, -3, 4, -4):
            if (fi + delta) in pos_by_fi:
                return pos_by_fi[fi + delta]
        return None

    def _is_coast_gap_cut(
        a: list,
        b: list,
        tid: int,
        interp_fis: set[int] | None = None,
        real_gaps: list[tuple[int, int]] | None = None,
    ) -> bool:
        if not use_coast_split or a[0] == b[0]:
            return False
        if (
            max(a[1], b[1]) >= min_run
            and min(a[1], b[1]) >= COAST_GAP_ID_SPLIT_MIN_RUN
            and (b[2] - a[3]) >= COAST_GAP_ID_SPLIT_GAP_FRAMES
        ):
            minor_pid = a[0] if a[1] <= b[1] else b[0]
            major_pid = b[0] if a[1] <= b[1] else a[0]
            has_coast = bool(interp_fis and any(a[3] < fi < b[2] for fi in interp_fis))
            if not has_coast and use_cc_guard and real_gaps:
                has_coast = any(a[3] <= g0 and g1 <= b[2] for g0, g1 in real_gaps)
            if (
                has_coast
                and pair_conf.get((tid, minor_pid), 0.0) >= COAST_GAP_ID_SPLIT_MIN_CONF
                and pair_conf.get((tid, major_pid), 0.0) >= COAST_GAP_ID_SPLIT_MAJOR_CONF
            ):
                return True
        return False

    def _is_merged_opp_contamination(a: list, b: list, tid: int) -> bool:
        """True when a weak opposing-team identity run shares the same jersey clf color as a strong dominant run."""
        if not use_merged_guard or blind:
            return False
        ta, tb = pid_team.get(a[0]), pid_team.get(b[0])
        if ta not in _SWAP_SIDE or tb not in _SWAP_SIDE or ta == tb:
            return False
        # Identify minor (weak) vs major (strong) run
        if a[1] <= b[1]:
            minor, major = a, b
        else:
            minor, major = b, a
        if major[1] < 20 or minor[1] >= 25:
            return False
        if pair_conf.get((tid, major[0]), 0.0) < 0.80 or pair_conf.get((tid, minor[0]), 0.0) >= 0.70:
            return False
        nonlocal det_by_tid
        if det_by_tid is None:
            det_by_tid = _det_label_seq_map(tracks_payload)
        seq = det_by_tid.get(tid, ())
        if not seq:
            return False
        maj_labs = [lab for fi, lab in seq if major[2] <= fi <= major[3] and lab in _SWAP_SIDE]
        min_labs = [lab for fi, lab in seq if minor[2] <= fi <= minor[3] and lab in _SWAP_SIDE]
        if len(maj_labs) < 10 or len(min_labs) < 4:
            return False
        maj_dom = "home" if maj_labs.count("home") >= maj_labs.count("away") else "away"
        if maj_labs.count(maj_dom) < 0.75 * len(maj_labs):
            return False
        # Reversal-invariant check: if the minor span's jersey color STILL matches the major
        # span's jersey color (>= 70%), the opposing-team identity votes are merged-box noise.
        return min_labs.count(maj_dom) >= 0.70 * len(min_labs)

    def _should_cut_id_pair(
        a: list,
        b: list,
        pos_by_fi: dict[int, tuple[float, float]],
        tid: int,
        interp_fis: set[int] | None = None,
        real_gaps: list[tuple[int, int]] | None = None,
    ) -> bool:
        if a[0] == b[0]:
            return False
        if _is_merged_opp_contamination(a, b, tid):
            return False
        if a[1] >= min_run and b[1] >= min_run:
            return True
        if _is_coast_gap_cut(a, b, tid, interp_fis, real_gaps):
            return True
        if blind:
            ta, tb = pid_team.get(a[0]), pid_team.get(b[0])
            if ta in _SWAP_SIDE and tb in _SWAP_SIDE and ta != tb:
                minor_pid = a[0] if a[1] <= b[1] else b[0]
                if (
                    max(a[1], b[1]) >= min_run
                    and min(a[1], b[1]) >= GOALIE_ID_SPLIT_MIN_RUN
                    and pair_conf.get((tid, minor_pid), 0.0) >= 0.80
                ):
                    return True
        if not goalie_ids:
            return False
        a_is_g = str(a[0]) in goalie_ids
        b_is_g = str(b[0]) in goalie_ids
        if a_is_g == b_is_g:
            return False
        # Goalie <-> skater transition: physically distinct roles.
        if max(a[1], b[1]) >= min_run and min(a[1], b[1]) >= GOALIE_ID_SPLIT_MIN_RUN:
            return True
        if max(a[1], b[1]) >= GOALIE_ID_SPLIT_MIN_RUN and min(a[1], b[1]) >= GOALIE_ID_SPLIT_GAP_MIN_RUN:
            if (b[2] - a[3]) >= GOALIE_ID_SPLIT_GAP_FRAMES:
                return True
            pa, pb = _pos_near(pos_by_fi, a[3]), _pos_near(pos_by_fi, b[2])
            if pa is not None and pb is not None:
                if float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])) >= GOALIE_ID_SPLIT_JUMP_DIST_IN:
                    return True
        return False

    for tr in tracks_payload.get("tracks", []):
        tid = tr["track_id"]
        reals = _track_real_rows(tr)
        pos_by_fi = {int(f["frame_index"]): (float(f["x_in"]), float(f["y_in"])) for f in reals}
        interp_fis = (
            {int(f["frame_index"]) for f in tr.get("frames") or () if f.get("interpolated")}
            if use_coast_split
            else None
        )
        real_gaps: list[tuple[int, int]] | None = None
        if use_coast_split and use_cc_guard and len(reals) >= 2:
            r_fis = [int(f["frame_index"]) for f in reals]
            real_gaps = [
                (r_fis[k], r_fis[k + 1])
                for k in range(len(r_fis) - 1)
                if (r_fis[k + 1] - r_fis[k]) >= COAST_GAP_ID_SPLIT_GAP_FRAMES
            ]
        seq = sorted(ev_by_track.get(tid, []))
        cuts_set: set[int] = set()
        min_ev_len = (
            GOALIE_ID_SPLIT_MIN_RUN + GOALIE_ID_SPLIT_GAP_MIN_RUN
            if goalie_ids
            else (
                min_run + COAST_GAP_ID_SPLIT_MIN_RUN
                if use_coast_split
                else (min_run + GOALIE_ID_SPLIT_MIN_RUN if blind else 2 * min_run)
            )
        )
        if len(seq) >= min_ev_len:
            runs = _runs(seq)
            i = 0
            while i < len(runs) - 1:
                a = runs[i]
                b = runs[i + 1]
                if _should_cut_id_pair(a, b, pos_by_fi, tid, interp_fis, real_gaps):
                    cuts_set.add(b[2])
                    i += 1
                    continue
                if (
                    (goalie_ids or blind)
                    and i + 2 < len(runs)
                    and b[1] <= 2
                    and _should_cut_id_pair(a, runs[i + 2], pos_by_fi, tid, interp_fis, real_gaps)
                ):
                    cuts_set.add(runs[i + 2][2])
                    i += 2
                    continue
                if (
                    use_coast_split
                    and i + 2 < len(runs)
                    and b[1] <= 2
                    and _is_coast_gap_cut(a, runs[i + 2], tid, interp_fis, real_gaps)
                ):
                    cuts_set.add(runs[i + 2][2])
                    i += 2
                    continue
                i += 1
            if split_bridged:
                b_seq = sorted(bridged_ev_by_track.get(tid, ()))
                if len(b_seq) >= 2 * min_run:
                    b_runs = _runs(b_seq)
                    strong_idx = [idx_r for idx_r, r in enumerate(b_runs) if r[1] >= min_run]
                    for idx_p, idx_n in zip(strong_idx, strong_idx[1:]):
                        prev_r = b_runs[idx_p]
                        next_r = b_runs[idx_n]
                        if prev_r[0] != next_r[0]:
                            cut_fi = next_r[2]
                            if use_cc_guard:
                                # Walk back to the earliest high-conf run of next_r's player
                                # after prev_r when prev_r's player never recurs after it.
                                for k_mid in range(idx_n - 1, idx_p, -1):
                                    mid_r = b_runs[k_mid]
                                    if mid_r[0] == prev_r[0]:
                                        break
                                    if mid_r[0] == next_r[0] and mid_r[1] >= 4:
                                        cut_fi = mid_r[2]
                            cuts_set.add(cut_fi)

        # Goalie coast-teleport spatial split: even when an attached skater head
        # or tail has zero identity votes, sever a large blind coast jumping
        # between the defending deep end and mid-ice / non-bench space.
        dom = dom_by_track.get(tid)
        if goalie_ids and dom is not None and dom[0] >= GOALIE_ID_SPLIT_MIN_RUN and str(dom[1]) in goalie_ids:
            def_side = _defending_side_for_team(dom[2], home_defending_side)
            for idx_r in range(len(reals) - 1):
                fa, fb = reals[idx_r], reals[idx_r + 1]
                fi_a, fi_b = int(fa["frame_index"]), int(fb["frame_index"])
                df = fi_b - fi_a
                if df < GOALIE_COAST_SPLIT_GAP_FRAMES:
                    continue
                xa, ya = float(fa["x_in"]), float(fa["y_in"])
                xb, yb = float(fb["x_in"]), float(fb["y_in"])
                dist = float(np.hypot(xb - xa, yb - ya))
                if dist < GOALIE_COAST_SPLIT_DIST_IN:
                    continue
                spd = dist / max(df / fps, 1e-6)
                if def_side == "left":
                    a_deep = xa <= GOALIE_DEEP_END_LEFT_MAX_X
                    b_deep = xb <= GOALIE_DEEP_END_LEFT_MAX_X
                    a_far = xa >= 500.0
                    b_far = xb >= 500.0
                elif def_side == "right":
                    a_deep = xa >= GOALIE_DEEP_END_RIGHT_MIN_X
                    b_deep = xb >= GOALIE_DEEP_END_RIGHT_MIN_X
                    a_far = xa <= 1900.0
                    b_far = xb <= 1900.0
                else:
                    a_deep = xa <= GOALIE_DEEP_END_LEFT_MAX_X or xa >= GOALIE_DEEP_END_RIGHT_MIN_X
                    b_deep = xb <= GOALIE_DEEP_END_LEFT_MAX_X or xb >= GOALIE_DEEP_END_RIGHT_MIN_X
                    a_far = 500.0 <= xa <= 1900.0
                    b_far = 500.0 <= xb <= 1900.0
                if not ((a_deep and b_far) or (b_deep and a_far)):
                    continue
                # Preserve smooth monotonic goalie pulls from crease to bench door.
                if a_deep and b_far and def_side in ("left", "right"):
                    tail_reals = reals[idx_r + 1 :]
                    if spd < GOALIE_COAST_SPLIT_SPEED_IN_S and _looks_like_goalie_bench_pull(
                        [fa, *tail_reals], def_side
                    ):
                        continue
                cuts_set.add(fi_b)

        cuts = sorted(cuts_set)
        if not cuts:
            out_tracks.append(tr)
            continue
        n_cuts += len(cuts)
        if det_by_tid is None:
            det_by_tid = _det_label_seq_map(tracks_payload)
        do_sync = DEFAULT_JOIN.sync_split_track_ids if sync_splits is None else bool(sync_splits)
        pieces, next_id = _apply_track_cuts(
            tracks_payload, tr, cuts, next_id, det_by_tid.get(int(tid), []), sync_splits=do_sync
        )
        if not pieces and do_sync:
            out_tracks.append(tr)
            continue
        out_tracks.extend(pieces)
    tracks_payload["tracks"] = out_tracks
    tracks_payload["n_tracks"] = len(out_tracks)
    return n_cuts


def _game_goalie_ids(game_id: str, season_start: int | None, base_directory) -> frozenset[str]:
    from deephockeyvision.alignment.temporal import config as t_config
    from deephockeyvision.identity.game_roster import goalie_player_ids

    if season_start is None:
        head = str(game_id)[:4]
        season_start = int(head) if head.isdigit() else t_config.DEFAULT_SEASON_START
    return goalie_player_ids(
        str(game_id),
        int(season_start),
        str(base_directory) if base_directory is not None else str(t_config.DEFAULT_BASE_DIRECTORY),
    )


def _game_periods(game_id: str, season_start: int | None, base_directory):
    """Per-period defending-side model from play-by-play, or None if unavailable."""
    from deephockeyvision.alignment.temporal import config as t_config
    from deephockeyvision.metrics.gamedata import load_play_by_play
    from deephockeyvision.metrics.zones import GamePeriods

    if season_start is None:
        head = str(game_id)[:4]
        season_start = int(head) if head.isdigit() else t_config.DEFAULT_SEASON_START
    try:
        pbp = load_play_by_play(
            str(game_id),
            int(season_start),
            str(base_directory) if base_directory is not None else str(t_config.DEFAULT_BASE_DIRECTORY),
        )
        return GamePeriods.from_play_by_play(pbp)
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None


def _segment_home_defending_side(game_periods, identity_seg: dict | None) -> str | None:
    if game_periods is None or not identity_seg:
        return None
    period = identity_seg.get("period")
    if period is None:
        return None
    try:
        return game_periods.home_defending_side(int(period))
    except (ValueError, TypeError):
        return None


VERIFY_DEFENDING_SIDE_MIN_TRACK_FRAMES = 5
VERIFY_DEFENDING_SIDE_MAX_SPREAD_IN = 150.0
VERIFY_DEFENDING_SIDE_MIN_CLF_PROB = 0.70
VERIFY_DEFENDING_SIDE_MIN_GOALIE_JOIN_FRAMES = 5
VERIFY_DEFENDING_SIDE_MIN_GOALIE_CONF = 0.80
VERIFY_DEFENDING_SIDE_MIN_CONTRA_VOTES = 8
VERIFY_DEFENDING_SIDE_MIN_CONTRA_FRAC = 0.75
VERIFY_DEFENDING_SIDE_MIN_CONTRA_SEGS = 2


def _goalie_crease_identity_votes(
    tracks_payload: dict,
    identity_seg: dict | None,
    goalie_ids: frozenset[str],
    crease_tids: set[int],
    *,
    iou_thresh: float = 0.5,
) -> dict[int, str]:
    """Map crease-confined ``track_id`` -> goalie ``team_side`` from high-conf goalie tracklets.

    Lightweight O(goalie tracklets) check used by ``verify_period_defending_sides``
    so empirical verification also works on blind (color-vs-color) games where raw
    ``npclf`` probabilities carry no home/away signal.
    """
    if not identity_seg or not goalie_ids or not crease_tids:
        return {}
    width = float(tracks_payload.get("frame_size", (1280.0, 720.0))[0])
    id_width = float(identity_seg.get("identity_frame_width") or 1920.0)
    scale = width / id_width
    boxes_by_frame: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for frame in tracks_payload.get("frames") or ():
        fi = int(frame["frame_index"])
        for p in frame.get("players") or ():
            tid = p.get("track_id")
            if tid is not None and int(tid) in crease_tids:
                boxes_by_frame[fi].append((int(tid), p["bbox"]))
    if not boxes_by_frame:
        return {}
    votes: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for tl in identity_seg.get("tracklets") or ():
        pid = tl.get("player_id")
        if pid is None or str(pid) not in goalie_ids or tl.get("status") != "player":
            continue
        side = tl.get("team_side")
        if side not in _SWAP_SIDE:
            continue
        if float(tl.get("confidence") or 0.0) < VERIFY_DEFENDING_SIDE_MIN_GOALIE_CONF:
            continue
        for row in tl.get("frames") or ():
            if len(row) > 5 and bool(row[5]):
                continue
            fi = int(row[0])
            cands = boxes_by_frame.get(fi) or boxes_by_frame.get(fi - 1) or boxes_by_frame.get(fi + 1)
            if not cands:
                continue
            sb = tuple(float(row[k]) * scale for k in range(1, 5))
            best = None
            for tid, bbox in cands:
                iou = _iou(sb, bbox)
                if iou >= iou_thresh and (best is None or iou > best[0]):
                    best = (iou, tid)
            if best is not None:
                votes[best[1]][side] += 1
    out: dict[int, str] = {}
    for tid, counts in votes.items():
        h = counts.get("home", 0)
        a = counts.get("away", 0)
        tot = h + a
        if tot < VERIFY_DEFENDING_SIDE_MIN_GOALIE_JOIN_FRAMES:
            continue
        if h >= 0.80 * tot:
            out[tid] = "home"
        elif a >= 0.80 * tot:
            out[tid] = "away"
    return out


def verify_period_defending_sides(
    items,
    game_periods,
    *,
    team_labels: str | None = None,
    goalie_ids: frozenset[str] = frozenset(),
    iou_thresh: float = 0.5,
) -> tuple[dict[int, str], dict[int, dict]]:
    """Empirically verify per-period ``home_defending_side`` against crease evidence.

    Pools confident crease-confined tracks across every segment in each period
    (respecting ``team_labels``: flipping raw appearance votes in ``reversed``
    mode and using ONLY high-confidence goalie identity votes in ``blind`` mode).

    Preserves PBP on every agreeing period; overrides a period only when
    decisive multi-segment crease evidence contradicts PBP
    (``>= 8`` contra votes, ``>= 75%`` contra share, ``>= 2`` segments).
    When PBP is unavailable for a period, infers the defending side under the
    same decisive threshold.

    Returns ``(effective_sides, audit_by_period)``.
    """
    tallies: dict[int, dict] = {}
    for seg_id, payload, seg in items:
        if not seg:
            continue
        period = seg.get("period")
        if period is None:
            continue
        try:
            period_i = int(period)
        except (ValueError, TypeError):
            continue
        rec = tallies.setdefault(
            period_i,
            {
                "votes_left": 0,
                "votes_right": 0,
                "segs_left": set(),
                "segs_right": set(),
                "n_segs": 0,
                "goalie_id_votes": 0,
                "clf_votes": 0,
            },
        )
        rec["n_segs"] += 1

        crease_tracks: list[tuple[int, dict, str]] = []
        for tr in payload.get("tracks") or ():
            clf = tr.get("clf") or {}
            if tr.get("camera_persistence") or clf.get("pred") in ("ref", "not_on_ice"):
                continue
            reals = _track_real_rows(tr)
            if len(reals) < VERIFY_DEFENDING_SIDE_MIN_TRACK_FRAMES:
                continue
            xs = np.asarray([float(f["x_in"]) for f in reals], dtype=float)
            ys = np.asarray([float(f["y_in"]) for f in reals], dtype=float)
            mx, my = float(np.median(xs)), float(np.median(ys))
            if not (GOALIE_CREASE_Y[0] <= my <= GOALIE_CREASE_Y[1]):
                continue
            if GOALIE_CREASE_LEFT_X[0] <= mx <= GOALIE_CREASE_LEFT_X[1]:
                phys_side = "left"
            elif GOALIE_CREASE_RIGHT_X[0] <= mx <= GOALIE_CREASE_RIGHT_X[1]:
                phys_side = "right"
            else:
                continue
            spread = float(np.hypot(xs.std(), ys.std()))
            if spread > VERIFY_DEFENDING_SIDE_MAX_SPREAD_IN:
                continue
            crease_tracks.append((int(tr["track_id"]), tr, phys_side))

        if not crease_tracks:
            continue
        g_votes = _goalie_crease_identity_votes(
            payload,
            seg,
            goalie_ids,
            {tid for tid, _tr, _side in crease_tracks},
            iou_thresh=iou_thresh,
        )
        for tid, tr, phys_side in crease_tracks:
            team_vote = g_votes.get(tid)
            if team_vote is not None:
                rec["goalie_id_votes"] += 1
            elif team_labels != "blind":
                probs = (tr.get("clf") or {}).get("probs") or []
                if len(probs) >= 2 and max(float(probs[0]), float(probs[1])) >= VERIFY_DEFENDING_SIDE_MIN_CLF_PROB:
                    raw_lab = "home" if float(probs[0]) >= float(probs[1]) else "away"
                    if team_labels == "reversed":
                        raw_lab = _SWAP_SIDE[raw_lab]
                    team_vote = raw_lab
                    rec["clf_votes"] += 1
            if team_vote not in _SWAP_SIDE:
                continue
            implied_home = phys_side if team_vote == "home" else ("right" if phys_side == "left" else "left")
            if implied_home == "left":
                rec["votes_left"] += 1
                rec["segs_left"].add(seg_id)
            else:
                rec["votes_right"] += 1
                rec["segs_right"].add(seg_id)

    effective: dict[int, str] = {}
    audit: dict[int, dict] = {}
    for period_i, rec in sorted(tallies.items()):
        pbp_side = None
        if game_periods is not None:
            try:
                pbp_side = game_periods.home_defending_side(period_i)
            except (ValueError, TypeError):
                pbp_side = None
        vl, vr = int(rec["votes_left"]), int(rec["votes_right"])
        sl, sr = len(rec["segs_left"]), len(rec["segs_right"])
        tot = vl + vr
        if pbp_side in ("left", "right"):
            opp = "right" if pbp_side == "left" else "left"
            agree = vl if pbp_side == "left" else vr
            contra = vr if pbp_side == "left" else vl
            contra_segs = sr if pbp_side == "left" else sl
            if (
                contra >= VERIFY_DEFENDING_SIDE_MIN_CONTRA_VOTES
                and tot > 0
                and (contra / float(tot)) >= VERIFY_DEFENDING_SIDE_MIN_CONTRA_FRAC
                and contra_segs >= VERIFY_DEFENDING_SIDE_MIN_CONTRA_SEGS
            ):
                eff = opp
                status = "overridden"
            elif tot > 0 and contra > agree:
                eff = pbp_side
                status = "pbp_unverified"
            else:
                eff = pbp_side
                status = "verified_pbp"
            effective[period_i] = eff
            audit[period_i] = {
                "pbp_side": pbp_side,
                "effective_side": eff,
                "status": status,
                "agree_votes": agree,
                "contra_votes": contra,
                "contra_segs": contra_segs,
                "n_segs": rec["n_segs"],
                "goalie_id_votes": rec["goalie_id_votes"],
                "clf_votes": rec["clf_votes"],
            }
        else:
            dom = "left" if vl >= vr else "right"
            dom_votes = vl if dom == "left" else vr
            dom_segs = sl if dom == "left" else sr
            if (
                dom_votes >= VERIFY_DEFENDING_SIDE_MIN_CONTRA_VOTES
                and tot > 0
                and (dom_votes / float(tot)) >= VERIFY_DEFENDING_SIDE_MIN_CONTRA_FRAC
                and dom_segs >= VERIFY_DEFENDING_SIDE_MIN_CONTRA_SEGS
            ):
                effective[period_i] = dom
                status = "inferred_no_pbp"
                eff = dom
            else:
                status = "unavailable"
                eff = None
            audit[period_i] = {
                "pbp_side": None,
                "effective_side": eff,
                "status": status,
                "votes_left": vl,
                "votes_right": vr,
                "n_segs": rec["n_segs"],
                "goalie_id_votes": rec["goalie_id_votes"],
                "clf_votes": rec["clf_votes"],
            }
    return effective, audit


def _effective_segment_home_defending_side(
    game_periods,
    identity_seg: dict | None,
    verified_sides: dict[int, str] | None = None,
    verified_audit: dict[int, dict] | None = None,
) -> tuple[str | None, bool]:
    """Return ``(home_defending_side, verified_for_crease_prior)`` for one segment."""
    if verified_sides is None:
        return _segment_home_defending_side(game_periods, identity_seg), True
    if not identity_seg:
        return None, False
    period = identity_seg.get("period")
    if period is None:
        return None, False
    try:
        period_i = int(period)
    except (ValueError, TypeError):
        return None, False
    side = verified_sides.get(period_i)
    if side not in ("left", "right"):
        side = _segment_home_defending_side(game_periods, identity_seg)
    info = (verified_audit or {}).get(period_i) or {}
    trusted = info.get("status") != "pbp_unverified"
    return side, trusted


def _strip_implausible_goalies(
    tracks_payload: dict,
    goalie_ids: frozenset[str],
    home_defending_side: str | None,
) -> int:
    """Clear any goalie identity left on an implausible mid-ice/wrong-zone track."""
    if not goalie_ids:
        return 0
    cleared = 0
    for tr in tracks_payload.get("tracks") or ():
        ident = tr.get("identity") or {}
        pid = ident.get("player_id")
        if pid is not None and str(pid) in goalie_ids:
            if not _goalie_track_plausible(tr, ident.get("team_side"), home_defending_side):
                tr["identity"] = None
                cleared += 1
    if cleared:
        tracks_payload["tracks_identified"] = sum(
            (tr.get("identity") or {}).get("player_id") is not None
            for tr in tracks_payload.get("tracks") or ()
        )
    return cleared


def _stamp_goalies(
    result: dict,
    game_id: str,
    season_start: int | None,
    base_directory,
    *,
    goalie_ids: frozenset[str] | None = None,
) -> None:
    """Write ``identity.is_goalie`` on the named tracks (possession and entry
    typing read it); a game without a roster is left as it is."""
    from deephockeyvision.identity.game_roster import stamp_goalie_flags

    goalies = _game_goalie_ids(game_id, season_start, base_directory) if goalie_ids is None else goalie_ids
    stamp_goalie_flags(result.get("tracks") or [], goalies)


def _graph_roster(game_id: str, season_start: int, base_directory) -> list:
    from deephockeyvision.identity.game_roster import GameRoster
    from deephockeyvision.tracking.identity_graph import GraphPlayer

    roster = GameRoster.load(game_id, season_start, base_directory)
    return [
        GraphPlayer(str(player.player_id), player.name, player.team_side, player.sweater_number)
        for player in roster.players.values()
    ]


def _apply_graph_mode(
    result: dict,
    identity_seg: dict,
    roster_players: list,
    *,
    identity_width: float,
    inplace: bool = False,
    fast_cpu: bool | None = None,
) -> tuple[dict, dict]:
    from deephockeyvision.tracking.identity_graph_product import apply_identity_graph_product

    graph_result, diagnostic = apply_identity_graph_product(
        result,
        identity_seg,
        roster_players,
        identity_width=identity_width,
        inplace=inplace,
        fast_cpu=fast_cpu,
    )
    prune_orphaned_low_conf_frame_players(graph_result)
    graph_result["tracks_identified"] = sum(
        (track.get("identity") or {}).get("player_id") is not None for track in graph_result.get("tracks", [])
    )
    return graph_result, diagnostic


def _load_low_conf_for_payload(
    detections_dir: Path | None,
    seg_id: str,
    payload: dict,
) -> dict[int, list] | None:
    """Load scaled low-confidence detections for ``seg_id`` when ByteTrack recovery is active.

    Reads the compact binary ``<seg_id>.low_conf.npz`` sidecar (~200 KB, ~2 ms)
    without ever parsing the multi-MB ``<seg_id>.json`` primary detection cache.
    """
    from deephockeyvision.tracking.tracker import low_conf_recovery_enabled

    if not low_conf_recovery_enabled() or detections_dir is None:
        return None
    cache_path = detections_dir / f"{seg_id}.json"
    try:
        from deephockeyvision.detection.shared_cache import load_low_conf_sidecar, low_conf_sidecar_path

        if not low_conf_sidecar_path(cache_path).is_file():
            return None
        fs = payload.get("frame_size")
        w = int(fs[0]) if fs and len(fs) == 2 else None
        h = int(fs[1]) if fs and len(fs) == 2 else None
        fis = {int(f["frame_index"]) for f in payload.get("frames") or ()}
        lc = load_low_conf_sidecar(cache_path, fis, width=w, height=h, compact=True)
        return lc or None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _track_segment_worker(
    payload: dict,
    smooth_state: str,
    npclf_topology: str,
    has_clf: bool,
    cam_fingerprint: str,
    low_conf_by_frame: dict[int, list[dict]] | None = None,
) -> dict:
    """Top-level picklable worker for parallel Stage-3 physical tracking."""
    result = build_clip_tracks(
        payload,
        TrackerConfig(profile="continuity"),
        copy_payload=False,
        low_conf_by_frame=low_conf_by_frame,
    )
    result["camera_fingerprint"] = cam_fingerprint
    result["camera_input_mode"] = (
        "game_smoothed_reused" if smooth_state == "smoothed" else "game_smoothed_inline"
    )
    result["npclf_topology"] = npclf_topology if has_clf else "off"
    return result


def _finalize_segment_worker(
    seg_id: str,
    num: int,
    result: dict,
    seg: dict | None,
    home_def_side: str | None,
    side_verified: bool,
    join_cfg: IdentityJoinConfig,
    team_labels: str | None,
    goalie_ids: frozenset[str],
    jersey_meta: dict | None,
    identity_graph_mode: str,
    roster_players: list,
    continuity_cfg,
    game_id: str,
    season_start: int | None,
    base_directory,
    out_dir: Path,
    fast_cpu: bool,
    shifts=None,
    roster=None,
    collapsed_sides: frozenset[str] = frozenset(),
    ps_bias: dict[int, float] | None = None,
) -> tuple[str, int, int, int, int, dict | None]:
    """Top-level picklable worker for parallel Stage-3 identity join, graph, continuity & write."""
    from deephockeyvision.tracking.camera_validity import filter_nonbroadcast_track_frames
    from deephockeyvision.tracking.continuity import apply_continuity

    graph_diagnostic = None
    if seg is not None:
        identity_width = float(seg.get("identity_frame_width") or 1920.0)
        result = attach_identities(
            result,
            seg,
            config=join_cfg,
            identity_width=identity_width,
            team_labels=team_labels,
            goalie_ids=goalie_ids,
            home_defending_side=home_def_side,
            shifts=shifts,
            roster=roster,
            collapsed_sides=collapsed_sides,
            ps_bias=ps_bias,
        )
        if jersey_meta is not None:
            result.setdefault("team_label_check", {})["jersey_color_model"] = jersey_meta
        if identity_graph_mode != "off":
            graph_result, graph_diagnostic = _apply_graph_mode(
                result,
                seg,
                roster_players,
                identity_width=identity_width,
                inplace=(identity_graph_mode != "shadow"),
                fast_cpu=fast_cpu,
            )
            if identity_graph_mode == "shadow":
                write_json(out_dir / f"{seg_id}.tracks.graph.json", graph_result)
            else:
                result = graph_result
                _strip_implausible_goalies(result, goalie_ids, home_def_side)
                _reconcile_named_track_teams(result)
        apply_continuity(
            result,
            continuity_cfg,
            identity_seg=seg,
            shifts=shifts,
            identity_width=identity_width,
            goalie_ids=goalie_ids,
        )
    else:
        result["tracks_identified"] = 0
    prune_orphaned_low_conf_frame_players(result)
    filter_nonbroadcast_track_frames(result)
    _stamp_goalies(result, game_id, season_start, base_directory, goalie_ids=goalie_ids)
    _reconcile_named_track_teams(result)
    apply_defending_crease_team_prior(
        result, home_def_side, goalie_ids=goalie_ids, defending_side_verified=side_verified
    )
    write_json(out_dir / f"{seg_id}.tracks.json", result)
    n_ident = int(result.get("tracks_identified", 0))
    n_cam = sum(1 for tr in result["tracks"] if tr.get("camera_persistence"))
    graph_summary = (
        None
        if graph_diagnostic is None
        else {
            "mode": identity_graph_mode,
            "routed_windows": graph_diagnostic["routed_windows"],
            "evaluated_windows": graph_diagnostic["evaluated_windows"],
            "accepted_frames": graph_diagnostic["accepted_frames"],
        }
    )
    return seg_id, num, int(result["n_tracks"]), n_ident, n_cam, graph_summary


def _split_and_judge_teams(
    items,
    segments_dir: Path,
    *,
    goalie_ids: frozenset[str] = frozenset(),
    game_periods=None,
    join_config: IdentityJoinConfig | None = None,
) -> tuple[dict, str | None]:
    """Identity chimera splits for every segment, then ONE colour-label verdict
    for the game (game_team_label_verdict). Returns ({key: identity seg}, verdict)."""
    cfg = join_config or DEFAULT_JOIN
    identity_segs: dict = {}
    for key, num, result in items:
        identity_path = segments_dir / f"seg_{num:04d}.json"
        if identity_path.exists():
            seg = read_json(identity_path)
            home_def_side = _segment_home_defending_side(game_periods, seg)
            split_identity_chimeras(
                result,
                seg,
                identity_width=float(seg.get("identity_frame_width") or 1920.0),
                goalie_ids=goalie_ids,
                home_defending_side=home_def_side,
                split_bridged=cfg.split_bridged_chimeras,
                sync_splits=cfg.sync_split_track_ids,
            )
            identity_segs[key] = seg
    verdict = game_team_label_verdict([(result, identity_segs[key]) for key, _num, result in items
                                       if key in identity_segs], cfg=cfg)
    if verdict is not None:
        print(f"[game_tracks] colour labels for the game: {verdict}", flush=True)
    return identity_segs, verdict


def _resolve_blind_video_path(
    explicit_video: str | Path | None,
    root: Path | None,
    game_id: str,
    payloads: dict[str, dict],
) -> Path | None:
    """Resolve a local readable video file for blind jersey-color recovery."""
    from deephockeyvision.video.trimmed_recording import resolve_local_video_in_roots

    if explicit_video:
        p = Path(explicit_video)
        if p.exists():
            return p

    fallbacks: list[Path] = []
    if root is not None:
        try:
            from deephockeyvision.metrics.gamedata import pinned_recording_inputs

            pinned = pinned_recording_inputs(root)
            if pinned and pinned[0].exists():
                return pinned[0]
            if pinned:
                fallbacks.append(pinned[0])
        except (FileNotFoundError, OSError, ValueError):
            pass

    recorded: str | None = None
    for pl in payloads.values():
        vp = pl.get("video_path") or pl.get("video")
        if vp:
            recorded = str(vp)
            break

    roots: list[Path] = []
    for fb in fallbacks:
        if len(fb.parents) >= 2:
            roots.append(fb.parents[1])
    return resolve_local_video_in_roots(recorded, game_id, roots, fallback_paths=fallbacks)


def _repool_tracks_after_jersey_scoring(payload: dict) -> int:
    """Re-pool ``clf`` (``pred`` / ``probs``) and ``team`` for skater tracks after rejoin jersey scoring."""
    per_track: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for frame in payload.get("frames") or ():
        for p in frame.get("players") or ():
            tid = p.get("track_id")
            lab = p.get("clf")
            if tid is None or lab not in _SWAP_SIDE:
                continue
            conf = float(p.get("team_conf") or 0.75)
            per_track[int(tid)].append((str(lab), conf))

    updated = 0
    for tr in payload.get("tracks") or ():
        clf = tr.get("clf") or {}
        if tr.get("camera_persistence") or clf.get("pred") in ("ref", "not_on_ice"):
            _sync_track_team_from_clf(tr)
            continue
        rows = per_track.get(int(tr["track_id"]))
        if not rows:
            continue
        p_homes = [c if lab == "home" else (1.0 - c) for lab, c in rows]
        mh = float(np.mean(p_homes))
        ma = 1.0 - mh
        old_probs = clf.get("probs") if isinstance(clf.get("probs"), list) and len(clf.get("probs")) == 4 else None
        p_ref = float(old_probs[2]) if old_probs is not None else 0.0
        p_noi = float(old_probs[3]) if old_probs is not None else 0.0
        p_skater = max(0.0, 1.0 - p_ref - p_noi)
        pred = "home" if mh >= 0.5 else "away"
        tr["clf"] = {
            "pred": pred,
            "probs": [
                round(p_skater * mh, 3),
                round(p_skater * ma, 3),
                round(p_ref, 3),
                round(p_noi, 3),
            ],
        }
        _sync_track_team_from_clf(tr)
        updated += 1
    return updated


def _apply_blind_jersey_color_recovery(
    *,
    game_id: str,
    results: dict[str, dict],
    identity_segs: dict[str, dict],
    join_cfg: IdentityJoinConfig,
    goalie_ids: frozenset[str],
    game_periods,
    video_path: Path | None,
    smoothed: dict[str, dict] | None = None,
    jersey_store=None,
    smooth_state: str = "smoothed",
    npclf_topology: str = "pipelined",
    has_clf: bool = True,
    detections_dir: Path | None = None,
) -> tuple[dict[str, dict], str, dict, dict | None]:
    """Calibrate and apply per-game jersey-color separation on a blind game.

    Uses the zero-redecode in-pass ``jersey_store`` when available (sub-second
    calibration & scoring), falling back to ``video_path`` otherwise.
    Fail-closed: returns ``(results, 'blind', meta, None)`` unchanged if
    player-ID-disjoint CV falls below threshold or inputs are unavailable.
    """
    from deephockeyvision.tracking.blind_jersey_color import (
        calibrate_blind_jersey_color,
        calibrate_blind_jersey_color_from_store,
        score_payloads_from_store,
        score_payloads_with_jersey_model,
    )

    use_store = jersey_store is not None and len(jersey_store) > 0
    if use_store:
        fit = calibrate_blind_jersey_color_from_store(
            jersey_store,
            results,
            identity_segs,
            join_cfg=join_cfg,
            goalie_ids=goalie_ids,
        )
    else:
        if video_path is None or not video_path.exists():
            meta = {"activated": False, "reason": "video_unavailable"}
            print("[game_tracks] blind jersey-color skipped: video unavailable", flush=True)
            return results, "blind", meta, None
        fit = calibrate_blind_jersey_color(
            video_path,
            results,
            identity_segs,
            join_cfg=join_cfg,
            goalie_ids=goalie_ids,
        )
    meta = fit.to_metadata()
    if not fit.activated or fit.model is None:
        print(
            f"[game_tracks] blind jersey-color declined ({fit.reason}; "
            f"cv={meta.get('cv_balanced_acc')}, players={fit.n_home_players}/{fit.n_away_players})",
            flush=True,
        )
        return results, "blind", meta, None

    print(
        f"[game_tracks] blind jersey-color activated: cv={fit.cv_balanced_acc:.3f} "
        f"(player_cv={fit.cv_player_balanced_acc:.3f}, "
        f"players={fit.n_home_players}H/{fit.n_away_players}A, "
        f"crops={fit.n_home_crops}H/{fit.n_away_crops}A, T={fit.temperature:.2f}, "
        f"calib={fit.calib_wall_s:.2f}s, store={use_store})",
        flush=True,
    )

    if smoothed is not None:
        if use_store:
            score_stats = score_payloads_from_store(jersey_store, smoothed, fit.model)
        else:
            score_stats = score_payloads_with_jersey_model(video_path, smoothed, fit.model)
        retrack_started = time.perf_counter()
        new_results: dict[str, dict] = {}
        for seg_id in results:
            payload = smoothed.get(seg_id)
            if payload is None:
                continue
            seg_lc = _load_low_conf_for_payload(detections_dir, seg_id, payload)
            new_results[seg_id] = build_clip_tracks(
                payload,
                TrackerConfig(profile="continuity"),
                low_conf_by_frame=seg_lc,
            )
            new_results[seg_id]["camera_fingerprint"] = camera_output_fingerprint(payload)
            new_results[seg_id]["camera_input_mode"] = (
                "game_smoothed_reused" if smooth_state == "smoothed" else "game_smoothed_inline"
            )
            new_results[seg_id]["npclf_topology"] = npclf_topology if has_clf else "off"
        if has_clf:
            for result in new_results.values():
                pool_rink_track_classifications(result)
            n_split = sum(
                split_nonplayer_chimeras(result, sync_splits=join_cfg.sync_split_track_ids)
                for result in new_results.values()
            )
        else:
            n_split = 0
        n_camera = persistence_camera_veto(new_results)
        for seg_id, result in new_results.items():
            seg = identity_segs.get(seg_id)
            if seg is not None:
                home_def_side = _segment_home_defending_side(game_periods, seg)
                split_identity_chimeras(
                    result,
                    seg,
                    identity_width=float(seg.get("identity_frame_width") or 1920.0),
                    goalie_ids=goalie_ids,
                    home_defending_side=home_def_side,
                    split_bridged=join_cfg.split_bridged_chimeras,
                    sync_splits=join_cfg.sync_split_track_ids,
                )
        score_stats["retrack_wall_s"] = round(time.perf_counter() - retrack_started, 3)
        score_stats["nonplayer_chimera_splits"] = n_split
        score_stats["camera_persistence_tracks"] = n_camera
        meta["scoring"] = score_stats
        print(
            f"[game_tracks] blind jersey-color re-track done: score={score_stats['wall_s']:.2f}s, "
            f"retrack={score_stats['retrack_wall_s']:.1f}s, splits={n_split}, cam={n_camera}",
            flush=True,
        )
        return new_results, "jersey_color_recovered", meta, score_stats

    # Rejoin path (no smoothed payloads in memory): score detections in place,
    # re-pool track classifications, re-run chimera splits and persistence veto.
    score_stats = score_payloads_with_jersey_model(video_path, results, fit.model)
    repool_started = time.perf_counter()
    for result in results.values():
        _repool_tracks_after_jersey_scoring(result)
    n_split = sum(
        split_nonplayer_chimeras(result, sync_splits=join_cfg.sync_split_track_ids)
        for result in results.values()
    )
    n_camera = persistence_camera_veto(results)
    for seg_id, result in results.items():
        for tr in result["tracks"]:
            _sync_track_team_from_clf(tr)
        seg = identity_segs.get(seg_id)
        if seg is not None:
            home_def_side = _segment_home_defending_side(game_periods, seg)
            split_identity_chimeras(
                result,
                seg,
                identity_width=float(seg.get("identity_frame_width") or 1920.0),
                goalie_ids=goalie_ids,
                home_defending_side=home_def_side,
                split_bridged=join_cfg.split_bridged_chimeras,
                sync_splits=join_cfg.sync_split_track_ids,
            )
    score_stats["repool_split_wall_s"] = round(time.perf_counter() - repool_started, 3)
    score_stats["nonplayer_chimera_splits"] = n_split
    score_stats["camera_persistence_tracks"] = n_camera
    meta["scoring"] = score_stats
    print(
        f"[game_tracks] blind jersey-color rejoin done: score={score_stats['wall_s']:.1f}s, "
        f"repool+split={score_stats['repool_split_wall_s']:.1f}s, splits={n_split}, cam={n_camera}",
        flush=True,
    )
    return results, "jersey_color_recovered", meta, score_stats


def _rejoin(
    out_dir: Path,
    segments_dir: Path,
    game_id: str,
    *,
    graph_mode: str = "off",
    roster_players: list | None = None,
    continuity_cfg=None,
    season_start: int | None = None,
    base_directory=None,
    join_config: IdentityJoinConfig | None = None,
    video_path: str | Path | None = None,
    game_root: Path | None = None,
) -> int:
    """Re-attach identities over existing tracks JSONs (no camera re-smoothing)."""
    join_cfg = join_config or DEFAULT_JOIN
    paths = sorted(out_dir.glob(f"{game_id}_seg*.tracks.json"))
    if not paths:
        raise SystemExit(f"no tracks in {out_dir} — run the full game_tracks first")
    # Carry the full run's provenance forward (camera_dir, camera_input_mode,
    # npclf_topology, ...): a rejoin changes only the identity join, and the
    # orchestrator's stage table reads camera_input_mode from this summary.
    summary_path = out_dir / "game_tracks_summary.json"
    previous: dict = {}
    if summary_path.exists():
        try:
            previous = read_json(summary_path)
        except (OSError, ValueError):
            previous = {}
    summary = {k: v for k, v in previous.items()
               if k not in ("game", "segments", "total_tracks", "total_identified")}
    summary.update({"game": game_id, "segments": [], "team_mode_rule": team_mode_rule(),
                    "rejoined_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    t0 = time.time()
    results = {path.stem.split(".")[0]: read_json(path) for path in paths}
    for result in results.values():
        if join_cfg.sync_split_track_ids or (continuity_cfg is not None and continuity_cfg.clear_orphan_track_ids):
            valid_tids = {int(tr["track_id"]) for tr in result.get("tracks") or ()}
            for fr in result.get("frames") or ():
                for p in fr.get("players") or ():
                    tid = p.get("track_id")
                    if tid is not None and int(tid) not in valid_tids:
                        p["track_id"] = None
        prune_untracked_frame_players(result)
        # Legacy reversed games swapped tracks[].clf/team without swapping
        # per-frame detection labels; align frame detections once before
        # chimera splits re-pool from frame["players"].
        if (result.get("team_label_check") or {}).get("reversed") and not result.get("frame_players_team_reversed"):
            _swap_frame_player_team_labels(result)
            result["frame_players_team_reversed"] = True
        for tr in result["tracks"]:
            tr.pop("identity", None)
            tr.pop("camera_persistence", None)
            _sync_track_team_from_clf(tr)
    # stored per-detection clf labels allow the chimera split on rejoin too
    # (idempotent: already-split fragments are label-homogeneous)
    n_split = sum(
        split_nonplayer_chimeras(result, sync_splits=join_cfg.sync_split_track_ids)
        for result in results.values()
    )
    n_camera = persistence_camera_veto(results)
    for result in results.values():
        for tr in result["tracks"]:
            _sync_track_team_from_clf(tr)
    print(f"[game_tracks] rejoin: {n_split} chimera splits, persistence flagged {n_camera} camera tracks", flush=True)
    goalie_ids = _game_goalie_ids(game_id, season_start, base_directory)
    game_periods = _game_periods(game_id, season_start, base_directory)
    identity_segs, team_labels = _split_and_judge_teams(
        [(key, int(key.rsplit("seg", 1)[1]), result) for key, result in results.items()],
        segments_dir,
        goalie_ids=goalie_ids,
        game_periods=game_periods,
        join_config=join_cfg,
    )
    jersey_meta: dict | None = None
    if team_labels == "blind" and join_cfg.blind_jersey_color:
        resolved_video = _resolve_blind_video_path(video_path, game_root, game_id, results)
        results, team_labels, jersey_meta, _score_stats = _apply_blind_jersey_color_recovery(
            game_id=game_id,
            results=results,
            identity_segs=identity_segs,
            join_cfg=join_cfg,
            goalie_ids=goalie_ids,
            game_periods=game_periods,
            video_path=resolved_video,
            smoothed=None,
        )
        summary["jersey_color_model"] = jersey_meta
    if team_labels == "blind":
        for key, result in results.items():
            seg = identity_segs.get(key)
            if seg is not None:
                home_def_side = _segment_home_defending_side(game_periods, seg)
                split_identity_chimeras(
                    result,
                    seg,
                    identity_width=float(seg.get("identity_frame_width") or 1920.0),
                    goalie_ids=goalie_ids,
                    home_defending_side=home_def_side,
                    split_bridged=join_cfg.split_bridged_chimeras,
                    blind=True,
                    sync_splits=join_cfg.sync_split_track_ids,
                )
    verified_sides: dict[int, str] | None = None
    verified_audit: dict[int, dict] | None = None
    if verify_defending_side_enabled(join_cfg.verify_defending_side):
        verified_sides, verified_audit = verify_period_defending_sides(
            [(key, result, identity_segs.get(key)) for key, result in results.items()],
            game_periods,
            team_labels=team_labels,
            goalie_ids=goalie_ids,
            iou_thresh=join_cfg.iou,
        )
        summary["defending_side_verification"] = {str(p): info for p, info in sorted(verified_audit.items())}
        overridden_periods = {
            p for p, info in verified_audit.items() if info.get("status") in ("overridden", "inferred_no_pbp")
        }
        if overridden_periods:
            desc = ", ".join(
                f"P{p}:{verified_audit[p]['pbp_side']}->{verified_audit[p]['effective_side']}({verified_audit[p]['status']})"
                for p in sorted(overridden_periods)
            )
            print(f"[game_tracks] period defending sides overridden: {desc}", flush=True)
            for key, result in results.items():
                seg = identity_segs.get(key)
                if seg is not None and seg.get("period") is not None and int(seg["period"]) in overridden_periods:
                    eff_side, _ = _effective_segment_home_defending_side(
                        game_periods, seg, verified_sides, verified_audit
                    )
                    split_identity_chimeras(
                        result,
                        seg,
                        identity_width=float(seg.get("identity_frame_width") or 1920.0),
                        goalie_ids=goalie_ids,
                        home_defending_side=eff_side,
                        split_bridged=join_cfg.split_bridged_chimeras,
                        blind=(team_labels == "blind"),
                        sync_splits=join_cfg.sync_split_track_ids,
                    )
    use_shift_join = shift_aware_join_enabled(join_cfg.shift_aware_join)
    game_shifts = _load_game_shifts(game_id, season_start, base_directory) if use_shift_join else None
    game_roster = _load_game_roster(game_id, season_start, base_directory) if use_shift_join else None
    collapsed_sides: frozenset[str] = frozenset()
    ps_bias: dict[int, float] = {}
    if use_shift_join and game_shifts is not None:
        # Pool full-game segment headers when rejoining a subset of segments so
        # team-collapse detection and off-ice player_scores debiasing stay consistent.
        all_game_segs = dict(identity_segs)
        if segments_dir.is_dir():
            for sp in sorted(segments_dir.glob("seg_*.json")):
                seg_num = int(sp.stem.split("_")[1])
                seg_key = f"{game_id}_seg{seg_num:04d}"
                if seg_key not in all_game_segs:
                    try:
                        all_game_segs[seg_key] = read_json(sp)
                    except (OSError, ValueError):
                        pass
        if os.getenv("HOCKEYVISION_STRICT_SHIFT_EXCLUSION") == "1" or os.getenv("HOCKEYVISION_SHIFT_CONTINUITY") == "1":
            game_shifts.check_periods(all_game_segs.values(), season_start, base_directory)
        collapsed_sides = _detect_collapsed_teams(all_game_segs, game_roster)
        ps_bias = _compute_off_ice_ps_bias(all_game_segs, game_roster, game_shifts, collapsed_sides)
        if collapsed_sides:
            print(
                f"[game_tracks] shift-aware join: collapsed_sides={sorted(collapsed_sides)}, "
                f"debiased_skaters={len(ps_bias)}",
                flush=True,
            )
        for key in list(results):
            seg = identity_segs.get(key)
            if seg is not None:
                identity_segs[key] = _filter_off_ice_identity_segment(
                    seg, game_shifts, collapsed_sides=collapsed_sides
                )

    for path in paths:
        result = results[path.stem.split(".")[0]]
        num = int(path.stem.rsplit("seg", 1)[1].split(".")[0])
        seg = identity_segs.get(path.stem.split(".")[0])
        home_def_side, side_verified = _effective_segment_home_defending_side(
            game_periods, seg, verified_sides, verified_audit
        )
        if seg is not None:
            identity_width = float(seg.get("identity_frame_width") or 1920.0)
            result = attach_identities(
                result,
                seg,
                config=join_cfg,
                identity_width=identity_width,
                team_labels=team_labels,
                goalie_ids=goalie_ids,
                home_defending_side=home_def_side,
                shifts=game_shifts,
                roster=game_roster,
                collapsed_sides=collapsed_sides,
                ps_bias=ps_bias,
            )
            if jersey_meta is not None:
                result.setdefault("team_label_check", {})["jersey_color_model"] = jersey_meta
            graph_diagnostic = None
            if graph_mode != "off":
                graph_result, graph_diagnostic = _apply_graph_mode(
                    result, seg, roster_players or [], identity_width=identity_width
                )
                if graph_mode == "shadow":
                    write_json(out_dir / f"{path.stem.split('.')[0]}.tracks.graph.json", graph_result)
                else:
                    result = graph_result
                    _strip_implausible_goalies(result, goalie_ids, home_def_side)
                    _reconcile_named_track_teams(result)
            if continuity_cfg is not None:
                from deephockeyvision.tracking.continuity import apply_continuity

                apply_continuity(
                    result,
                    continuity_cfg,
                    identity_seg=seg,
                    shifts=game_shifts,
                    identity_width=identity_width,
                    goalie_ids=goalie_ids,
                )
        else:
            result["tracks_identified"] = 0
            graph_diagnostic = None
        prune_orphaned_low_conf_frame_players(result)
        from deephockeyvision.tracking.camera_validity import filter_nonbroadcast_track_frames

        filter_nonbroadcast_track_frames(result)
        _stamp_goalies(result, game_id, season_start, base_directory, goalie_ids=goalie_ids)
        _reconcile_named_track_teams(result)
        apply_defending_crease_team_prior(
            result, home_def_side, goalie_ids=goalie_ids, defending_side_verified=side_verified
        )
        write_json(path, result)
        summary["segments"].append(
            {
                "segment": num,
                "tracks": result["n_tracks"],
                "identified": result.get("tracks_identified", 0),
                "identity_graph": None
                if graph_diagnostic is None
                else {
                    "mode": graph_mode,
                    "routed_windows": graph_diagnostic["routed_windows"],
                    "evaluated_windows": graph_diagnostic["evaluated_windows"],
                    "accepted_frames": graph_diagnostic["accepted_frames"],
                },
            }
        )
    summary["total_tracks"] = sum(s["tracks"] for s in summary["segments"])
    summary["total_identified"] = sum(s["identified"] for s in summary["segments"])
    write_json(out_dir / "game_tracks_summary.json", summary)
    print(f"[game_tracks] rejoin {game_id}: {summary['total_tracks']} tracks, {summary['total_identified']} identified in {time.time()-t0:.0f}s")
    return 0


def _default_camera_dir(root: Path, game_id: str) -> Path:
    """Prefer the automatic complete-game smoother output when it exists.

    ``rink.game_batch`` now finishes successful full-game runs in the sibling
    ``camera_smoothed`` directory.  Keeping ``game_tracks`` pointed at raw
    ``camera`` by default made the next stage repeat the expensive smoother
    and, worse, left two independently generated smoothed products for one
    game.  Presence is only the routing hint; :func:`_game_smoothed_state`
    validates the complete game lock before any output is built.
    """
    smoothed = root / "camera_smoothed"
    if any(smoothed.glob(f"{game_id}_seg*.json")):
        return smoothed
    return root / "camera"


def _game_smoothed_state(
    payloads: dict[str, dict], expected_members: list[str] | None = None
) -> str:
    """Classify a camera cohort as raw, valid-smoothed, mixed, or invalid.

    A valid cohort is not merely a set of payloads containing
    ``camera_smooth``. Every smoother stamp must be self-verifying, use the
    production contract, name the same complete game-lock membership, and
    cover exactly the payloads being consumed. This prevents a resumed or
    season-renamed run from silently combining partial smoother generations.
    """
    if not payloads:
        return "raw"
    stamps = [(payload.get("camera_smooth") or {}).get("provenance") for payload in payloads.values()]
    present = [isinstance(stamp, dict) for stamp in stamps]
    if any(present) and not all(present):
        return "mixed"
    if not any(present):
        return "raw"

    expected = sorted(expected_members if expected_members is not None else payloads)
    if sorted(payloads) != expected:
        return "invalid"
    for stamp in stamps:
        if not is_valid_stamp(stamp):
            return "invalid"
        if stamp.get("contract") != CAMERA_SMOOTHER_CONTRACT:
            return "invalid"
        if stamp.get("game_lock") is not True:
            return "invalid"
        if sorted(stamp.get("game_lock_members") or []) != expected:
            return "invalid"
    return "smoothed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True)
    parser.add_argument("--video", help="A local copy of the camera run's recording")
    parser.add_argument(
        "--camera-dir",
        default=None,
        help=(
            "Camera payload directory. Default: games/<game>/camera_smoothed when the "
            "automatic game-locked smoother output exists, otherwise games/<game>/camera."
        ),
    )
    parser.add_argument("--out-dir", default=None, help="Default: games/<game>/tracks")
    parser.add_argument(
        "--rejoin",
        action="store_true",
        help="Re-run only the identity join over EXISTING <seg>.tracks.json (no re-smoothing) — "
        "seconds instead of minutes; use after a join-logic/threshold change.",
    )
    parser.add_argument("--season-start", type=int, default=t_config.DEFAULT_SEASON_START)
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--nonplayer-clf", default=None,
                        help="Standalone classifier to veto ref/not-on-ice rink tracks; defaults to "
                             "config.production_nonplayer_clf. Use --no-nonplayer-clf to disable.")
    parser.add_argument("--no-nonplayer-clf", action="store_true")
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--npclf-topology",
        choices=("pipelined", "serial"),
        default="pipelined",
        help=(
            "Production default overlaps video decode, crop preparation, and one-owner GPU "
            "inference. 'serial' retains the previous exact A/B path."
        ),
    )
    parser.add_argument(
        "--identity-graph",
        choices=("off", "shadow", "apply"),
        default="apply",
        help="Bounded safe graph correction (default: apply); shadow writes *.tracks.graph.json; off uses the legacy join.",
    )
    parser.add_argument(
        "--continuity",
        choices=("off", "p1a-only", "on", "full"),
        default="full",
        help="Continuity stack after the join+graph. 'full' (default) = P1a overlap "
        "resolution + P1b concurrent coalesce-and-resmooth + P2a boundary-gated fragment "
        "stitch (the audited ~2%% stitch residual is accepted — it extends "
        "already-wrong segments, mints no new wrong samples). 'on' = P1a+P1b; "
        "'p1a-only'/'off' = staged escape hatches.",
    )
    parser.add_argument(
        "--blind-jersey-color",
        dest="blind_jersey_color",
        action="store_true",
        default=DEFAULT_JOIN.blind_jersey_color,
        help="Enable self-supervised per-game jersey-color team recovery on blind games.",
    )
    parser.add_argument(
        "--no-blind-jersey-color",
        dest="blind_jersey_color",
        action="store_false",
        help="Disable self-supervised per-game jersey-color team recovery (rollback).",
    )
    parser.add_argument(
        "--verify-defending-side",
        dest="verify_defending_side",
        action="store_true",
        default=None,
        help="Enable empirical per-period home_defending_side verification against crease evidence.",
    )
    parser.add_argument(
        "--no-verify-defending-side",
        dest="verify_defending_side",
        action="store_false",
        help="Disable empirical per-period home_defending_side verification (rollback).",
    )
    parser.add_argument(
        "--crease-cage-track-guard",
        dest="crease_cage_track_guard",
        action="store_true",
        default=None,
        help="Enable Stage-3 crease-crossing goalie/skater swap guard, goal-cage bbox stretch/giant-box guard, and continuity hardening.",
    )
    parser.add_argument(
        "--no-crease-cage-track-guard",
        dest="crease_cage_track_guard",
        action="store_false",
        help="Disable Stage-3 crease/goal-cage tracking guards (rollback).",
    )
    parser.add_argument(
        "--shift-aware-join",
        dest="shift_aware_join",
        action="store_true",
        default=None,
        help="Enable shift-aware Stage-3 line-change splits, off-ice vote gating, team-conflict override & collapsed-team recovery.",
    )
    parser.add_argument(
        "--no-shift-aware-join",
        dest="shift_aware_join",
        action="store_false",
        help="Disable shift-aware Stage-3 identity join (rollback).",
    )
    args = parser.parse_args(argv)
    if args.crease_cage_track_guard is not None:
        os.environ["HOCKEYVISION_CREASE_CAGE_TRACK_GUARD"] = "1" if args.crease_cage_track_guard else "0"
    from dataclasses import replace as _dc_replace

    join_cfg = _dc_replace(
        DEFAULT_JOIN,
        blind_jersey_color=bool(args.blind_jersey_color),
        verify_defending_side=args.verify_defending_side,
        shift_aware_join=args.shift_aware_join,
    )

    clf = None
    if not args.no_nonplayer_clf:
        from deephockeyvision.identity.nonplayer_clf import load_classifier
        clf_path = args.nonplayer_clf or str(i_config.production_nonplayer_clf(args.base_directory))
        clf = load_classifier(clf_path, device=args.device)
        print(f"[game_tracks] rink-track veto: standalone classifier {clf_path}", flush=True)

    root = i_config.identity_intermediate_dir(args.season_start, args.base_directory) / "games" / args.game
    camera_dir = Path(args.camera_dir) if args.camera_dir else _default_camera_dir(root, args.game)
    out_dir = Path(args.out_dir) if args.out_dir else root / "tracks"
    segments_dir = root / "segments"
    out_dir.mkdir(parents=True, exist_ok=True)

    roster_players = (
        _graph_roster(args.game, args.season_start, args.base_directory)
        if args.identity_graph != "off"
        else None
    )
    from deephockeyvision.tracking.continuity import ContinuityConfig

    continuity_cfg = ContinuityConfig(
        enabled=args.continuity in ("full", "on", "p1a-only"),
        p1b_enabled=args.continuity in ("full", "on"),
        stitch_enabled=args.continuity == "full",
    )

    if args.rejoin:
        return _rejoin(
            out_dir,
            segments_dir,
            args.game,
            graph_mode=args.identity_graph,
            roster_players=roster_players,
            continuity_cfg=continuity_cfg,
            season_start=args.season_start,
            base_directory=args.base_directory,
            join_config=join_cfg,
            video_path=args.video,
            game_root=root,
        )

    payloads: dict[str, dict] = {}
    for path in sorted(camera_dir.glob(f"{args.game}_seg*.json")):
        payload = read_json(path)
        if payload.get("frames") and payload.get("frame_size"):
            payloads[path.stem] = payload
    if not payloads:
        raise SystemExit(f"no camera payloads in {camera_dir} — run rink.game_batch first")
    from deephockeyvision.metrics.gamedata import pinned_recording_inputs
    pinned = pinned_recording_inputs(root)
    decode_video = args.video or (str(pinned[0]) if pinned else None)
    t0 = time.time()
    expected_members = sorted(
        f"{args.game}_seg{int(path.stem.rsplit('_', 1)[1]):04d}"
        for path in segments_dir.glob("seg_*.json")
    )
    smooth_state = _game_smoothed_state(
        payloads, expected_members=expected_members or None
    )
    if smooth_state == "mixed":
        raise SystemExit(
            f"mixed raw/smoothed camera payloads in {camera_dir}; refusing to build "
            "tracks from an incoherent camera generation"
        )
    if smooth_state == "invalid":
        raise SystemExit(
            f"invalid or incomplete game-locked smoother provenance in {camera_dir}; "
            "rerun rink.game_batch for the complete game"
        )
    if smooth_state == "smoothed":
        smoothed = payloads
        print(
            f"[game_tracks] {len(payloads)} production-smoothed camera segments; "
            "reusing the automatic game-locked output",
            flush=True,
        )
    else:
        print(
            f"[game_tracks] {len(payloads)} raw camera segments; smoothing with game mount lock...",
            flush=True,
        )
        smoothed = smooth_game_cameras(payloads)
        print(f"[game_tracks] smoothing done in {time.time()-t0:.0f}s", flush=True)

    # Build all segment tracks first, then run the cross-segment persistence
    # camera veto (P3), then attach identities (which skips vetoed tracks).
    results: dict[str, dict] = {}
    npclf_stats: list[dict] = []
    physical_track_s = 0.0
    jersey_store = None
    jdesc_home_dets = 0
    jdesc_away_dets = 0
    if join_cfg.blind_jersey_color and clf is not None:
        from deephockeyvision.tracking.blind_jersey_color import JerseyDescriptorStore

        jersey_store = JerseyDescriptorStore()
    use_fast_npclf = fast_npclf_enabled()
    use_fast_cpu = fast_stage3_cpu_enabled()
    shared_npclf_cap = None
    shared_npclf_path: str | None = None
    shared_npclf_pos = [-1]
    n_track_workers = min(4, max(2, (os.cpu_count() or 4) // 4)) if (use_fast_cpu and len(smoothed) >= 2) else 0
    track_pool = ProcessPoolExecutor(max_workers=n_track_workers) if n_track_workers >= 2 else None
    pending_tracks: list[tuple[str, object]] = []
    max_pending_tracks = max(2, n_track_workers * 2) if n_track_workers else 0
    try:
        for seg_id, payload in smoothed.items():
            try:
                if clf is not None:
                    if decode_video:
                        payload = {**payload, "video_path": decode_video}
                    seg_cap = None
                    seg_cap_pos = None
                    if use_fast_npclf and args.npclf_topology == "pipelined":
                        vpath_str = str(payload.get("video_path") or "")
                        if vpath_str:
                            if shared_npclf_cap is None or shared_npclf_path != vpath_str:
                                if shared_npclf_cap is not None:
                                    shared_npclf_cap.release()
                                shared_npclf_cap = _open_npclf_video(vpath_str)
                                shared_npclf_path = vpath_str
                                shared_npclf_pos = [-1]
                            seg_cap = shared_npclf_cap
                            seg_cap_pos = shared_npclf_pos
                    npclf_stats.append(
                        classify_rink_detections(
                            payload,
                            clf,
                            args.device,
                            topology=args.npclf_topology,
                            jersey_desc_store=jersey_store,
                            shared_cap=seg_cap,
                            shared_cap_pos=seg_cap_pos,
                            fast_npclf=use_fast_npclf,
                        )
                    )
                    filter_not_on_ice_detections(payload)
                    if jersey_store is not None:
                        for fr in payload.get("frames") or ():
                            for p in fr.get("players") or ():
                                lab = p.get("clf")
                                if lab == "home":
                                    jdesc_home_dets += 1
                                elif lab == "away":
                                    jdesc_away_dets += 1
                        tot_ha = jdesc_home_dets + jdesc_away_dets
                        if tot_ha >= 1000:
                            dom = max(jdesc_home_dets, jdesc_away_dets) / float(tot_ha)
                            if dom < 0.72:
                                # Balanced normal/reversed game: stop capturing immediately (+0.0s on remaining segments).
                                jersey_store.clear()
                                jersey_store = None
                                from deephockeyvision.tracking.blind_jersey_color import strip_transient_jersey_keys

                                strip_transient_jersey_keys(smoothed)
                                strip_transient_jersey_keys(results)
                seg_low_conf = _load_low_conf_for_payload(root / "detections", seg_id, payload)
                if track_pool is not None:
                    cam_fp = camera_output_fingerprint(payload)
                    submit_t0 = time.perf_counter()
                    fut = track_pool.submit(
                        _track_segment_worker,
                        payload,
                        smooth_state,
                        args.npclf_topology,
                        clf is not None,
                        cam_fp,
                        seg_low_conf,
                    )
                    pending_tracks.append((seg_id, fut))
                    while len(pending_tracks) >= max_pending_tracks:
                        done_seg, done_fut = pending_tracks.pop(0)
                        try:
                            results[done_seg] = done_fut.result()
                        except (ValueError, KeyError) as exc:
                            print(f"[game_tracks] {done_seg} FAILED: {exc}", flush=True)
                    physical_track_s += time.perf_counter() - submit_t0
                else:
                    track_started = time.perf_counter()
                    results[seg_id] = build_clip_tracks(
                        payload,
                        TrackerConfig(profile="continuity"),
                        low_conf_by_frame=seg_low_conf,
                    )
                    physical_track_s += time.perf_counter() - track_started
                    results[seg_id]["camera_fingerprint"] = camera_output_fingerprint(payload)
                    results[seg_id]["camera_input_mode"] = (
                        "game_smoothed_reused" if smooth_state == "smoothed" else "game_smoothed_inline"
                    )
                    results[seg_id]["npclf_topology"] = args.npclf_topology if clf is not None else "off"
            except (ValueError, KeyError) as exc:
                print(f"[game_tracks] {seg_id} FAILED: {exc}", flush=True)
        if pending_tracks:
            drain_t0 = time.perf_counter()
            for done_seg, done_fut in pending_tracks:
                try:
                    results[done_seg] = done_fut.result()
                except (ValueError, KeyError) as exc:
                    print(f"[game_tracks] {done_seg} FAILED: {exc}", flush=True)
            pending_tracks.clear()
            physical_track_s += time.perf_counter() - drain_t0
    finally:
        if track_pool is not None:
            track_pool.shutdown(wait=True)
        if shared_npclf_cap is not None:
            shared_npclf_cap.release()
    if clf is not None:
        for seg_id, result in results.items():
            pool_rink_track_classifications(result)
        n_split = sum(
            split_nonplayer_chimeras(result, sync_splits=join_cfg.sync_split_track_ids)
            for result in results.values()
        )
        n_clf = sum(1 for r in results.values() for tr in r["tracks"] if (tr.get("clf") or {}).get("pred") in ("ref", "not_on_ice"))
        print(
            f"[game_tracks] classifier: {n_clf} ref/not-on-ice tracks vetoed, "
            f"{n_split} non-player chimeras split; npclf={sum(row.get('wall_s', 0.0) for row in npclf_stats):.0f}s "
            f"physical-track={physical_track_s:.0f}s ({time.time()-t0:.0f}s elapsed)",
            flush=True,
        )
    # after the split so stationary camera fragments (freed from merged player
    # tracks) can recur across segments and be caught here too
    n_camera = persistence_camera_veto(results)
    print(f"[game_tracks] persistence veto flagged {n_camera} camera tracks ({time.time()-t0:.0f}s)", flush=True)

    summary = {
        "game": args.game,
        "segments": [],
        "camera_dir": str(camera_dir),
        "camera_input_mode": (
            "game_smoothed_reused" if smooth_state == "smoothed" else "game_smoothed_inline"
        ),
        "npclf_topology": args.npclf_topology if clf is not None else "off",
        "camera_persistence_tracks": n_camera,
        "team_mode_rule": team_mode_rule(),
    }
    post_started = time.perf_counter()
    goalie_ids = _game_goalie_ids(args.game, args.season_start, args.base_directory)
    game_periods = _game_periods(args.game, args.season_start, args.base_directory)
    identity_segs, team_labels = _split_and_judge_teams(
        [(seg_id, int(seg_id.rsplit("seg", 1)[1]), result) for seg_id, result in results.items()],
        segments_dir,
        goalie_ids=goalie_ids,
        game_periods=game_periods,
        join_config=join_cfg,
    )
    jersey_meta: dict | None = None
    blind_color_wall_s = 0.0
    if team_labels == "blind" and join_cfg.blind_jersey_color:
        bc_started = time.perf_counter()
        resolved_video = _resolve_blind_video_path(decode_video, root, args.game, smoothed)
        results, team_labels, jersey_meta, _score_stats = _apply_blind_jersey_color_recovery(
            game_id=args.game,
            results=results,
            identity_segs=identity_segs,
            join_cfg=join_cfg,
            goalie_ids=goalie_ids,
            game_periods=game_periods,
            video_path=resolved_video,
            smoothed=smoothed,
            jersey_store=jersey_store,
            smooth_state=smooth_state,
            npclf_topology=args.npclf_topology,
            has_clf=clf is not None,
            detections_dir=root / "detections",
        )
        blind_color_wall_s = time.perf_counter() - bc_started
        summary["jersey_color_model"] = jersey_meta
        if jersey_meta.get("activated"):
            summary["camera_persistence_tracks"] = int(
                (jersey_meta.get("scoring") or {}).get("camera_persistence_tracks", n_camera)
            )
    if jersey_store is not None:
        jersey_store.clear()
        jersey_store = None
    if join_cfg.blind_jersey_color:
        from deephockeyvision.tracking.blind_jersey_color import strip_transient_jersey_keys

        strip_transient_jersey_keys(smoothed)
        strip_transient_jersey_keys(results)
    if team_labels == "blind":
        for seg_id, result in results.items():
            seg = identity_segs.get(seg_id)
            if seg is not None:
                home_def_side = _segment_home_defending_side(game_periods, seg)
                split_identity_chimeras(
                    result,
                    seg,
                    identity_width=float(seg.get("identity_frame_width") or 1920.0),
                    goalie_ids=goalie_ids,
                    home_defending_side=home_def_side,
                    split_bridged=join_cfg.split_bridged_chimeras,
                    blind=True,
                    sync_splits=join_cfg.sync_split_track_ids,
                )
    verified_sides: dict[int, str] | None = None
    verified_audit: dict[int, dict] | None = None
    if verify_defending_side_enabled(join_cfg.verify_defending_side):
        verified_sides, verified_audit = verify_period_defending_sides(
            [(seg_id, result, identity_segs.get(seg_id)) for seg_id, result in results.items()],
            game_periods,
            team_labels=team_labels,
            goalie_ids=goalie_ids,
            iou_thresh=join_cfg.iou,
        )
        summary["defending_side_verification"] = {str(p): info for p, info in sorted(verified_audit.items())}
        overridden_periods = {
            p for p, info in verified_audit.items() if info.get("status") in ("overridden", "inferred_no_pbp")
        }
        if overridden_periods:
            desc = ", ".join(
                f"P{p}:{verified_audit[p]['pbp_side']}->{verified_audit[p]['effective_side']}({verified_audit[p]['status']})"
                for p in sorted(overridden_periods)
            )
            print(f"[game_tracks] period defending sides overridden: {desc}", flush=True)
            for seg_id, result in results.items():
                seg = identity_segs.get(seg_id)
                if seg is not None and seg.get("period") is not None and int(seg["period"]) in overridden_periods:
                    eff_side, _ = _effective_segment_home_defending_side(
                        game_periods, seg, verified_sides, verified_audit
                    )
                    split_identity_chimeras(
                        result,
                        seg,
                        identity_width=float(seg.get("identity_frame_width") or 1920.0),
                        goalie_ids=goalie_ids,
                        home_defending_side=eff_side,
                        split_bridged=join_cfg.split_bridged_chimeras,
                        blind=(team_labels == "blind"),
                        sync_splits=join_cfg.sync_split_track_ids,
                    )
    use_shift_join = shift_aware_join_enabled(join_cfg.shift_aware_join)
    game_shifts = _load_game_shifts(args.game, args.season_start, args.base_directory) if use_shift_join else None
    game_roster = _load_game_roster(args.game, args.season_start, args.base_directory) if use_shift_join else None
    collapsed_sides: frozenset[str] = frozenset()
    ps_bias: dict[int, float] = {}
    if use_shift_join and game_shifts is not None:
        # Pool full-game segment headers when rejoining a subset of segments so
        # team-collapse detection and off-ice player_scores debiasing stay consistent.
        all_game_segs = dict(identity_segs)
        if segments_dir.is_dir():
            for sp in sorted(segments_dir.glob("seg_*.json")):
                seg_num = int(sp.stem.split("_")[1])
                seg_key = f"{args.game}_seg{seg_num:04d}"
                if seg_key not in all_game_segs:
                    try:
                        all_game_segs[seg_key] = read_json(sp)
                    except (OSError, ValueError):
                        pass
        if os.getenv("HOCKEYVISION_STRICT_SHIFT_EXCLUSION") == "1" or os.getenv("HOCKEYVISION_SHIFT_CONTINUITY") == "1":
            game_shifts.check_periods(all_game_segs.values(), args.season_start, args.base_directory)
        collapsed_sides = _detect_collapsed_teams(all_game_segs, game_roster)
        ps_bias = _compute_off_ice_ps_bias(all_game_segs, game_roster, game_shifts, collapsed_sides)
        if collapsed_sides:
            print(
                f"[game_tracks] shift-aware join: collapsed_sides={sorted(collapsed_sides)}, "
                f"debiased_skaters={len(ps_bias)}",
                flush=True,
            )
        for seg_id in list(results):
            seg = identity_segs.get(seg_id)
            if seg is not None:
                identity_segs[seg_id] = _filter_off_ice_identity_segment(
                    seg, game_shifts, collapsed_sides=collapsed_sides
                )
    if use_fast_cpu and len(results) >= 2:
        n_post_workers = min(6, max(2, (os.cpu_count() or 4) // 2))
        post_futs: list[tuple[str, object]] = []
        with ProcessPoolExecutor(max_workers=n_post_workers) as post_pool:
            for seg_id, result in results.items():
                num = int(seg_id.rsplit("seg", 1)[1])
                seg = identity_segs.get(seg_id)
                home_def_side, side_verified = _effective_segment_home_defending_side(
                    game_periods, seg, verified_sides, verified_audit
                )
                post_futs.append(
                    (
                        seg_id,
                        post_pool.submit(
                            _finalize_segment_worker,
                            seg_id,
                            num,
                            result,
                            seg,
                            home_def_side,
                            side_verified,
                            join_cfg,
                            team_labels,
                            goalie_ids,
                            jersey_meta,
                            args.identity_graph,
                            roster_players or [],
                            continuity_cfg,
                            args.game,
                            args.season_start,
                            args.base_directory,
                            out_dir,
                            True,
                            game_shifts,
                            game_roster,
                            collapsed_sides,
                            ps_bias,
                        ),
                    )
                )
            for _seg_id_key, fut in post_futs:
                seg_id, num, n_tracks, n_ident, n_cam, graph_summary = fut.result()
                summary["segments"].append(
                    {
                        "segment": num,
                        "tracks": n_tracks,
                        "identified": n_ident,
                        "camera": n_cam,
                        "identity_graph": graph_summary,
                    }
                )
                print(
                    f"[game_tracks] {seg_id}: {n_tracks} tracks, {n_ident} identified, {n_cam} camera ({time.time()-t0:.0f}s)",
                    flush=True,
                )
    else:
        for seg_id, result in results.items():
            num = int(seg_id.rsplit("seg", 1)[1])
            graph_diagnostic = None
            seg = identity_segs.get(seg_id)
            home_def_side, side_verified = _effective_segment_home_defending_side(
                game_periods, seg, verified_sides, verified_audit
            )
            if seg is not None:
                identity_width = float(seg.get("identity_frame_width") or 1920.0)
                result = attach_identities(
                    result,
                    seg,
                    config=join_cfg,
                    identity_width=identity_width,
                    team_labels=team_labels,
                    goalie_ids=goalie_ids,
                    home_defending_side=home_def_side,
                    shifts=game_shifts,
                    roster=game_roster,
                    collapsed_sides=collapsed_sides,
                    ps_bias=ps_bias,
                )
                if jersey_meta is not None:
                    result.setdefault("team_label_check", {})["jersey_color_model"] = jersey_meta
                if args.identity_graph != "off":
                    graph_result, graph_diagnostic = _apply_graph_mode(
                        result,
                        seg,
                        roster_players or [],
                        identity_width=identity_width,
                        inplace=(use_fast_cpu and args.identity_graph != "shadow"),
                        fast_cpu=use_fast_cpu,
                    )
                    if args.identity_graph == "shadow":
                        write_json(out_dir / f"{seg_id}.tracks.graph.json", graph_result)
                    else:
                        result = graph_result
                        _strip_implausible_goalies(result, goalie_ids, home_def_side)
                        _reconcile_named_track_teams(result)
                from deephockeyvision.tracking.continuity import apply_continuity

                apply_continuity(
                    result,
                    continuity_cfg,
                    identity_seg=seg,
                    shifts=game_shifts,
                    identity_width=identity_width,
                    goalie_ids=goalie_ids,
                )
            else:
                result["tracks_identified"] = 0
            prune_orphaned_low_conf_frame_players(result)
            from deephockeyvision.tracking.camera_validity import filter_nonbroadcast_track_frames
            filter_nonbroadcast_track_frames(result)
            _stamp_goalies(result, args.game, args.season_start, args.base_directory, goalie_ids=goalie_ids)
            _reconcile_named_track_teams(result)
            apply_defending_crease_team_prior(
                result, home_def_side, goalie_ids=goalie_ids, defending_side_verified=side_verified
            )
            write_json(out_dir / f"{seg_id}.tracks.json", result)
            n_ident = result.get("tracks_identified", 0)
            n_cam = sum(1 for tr in result["tracks"] if tr.get("camera_persistence"))
            summary["segments"].append(
                {
                    "segment": num,
                    "tracks": result["n_tracks"],
                    "identified": n_ident,
                    "camera": n_cam,
                    "identity_graph": None
                    if graph_diagnostic is None
                    else {
                        "mode": args.identity_graph,
                        "routed_windows": graph_diagnostic["routed_windows"],
                        "evaluated_windows": graph_diagnostic["evaluated_windows"],
                        "accepted_frames": graph_diagnostic["accepted_frames"],
                    },
                }
            )
            print(f"[game_tracks] {seg_id}: {result['n_tracks']} tracks, {n_ident} identified, {n_cam} camera ({time.time()-t0:.0f}s)", flush=True)

    summary["total_tracks"] = sum(s["tracks"] for s in summary["segments"])
    summary["total_identified"] = sum(s["identified"] for s in summary["segments"])
    summary["stage_timing_sec"] = {
        "npclf_pipeline_wall": round(sum(row.get("wall_s", 0.0) for row in npclf_stats), 3),
        "npclf_decode_work": round(sum(row.get("decode_work_s", 0.0) for row in npclf_stats), 3),
        "npclf_preprocess_work": round(
            sum(row.get("preprocess_work_s", 0.0) for row in npclf_stats), 3
        ),
        "npclf_inference_work": round(
            sum(row.get("inference_work_s", 0.0) for row in npclf_stats), 3
        ),
        "npclf_classified_crops": sum(
            int(row.get("classified_crops", 0)) for row in npclf_stats
        ),
        "physical_tracking": round(physical_track_s, 3),
        "blind_jersey_color_wall": round(blind_color_wall_s, 3),
        "identity_graph_continuity_write": round(
            time.perf_counter() - post_started, 3
        ),
        "total_after_camera_load": round(time.time() - t0, 3),
        "note": "npclf decode/preprocess/inference work overlaps inside pipeline wall",
    }
    write_json(out_dir / "game_tracks_summary.json", summary)
    print(
        f"[game_tracks] {args.game}: {summary['total_tracks']} tracks, "
        f"{summary['total_identified']} identified -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
