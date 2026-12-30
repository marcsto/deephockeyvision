"""Output-layer track-continuity passes.

P1a — ``resolve_same_name_overlaps``: when one player owns two (or more)
temporally-overlapping named tracks, remove duplicated FABRICATED coverage:

1. **Tail/head truncation** (any rank): a track's contiguous run of
   interpolated rows at its start or end is dropped frame-by-frame where a
   same-named sibling holds a REAL row — the dying track's ghost-drift tail
   and a successor's interpolated lead-in. Contiguous truncation only, so a
   winner never acquires interior holes (codex round 2's comb objection
   applies to alternating interior removal, not to truncation).
2. **Interior shadow removal** (weaker ranks only, codex round-1 P1a
   verbatim): a weaker sibling's interpolated row is dropped where a
   stronger sibling has any row at that exact frame.

The overlap is typically the single detection flapping between two tracks
with Stage-C smoothing interpolating each side's gaps — the removed rows are
duplicated fabricated coverage, and the player's visible second dot.

Safety contract:

* real (non-interpolated) rows are NEVER removed — the two-real case is a
  box-dedup question, not a naming one, and stays a measured residual;
* the unique named coverage set ``{(player_id, frame_index)}`` is preserved
  exactly — a row is only removed where a kept named sibling covers that
  frame;
* per-frame duplicate names strictly decrease (or stay) — the same invariant
  direction ``identity_graph_product`` enforces;
* any invariant violation reverts the payload unchanged (fail closed).

The pass is config-gated and OFF by default: with ``enabled=False`` the
payload is byte-identical to today's output.
Shared by ``game_tracks``, ``failure_miner`` and ``production_goal_run`` so
the product and the rig cannot drift.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass

# Promoted 2026-12-14 (Tier A auto-promote): absorb occluded/fallen short
# unnamed head/tail fragments adjacent to a continuing named track
# (bkl-20261213-221838-3ee3). Shared across production_game_run and
# production_goal_run. HOCKEYVISION_SHORT_FRAG_RELINK=0 rolls back bit-identically.
DEFAULT_SHORT_FRAG_RELINK = True
_SHORT_FRAG_RELINK_ENV = "HOCKEYVISION_SHORT_FRAG_RELINK"


def short_frag_relink_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether occluded/fallen short-fragment absorption is active."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_SHORT_FRAG_RELINK_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_SHORT_FRAG_RELINK)


@dataclass(frozen=True)
class ContinuityConfig:
    enabled: bool = False  # OFF until promotion — off must be byte-equivalent
    # P2a — identity-keyed coalesce-only stitch. Both sides must
    # already carry the SAME player identity (each independently passed the
    # join gates) — one variable: coalescing, never identity propagation.
    stitch_enabled: bool = False
    stitch_max_gap_sec: float = 2.0  # G — swept on the fast tier only
    stitch_max_speed_in_s: float = 300.0  # implied bridge speed cap
    stitch_dist_floor_in: float = 15.0  # near-zero gaps demand near-continuity
    stitch_margin_in: float = 40.0  # mutual-best runner-up margin
    stitch_ledger_reals: int = 5  # boundary real rows per side for auditing
    # Crowded-boundary isolation (first audit round: all 7 cross-entity
    # stitches had another track hugging an endpoint — the flap's other rival).
    # Contested proxy not using reference data: reject if ANY other non-vetoed rival-owner
    # track holds a position this close to either endpoint within the
    # boundary window. The window matters (audit round 2): the rival whose
    # detection the flap stole has NO row at the exact boundary frame —
    # that is precisely why the merge happened — but exists frames away.
    stitch_isolation_in: float = 40.0
    stitch_isolation_window_frames: int = 6
    # Evidence floor per SIDE (audit round 3): the residual cross-entity
    # stitch had a correctly-gated geometry but a wrong-named right fragment —
    # upstream join imprecision the stitcher must not concatenate into a
    # sustained wrong name. Mirror the identity short-evidence rule and never
    # extend an inherited name.
    stitch_side_min_join_frames: int = 15
    stitch_side_min_conf: float = 0.8
    stitch_exclude_inherited: bool = True
    # Boundary identity-evidence consistency (round 5 / P2a-r2): aggregate
    # evidence can be strong while the name is WRONG at the boundary (a
    # chimera head/tail) — every val40 cross-entity specimen was this class.
    # The per-frame join evidence inside the boundary window must exist
    # (evidence-dark sides are rejected — the same boundaries that were
    # unauditable) and majority-agree with the side's label.
    stitch_boundary_window_frames: int = 45
    stitch_boundary_min_rows: int = 2
    stitch_boundary_majority: float = 0.6
    # P1b — coalesce-and-resmooth: CONCURRENT same-player tracks (the alternating-overlap
    # residual P1a leaves, plus exclusivity-blocked unnamed siblings whose
    # own join evidence passed every threshold for the SAME player) are
    # merged at the observation level and re-smoothed into ONE track.
    # Disjoint-in-time fragments stay P2a's domain — P1b never bridges gaps.
    p1b_enabled: bool = False
    p1b_absorb_blocked_siblings: bool = True
    # Do not merge two overlapping tracks into one trajectory when their
    # concurrent real detections sit far apart (physically distinct objects).
    p1b_max_concurrent_dist_in: float = 90.0
    # Default True in production (2026-12-11, Tier A auto-promote): clear dangling
    # orphan track_ids after continuity merges/drops and prune absorbed overlapping
    # duplicates. Set False to roll back.
    clear_orphan_track_ids: bool = True
    # Occluded/fallen short unnamed head/tail fragment absorption (Cycle 5,
    # bkl-20261213-221838-3ee3). None resolves via HOCKEYVISION_SHORT_FRAG_RELINK
    # / DEFAULT_SHORT_FRAG_RELINK.
    absorb_short_fragments: bool | None = None
    short_frag_min_reals: int = 3
    short_frag_max_reals: int = 15
    short_frag_max_frames: int = 25
    short_frag_host_min_reals: int = 20
    short_frag_host_min_conf: float = 0.60
    short_frag_max_gap_frames: int = 8
    short_frag_max_dist_in: float = 24.0
    short_frag_min_iou: float = 0.55
    short_frag_ambig_dist_in: float = 36.0
    short_frag_ambig_iou: float = 0.35
    short_frag_id_min_votes: int = 2
    short_frag_id_min_conf: float = 0.80
    short_frag_dark_max_gap_frames: int = 4
    short_frag_dark_max_dist_in: float = 12.0
    short_frag_dark_min_iou: float = 0.75


def _strength(track: dict) -> tuple[float, int, int]:
    """Claim strength: join evidence volume x engine confidence (the ordering
    attach_identities ranks by). Inherited identities carry join_frames=0 and
    correctly rank below any directly-evidenced sibling. Ties break on real
    rows, then track_id (deterministic)."""
    ident = track.get("identity") or {}
    n = ident.get("join_frames") or 0
    conf = ident.get("assign_confidence") or 0.0
    reals = sum(1 for f in track.get("frames", ()) if "x_in" in f and not f.get("interpolated"))
    return (float(n) * float(conf), reals, -int(track["track_id"]))


def _named_coverage_set(tracks: list[dict]) -> set[tuple[object, int]]:
    cov: set[tuple[object, int]] = set()
    for tr in tracks:
        pid = (tr.get("identity") or {}).get("player_id")
        if pid is None:
            continue
        for f in tr.get("frames", ()):
            if "x_in" in f:
                cov.add((pid, int(f["frame_index"])))
    return cov


def _duplicate_named_rows(tracks: list[dict]) -> int:
    per_frame: dict[int, list[object]] = defaultdict(list)
    for tr in tracks:
        pid = (tr.get("identity") or {}).get("player_id")
        if pid is None:
            continue
        for f in tr.get("frames", ()):
            if "x_in" in f:
                per_frame[int(f["frame_index"])].append(pid)
    return sum(len(v) - len(set(v)) for v in per_frame.values())


def _real_row_count(tracks: list[dict]) -> int:
    return sum(
        1 for tr in tracks for f in tr.get("frames", ()) if "x_in" in f and not f.get("interpolated")
    )


def _pos_rows(track: dict) -> list[dict]:
    return [f for f in track.get("frames", ()) if "x_in" in f]


def resolve_same_name_overlaps(tracks_payload: dict, cfg: ContinuityConfig | None = None) -> dict:
    """P1a. Mutates ``tracks_payload`` in place; returns a stats dict.

    Disabled (default) is a strict no-op. On any invariant violation the
    payload is restored and ``stats["reverted"]`` is set.
    """
    cfg = cfg or ContinuityConfig()
    stats = {
        "enabled": bool(cfg.enabled),
        "players_with_overlaps": 0,
        "tail_rows_removed": 0,
        "shadow_rows_removed": 0,
        "tracks_emptied": 0,
        "reverted": False,
    }
    if not cfg.enabled:
        return stats  # strict no-op: no stats key either — off is byte-equivalent
    saved_tracks = list(tracks_payload.get("tracks", []))
    saved_frames = {tr["track_id"]: list(tr["frames"]) for tr in saved_tracks}
    saved_n = tracks_payload.get("n_tracks")
    tracks = tracks_payload["tracks"] = list(saved_tracks)

    before_real = _real_row_count(tracks)
    before_cov = _named_coverage_set(tracks)
    before_dups = _duplicate_named_rows(tracks)

    by_pid: dict[object, list[dict]] = defaultdict(list)
    for tr in tracks:
        pid = (tr.get("identity") or {}).get("player_id")
        if pid is not None:
            by_pid[pid].append(tr)

    for pid, group in by_pid.items():
        if len(group) < 2:
            continue
        touched = False

        # Rule 1 — tail/head truncation against siblings' REAL coverage.
        real_cov: dict[int, int] = defaultdict(int)  # frame -> tracks with a real row
        for tr in group:
            for f in _pos_rows(tr):
                if not f.get("interpolated"):
                    real_cov[int(f["frame_index"])] += 1
        for tr in group:
            own_real = {int(f["frame_index"]) for f in _pos_rows(tr) if not f.get("interpolated")}

            def sibling_real(fi: int, own=own_real) -> bool:
                return real_cov.get(fi, 0) >= (2 if fi in own else 1)

            rows = tr["frames"]
            drop: set[int] = set()
            for seq in (range(len(rows) - 1, -1, -1), range(len(rows))):  # tail, then head
                for i in seq:
                    f = rows[i]
                    if "x_in" not in f:
                        continue  # non-position rows don't break contiguity
                    if f.get("interpolated") and sibling_real(int(f["frame_index"])) and i not in drop:
                        drop.add(i)
                    else:
                        break
            if drop:
                tr["frames"] = [f for i, f in enumerate(rows) if i not in drop]
                stats["tail_rows_removed"] += len(drop)
                touched = True

        # Rule 2 — interior shadow removal on weaker ranks (codex P1a).
        group_sorted = sorted(group, key=_strength, reverse=True)
        covered: set[int] = {int(f["frame_index"]) for f in _pos_rows(group_sorted[0])}
        for tr in group_sorted[1:]:
            kept: list[dict] = []
            removed = 0
            for f in tr["frames"]:
                if "x_in" in f and f.get("interpolated") and int(f["frame_index"]) in covered:
                    removed += 1
                    continue
                kept.append(f)
            if removed:
                tr["frames"] = kept
                stats["shadow_rows_removed"] += removed
                touched = True
            covered.update(int(f["frame_index"]) for f in _pos_rows(tr))

        if touched:
            stats["players_with_overlaps"] += 1

    # A weaker track whose position rows were ALL duplicated interpolation
    # ends empty: drop it — an empty husk would still render as a track row.
    non_empty = [tr for tr in tracks if any("x_in" in f for f in tr["frames"])]
    stats["tracks_emptied"] = len(tracks) - len(non_empty)
    tracks_payload["tracks"] = non_empty
    tracks_payload["n_tracks"] = len(non_empty)

    ok = (
        _real_row_count(non_empty) == before_real
        and _named_coverage_set(non_empty) == before_cov
        and _duplicate_named_rows(non_empty) <= before_dups
    )
    if not ok:
        for tr in saved_tracks:
            tr["frames"] = saved_frames[tr["track_id"]]
        tracks_payload["tracks"] = saved_tracks
        tracks_payload["n_tracks"] = saved_n if saved_n is not None else len(saved_tracks)
        stats.update(
            {"reverted": True, "tail_rows_removed": 0, "shadow_rows_removed": 0, "tracks_emptied": 0}
        )
    tracks_payload["continuity_p1a"] = stats
    return stats


def boundary_evidence_map(
    tracks_payload: dict,
    identity_seg: dict,
    *,
    identity_width: float,
    window_frames: int = 45,
) -> dict[int, dict[str, dict]]:
    """Per-track head/tail identity-evidence votes for the P2a boundary gate.

    ``{track_id: {"head": {pid: rows}, "tail": {pid: rows}}}`` — how many
    per-frame join-evidence rows inside each boundary window voted for each
    player. Built from ``join_candidates(record_frames=True)``; the same
    evidence ``attach_identities`` aggregates, sliced to the window where a
    chimera head/tail hides from aggregate stats.
    """
    from deephockeyvision.tracking.game_tracks import join_candidates

    raw = join_candidates(
        tracks_payload, identity_seg, 0.5, identity_width=identity_width, record_frames=True
    )
    spans: dict[int, tuple[int, int]] = {}
    for tr in tracks_payload.get("tracks", []):
        fis = [int(f["frame_index"]) for f in tr.get("frames", ()) if "x_in" in f]
        if fis:
            spans[int(tr["track_id"])] = (min(fis), max(fis))
    out: dict[int, dict[str, dict]] = defaultdict(lambda: {"head": defaultdict(int), "tail": defaultdict(int)})
    for (tid, pid), m in raw.items():
        span = spans.get(int(tid))
        if span is None:
            continue
        lo, hi = span
        for fi in m.get("fis", ()):
            if fi <= lo + window_frames:
                out[int(tid)]["head"][pid] += 1
            if fi >= hi - window_frames:
                out[int(tid)]["tail"][pid] += 1
    return {tid: {"head": dict(v["head"]), "tail": dict(v["tail"])} for tid, v in out.items()}


def _boundary_consistent(votes: dict, pid: object, cfg: ContinuityConfig) -> bool:
    total = sum(votes.values())
    if total < cfg.stitch_boundary_min_rows:
        return False  # evidence-dark boundary — the unauditable class; reject
    return votes.get(pid, 0) / total >= cfg.stitch_boundary_majority


def _real_rows(track: dict) -> list[dict]:
    return [f for f in track.get("frames", ()) if "x_in" in f and not f.get("interpolated")]


def _boundary(rows: list[dict]) -> list[list[float]]:
    return [[int(f["frame_index"]), float(f["x_in"]), float(f["y_in"])] for f in rows]


def stitch_same_player_tracks(
    tracks_payload: dict,
    cfg: ContinuityConfig | None = None,
    *,
    boundary_evidence: dict[int, dict[str, dict]] | None = None,
    goalie_ids: frozenset[str] = frozenset(),
) -> dict:
    """P2a. Coalesce non-overlapping fragments ALREADY named as the same player.

    One variable only: no identity propagates anywhere (both sides earned the
    name independently), no bridge frames are fabricated (the temporal gap
    stays open under the merged track id — post-smoothing interpolation would
    invent velocities, codex round 1). Gates: gap <= ``stitch_max_gap_sec``,
    endpoint distance <= max(floor, speed_cap x gap), and MUTUAL-BEST pairing
    with a runner-up margin so a fragment between two plausible partners
    stitches to neither. Lineage follows the lineage contract: per-row
    ``source_track_id`` + merged ``source_track_ids``; the caller runs
    ``synchronize_detection_track_ids`` afterwards.

    Every accepted stitch is recorded with its boundary REAL observations so
    it can be audited independently of the fragments metric (the
    metric a wrong merge would otherwise game).

    Mutates in place; returns stats. Disabled (default) is a strict no-op.
    """
    cfg = cfg or ContinuityConfig()
    stats = {
        "enabled": bool(cfg.stitch_enabled),
        "stitches": 0,
        "candidates": 0,
        "rejected_margin": 0,
        "rejected_crowded": 0,
        "rejected_boundary": 0,
    }
    if not cfg.stitch_enabled:
        return stats
    fps = float(tracks_payload.get("source_fps") or 60.0)
    ledger: list[dict] = tracks_payload.setdefault("continuity_p2a_ledger", [])
    tracks = tracks_payload.get("tracks", [])

    vetoed = {
        tr["track_id"]
        for tr in tracks
        if tr.get("camera_persistence") or (tr.get("clf") or {}).get("pred") in ("ref", "not_on_ice")
    }

    def crowded(endpoint_row: dict, own_ids: set[int], pid: object) -> bool:
        """A RIVAL track near the endpoint — a track of a different (or
        unknown) player. Same-player fragments are the margin gate's domain,
        not crowding."""
        fi = int(endpoint_row["frame_index"])
        x, y = float(endpoint_row["x_in"]), float(endpoint_row["y_in"])
        for other in tracks:
            if other["track_id"] in own_ids or other["track_id"] in vetoed:
                continue
            if ((other.get("identity") or {}).get("player_id")) == pid:
                continue
            best = None
            for f in other.get("frames", ()):
                if "x_in" not in f:
                    continue
                dfi = abs(int(f["frame_index"]) - fi)
                if dfi > cfg.stitch_isolation_window_frames:
                    continue
                if best is None or dfi < best[0]:
                    best = (dfi, float(f["x_in"]), float(f["y_in"]))
            if best is not None:
                d = ((best[1] - x) ** 2 + (best[2] - y) ** 2) ** 0.5
                if d <= cfg.stitch_isolation_in:
                    return True
        return False

    changed = True
    while changed:
        changed = False
        def side_ok(tr: dict) -> bool:
            ident = tr.get("identity") or {}
            if cfg.stitch_exclude_inherited and ident.get("inherited"):
                return False
            n = ident.get("join_frames") or 0
            conf = ident.get("assign_confidence") or 0.0
            return n >= cfg.stitch_side_min_join_frames or conf >= cfg.stitch_side_min_conf

        by_pid: dict[object, list[dict]] = defaultdict(list)
        for tr in tracks:
            pid = (tr.get("identity") or {}).get("player_id")
            if pid is not None and _real_rows(tr) and side_ok(tr):
                by_pid[pid].append(tr)
        for pid, group in by_pid.items():
            if len(group) < 2:
                continue
            is_goalie = (str(pid) in goalie_ids) or any(
                bool((tr.get("identity") or {}).get("is_goalie")) for tr in group
            )
            spans = []
            for tr in group:
                fis = [int(f["frame_index"]) for f in tr["frames"] if "x_in" in f]
                spans.append((min(fis), max(fis), tr))
            spans.sort(key=lambda s: s[0])
            # candidate pairs: A ends before B starts, within gates
            cands: list[tuple[float, dict, dict, dict]] = []
            for i, (a0, a1, a) in enumerate(spans):
                for b0, b1, b in spans[i + 1 :]:
                    if b0 <= a1:
                        continue  # overlap — P1a's territory, never stitch
                    gap_frames = b0 - a1 - 1
                    gap_sec = gap_frames / fps
                    if gap_sec > cfg.stitch_max_gap_sec:
                        continue
                    a_last = _real_rows(a)[-1]
                    b_first = _real_rows(b)[0]
                    ax, bx = float(a_last["x_in"]), float(b_first["x_in"])
                    dist = (
                        (bx - ax) ** 2
                        + (float(b_first["y_in"]) - float(a_last["y_in"])) ** 2
                    ) ** 0.5
                    allowed = max(cfg.stitch_dist_floor_in, cfg.stitch_max_speed_in_s * max(gap_sec, 1e-6))
                    if is_goalie:
                        allowed = min(allowed, 150.0)
                        a_deep = ax <= 420.0 or ax >= 1980.0
                        b_deep = bx <= 420.0 or bx >= 1980.0
                        a_mid = 500.0 <= ax <= 1900.0
                        b_mid = 500.0 <= bx <= 1900.0
                        if (a_deep and b_mid) or (b_deep and a_mid):
                            continue
                    if dist > allowed:
                        continue
                    own = {int(a["track_id"]), int(b["track_id"])}
                    if crowded(a_last, own, pid) or crowded(b_first, own, pid):
                        stats["rejected_crowded"] += 1
                        continue
                    if boundary_evidence is not None:
                        ev_a = (boundary_evidence.get(int(a["track_id"])) or {}).get("tail") or {}
                        ev_b = (boundary_evidence.get(int(b["track_id"])) or {}).get("head") or {}
                        if not _boundary_consistent(ev_a, pid, cfg) or not _boundary_consistent(
                            ev_b, pid, cfg
                        ):
                            stats["rejected_boundary"] += 1
                            continue
                    cost = dist + 60.0 * gap_sec
                    cands.append((cost, {"gap_frames": gap_frames, "gap_sec": gap_sec, "dist": dist}, a, b))
            stats["candidates"] += len(cands)
            if not cands:
                continue
            cands.sort(key=lambda c: c[0])
            best_fwd: dict[int, tuple[float, int]] = {}
            best_bwd: dict[int, tuple[float, int]] = {}
            second_fwd: dict[int, float] = {}
            second_bwd: dict[int, float] = {}
            for cost, _m, a, b in cands:
                ta, tb = int(a["track_id"]), int(b["track_id"])
                if ta not in best_fwd:
                    best_fwd[ta] = (cost, tb)
                elif ta not in second_fwd:
                    second_fwd[ta] = cost
                if tb not in best_bwd:
                    best_bwd[tb] = (cost, ta)
                elif tb not in second_bwd:
                    second_bwd[tb] = cost
            for cost, m, a, b in cands:
                ta, tb = int(a["track_id"]), int(b["track_id"])
                if best_fwd.get(ta, (None, None))[1] != tb or best_bwd.get(tb, (None, None))[1] != ta:
                    continue
                if second_fwd.get(ta, float("inf")) < cost + cfg.stitch_margin_in or second_bwd.get(
                    tb, float("inf")
                ) < cost + cfg.stitch_margin_in:
                    stats["rejected_margin"] += 1
                    continue
                # merge b into a, lineage contract
                for tr in (a, b):
                    default_source = tr.get("source_track_id", tr.get("track_id"))
                    for f in tr["frames"]:
                        f.setdefault("source_track_id", int(default_source))
                a_reals, b_reals = _real_rows(a), _real_rows(b)
                ledger.append(
                    {
                        "player_id": pid,
                        "left_track": ta,
                        "right_track": tb,
                        "gap_frames": m["gap_frames"],
                        "gap_sec": round(m["gap_sec"], 3),
                        "endpoint_dist_in": round(m["dist"], 1),
                        "implied_speed_in_s": round(m["dist"] / max(m["gap_sec"], 1e-6), 1),
                        "left_boundary_reals": _boundary(a_reals[-cfg.stitch_ledger_reals :]),
                        "right_boundary_reals": _boundary(b_reals[: cfg.stitch_ledger_reals]),
                    }
                )
                a["frames"] = sorted(a["frames"] + b["frames"], key=lambda r: int(r["frame_index"]))
                a["source_track_ids"] = sorted(
                    {
                        int(v)
                        for tr in (a, b)
                        for v in tr.get("source_track_ids", [tr.get("source_track_id", tr.get("track_id"))])
                        if v is not None
                    }
                )
                if "start_frame" in a or "start_frame" in b:
                    a["start_frame"] = int(a["frames"][0]["frame_index"])
                    a["end_frame"] = int(a["frames"][-1]["frame_index"])
                tracks_payload["tracks"] = tracks = [tr for tr in tracks if tr is not b]
                tracks_payload["n_tracks"] = len(tracks)
                stats["stitches"] += 1
                changed = True
                break
            if changed:
                break
    tracks_payload["continuity_p2a"] = stats
    return stats


def _bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter, 1e-9)


def _short_fragment_identity_votes(
    tracks_payload: dict,
    identity_seg: dict,
    cand_tids: set[int],
    *,
    iou_thresh: float = 0.5,
    identity_width: float = 1920.0,
    min_conf: float = 0.40,
) -> dict[int, dict[object, tuple[int, float]]]:
    """Compute per-(track_id, player_id) identity votes ONLY for ``cand_tids``.

    Exact equivalent of filtering ``join_candidates(tracks_payload, identity_seg, ...)``
    to ``tid in cand_tids`` and ``conf >= min_conf``, but O(frames of cand_tids)
    instead of scanning every track in the segment (~50x faster).
    """
    if not cand_tids or not identity_seg:
        return {}
    width = float(tracks_payload["frame_size"][0])
    scale = width / float(identity_width)
    boxes_by_frame: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    min_fi = 1 << 60
    max_fi = -1
    for fr in tracks_payload.get("frames") or ():
        fi = int(fr["frame_index"])
        for p in fr.get("players") or ():
            tid = p.get("track_id")
            if tid is not None and int(tid) in cand_tids:
                boxes_by_frame[fi].append((int(tid), p["bbox"]))
                if fi < min_fi:
                    min_fi = fi
                if fi > max_fi:
                    max_fi = fi
    if not boxes_by_frame:
        return {}
    # Note: join_candidates checks exact r, then r-1, then r+1 across ALL tracked
    # boxes. A row at r = fi - 1 checks r-1 = fi - 2 before reaching r+1 = fi,
    # so include {fi-2, fi-1, fi, fi+1} for 100% exact parity with join_candidates.
    active_fis = set(boxes_by_frame.keys())
    neighbor_fis = (
        active_fis
        | {fi - 2 for fi in active_fis}
        | {fi - 1 for fi in active_fis}
        | {fi + 1 for fi in active_fis}
    )
    all_boxes_by_frame: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for fr in tracks_payload.get("frames") or ():
        fi = int(fr["frame_index"])
        if fi in neighbor_fis:
            for p in fr.get("players") or ():
                tid = p.get("track_id")
                if tid is not None:
                    all_boxes_by_frame[fi].append((int(tid), p["bbox"]))

    # Tracklet frames are not guaranteed to be sorted; check exact fi in
    # active_fis +- 1 before inspecting boxes.
    active_pm1 = active_fis | {fi - 1 for fi in active_fis} | {fi + 1 for fi in active_fis}
    match: dict[tuple[int, object], list] = {}  # (tid, pid) -> [n, max_conf]
    for tl in identity_seg.get("tracklets") or ():
        pid = tl.get("player_id")
        if pid is None or tl.get("status") != "player":
            continue
        conf = float(tl.get("confidence") or 0.0)
        if conf < min_conf:
            continue
        for row in tl.get("frames") or ():
            if len(row) > 5 and bool(row[5]):
                continue
            fi = int(row[0])
            if fi not in active_pm1:
                continue
            cands = all_boxes_by_frame.get(fi) or all_boxes_by_frame.get(fi - 1) or all_boxes_by_frame.get(fi + 1)
            if not cands:
                continue
            sb = tuple(float(row[k]) * scale for k in range(1, 5))
            best = None
            for tid, bbox in cands:
                iou = _bbox_iou(sb, bbox)
                if iou >= iou_thresh and (best is None or iou > best[0]):
                    best = (iou, tid)
            if best is not None and best[1] in cand_tids:
                key = (best[1], pid)
                cur = match.get(key)
                if cur is None:
                    match[key] = [1, conf]
                else:
                    cur[0] += 1
                    if conf > cur[1]:
                        cur[1] = conf

    out: dict[int, dict[object, tuple[int, float]]] = defaultdict(dict)
    for (tid, pid), (n, conf) in match.items():
        out[tid][pid] = (n, conf)
    return out


def absorb_short_adjacent_fragments(
    tracks_payload: dict,
    cfg: ContinuityConfig | None = None,
    *,
    identity_seg: dict | None = None,
    identity_width: float = 1920.0,
    goalie_ids: frozenset[str] = frozenset(),
) -> dict:
    """Absorb occluded/fallen short unnamed head/tail fragments into a continuing named track.

    Targets short unnamed tracks (3..15 real frames) created when crop contamination
    from an adjacent opposing skater or a horizontal fall causes noisy/inverted
    ``npclf`` predictions at a track boundary, causing ``split_nonplayer_chimeras``
    to sever a tight high-IoU continuation (``bkl-20261213-221838-3ee3``).

    Fail-closed guards:
    - Strictly zero temporal overlap with the host track AND with any other track
      of the host's ``player_id`` (preserves ``duplicate_player == 0``).
    - Mutual non-ambiguity: rejects if any other non-vetoed track sits nearby on
      the same boundary side (blocks merged-box splits between two players).
    - Hard zero-conflict identity veto: if ``identity_seg`` has ANY vote
      (``conf >= 0.40``) for a different ``player_id`` on the short fragment,
      reject immediately.
    - Requires EITHER identity-engine confirmation (``>= 2`` votes at
      ``conf >= 0.80`` for the host's ``player_id`` with contamination/same-team
      evidence) OR extreme visual lock on an identity-dark boundary
      (``dt <= 4``, ``dist <= 12 in``, ``IoU >= 0.75`` with low boundary
      ``team_conf < 0.65`` & ``mean_tc < 0.70`` or same-team).
    - Snapshot rollback if duplicate named rows increase or named coverage shrinks.
    """
    import copy
    import math

    cfg = cfg or ContinuityConfig()
    active = bool(cfg.enabled and short_frag_relink_enabled(cfg.absorb_short_fragments))
    stats = {
        "enabled": active,
        "absorbed": 0,
        "absorbed_opp_team": 0,
        "absorbed_same_team": 0,
        "tier1_id_confirmed": 0,
        "tier2_dark_visual": 0,
        "rejected_id_conflict": 0,
        "rejected_ambiguous": 0,
        "rejected_exclusivity": 0,
        "reverted": False,
    }
    if not active:
        return stats  # strict no-op when disabled — zero new keys added

    tracks = tracks_payload.get("tracks") or []
    if len(tracks) < 2:
        return stats

    # Index detections by (frame_index, track_id) and per-frame lists for overlap checks.
    det_by_fi_tid: dict[tuple[int, int], dict] = {}
    dets_by_fi: dict[int, list[dict]] = defaultdict(list)
    for fr in tracks_payload.get("frames") or ():
        fi = int(fr["frame_index"])
        for p in fr.get("players") or ():
            dets_by_fi[fi].append(p)
            tid = p.get("track_id")
            if tid is not None:
                det_by_fi_tid[(fi, int(tid))] = p

    # Build lightweight per-track geometry table for non-vetoed tracks.
    info_by_tid: dict[int, dict] = {}
    pid_spans: dict[object, list[tuple[int, int, int]]] = defaultdict(list)
    for tr in tracks:
        clf = tr.get("clf") or {}
        if tr.get("camera_persistence") or clf.get("pred") in ("ref", "not_on_ice"):
            continue
        reals = _real_rows(tr)
        if not reals:
            continue
        tid = int(tr["track_id"])
        all_fis = [int(f["frame_index"]) for f in tr.get("frames") or () if "x_in" in f]
        if not all_fis:
            continue
        f0, f1 = int(reals[0]["frame_index"]), int(reals[-1]["frame_index"])
        s_lo, s_hi = min(all_fis), max(all_fis)
        ident = tr.get("identity") or {}
        pid = ident.get("player_id")
        if pid is not None:
            pid_spans[pid].append((s_lo, s_hi, tid))
        info_by_tid[tid] = {
            "tr": tr,
            "reals": reals,
            "n_real": len(reals),
            "n_frames": len(tr.get("frames") or ()),
            "f0": f0,
            "f1": f1,
            "s_lo": s_lo,
            "s_hi": s_hi,
            "p0": (float(reals[0]["x_in"]), float(reals[0]["y_in"])),
            "p1": (float(reals[-1]["x_in"]), float(reals[-1]["y_in"])),
            "ident": ident if pid is not None else None,
            "pid": pid,
            "team": tr.get("team"),
        }

    # Find geometrically eligible (short unnamed fragment, continuing named host) pairs.
    geom_pairs: list[tuple[int, int, str, int, float, float, dict]] = []
    for tid_s, s in info_by_tid.items():
        if s["pid"] is not None:
            continue
        if not (cfg.short_frag_min_reals <= s["n_real"] <= cfg.short_frag_max_reals):
            continue
        if s["n_frames"] > cfg.short_frag_max_frames:
            continue

        best_host: tuple[float, float, int, str, int, float, dict] | None = None
        for tid_l, l in info_by_tid.items():
            if tid_l == tid_s or l["pid"] is None:
                continue
            ident_l = l["ident"]
            if ident_l.get("inherited"):
                continue
            if l["n_real"] < cfg.short_frag_host_min_reals:
                continue
            if float(ident_l.get("assign_confidence") or 0.0) < cfg.short_frag_host_min_conf:
                continue
            # Strictly disjoint spans (including interpolated rows)
            if not (s["s_hi"] < l["s_lo"] or l["s_hi"] < s["s_lo"]):
                continue
            if 1 <= l["f0"] - s["f1"] <= cfg.short_frag_max_gap_frames:
                mode = "head"
                dt = l["f0"] - s["f1"]
                dist = math.hypot(l["p0"][0] - s["p1"][0], l["p0"][1] - s["p1"][1])
                ds = det_by_fi_tid.get((s["f1"], tid_s))
                dl = det_by_fi_tid.get((l["f0"], tid_l))
            elif 1 <= s["f0"] - l["f1"] <= cfg.short_frag_max_gap_frames:
                mode = "tail"
                dt = s["f0"] - l["f1"]
                dist = math.hypot(s["p0"][0] - l["p1"][0], s["p0"][1] - l["p1"][1])
                ds = det_by_fi_tid.get((s["f0"], tid_s))
                dl = det_by_fi_tid.get((l["f1"], tid_l))
            else:
                continue
            if ds is None or dl is None:
                continue
            if dist > cfg.short_frag_max_dist_in:
                continue
            iou = _bbox_iou(ds["bbox"], dl["bbox"])
            if iou < cfg.short_frag_min_iou:
                continue
            if best_host is None or (iou, -dist) > (best_host[0], best_host[1]):
                best_host = (iou, -dist, tid_l, mode, dt, dist, ds)
        if best_host is None:
            continue
        iou, _neg_d, tid_l, mode, dt, dist, ds = best_host
        geom_pairs.append((tid_s, tid_l, mode, dt, dist, iou, ds))

    if not geom_pairs:
        return stats

    # Lazy identity-vote computation ONLY for the candidate short fragment IDs.
    votes_by_tid: dict[int, dict[object, tuple[int, float]]] = {}
    if identity_seg is not None:
        cand_tids = {item[0] for item in geom_pairs}
        votes_by_tid = _short_fragment_identity_votes(
            tracks_payload,
            identity_seg,
            cand_tids,
            iou_thresh=0.5,
            identity_width=identity_width,
            min_conf=0.40,
        )

    saved_tracks_list = list(tracks)
    saved_n = tracks_payload.get("n_tracks")
    host_snapshots: dict[int, tuple[dict, list, object, object, object]] = {}
    before_dups: int | None = None
    before_cov: set[tuple[object, int]] | None = None

    # Sort best visual lock first for deterministic greedy absorption.
    geom_pairs.sort(key=lambda item: (-item[5], item[4], item[0], item[1]))
    absorbed_tids: set[int] = set()
    remapped_team_frames: list[tuple[int, int, str]] = []  # (source_tid, fi, target_team)

    for tid_s, tid_l, mode, dt, dist, iou, ds in geom_pairs:
        if tid_s in absorbed_tids or tid_l in absorbed_tids:
            continue
        s = info_by_tid[tid_s]
        l = info_by_tid[tid_l]
        l_pid = l["pid"]
        l_ident = l["ident"]
        l_team = l_ident.get("team_side")
        s_team = s["team"]

        # Exclusivity: no track of l_pid may overlap s's span (re-checked live).
        if any(not (s["s_hi"] < lo or s["s_lo"] > hi) for lo, hi, _otid in pid_spans[l_pid]):
            stats["rejected_exclusivity"] += 1
            continue

        # Mutual non-ambiguity: reject if another non-vetoed track sits adjacent to s
        # on the same boundary side (guards against merged-box splits between two players).
        ambiguous = False
        for tid_o, o in info_by_tid.items():
            if tid_o in (tid_s, tid_l) or tid_o in absorbed_tids:
                continue
            if mode == "head":
                dt_o = o["f0"] - s["f1"]
                if not (1 <= dt_o <= cfg.short_frag_max_gap_frames):
                    continue
                d_o = math.hypot(o["p0"][0] - s["p1"][0], o["p0"][1] - s["p1"][1])
                det_o = det_by_fi_tid.get((o["f0"], tid_o))
            else:
                dt_o = s["f0"] - o["f1"]
                if not (1 <= dt_o <= cfg.short_frag_max_gap_frames):
                    continue
                d_o = math.hypot(s["p0"][0] - o["p1"][0], s["p0"][1] - o["p1"][1])
                det_o = det_by_fi_tid.get((o["f1"], tid_o))
            if d_o <= cfg.short_frag_ambig_dist_in and det_o is not None:
                if _bbox_iou(ds["bbox"], det_o["bbox"]) >= cfg.short_frag_ambig_iou:
                    ambiguous = True
                    break
        if ambiguous:
            stats["rejected_ambiguous"] += 1
            continue

        # Identity-engine corroboration & hard zero-conflict veto.
        vmap = votes_by_tid.get(tid_s, {})
        same_pid_n, same_pid_conf = vmap.get(l_pid, (0, 0.0))
        other_pid_n = sum(n for pid_v, (n, _c) in vmap.items() if pid_v != l_pid)
        if other_pid_n > 0:
            stats["rejected_id_conflict"] += 1
            continue

        is_goalie = (str(l_pid) in goalie_ids) or bool(l_ident.get("is_goalie"))
        if is_goalie and not (same_pid_n >= cfg.short_frag_id_min_votes and same_pid_conf >= cfg.short_frag_id_min_conf):
            continue

        # Extract contamination signals on s's per-frame detections.
        s_dets = [
            det_by_fi_tid[(int(r["frame_index"]), tid_s)]
            for r in s["reals"]
            if (int(r["frame_index"]), tid_s) in det_by_fi_tid
        ]
        bnd_tc = float(ds.get("team_conf") or 1.0)
        tcs = [float(d.get("team_conf") or 1.0) for d in s_dets]
        min_tc = min(tcs) if tcs else 1.0
        mean_tc = (sum(tcs) / len(tcs)) if tcs else 1.0
        bnd_window = s_dets[-3:] if mode == "head" else s_dets[:3]
        fallen = any((d["bbox"][2] - d["bbox"][0]) > (d["bbox"][3] - d["bbox"][1]) for d in bnd_window)
        has_overlap = False
        for r in s["reals"]:
            fi = int(r["frame_index"])
            d_me = det_by_fi_tid.get((fi, tid_s))
            if d_me is None:
                continue
            for other in dets_by_fi.get(fi, ()):
                if other is d_me or other.get("track_id") == tid_s:
                    continue
                if _bbox_iou(d_me["bbox"], other["bbox"]) >= 0.08:
                    has_overlap = True
                    break
            if has_overlap:
                break

        same_team = (s_team in ("home", "away") and l_team in ("home", "away") and s_team == l_team)
        unknown_team = s_team not in ("home", "away")

        tier = 0
        if same_pid_n >= cfg.short_frag_id_min_votes and same_pid_conf >= cfg.short_frag_id_min_conf:
            if same_team or unknown_team or min_tc < 0.70 or bnd_tc < 0.70 or fallen or has_overlap:
                tier = 1
        elif (
            same_pid_n == 0
            and dt <= cfg.short_frag_dark_max_gap_frames
            and dist <= cfg.short_frag_dark_max_dist_in
            and iou >= cfg.short_frag_dark_min_iou
        ):
            if same_team or (bnd_tc < 0.65 and mean_tc < 0.70 and (has_overlap or fallen or min_tc < 0.55)):
                tier = 2

        if tier == 0:
            continue

        # Snapshot pre-mutation invariants lazily on first accepted absorption.
        if before_dups is None:
            before_dups = _duplicate_named_rows(tracks)
            before_cov = _named_coverage_set(tracks)

        # Merge s into l while preserving per-row source_track_id lineage.
        tr_s = s["tr"]
        tr_l = l["tr"]
        if tid_l not in host_snapshots:
            host_snapshots[tid_l] = (
                tr_l,
                [dict(f) for f in tr_l.get("frames") or ()],
                copy.deepcopy(tr_l.get("source_track_ids")) if "source_track_ids" in tr_l else None,
                tr_l.get("start_frame"),
                tr_l.get("end_frame"),
            )
        src_s = int(tr_s.get("source_track_id", tr_s["track_id"]))
        src_l = int(tr_l.get("source_track_id", tr_l["track_id"]))
        for f in tr_l.get("frames") or ():
            f.setdefault("source_track_id", src_l)
        merged_s_frames = []
        for f in tr_s.get("frames") or ():
            fc = dict(f)
            fc.setdefault("source_track_id", src_s)
            merged_s_frames.append(fc)
            if l_team in ("home", "away"):
                remapped_team_frames.append((int(fc["source_track_id"]), int(fc["frame_index"]), l_team))
        tr_l["frames"] = sorted(list(tr_l.get("frames") or ()) + merged_s_frames, key=lambda r: int(r["frame_index"]))
        tr_l["source_track_ids"] = sorted(
            {
                int(v)
                for tr_m in (tr_l, tr_s)
                for v in tr_m.get("source_track_ids", [tr_m.get("source_track_id", tr_m.get("track_id"))])
                if v is not None
            }
        )
        if "start_frame" in tr_l or "start_frame" in tr_s:
            tr_l["start_frame"] = int(tr_l["frames"][0]["frame_index"])
            tr_l["end_frame"] = int(tr_l["frames"][-1]["frame_index"])

        # Update live span & stats so subsequent candidates see the expanded host.
        l["s_lo"] = min(l["s_lo"], s["s_lo"])
        l["s_hi"] = max(l["s_hi"], s["s_hi"])
        pid_spans[l_pid].append((s["s_lo"], s["s_hi"], tid_l))
        absorbed_tids.add(tid_s)
        stats["absorbed"] += 1
        if same_team:
            stats["absorbed_same_team"] += 1
        else:
            stats["absorbed_opp_team"] += 1
        if tier == 1:
            stats["tier1_id_confirmed"] += 1
        else:
            stats["tier2_dark_visual"] += 1

    if absorbed_tids:
        tracks_payload["tracks"] = [tr for tr in tracks if int(tr["track_id"]) not in absorbed_tids]
        tracks_payload["n_tracks"] = len(tracks_payload["tracks"])
        after = tracks_payload["tracks"]
        ok = _duplicate_named_rows(after) <= before_dups and _named_coverage_set(after) >= before_cov
        if not ok:
            for _tid_h, (tr_h, orig_frames, orig_src_ids, orig_sf, orig_ef) in host_snapshots.items():
                tr_h["frames"] = orig_frames
                if orig_src_ids is None:
                    tr_h.pop("source_track_ids", None)
                else:
                    tr_h["source_track_ids"] = orig_src_ids
                if orig_sf is not None:
                    tr_h["start_frame"] = orig_sf
                if orig_ef is not None:
                    tr_h["end_frame"] = orig_ef
            tracks_payload["tracks"] = saved_tracks_list
            tracks_payload["n_tracks"] = saved_n if saved_n is not None else len(saved_tracks_list)
            stats.update(
                {
                    "reverted": True,
                    "absorbed": 0,
                    "absorbed_opp_team": 0,
                    "absorbed_same_team": 0,
                    "tier1_id_confirmed": 0,
                    "tier2_dark_visual": 0,
                }
            )
        elif remapped_team_frames:
            team_by_src_fi = {(src_tid, fi): team for src_tid, fi, team in remapped_team_frames}
            for fr in tracks_payload.get("frames") or ():
                fi = int(fr["frame_index"])
                for p in fr.get("players") or ():
                    raw_src = p.get("source_track_id")
                    if raw_src is None:
                        raw_src = p.get("track_id")
                    if raw_src is None:
                        continue
                    target_team = team_by_src_fi.get((int(raw_src), fi))
                    if target_team is not None and p.get("team") in ("home", "away", "unknown"):
                        p["team"] = target_team

    tracks_payload["continuity_short_frag"] = stats
    return stats


def _link_shift_prefixes(payload: dict, shifts, clk) -> int:
    """Name a short prefix only when two measured tracks briefly follow the same path.

    Run immediately before overlap resolution. A single stray detection at the end
    of a fading track can otherwise block the ordinary zero-overlap backward join.
    """
    from deephockeyvision.tracking.game_tracks import _span_shift_outside

    rows = {t["track_id"]: _real_rows(t) for t in payload["tracks"]}
    tracks = [t for t in payload["tracks"] if rows[t["track_id"]]]
    named = [t for t in tracks if (t.get("identity") or {}).get("player_id")]
    linked = 0
    for prefix in tracks:
        side = prefix.get("team")
        if (
            prefix.get("identity")
            or prefix.get("identity_blocked")
            or prefix.get("camera_persistence")
            or side not in ("home", "away")
            or (prefix.get("clf") or {}).get("pred") != side
        ):
            continue
        real = rows[prefix["track_id"]]
        start, end = real[0].get("video_time_sec"), real[-1].get("video_time_sec")
        if start is None or end is None or len(real) < 5 or not 0.25 <= end - start <= 2.5:
            continue
        matches = []
        for host in named:
            if host.get("team") != side or host.get("camera_persistence"):
                continue
            future = rows[host["track_id"]]
            boundary = future[0].get("video_time_sec")
            if boundary is None or not 0 < end - boundary <= 0.5:
                continue
            before = [r for r in real if r["video_time_sec"] < boundary]
            if len(before) < 4 or len(real) - len(before) > 2:
                continue
            # Require proximity both immediately before the handoff and at
            # every shared observation. Interpolated tails are never evidence.
            last = before[-1]
            if (
                boundary - last["video_time_sec"] > 0.12
                or math.hypot(last["x_in"] - future[0]["x_in"], last["y_in"] - future[0]["y_in"]) > 20
            ):
                continue
            shared = {r["frame_index"]: r for r in future if r["video_time_sec"] <= end}
            if all(
                (s := shared.get(r["frame_index"])) is not None
                and math.hypot(r["x_in"] - s["x_in"], r["y_in"] - s["y_in"]) <= 24
                for r in real[len(before) :]
            ):
                matches.append(host)
        if len(matches) != 1:
            continue
        host = matches[0]
        ident = host["identity"]
        pid = ident["player_id"]
        if (
            ident.get("is_goalie")
            or ident.get("inherited")
            or ident.get("team_side") != side
            or (ident.get("assign_confidence") or 0) < 0.9
            or (ident.get("join_frames") or 0) < 15
            or (ident.get("join_purity") or 0) < 0.9
        ):
            continue
        outside = _span_shift_outside(shifts, int(pid), clk, start, end)
        if outside is None or outside[2] != 0:
            continue
        if any(
            t is not host
            and str(t["identity"]["player_id"]) == str(pid)
            and t["frames"][0]["frame_index"] <= prefix["frames"][-1]["frame_index"]
            and t["frames"][-1]["frame_index"] >= prefix["frames"][0]["frame_index"]
            for t in named
        ):
            continue
        prefix["identity"] = dict(
            ident,
            inherited=True,
            inherited_direction="backward",
            join_frames=0,
            join_purity=None,
            join_coverage=None,
        )
        named.append(prefix)
        linked += 1
    if linked:
        payload["tracks_identified"] = len(named)
    return linked


def apply_continuity(
    tracks_payload: dict,
    cfg: ContinuityConfig | None = None,
    *,
    identity_seg: dict | None = None,
    shifts=None,
    identity_width: float = 1920.0,
    goalie_ids: frozenset[str] = frozenset(),
) -> dict:
    """The product continuity stack: P1a overlap resolution → P1b concurrent
    coalesce-and-resmooth → P2a disjoint-fragment stitch (when enabled and
    the identity segment is available for its boundary-evidence gate) →
    occluded/fallen short-fragment absorption →
    detection-row lineage sync → post-merge classification/team re-pool. One
    function shared by ``game_tracks``, ``production_goal_run`` and the miner
    so rig and product cannot drift."""
    cfg = cfg or ContinuityConfig()
    stats = {}
    if cfg.enabled and cfg.p1b_enabled and shifts is not None and os.getenv("HOCKEYVISION_SHIFT_CONTINUITY") == "1":
        from deephockeyvision.identity.shift_charts import reliable_shift_clock
        from deephockeyvision.tracking.game_tracks import _segment_elapsed_fn

        clk = _segment_elapsed_fn(identity_seg)
        if clk is not None and not shifts.clock_conflict and reliable_shift_clock(identity_seg):
            stats["shift_prefixes"] = _link_shift_prefixes(tracks_payload, shifts, clk)
    stats["p1a"] = resolve_same_name_overlaps(tracks_payload, cfg)
    stats["p1b"] = coalesce_and_resmooth(tracks_payload, cfg, goalie_ids=goalie_ids)
    if cfg.stitch_enabled:
        if identity_seg is None:
            # Never stitch ungated: the boundary identity-evidence gate needs
            # the segment. No segment (e.g. a clip with no identity data) —
            # no stitches, fail safe.
            stats["p2a"] = {"enabled": True, "stitches": 0, "skipped_no_identity_seg": True}
        else:
            evidence = boundary_evidence_map(
                tracks_payload,
                identity_seg,
                identity_width=identity_width,
                window_frames=cfg.stitch_boundary_window_frames,
            )
            stats["p2a"] = stitch_same_player_tracks(
                tracks_payload, cfg, boundary_evidence=evidence, goalie_ids=goalie_ids
            )
    if cfg.enabled and short_frag_relink_enabled(cfg.absorb_short_fragments):
        stats["short_frag"] = absorb_short_adjacent_fragments(
            tracks_payload,
            cfg,
            identity_seg=identity_seg,
            identity_width=identity_width,
            goalie_ids=goalie_ids,
        )
    p1a_changed = bool(
        cfg.enabled
        and not stats["p1a"].get("reverted")
        and (
            stats["p1a"].get("tracks_emptied")
            or stats["p1a"].get("tail_rows_removed")
            or stats["p1a"].get("shadow_rows_removed")
        )
    )
    p1b_changed = bool(cfg.p1b_enabled and stats["p1b"].get("merge_sets"))
    p2a_changed = bool(cfg.stitch_enabled and stats.get("p2a", {}).get("stitches"))
    short_frag_changed = bool(stats.get("short_frag", {}).get("absorbed"))
    if p1b_changed or p2a_changed or short_frag_changed or (cfg.clear_orphan_track_ids and p1a_changed):
        from deephockeyvision.tracking.game_tracks import (
            _reconcile_named_track_teams,
            label_teams_from_names,
            repool_track_classifications_from_frames,
        )
        from deephockeyvision.tracking.identity_graph_apply import synchronize_detection_track_ids

        sync_stats = synchronize_detection_track_ids(
            tracks_payload,
            clear_unmatched=cfg.clear_orphan_track_ids,
        )
        if cfg.clear_orphan_track_ids:
            from deephockeyvision.tracking.build_tracks import prune_untracked_frame_players

            stats["post_sync_prune"] = prune_untracked_frame_players(tracks_payload)
            stats["post_sync_lineage"] = sync_stats
        merged_tids = {
            int(tr["track_id"])
            for tr in tracks_payload.get("tracks") or ()
            if len(tr.get("source_track_ids") or ()) >= 2
        }
        if merged_tids:
            repool_track_classifications_from_frames(tracks_payload, merged_tids)
        if cfg.clear_orphan_track_ids and (tracks_payload.get("team_label_check") or {}).get("verdict") == "blind":
            tracks_payload["team_label_check"]["tracks_unknown"] = label_teams_from_names(tracks_payload)
        else:
            _reconcile_named_track_teams(tracks_payload)
    from deephockeyvision.tracking.build_tracks import dup_player_guard_enabled

    if dup_player_guard_enabled():
        stats["dup_player_guard"] = resolve_residual_duplicate_players(tracks_payload)
    return stats


def resolve_residual_duplicate_players(tracks_payload: dict) -> dict[str, int]:
    """Eliminate any residual per-frame duplicate ``player_id`` or ``track_id`` entries.

    Runs after P1a/P1b/P2a when ``HOCKEYVISION_DUP_PLAYER_GUARD`` is active:
    1. If two distinct named tracks still share the same ``player_id`` on
       overlapping frames (e.g. an unmergeable boundary overlap), keep the
       stronger track intact and trim contiguous head/tail overlap frames from
       the weaker track (or clear the weaker track's identity if the overlap is
       interior or leaves fewer than 3 real frames — never deleting a distinct
       physical track's detections).
    2. Synchronize ``frames[].players[].track_id`` whenever tracks changed or
       whenever any frame contains duplicate ``track_id`` entries, and prune
       newly-untracked duplicate boxes.
    """
    from deephockeyvision.tracking.build_tracks import prune_untracked_frame_players
    from deephockeyvision.tracking.identity_graph_apply import synchronize_detection_track_ids

    tracks = tracks_payload.get("tracks") or []
    by_pid: dict[object, list[dict]] = defaultdict(list)
    for tr in tracks:
        pid = (tr.get("identity") or {}).get("player_id")
        if pid is not None:
            by_pid[pid].append(tr)

    tracks_trimmed = 0
    rows_trimmed = 0
    identities_cleared = 0

    for _pid, group in by_pid.items():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=_strength, reverse=True)
        claimed: set[int] = set()
        for tr in ordered:
            rows = tr.get("frames") or []
            pos_fis = [int(f["frame_index"]) for f in rows if "x_in" in f]
            if not pos_fis:
                continue
            ov_fis = {fi for fi in pos_fis if fi in claimed}
            if not ov_fis:
                claimed.update(pos_fis)
                continue
            # Check if removing ov_fis is a clean head and/or tail trim with >= 3
            # remaining real frames (no interior hole created).
            kept_indices = [i for i, f in enumerate(rows) if int(f["frame_index"]) not in ov_fis]
            is_contiguous = bool(kept_indices) and (
                kept_indices[-1] - kept_indices[0] + 1 == len(kept_indices)
            )
            if is_contiguous:
                trimmed = [rows[i] for i in kept_indices]
                while trimmed and trimmed[0].get("interpolated"):
                    trimmed.pop(0)
                while trimmed and trimmed[-1].get("interpolated"):
                    trimmed.pop()
                rem_reals = sum(1 for f in trimmed if "x_in" in f and not f.get("interpolated"))
                if rem_reals >= 3:
                    rows_trimmed += len(rows) - len(trimmed)
                    tr["frames"] = trimmed
                    tr["start_frame"] = int(trimmed[0]["frame_index"])
                    tr["end_frame"] = int(trimmed[-1]["frame_index"])
                    tracks_trimmed += 1
                    claimed.update(int(f["frame_index"]) for f in trimmed if "x_in" in f)
                    continue
            # Interior overlap or too few solo real frames left: clear identity
            # on the weaker duplicate track rather than deleting physical boxes.
            tr["identity"] = None
            identities_cleared += 1

    # Also check if any frame currently has duplicate track_id assignments (e.g.
    # on --rejoin over legacy tracks payloads where build_clip_tracks didn't rerun).
    has_dup_tid = False
    for fr in tracks_payload.get("frames") or ():
        seen_tids: set[int] = set()
        for p in fr.get("players") or ():
            tid = p.get("track_id")
            if tid is None:
                continue
            tid_i = int(tid)
            if tid_i in seen_tids:
                has_dup_tid = True
                break
            seen_tids.add(tid_i)
        if has_dup_tid:
            break

    dup_tid_cleared = 0
    if tracks_trimmed or has_dup_tid:
        sync_stats = synchronize_detection_track_ids(tracks_payload, clear_unmatched=True)
        dup_tid_cleared = int(sync_stats.get("dup_tid_cleared", 0))
        prune_untracked_frame_players(tracks_payload)

    if identities_cleared:
        tracks_payload["tracks_identified"] = sum(
            1 for tr in tracks if (tr.get("identity") or {}).get("player_id") is not None
        )
        if (tracks_payload.get("team_label_check") or {}).get("verdict") == "blind":
            from deephockeyvision.tracking.game_tracks import label_teams_from_names

            tracks_payload["team_label_check"]["tracks_unknown"] = label_teams_from_names(tracks_payload)

    return {
        "tracks_trimmed": tracks_trimmed,
        "rows_trimmed": rows_trimmed,
        "identities_cleared": identities_cleared,
        "dup_tid_cleared": dup_tid_cleared,
    }


def _span(track: dict) -> tuple[int, int] | None:
    fis = [int(f["frame_index"]) for f in track.get("frames", ()) if "x_in" in f]
    return (min(fis), max(fis)) if fis else None


def coalesce_and_resmooth(
    tracks_payload: dict,
    cfg: ContinuityConfig | None = None,
    *,
    goalie_ids: frozenset[str] = frozenset(),
) -> dict:
    """P1b. Merge CONCURRENT same-player tracks at the observation level and
    re-run the Stage-C smoother over the union — one player, one track.

    Members of a merge set: the player's named tracks whose position spans
    overlap (connected components), plus — when
    ``p1b_absorb_blocked_siblings`` — unnamed tracks whose ``identity_blocked``
    says their own join evidence passed every threshold for the SAME player
    and lost only to exclusivity (the join refusing to double-name is what
    turned the duplicate name into an unnamed sibling dot).

    Re-smoothing uses each real row's smoothed position with its stored
    ``pos_std_in`` as the measurement σ (raw measurements are not serialized;
    the per-side posteriors feed the merge). Same-frame conflicts keep the
    stronger member's row (the tracker v002 audit found same-frame near-pairs
    are the same physical player). Disjoint fragments are NEVER merged here —
    no gap bridging (P2a's domain).

    Mutates in place; returns stats; invariant violations revert (fail
    closed): per-frame duplicate names must strictly drop or hold, and the
    named coverage set may only grow (absorbed sibling frames become named).
    """
    import copy

    import numpy as np

    from deephockeyvision.tracking.noise_model import DEFAULT_Q_IN2_S3
    from deephockeyvision.tracking.robust_smoother import smooth

    cfg = cfg or ContinuityConfig()
    stats = {
        "enabled": bool(cfg.p1b_enabled),
        "merge_sets": 0,
        "members_merged": 0,
        "absorbed_unnamed": 0,
        "conflict_rows": 0,
        "reverted": False,
    }
    if not cfg.p1b_enabled:
        return stats
    tracks = tracks_payload.get("tracks", [])
    saved = copy.deepcopy(tracks)
    before_dups = _duplicate_named_rows(tracks)
    before_cov = _named_coverage_set(tracks)

    grid = sorted(
        (int(f["frame_index"]), float(f["video_time_sec"])) for f in tracks_payload.get("frames", ())
    )
    if not grid:
        return stats

    by_pid: dict[object, list[dict]] = defaultdict(list)
    absorb: dict[object, list[dict]] = defaultdict(list)
    for tr in tracks:
        pid = (tr.get("identity") or {}).get("player_id")
        if pid is not None and _span(tr) is not None:
            by_pid[pid].append(tr)
        elif (
            cfg.p1b_absorb_blocked_siblings
            and pid is None
            and (tr.get("identity_blocked") or {}).get("reason") == "exclusivity"
            and _span(tr) is not None
        ):
            absorb[tr["identity_blocked"]["player_id"]].append(tr)

    def _real_pos_map(tr: dict) -> dict[int, tuple[float, float]]:
        return {
            int(f["frame_index"]): (float(f["x_in"]), float(f["y_in"]))
            for f in tr.get("frames", ())
            if "x_in" in f and not f.get("interpolated")
        }

    def _tracks_compatible(
        a: dict,
        b: dict,
        pos_cache: dict[int, dict[int, tuple[float, float]]],
        *,
        is_goalie: bool = False,
    ) -> bool:
        pa, pb = pos_cache[id(a)], pos_cache[id(b)]
        ds = [
            float(np.hypot(pa[fi][0] - pb[fi][0], pa[fi][1] - pb[fi][1]))
            for fi in pa
            if fi in pb
        ]
        if ds and float(np.median(ds)) > cfg.p1b_max_concurrent_dist_in:
            return False
        if is_goalie and pa and pb:
            from deephockeyvision.tracking.build_tracks import dup_player_guard_enabled

            xs_a = [pt[0] for pt in pa.values()]
            xs_b = [pt[0] for pt in pb.values()]
            mx_a, mx_b = float(np.median(xs_a)), float(np.median(xs_b))
            if abs(mx_a - mx_b) > 200.0:
                return False
            a_left = mx_a <= 420.0
            a_right = mx_a >= 1980.0
            b_left = mx_b <= 420.0
            b_right = mx_b >= 1980.0
            same_crease_colocated = (
                dup_player_guard_enabled()
                and bool(ds)
                and ((a_left and b_left) or (a_right and b_right))
            )
            if not same_crease_colocated:
                if (a_left and max(xs_b) > 900.0) or (b_left and max(xs_a) > 900.0):
                    return False
                if (a_right and min(xs_b) < 1500.0) or (b_right and min(xs_a) < 1500.0):
                    return False
        return True

    removed_ids: set[int] = set()
    for pid, group in by_pid.items():
        candidates = sorted(group, key=lambda tr: _span(tr)[0])
        sibs = absorb.get(pid, ())
        is_goalie = (str(pid) in goalie_ids) or any(
            bool((tr.get("identity") or {}).get("is_goalie")) for tr in candidates
        )
        pos_cache = {id(tr): _real_pos_map(tr) for tr in (*candidates, *sibs)}
        # Transitive connected components by span overlap among compatible named tracks
        n_c = len(candidates)
        parent = list(range(n_c))

        def _find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        spans_c = [_span(tr) for tr in candidates]
        for i in range(n_c):
            lo_i, hi_i = spans_c[i]
            for j in range(i + 1, n_c):
                lo_j, hi_j = spans_c[j]
                if lo_j <= hi_i and lo_i <= hi_j and _tracks_compatible(
                    candidates[i], candidates[j], pos_cache, is_goalie=is_goalie
                ):
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[rj] = ri
        comp_map: dict[int, list[dict]] = defaultdict(list)
        for i, tr in enumerate(candidates):
            comp_map[_find(i)].append(tr)
        comps: list[list[dict]] = list(comp_map.values())

        # Attach absorbable unnamed siblings overlapping exactly one compatible component
        # (never bridge two separate components or attach a far-apart sibling).
        for sib in sibs:
            slo, shi = _span(sib)
            matching = [
                ci
                for ci, comp in enumerate(comps)
                if any(slo <= _span(m)[1] and _span(m)[0] <= shi for m in comp)
            ]
            if len(matching) == 1:
                comp = comps[matching[0]]
                if all(_tracks_compatible(sib, m, pos_cache, is_goalie=is_goalie) for m in comp):
                    comp.append(sib)
        for comp in comps:
            if len(comp) < 2:
                continue
            named_members = [tr for tr in comp if (tr.get("identity") or {}).get("player_id") == pid]
            host = max(named_members, key=_strength)
            order = {id(tr): rank for rank, tr in enumerate(sorted(comp, key=_strength, reverse=True))}
            rows: dict[int, tuple] = {}  # fi -> (rank, row, source_tid)
            # Also track named-member rows (including leading/trailing interpolated rows)
            # so any edge interpolated coverage outside [min(real), max(real)] is preserved.
            named_all_rows: dict[int, tuple[int, dict, int]] = {}
            for tr in comp:
                default_source = tr.get("source_track_id", tr.get("track_id"))
                is_named = (tr.get("identity") or {}).get("player_id") == pid
                rank = order[id(tr)]
                for f in tr["frames"]:
                    if "x_in" not in f:
                        continue
                    fi = int(f["frame_index"])
                    src_tid = int(f.get("source_track_id", default_source))
                    if is_named:
                        cur_all = named_all_rows.get(fi)
                        if cur_all is None or rank < cur_all[0]:
                            named_all_rows[fi] = (rank, f, src_tid)
                    if f.get("interpolated"):
                        continue
                    cur = rows.get(fi)
                    if cur is None or rank < cur[0]:
                        if cur is not None:
                            stats["conflict_rows"] += 1
                        rows[fi] = (rank, f, src_tid)
                    else:
                        stats["conflict_rows"] += 1
            if not rows:
                continue
            lo, hi = min(rows), max(rows)
            span_grid = [(fi, t) for fi, t in grid if lo <= fi <= hi]
            times = np.array([t for _, t in span_grid], dtype=float)
            values = np.full((len(span_grid), 2), np.nan)
            sigmas = np.full(len(span_grid), 6.0)
            meta_rows: list[tuple | None] = []
            for k, (fi, _t) in enumerate(span_grid):
                hit = rows.get(fi)
                if hit is None:
                    meta_rows.append(None)
                    continue
                _rank, f, src = hit
                values[k] = (float(f["x_in"]), float(f["y_in"]))
                sigmas[k] = max(float(f.get("pos_std_in") or 6.0), 1.0)
                meta_rows.append((f, src))
            result = smooth(times, values, sigmas, DEFAULT_Q_IN2_S3, huber_delta=2.5, iterations=3, init_rate_std=500.0)
            new_frames = []
            covered_fis: set[int] = set()
            for k, (fi, t) in enumerate(span_grid):
                vx, vy = float(result.rate[k, 0]), float(result.rate[k, 1])
                observed = bool(result.observed[k])
                src_f = meta_rows[k][0] if meta_rows[k] else None
                covered_fis.add(fi)
                new_frames.append(
                    {
                        "frame_index": fi,
                        "video_time_sec": round(t, 4),
                        "x_in": round(float(result.value[k, 0]), 1),
                        "y_in": round(float(result.value[k, 1]), 1),
                        "vx_in_s": round(vx, 1),
                        "vy_in_s": round(vy, 1),
                        "speed_in_s": round(float(np.hypot(vx, vy)), 1),
                        "pos_std_in": round(float(np.hypot(result.value_std[k, 0], result.value_std[k, 1])), 1),
                        "interpolated": not observed,
                        "ambiguous": bool(src_f.get("ambiguous")) if src_f is not None else False,
                        "border": bool(src_f.get("border")) if src_f is not None else False,
                        "source_track_id": meta_rows[k][1] if meta_rows[k] else int(host.get("source_track_id", host["track_id"])),
                    }
                )
            # Preserve any named member rows outside [lo, hi] (or off-grid) so
            # leading/trailing interpolated coverage is never lost.
            extra_rows = []
            for fi, (_rank, f, src_tid) in sorted(named_all_rows.items()):
                if fi not in covered_fis:
                    row_copy = dict(f)
                    row_copy.setdefault("source_track_id", src_tid)
                    extra_rows.append(row_copy)
            if extra_rows:
                new_frames = sorted(new_frames + extra_rows, key=lambda r: int(r["frame_index"]))
            host["frames"] = new_frames
            host["source_track_ids"] = sorted(
                {
                    int(v)
                    for tr in comp
                    for v in tr.get("source_track_ids", [tr.get("source_track_id", tr.get("track_id"))])
                    if v is not None
                }
            )
            if "start_frame" in host:
                host["start_frame"] = int(new_frames[0]["frame_index"])
                host["end_frame"] = int(new_frames[-1]["frame_index"])
            for tr in comp:
                if tr is not host:
                    removed_ids.add(int(tr["track_id"]))
                    if (tr.get("identity") or {}).get("player_id") is None:
                        stats["absorbed_unnamed"] += 1
            stats["merge_sets"] += 1
            stats["members_merged"] += len(comp)

    if removed_ids:
        tracks_payload["tracks"] = [tr for tr in tracks if int(tr["track_id"]) not in removed_ids]
        tracks_payload["n_tracks"] = len(tracks_payload["tracks"])

    after = tracks_payload["tracks"]
    ok = _duplicate_named_rows(after) <= before_dups and _named_coverage_set(after) >= before_cov
    if not ok:
        tracks_payload["tracks"] = saved
        tracks_payload["n_tracks"] = len(saved)
        stats.update({"reverted": True, "merge_sets": 0, "members_merged": 0, "absorbed_unnamed": 0})
    tracks_payload["continuity_p1b"] = stats
    return stats
