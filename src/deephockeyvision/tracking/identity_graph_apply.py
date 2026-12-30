"""Applying the bounded identity graph's decisions to production tracks.

Moved verbatim from ``deephockeyvision.tracking.identity_graph_eval`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from deephockeyvision.tracking.ambiguity_router import AmbiguityRouterConfig, route_ambiguities, track_team


TRACK_LINEAGE_VERSION = "stable_track_ids_v1"
# Default True in production (2026-12-11, Tier A auto-promote): clear dangling
# player['track_id'] to None when final_by_source_frame has no matching track
# at (source_tid, fi). Pass clear_unmatched=False to roll back.
DEFAULT_CLEAR_ORPHAN_TRACK_IDS: bool = True


def _assign_unique_track_ids(tracks: list[dict]) -> None:
    """Preserve existing IDs and allocate only for graph-created splits.

    Detection rows already point at the baseline tracker IDs. Compactly
    renumbering every serialized track breaks that foreign key even when the
    graph abstains. A split may duplicate one ID, so only later duplicates get
    a fresh ID above the existing range.
    """
    next_id = max((int(track.get("track_id", -1)) for track in tracks), default=-1) + 1
    used: set[int] = set()
    for track in tracks:
        track_id = int(track.get("track_id", -1))
        if track_id in used or track_id < 0:
            while next_id in used:
                next_id += 1
            track_id = next_id
            next_id += 1
            track["track_id"] = track_id
        used.add(track_id)


def synchronize_detection_track_ids(
    payload: dict,
    *,
    clear_unmatched: bool | None = None,
) -> dict[str, int | str]:
    """Synchronize per-detection track foreign keys to final graph tracks.

    Graph relabeling can split or stitch a source trajectory. Frame-level
    ``source_track_id`` identifies the pre-graph physical path; this function
    resolves that lineage to the final per-frame product track and retains the
    original ID beside the updated foreign key.

    When ``clear_unmatched`` is enabled (defaulting to
    ``DEFAULT_CLEAR_ORPHAN_TRACK_IDS``), detections whose ``(source_track_id,
    frame_index)`` no longer belongs to any surviving track (e.g. absorbed
    concurrent duplicate rows dropped by continuity P1b/P2a, or tracks emptied
    by P1a/trimming) have their dangling ``track_id`` cleared to ``None`` while
    preserving ``source_track_id`` lineage.
    """
    from deephockeyvision.tracking.build_tracks import dup_player_guard_enabled

    do_clear = DEFAULT_CLEAR_ORPHAN_TRACK_IDS if clear_unmatched is None else bool(clear_unmatched)
    use_dup_guard = dup_player_guard_enabled()
    final_by_source_frame: dict[tuple[int, int], int] = {}
    track_xy_by_frame: dict[tuple[int, int], tuple[float, float]] = {}
    collisions = 0
    for track in payload.get("tracks", []):
        final_track_id = int(track["track_id"])
        default_source = int(track.get("source_track_id", final_track_id))
        for frame in track.get("frames", []):
            fi = int(frame["frame_index"])
            if use_dup_guard and "x_in" in frame and "y_in" in frame:
                track_xy_by_frame[(final_track_id, fi)] = (float(frame["x_in"]), float(frame["y_in"]))
            source_track_id = int(frame.get("source_track_id", default_source))
            frame.setdefault("source_track_id", source_track_id)
            key = (source_track_id, fi)
            previous = final_by_source_frame.get(key)
            if previous is not None and previous != final_track_id:
                collisions += 1
                continue
            final_by_source_frame[key] = final_track_id

    linked = unmatched = cleared = dup_tid_cleared = 0
    for frame in payload.get("frames", []):
        frame_index = int(frame["frame_index"])
        claimed_by_tid: dict[int, list[tuple[int, dict]]] = defaultdict(list) if use_dup_guard else {}
        for idx, player in enumerate(frame.get("players", [])):
            raw_track_id = player.get("source_track_id")
            if raw_track_id is None:
                raw_track_id = player.get("track_id")
            if raw_track_id is None:
                continue
            source_track_id = int(raw_track_id)
            player["source_track_id"] = source_track_id
            final_track_id = final_by_source_frame.get((source_track_id, frame_index))
            if final_track_id is None:
                if do_clear and player.get("track_id") is not None:
                    player["track_id"] = None
                    cleared += 1
                unmatched += 1
                continue
            player["track_id"] = final_track_id
            linked += 1
            if use_dup_guard:
                claimed_by_tid[final_track_id].append((idx, player))
        if use_dup_guard:
            for final_tid, entries in claimed_by_tid.items():
                if len(entries) <= 1:
                    continue
                target_xy = track_xy_by_frame.get((final_tid, frame_index))

                def _det_rank(item: tuple[int, dict]) -> tuple[float, float, int]:
                    det_idx, det = item
                    dist = 0.0
                    if target_xy is not None:
                        px, py = det.get("x_in"), det.get("y_in")
                        if px is not None and py is not None:
                            dist = math.hypot(float(px) - target_xy[0], float(py) - target_xy[1])
                    conf = float(det.get("conf") or 0.0)
                    return (-dist, conf, -det_idx)

                winner_idx, _winner = max(entries, key=_det_rank)
                for det_idx, det in entries:
                    if det_idx != winner_idx:
                        det["track_id"] = None
                        cleared += 1
                        dup_tid_cleared += 1
                        linked -= 1

    payload["track_lineage_version"] = TRACK_LINEAGE_VERSION
    return {
        "version": TRACK_LINEAGE_VERSION,
        "linked_detections": linked,
        "unmatched_detections": unmatched,
        "cleared_detections": cleared,
        "dup_tid_cleared": dup_tid_cleared,
        "source_frame_collisions": collisions,
    }


@dataclass(frozen=True)
class EventWindow:
    clip_id: str
    frame_start: int
    frame_end: int
    player_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    categories: tuple[str, ...]


def overlay_graph_permutations(
    baseline: dict,
    graph: dict,
    window: EventWindow,
    *,
    min_track_confidence: float = 0.55,
    min_anchor_frames: int = 3,
    min_run_frames: int = 3,
    min_accepted_frames: int = 1,
    max_observed_gap: int = 6,
    max_source_join_purity: float = 1.01,
    recovery_candidates: dict[int, dict[str, dict]] | None = None,
    inplace: bool = False,
) -> dict:
    """Apply stable identity reassignments and guarded unnamed recovery.

    The graph is used as a relabel oracle; production coordinates, smoothing,
    visibility, and interpolation remain untouched.  Relabel proposals cannot
    introduce a duplicate player.  Optional unnamed recovery is narrower: the
    source trajectory must have independently strong identity-join evidence
    for that exact player, and the graph must assign it without duplicating an
    identity already emitted on the frame.
    """
    out = baseline if inplace else copy.deepcopy(baseline)
    recovery_candidates = recovery_candidates or {}
    component = set(window.player_ids)
    graph_identity: dict[str, dict] = {}
    proposals_by_frame: dict[int, dict[int, str]] = defaultdict(dict)

    for track in graph.get("tracks", []):
        identity = track.get("identity") or {}
        pid = identity.get("player_id")
        if pid is None or str(pid) not in component:
            continue
        pid_s = str(pid)
        confidence = float(identity.get("confidence") or 0.0)
        if confidence < min_track_confidence:
            continue
        anchor_frames = sum(
            float(frame.get("graph_identity_score") or 0.0) >= min_track_confidence
            for frame in track.get("frames", [])
        )
        if anchor_frames < min_anchor_frames:
            continue
        graph_identity[pid_s] = copy.deepcopy(identity)
        for frame in track.get("frames", []):
            source_tid = frame.get("graph_source_track_id")
            if source_tid is None:
                continue
            proposals_by_frame[int(frame["frame_index"])][int(source_tid)] = pid_s

    tracks_by_source: dict[int, list[dict]] = defaultdict(list)
    frame_identity: dict[tuple[int, int], str] = {}
    paths_by_frame: dict[int, dict[int, str | None]] = defaultdict(dict)
    source_frames: set[tuple[int, int]] = set()
    source_quality: dict[int, tuple[float | None, bool]] = {}
    source_team: dict[int, str | None] = {}
    for track in out.get("tracks", []):
        identity = track.get("identity") or {}
        pid = identity.get("player_id")
        source_tid = int(track.get("source_track_id", track.get("track_id", -1)))
        purity_raw = identity.get("source_join_purity", identity.get("join_purity"))
        purity = None if purity_raw is None else float(purity_raw)
        source_quality.setdefault(source_tid, (purity, bool(identity.get("inherited"))))
        source_team.setdefault(source_tid, track_team(track))
        tracks_by_source[source_tid].append(track)
        for frame in track.get("frames", []):
            fi = int(frame["frame_index"])
            source_frames.add((source_tid, fi))
            pid_s = None if pid is None else str(pid)
            paths_by_frame[fi][source_tid] = pid_s
            if pid_s is not None:
                frame_identity[(source_tid, fi)] = pid_s

    valid: dict[int, tuple[tuple[int, str], ...]] = {}
    for fi, proposed in proposals_by_frame.items():
        current: dict[int, str | None] = {}
        filtered: dict[int, str] = {}
        for tid, target_pid in proposed.items():
            if (tid, fi) not in source_frames or target_pid not in component:
                continue
            current_pid = frame_identity.get((tid, fi))
            if current_pid is None:
                recovery = recovery_candidates.get(tid, {}).get(target_pid)
                evidence_frames = set(recovery.get("fis", ())) if recovery is not None else set()
                if recovery is None or (evidence_frames and fi not in evidence_frames):
                    continue
            elif current_pid not in component:
                continue
            current[tid] = current_pid
            filtered[tid] = target_pid
        proposed = filtered
        if not proposed or len(set(proposed.values())) != len(proposed):
            continue
        if all(current[tid] == pid for tid, pid in proposed.items()):
            continue
        changed_tids = [tid for tid, pid in proposed.items() if current[tid] != pid]
        if any(
            source_team.get(tid) in {"home", "away"}
            and (graph_identity.get(proposed[tid]) or {}).get("team_side") in {"home", "away"}
            and source_team[tid] != (graph_identity.get(proposed[tid]) or {}).get("team_side")
            for tid in changed_tids
        ):
            continue
        if any(
            purity is not None and purity >= max_source_join_purity and not inherited
            for tid in changed_tids
            for purity, inherited in (source_quality.get(tid, (None, False)),)
        ):
            continue
        # Simulate the reassignment over every named production path at this
        # frame. Named cardinality is unchanged because no frame is inserted or
        # removed; additionally require that duplicate identities do not grow.
        before_by_source = paths_by_frame.get(fi, {})
        before = [pid for pid in before_by_source.values() if pid is not None]
        after_by_source = dict(before_by_source)
        after_by_source.update(proposed)
        after = [pid for pid in after_by_source.values() if pid is not None]
        before_dups = len(before) - len(set(before))
        after_dups = len(after) - len(set(after))
        if after_dups > before_dups:
            continue
        valid[fi] = tuple(sorted(proposed.items()))

    accepted: dict[tuple[int, int], str] = {}
    sorted_frames = sorted(valid)
    run: list[int] = []
    signature: tuple[tuple[int, str], ...] | None = None

    def flush() -> None:
        if len(run) < min_run_frames or signature is None:
            return
        lo, hi = run[0], run[-1]
        for source_tid, target_pid in signature:
            for fi in range(lo, hi + 1):
                if (source_tid, fi) in source_frames:
                    accepted[(source_tid, fi)] = target_pid

    for fi in sorted_frames:
        sig = valid[fi]
        if signature == sig and run and fi - run[-1] <= max_observed_gap:
            run.append(fi)
        else:
            flush()
            run = [fi]
            signature = sig
    flush()

    # A locally valid but tiny permutation can still create an identity flicker
    # after the production path is split and re-stitched.  Require enough total
    # source-frame support for the window as a second, component-level guard.
    # This is deliberately based only on graph output, not evaluation GT.
    if len(accepted) < min_accepted_frames:
        accepted.clear()

    if not accepted:
        out.setdefault("identity_graph_overlays", []).append(
            {
                "mode": "stable_permutation",
                "frame_start": window.frame_start,
                "frame_end": window.frame_end,
                "event_ids": list(window.event_ids),
                "accepted_frames": 0,
            }
        )
        return out

    rebuilt: list[dict] = []
    recovered_frames = 0
    for track in out.get("tracks", []):
        source_tid = int(track.get("source_track_id", track.get("track_id", -1)))
        original_identity = track.get("identity") or {}
        original_pid = None if original_identity.get("player_id") is None else str(original_identity["player_id"])
        groups: dict[str | None, list[dict]] = defaultdict(list)
        for frame in track.get("frames", []):
            fi = int(frame["frame_index"])
            groups[accepted.get((source_tid, fi), original_pid)].append(frame)
        for target_pid, frames in groups.items():
            row = copy.deepcopy(track)
            row["source_track_id"] = source_tid
            row["frames"] = copy.deepcopy(frames)
            for frame in row["frames"]:
                frame.setdefault("source_track_id", source_tid)
            row["start_frame"] = int(frames[0]["frame_index"])
            row["end_frame"] = int(frames[-1]["frame_index"])
            if target_pid is not None and target_pid != original_pid:
                row["identity"] = copy.deepcopy(graph_identity[target_pid])
                is_recovery = original_pid is None
                row["identity"]["source"] = (
                    "identity_graph_guarded_recovery_v1"
                    if is_recovery
                    else "identity_graph_stable_permutation_v1"
                )
                if is_recovery:
                    evidence = recovery_candidates[source_tid][target_pid]
                    row["identity"].update(
                        {
                            "recovery_join_frames": int(evidence["n"]),
                            "recovery_join_coverage": round(float(evidence["cov"]), 3),
                            "recovery_join_purity": round(float(evidence["pur"]), 3),
                            "recovery_assign_confidence": round(float(evidence["conf"]), 3),
                        }
                    )
                    recovered_frames += len(frames)
                row["identity"]["source_join_purity"] = original_identity.get(
                    "source_join_purity", original_identity.get("join_purity")
                )
                row["identity"]["source_assign_confidence"] = original_identity.get(
                    "source_assign_confidence", original_identity.get("assign_confidence")
                )
                row["identity_graph_window"] = {
                    "frame_start": window.frame_start,
                    "frame_end": window.frame_end,
                    "event_ids": list(window.event_ids),
                    "categories": list(window.categories),
                }
            rebuilt.append(row)

    _assign_unique_track_ids(rebuilt)
    out["tracks"] = rebuilt
    out["n_tracks"] = len(rebuilt)
    out.setdefault("identity_graph_overlays", []).append(
        {
            "mode": "stable_permutation",
            "frame_start": window.frame_start,
            "frame_end": window.frame_end,
            "event_ids": list(window.event_ids),
            "accepted_frames": len(accepted),
            "recovered_frames": recovered_frames,
        }
    )
    return out


def select_unnamed_recovery_candidates(
    baseline: dict,
    raw_join: dict[tuple[int, int], dict],
    *,
    min_join_frames: int = 15,
    min_coverage: float = 0.80,
    min_purity: float = 0.95,
    min_confidence: float = 0.90,
) -> dict[int, dict[str, dict]]:
    """Select exceptionally strong join claims blocked only by exclusivity.

    These are not generic low-threshold identity insertions.  The production
    join already found persistent, nearly exclusive box overlap with a highly
    confident identity tracklet, but left the rink trajectory unnamed because
    another overlapping trajectory won that player's global claim first.
    """
    tracks = {int(track["track_id"]): track for track in baseline.get("tracks", [])}
    selected: dict[int, dict[str, dict]] = defaultdict(dict)
    for (source_tid, player_id), evidence in raw_join.items():
        source_tid = int(source_tid)
        track = tracks.get(source_tid)
        if track is None or track.get("identity") is not None:
            continue
        if track.get("camera_persistence") or (track.get("clf") or {}).get("pred") in {"ref", "not_on_ice"}:
            continue
        team = track_team(track)
        identity_team = (evidence.get("meta") or (None, None, None, None))[3]
        if team in {"home", "away"} and identity_team in {"home", "away"} and team != identity_team:
            continue
        if (
            int(evidence.get("n", 0)) < min_join_frames
            or float(evidence.get("cov", 0.0)) < min_coverage
            or float(evidence.get("pur", 0.0)) < min_purity
            or float(evidence.get("conf", 0.0)) < min_confidence
        ):
            continue
        selected[source_tid][str(player_id)] = evidence
    return dict(selected)


def recover_graph_freed_identities(
    original: dict,
    candidate: dict,
    recovery_candidates: dict[int, dict[str, dict]],
    windows: list[EventWindow],
    *,
    min_evidence_samples: int = 3,
    max_evidence_gap: int = 6,
    require_multi_player_window: bool = True,
    inplace: bool = False,
) -> dict:
    """Transfer a blocked identity onto its stronger unnamed source path.

    This is deliberately downstream of the successful relabel solve.  It does
    not perturb the beam. A frame is eligible only when the original product
    emitted the target identity on another source and the unnamed source has a
    persistent run of independently selected, high-purity join evidence. If
    the graph already freed the identity, this grows correct recall; otherwise
    ownership is transferred from the weaker source without growing named
    cardinality or creating a duplicate.
    """
    out = candidate if inplace else copy.deepcopy(candidate)
    allowed: dict[str, set[int]] = defaultdict(set)
    for window in windows:
        # A one-player window cannot adjudicate ownership: it knows that an
        # unnamed trajectory overlaps the identity evidence, but has no
        # alternate identity with which to explain the current owner.  The old
        # path performed a direct transfer anyway.  Keep recovery behind an
        # actual ambiguity component so the graph, rather than pooled IoU
        # evidence alone, supplies the reason to reopen exclusivity.
        if require_multi_player_window and len(set(window.player_ids)) < 2:
            continue
        for pid in window.player_ids:
            allowed[str(pid)].update(range(window.frame_start, window.frame_end + 1))

    if not allowed or not recovery_candidates:
        out.setdefault("identity_graph_overlays", []).append(
            {"mode": "freed_identity_recovery", "recovered_frames": 0, "recovered_tracks": 0}
        )
        return out

    def identities_by_frame(payload: dict) -> dict[int, dict[str, set[int]]]:
        result: dict[int, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        for track in payload.get("tracks", []):
            identity = track.get("identity") or {}
            pid = identity.get("player_id")
            if pid is None:
                continue
            source_tid = int(track.get("source_track_id", track.get("track_id", -1)))
            for frame in track.get("frames", []):
                result[int(frame["frame_index"])][str(pid)].add(source_tid)
        return result

    original_named = identities_by_frame(original)
    candidate_named = identities_by_frame(out)
    unnamed_source_frames: dict[int, set[int]] = defaultdict(set)
    for track in out.get("tracks", []):
        if track.get("identity") is not None:
            continue
        source_tid = int(track.get("source_track_id", track.get("track_id", -1)))
        unnamed_source_frames[source_tid].update(int(frame["frame_index"]) for frame in track.get("frames", []))

    accepted: dict[tuple[int, int], str] = {}
    evidence_by_claim: dict[tuple[int, str], dict] = {}
    owner_by_player_frame: dict[tuple[str, int], tuple[int, tuple[float, float, float]]] = {}
    for source_tid, claims in recovery_candidates.items():
        source_fis = unnamed_source_frames.get(source_tid, set())
        if not source_fis:
            continue
        for pid, evidence in claims.items():
            permitted = allowed.get(pid, set())
            evidence_fis = sorted(
                {
                    int(fi)
                    for fi in evidence.get("fis", ())
                    if int(fi) in source_fis
                    and int(fi) in permitted
                    and source_tid not in original_named.get(int(fi), {}).get(pid, set())
                    and bool(original_named.get(int(fi), {}).get(pid))
                }
            )
            run: list[int] = []

            def flush() -> None:
                if len(run) < min_evidence_samples:
                    return
                lo, hi = run[0], run[-1]
                strength = (
                    float(evidence.get("pur", 0.0)),
                    float(evidence.get("cov", 0.0)),
                    float(evidence.get("conf", 0.0)) * int(evidence.get("n", 0)),
                )
                for fi in range(lo, hi + 1):
                    if (
                        fi in source_fis
                        and fi in permitted
                        and source_tid not in original_named.get(fi, {}).get(pid, set())
                        and bool(original_named.get(fi, {}).get(pid))
                    ):
                        owner_key = (pid, fi)
                        previous = owner_by_player_frame.get(owner_key)
                        if previous is not None and previous[1] >= strength:
                            continue
                        if previous is not None:
                            accepted.pop((previous[0], fi), None)
                        accepted[(source_tid, fi)] = pid
                        owner_by_player_frame[owner_key] = (source_tid, strength)
                        evidence_by_claim[(source_tid, pid)] = evidence

            for fi in evidence_fis:
                if run and fi - run[-1] <= max_evidence_gap:
                    run.append(fi)
                else:
                    flush()
                    run = [fi]
            flush()

    if not accepted:
        out.setdefault("identity_graph_overlays", []).append(
            {"mode": "freed_identity_recovery", "recovered_frames": 0, "recovered_tracks": 0}
        )
        return out

    # A recovered identity has exactly one owner. If the candidate still emits
    # it on another source, remove that weaker claim on the transferred frame.
    displaced: set[tuple[int, int]] = set()
    for (source_tid, fi), pid in accepted.items():
        for owner_tid in candidate_named.get(fi, {}).get(pid, set()):
            if owner_tid != source_tid:
                displaced.add((owner_tid, fi))

    rebuilt: list[dict] = []
    recovered_tracks = 0
    for track in out.get("tracks", []):
        source_tid = int(track.get("source_track_id", track.get("track_id", -1)))
        original_identity = track.get("identity") or {}
        original_pid = None if original_identity.get("player_id") is None else str(original_identity["player_id"])
        groups: dict[str | None, list[dict]] = defaultdict(list)
        for frame in track.get("frames", []):
            fi = int(frame["frame_index"])
            target_pid = original_pid
            if original_pid is not None and (source_tid, fi) in displaced:
                target_pid = None
            elif original_pid is None:
                target_pid = accepted.get((source_tid, fi))
            groups[target_pid].append(frame)
        for pid, frames in groups.items():
            row = copy.deepcopy(track)
            row["source_track_id"] = source_tid
            row["frames"] = copy.deepcopy(frames)
            for frame in row["frames"]:
                frame.setdefault("source_track_id", source_tid)
            row["start_frame"] = int(frames[0]["frame_index"])
            row["end_frame"] = int(frames[-1]["frame_index"])
            if pid is None:
                row["identity"] = None
            elif pid != original_pid:
                evidence = evidence_by_claim[(source_tid, pid)]
                meta = evidence.get("meta") or (pid, None, None, None)
                row["identity"] = {
                    "player_id": meta[0],
                    "sweater": meta[1],
                    "name": meta[2],
                    "team_side": meta[3],
                    "source": "identity_graph_freed_recovery_v1",
                    "recovery_join_frames": int(evidence["n"]),
                    "recovery_join_coverage": round(float(evidence["cov"]), 3),
                    "recovery_join_purity": round(float(evidence["pur"]), 3),
                    "recovery_assign_confidence": round(float(evidence["conf"]), 3),
                }
                recovered_tracks += 1
            rebuilt.append(row)
    _assign_unique_track_ids(rebuilt)
    out["tracks"] = rebuilt
    out["n_tracks"] = len(rebuilt)
    out.setdefault("identity_graph_overlays", []).append(
        {
            "mode": "freed_identity_recovery",
            "recovered_frames": len(accepted),
            "recovered_tracks": recovered_tracks,
            "displaced_frames": len(displaced),
        }
    )
    return out


def stitch_reassigned_identity_tracks(
    payload: dict,
    *,
    max_gap_frames: int = 12,
    max_endpoint_dist_in: float = 120.0,
    inplace: bool = False,
) -> dict:
    """Join graph-created identity pieces back to an adjacent same-player path.

    Relabeling must split serialized track records because identity is stored at
    track level. Once every window has been applied, adjacent non-overlapping
    pieces with the same player can be recombined without altering any frame,
    coordinate, or label. The conservative temporal/spatial gates prevent this
    bookkeeping repair from becoming a second association algorithm.
    """
    graph_sources = {
        "identity_graph_stable_permutation_v1",
        "identity_graph_guarded_recovery_v1",
        "identity_graph_freed_recovery_v1",
    }
    if not any(
        (tr.get("identity") or {}).get("source") in graph_sources
        for tr in payload.get("tracks", [])
    ):
        return payload if inplace else copy.deepcopy(payload)
    out = payload if inplace else copy.deepcopy(payload)
    tracks = list(out.get("tracks", []))
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(tracks):
            pid_a = (a.get("identity") or {}).get("player_id")
            if pid_a is None:
                continue
            for j in range(i + 1, len(tracks)):
                b = tracks[j]
                if str((b.get("identity") or {}).get("player_id")) != str(pid_a):
                    continue
                graph_sources = {
                    "identity_graph_stable_permutation_v1",
                    "identity_graph_guarded_recovery_v1",
                    "identity_graph_freed_recovery_v1",
                }
                if not (
                    (a.get("identity") or {}).get("source") in graph_sources
                    or (b.get("identity") or {}).get("source") in graph_sources
                ):
                    continue
                a_fis = {int(frame["frame_index"]) for frame in a.get("frames", [])}
                b_fis = {int(frame["frame_index"]) for frame in b.get("frames", [])}
                if a_fis & b_fis:
                    continue
                tagged = sorted(
                    [(int(frame["frame_index"]), 0, frame) for frame in a.get("frames", [])]
                    + [(int(frame["frame_index"]), 1, frame) for frame in b.get("frames", [])]
                )
                cross = [(left, right) for left, right in zip(tagged, tagged[1:]) if left[1] != right[1]]
                if not cross or any(
                    right[0] - left[0] - 1 > max_gap_frames
                    or math.hypot(
                        float(right[2]["x_in"]) - float(left[2]["x_in"]),
                        float(right[2]["y_in"]) - float(left[2]["y_in"]),
                    )
                    > max_endpoint_dist_in
                    for left, right in cross
                ):
                    continue
                first, second = (a, b) if tagged[0][1] == 0 else (b, a)
                merged = copy.deepcopy(first)
                def frames_with_source(track: dict) -> list[dict]:
                    default_source = track.get("source_track_id", track.get("track_id"))
                    rows = copy.deepcopy(track["frames"])
                    for frame in rows:
                        if default_source is not None:
                            frame.setdefault("source_track_id", int(default_source))
                    return rows

                merged["frames"] = sorted(
                    frames_with_source(first) + frames_with_source(second),
                    key=lambda row: int(row["frame_index"]),
                )
                merged["start_frame"] = int(merged["frames"][0]["frame_index"])
                merged["end_frame"] = int(merged["frames"][-1]["frame_index"])
                merged["source_track_ids"] = sorted(
                    {
                        int(value)
                        for track in (first, second)
                        for value in track.get("source_track_ids", [track.get("source_track_id", track.get("track_id"))])
                        if value is not None
                    }
                )
                tracks[i] = merged
                tracks.pop(j)
                changed = True
                break
            if changed:
                break
    _assign_unique_track_ids(tracks)
    out["tracks"] = tracks
    out["n_tracks"] = len(tracks)
    return out
