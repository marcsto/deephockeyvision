"""Production-only routing for local identity-graph components.

The router deliberately consumes no reference positions or failure labels. It uses
only product trajectories and the identity engine's raw tracklet joins to find
small windows where delayed identity reasoning may be useful. False-positive
windows are acceptable because the guarded graph can abstain; missing a true
contact is the more important routing error.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AmbiguityRouterConfig:
    proximity_dist_in: float = 144.0
    proximity_min_frames: int = 6
    proximity_max_gap: int = 3
    enable_proximity: bool = False
    proximity_require_vulnerable: bool = True
    proximity_vulnerable_purity: float = 0.98
    handoff_max_gap_frames: int = 18
    handoff_max_dist_in: float = 120.0
    padding_frames: int = 45
    max_window_frames: int = 180
    window_overlap_frames: int = 45
    alt_min_join_frames: int = 15
    # A graph relabel is allowed to reconsider a weak incumbent, but the
    # alternate must still explain a meaningful share of the physical source.
    # The old 0.10 floor admitted single-crossing contamination (18 alternate
    # votes against 129 incumbent votes) as a full identity conflict.
    alt_min_coverage: float = 0.15
    alt_min_purity: float = 0.15
    alt_min_confidence: float = 0.70
    recovery_min_join_frames: int = 40
    recovery_min_coverage: float = 0.65
    recovery_min_purity: float = 0.85
    recovery_min_confidence: float = 0.90
    max_component_players: int = 6


def _player_id(track: dict) -> str | None:
    value = (track.get("identity") or {}).get("player_id")
    return None if value is None else str(value)


def _source_id(track: dict) -> int:
    return int(track.get("source_track_id", track.get("track_id", -1)))


def _claim_team(evidence: dict) -> str | None:
    meta = evidence.get("meta")
    return meta[3] if isinstance(meta, (list, tuple)) and len(meta) >= 4 else None


def track_team(track: dict, *, classifier_confidence: float = 0.70) -> str | None:
    """Return the best production-observable home/away label for a track.

    Track pieces can retain a stale ``team`` field after a split or inherited
    identity handoff.  The standalone crop classifier is evaluated on the
    resulting physical path and is therefore the safer source when decisive.
    """
    clf = track.get("clf") or {}
    pred = clf.get("pred")
    probs = clf.get("probs")
    if pred in {"home", "away"}:
        confidence = None
        if isinstance(probs, (list, tuple)) and probs:
            confidence = max(float(value) for value in probs)
        elif clf.get("confidence") is not None:
            confidence = float(clf["confidence"])
        if confidence is None or confidence >= classifier_confidence:
            return str(pred)
    value = track.get("team")
    return str(value) if value in {"home", "away"} else None


def _team_compatible(track: dict, evidence: dict) -> bool:
    source_team = track_team(track)
    claim_team = _claim_team(evidence)
    return not (
        source_team in {"home", "away"}
        and claim_team in {"home", "away"}
        and source_team != claim_team
    )


def _passes_claim(
    evidence: dict,
    *,
    min_frames: int,
    min_coverage: float,
    min_purity: float,
    min_confidence: float,
) -> bool:
    return (
        int(evidence.get("n", 0)) >= min_frames
        and float(evidence.get("cov", 0.0)) >= min_coverage
        and float(evidence.get("pur", 0.0)) >= min_purity
        and float(evidence.get("conf", 0.0)) >= min_confidence
    )


def _split_span(lo: int, hi: int, config: AmbiguityRouterConfig) -> list[tuple[int, int]]:
    """Split an already-padded span without changing either outer boundary."""
    width = max(1, int(config.max_window_frames))
    if hi - lo + 1 <= width:
        return [(lo, hi)]
    step = max(1, width - int(config.window_overlap_frames))
    rows = []
    start = lo
    while start <= hi:
        end = min(hi, start + width - 1)
        rows.append((start, end))
        if end >= hi:
            break
        start += step
    return rows


def _split_window(lo: int, hi: int, config: AmbiguityRouterConfig) -> list[tuple[int, int]]:
    lo = max(0, int(lo) - config.padding_frames)
    hi = int(hi) + config.padding_frames
    return _split_span(lo, hi, config)


def coalesce_routed_windows(
    rows: list[dict], *, config: AmbiguityRouterConfig
) -> list[dict]:
    """Consolidate nearby evidence for the same ambiguity component.

    A temporal overlap alone is not evidence that two components belong in one
    solve.  Keeping disjoint player sets separate prevents an unrelated event
    from diluting the graph's support.  Conversely, repeated endpoint signals
    for the same player pair need one longer context span; otherwise each short
    window can lack enough evidence to pass the guarded correction layer.
    """
    grouped: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(sorted(str(pid) for pid in row["player_ids"]))].append(row)

    consolidated: list[dict] = []
    join_gap = max(0, int(config.window_overlap_frames))
    for player_ids, component_rows in sorted(grouped.items()):
        component_rows.sort(key=lambda row: (row["frame_start"], row["frame_end"]))
        groups: list[list[dict]] = []
        for row in component_rows:
            if groups and int(row["frame_start"]) <= max(
                int(member["frame_end"]) for member in groups[-1]
            ) + join_gap:
                groups[-1].append(row)
            else:
                groups.append([row])

        for members in groups:
            lo = min(int(row["frame_start"]) for row in members)
            hi = max(int(row["frame_end"]) for row in members)
            reasons = sorted({reason for row in members for reason in row["reasons"]})
            source_track_ids = sorted(
                {int(tid) for row in members for tid in row["source_track_ids"]}
            )
            details = [row.get("detail", {}) for row in members]
            for start, end in _split_span(lo, hi, config):
                consolidated.append(
                    {
                        "frame_start": start,
                        "frame_end": end,
                        "player_ids": list(player_ids),
                        "source_track_ids": source_track_ids,
                        "reasons": reasons,
                        "detail": {
                            "member_count": len(members),
                            "member_details": details,
                        },
                    }
                )
    return sorted(
        consolidated,
        key=lambda row: (row["frame_start"], row["frame_end"], row["player_ids"]),
    )


def _append(
    rows: list[dict],
    *,
    lo: int,
    hi: int,
    player_ids: set[str],
    source_track_ids: set[int],
    reason: str,
    detail: dict,
    config: AmbiguityRouterConfig,
    min_component_players: int = 2,
) -> None:
    if len(player_ids) < min_component_players or len(player_ids) > config.max_component_players:
        return
    for start, end in _split_window(lo, hi, config):
        rows.append(
            {
                "frame_start": start,
                "frame_end": end,
                "player_ids": sorted(player_ids),
                "source_track_ids": sorted(source_track_ids),
                "reasons": [reason],
                "detail": detail,
            }
        )


def _runs(frames: list[int], max_gap: int) -> list[list[int]]:
    out: list[list[int]] = []
    run: list[int] = []
    for fi in sorted(set(frames)):
        if run and fi - run[-1] > max_gap:
            out.append(run)
            run = []
        run.append(fi)
    if run:
        out.append(run)
    return out


def _vulnerable(track: dict, config: AmbiguityRouterConfig) -> bool:
    identity = track.get("identity") or {}
    if not identity or bool(identity.get("inherited")):
        return True
    purity = identity.get("source_join_purity", identity.get("join_purity"))
    return purity is None or float(purity) < config.proximity_vulnerable_purity


def route_ambiguities(
    baseline: dict,
    raw_join: dict[tuple[int, int], dict],
    *,
    config: AmbiguityRouterConfig = AmbiguityRouterConfig(),
) -> tuple[list[dict], dict]:
    """Return graph windows/components using production-observable signals."""
    tracks = {
        _source_id(track): track
        for track in baseline.get("tracks", [])
        if not track.get("camera_persistence")
        and (track.get("clf") or {}).get("pred") not in {"ref", "not_on_ice"}
    }
    claims_by_source: dict[int, dict[str, dict]] = defaultdict(dict)
    for (source_tid, pid), evidence in raw_join.items():
        source_tid = int(source_tid)
        if source_tid in tracks:
            claims_by_source[source_tid][str(pid)] = evidence

    rows: list[dict] = []

    # Identity disagreement: a named production path has sustained raw evidence
    # for a different roster player. This is the direct production signature of
    # a label handoff/chimera.
    for source_tid, track in tracks.items():
        current_pid = _player_id(track)
        if current_pid is None:
            continue
        alternatives = {
            pid: evidence
            for pid, evidence in claims_by_source.get(source_tid, {}).items()
            if pid != current_pid
            and _team_compatible(track, evidence)
            and _passes_claim(
                evidence,
                min_frames=config.alt_min_join_frames,
                min_coverage=config.alt_min_coverage,
                min_purity=config.alt_min_purity,
                min_confidence=config.alt_min_confidence,
            )
        }
        for alt_pid, evidence in alternatives.items():
            fis = [int(fi) for fi in evidence.get("fis", ())]
            if not fis:
                continue
            _append(
                rows,
                lo=min(fis),
                hi=max(fis),
                player_ids={current_pid, alt_pid},
                source_track_ids={source_tid},
                reason="identity_conflict",
                detail={
                    "source_track_id": source_tid,
                    "current_player_id": current_pid,
                    "alternate_player_id": alt_pid,
                    "join_frames": int(evidence.get("n", 0)),
                    "join_coverage": round(float(evidence.get("cov", 0.0)), 3),
                    "join_purity": round(float(evidence.get("pur", 0.0)), 3),
                },
                config=config,
            )

    # Blocked ownership: a strong unnamed path claims an identity already held
    # by a named source. Include the holder's credible alternate identities so
    # the graph can first repair the holder and then transfer the freed name.
    owners: dict[str, list[int]] = defaultdict(list)
    for source_tid, track in tracks.items():
        pid = _player_id(track)
        if pid is not None:
            owners[pid].append(source_tid)
    for source_tid, track in tracks.items():
        if _player_id(track) is not None:
            continue
        for target_pid, evidence in claims_by_source.get(source_tid, {}).items():
            if not owners.get(target_pid) or not _team_compatible(track, evidence):
                continue
            if not _passes_claim(
                evidence,
                min_frames=config.recovery_min_join_frames,
                min_coverage=config.recovery_min_coverage,
                min_purity=config.recovery_min_purity,
                min_confidence=config.recovery_min_confidence,
            ):
                continue
            component = {target_pid}
            owner_sources = set(owners[target_pid])
            evidence_fis = [int(fi) for fi in evidence.get("fis", ())]
            for owner_tid in owner_sources:
                owner = tracks[owner_tid]
                for alt_pid, alt in claims_by_source.get(owner_tid, {}).items():
                    if alt_pid == target_pid or not _team_compatible(owner, alt):
                        continue
                    if _passes_claim(
                        alt,
                        min_frames=config.alt_min_join_frames,
                        min_coverage=config.alt_min_coverage,
                        min_purity=config.alt_min_purity,
                        min_confidence=config.alt_min_confidence,
                    ):
                        component.add(alt_pid)
                        evidence_fis.extend(int(fi) for fi in alt.get("fis", ()))
            if not evidence_fis:
                continue
            _append(
                rows,
                lo=min(evidence_fis),
                hi=max(evidence_fis),
                player_ids=component,
                source_track_ids={source_tid, *owner_sources},
                reason="blocked_identity_owner",
                detail={
                    "unnamed_source_track_id": source_tid,
                    "target_player_id": target_pid,
                    "owner_source_track_ids": sorted(owner_sources),
                },
                config=config,
                # Recovery is independently guarded by a long, high-purity
                # raw claim. It only needs the disputed identity and time span;
                # an alternate owner hypothesis is optional.
                min_component_players=1,
            )

    # Physical contact/crossing: different named players occupy nearby product
    # trajectories for a persistent run. This catches ambiguous components even
    # before the identity engine produces an explicit conflicting claim.
    if config.enable_proximity:
        by_frame: dict[int, list[tuple[int, str, float, float]]] = defaultdict(list)
        for source_tid, track in tracks.items():
            pid = _player_id(track)
            if pid is None:
                continue
            for frame in track.get("frames", []):
                if "x_in" in frame and "y_in" in frame:
                    by_frame[int(frame["frame_index"])].append(
                        (source_tid, pid, float(frame["x_in"]), float(frame["y_in"]))
                    )
        pair_frames: dict[tuple[int, int, str, str], list[int]] = defaultdict(list)
        for fi, observations in by_frame.items():
            for i, a in enumerate(observations):
                for b in observations[i + 1 :]:
                    if a[1] == b[1] or math.hypot(a[2] - b[2], a[3] - b[3]) > config.proximity_dist_in:
                        continue
                    if config.proximity_require_vulnerable and not (
                        _vulnerable(tracks[a[0]], config) or _vulnerable(tracks[b[0]], config)
                    ):
                        continue
                    left, right = sorted((a, b), key=lambda row: row[0])
                    pair_frames[(left[0], right[0], left[1], right[1])].append(fi)
        for (left_tid, right_tid, left_pid, right_pid), fis in pair_frames.items():
            for run in _runs(fis, config.proximity_max_gap):
                if len(run) < config.proximity_min_frames:
                    continue
                _append(
                    rows,
                    lo=run[0],
                    hi=run[-1],
                    player_ids={left_pid, right_pid},
                    source_track_ids={left_tid, right_tid},
                    reason="trajectory_proximity",
                    detail={"run_frames": len(run), "distance_gate_in": config.proximity_dist_in},
                    config=config,
                )

    # Endpoint handoff: one identity ends almost exactly where a different
    # identity begins. This is a compact, high-value signal for the short
    # same-team swaps that broad proximity routing would find only by opening
    # hundreds of ordinary close-play windows.
    named_tracks = [
        (source_tid, track, _player_id(track))
        for source_tid, track in tracks.items()
        if _player_id(track) is not None and track.get("frames")
    ]
    for left_tid, left, left_pid in named_tracks:
        left_last = left["frames"][-1]
        for right_tid, right, right_pid in named_tracks:
            if left_tid == right_tid or left_pid == right_pid:
                continue
            gap = int(right.get("start_frame", right["frames"][0]["frame_index"])) - int(
                left.get("end_frame", left_last["frame_index"])
            ) - 1
            if gap < 0 or gap > config.handoff_max_gap_frames:
                continue
            left_team, right_team = track_team(left), track_team(right)
            if left_team in {"home", "away"} and right_team in {"home", "away"}:
                if left_team != right_team:
                    continue
            right_first = right["frames"][0]
            distance = math.hypot(
                float(left_last["x_in"]) - float(right_first["x_in"]),
                float(left_last["y_in"]) - float(right_first["y_in"]),
            )
            if distance > config.handoff_max_dist_in:
                continue
            if not (_vulnerable(left, config) or _vulnerable(right, config)):
                continue
            boundary = int(left_last["frame_index"])
            _append(
                rows,
                lo=boundary,
                hi=int(right_first["frame_index"]),
                player_ids={left_pid, right_pid},
                source_track_ids={left_tid, right_tid},
                reason="endpoint_handoff",
                detail={"gap_frames": gap, "distance_in": round(distance, 1)},
                config=config,
            )

    raw_windows = len(rows)
    result = coalesce_routed_windows(rows, config=config)
    reason_counts: dict[str, int] = defaultdict(int)
    for row in result:
        for reason in row["reasons"]:
            reason_counts[reason] += 1
    return result, {
        "config": asdict(config),
        "raw_windows": raw_windows,
        "windows": len(result),
        "components": len({tuple(row["player_ids"]) for row in result}),
        "reason_counts": dict(sorted(reason_counts.items())),
    }
