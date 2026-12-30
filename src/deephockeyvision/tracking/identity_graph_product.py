"""Bounded identity-graph correction for production track artifacts.

The graph is not a replacement tracker. It is routed only over small,
production-observable ambiguity windows and may only relabel existing paths.
The conservative preset is the Val40-safe arm: multi-player adjudication,
team guards, stable-run guards, and no one-player ownership transfer.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import asdict, dataclass

from deephockeyvision.tracking.ambiguity_router import AmbiguityRouterConfig, route_ambiguities
from deephockeyvision.tracking.game_tracks import DEFAULT_JOIN, join_candidates
from deephockeyvision.tracking.identity_graph import GraphConfig, GraphPlayer, build_identity_graph_payload


@dataclass(frozen=True)
class IdentityGraphProductConfig:
    permutation_min_confidence: float = 0.55
    permutation_min_anchor_frames: int = 3
    permutation_min_run_frames: int = 6
    permutation_min_accepted_frames: int = 15
    permutation_max_source_join_purity: float = 0.98
    recovery_min_join_frames: int = 40
    recovery_min_coverage: float = 0.65
    recovery_min_purity: float = 0.85
    recovery_min_confidence: float = 0.90
    recovery_max_evidence_gap: int = 36


def _product_invariants(payload: dict) -> dict[str, int]:
    named_by_frame: dict[int, list[str]] = defaultdict(list)
    physical = 0
    for track in payload.get("tracks", []):
        pid = (track.get("identity") or {}).get("player_id")
        for frame in track.get("frames", []):
            physical += 1
            if pid is not None:
                named_by_frame[int(frame["frame_index"])].append(str(pid))
    named = sum(len(values) for values in named_by_frame.values())
    duplicates = sum(len(values) - len(set(values)) for values in named_by_frame.values())
    return {"physical_track_frames": physical, "named_observations": named, "duplicate_names": duplicates}


def apply_identity_graph_product(
    baseline: dict,
    identity_segment: dict,
    roster_players: list[GraphPlayer],
    *,
    identity_width: float = 1920.0,
    graph_config: GraphConfig = GraphConfig(),
    router_config: AmbiguityRouterConfig = AmbiguityRouterConfig(),
    product_config: IdentityGraphProductConfig = IdentityGraphProductConfig(),
    inplace: bool = False,
    fast_cpu: bool | None = None,
) -> tuple[dict, dict]:
    """Return a corrected copy plus production-only routing diagnostics."""
    # The overlay implementation is shared with the paired evaluator so the
    # tested Val40 policy and the serialized product cannot silently diverge.
    from deephockeyvision.tracking.game_tracks import fast_stage3_cpu_enabled
    from deephockeyvision.tracking.identity_graph_apply import (
        EventWindow,
        overlay_graph_permutations,
        recover_graph_freed_identities,
        select_unnamed_recovery_candidates,
        stitch_reassigned_identity_tracks,
        synchronize_detection_track_ids,
    )

    use_fast = fast_stage3_cpu_enabled(fast_cpu)
    raw_join = join_candidates(
        baseline,
        identity_segment,
        DEFAULT_JOIN.iou,
        identity_width,
        record_frames=True,
    )
    routed, router_diagnostic = route_ambiguities(baseline, raw_join, config=router_config)
    recovery = select_unnamed_recovery_candidates(
        baseline,
        raw_join,
        min_join_frames=product_config.recovery_min_join_frames,
        min_coverage=product_config.recovery_min_coverage,
        min_purity=product_config.recovery_min_purity,
        min_confidence=product_config.recovery_min_confidence,
    )
    roster = {str(player.player_id): player for player in roster_players}
    # When fast_cpu + inplace and no windows are routed, baseline is unmodified
    # by overlays/recovery/stitching, so we can avoid deep-copying the full
    # segment payload unless an unexpected lineage collision triggers fallback.
    can_reuse_baseline = bool(use_fast and inplace and not routed)
    candidate = baseline if can_reuse_baseline else copy.deepcopy(baseline)
    evaluated: list[EventWindow] = []
    windows: list[dict] = []

    base_meta = (
        {k: v for k, v in baseline.items() if k not in ("frames", "tracks")}
        if use_fast
        else None
    )

    for index, row in enumerate(routed):
        players = [roster[str(pid)] for pid in row["player_ids"] if str(pid) in roster]
        diagnostic = {
            "frame_start": int(row["frame_start"]),
            "frame_end": int(row["frame_end"]),
            "player_ids": [str(player.player_id) for player in players],
            "reasons": list(row["reasons"]),
        }
        if len(players) < 2:
            diagnostic["status"] = "skipped_one_player"
            windows.append(diagnostic)
            continue
        window = EventWindow(
            clip_id="production",
            frame_start=diagnostic["frame_start"],
            frame_end=diagnostic["frame_end"],
            player_ids=tuple(diagnostic["player_ids"]),
            event_ids=(f"router_{index:04d}",),
            categories=tuple(str(value) for value in row["reasons"]),
        )
        component = set(window.player_ids)
        component_tracks = [
            track
            for track in baseline.get("tracks", [])
            if str((track.get("identity") or {}).get("player_id")) in component
        ]
        ambiguous = [
            track
            for track in component_tracks
            if bool((track.get("identity") or {}).get("inherited"))
            or (track.get("identity") or {}).get("join_purity") is None
            or float((track.get("identity") or {}).get("join_purity"))
            < product_config.permutation_max_source_join_purity
        ]
        if not ambiguous:
            diagnostic["status"] = "skipped_high_purity"
            windows.append(diagnostic)
            continue
        source_ids = {int(track.get("track_id", -1)) for track in component_tracks}
        if use_fast:
            assert base_meta is not None
            lo_f, hi_f = int(window.frame_start), int(window.frame_end)
            graph_input = dict(
                base_meta,
                frames=[
                    {
                        **frame,
                        "players": [
                            det
                            for det in frame.get("players", [])
                            if det.get("track_id") is not None and int(det["track_id"]) in source_ids
                        ],
                    }
                    for frame in baseline.get("frames", [])
                    if lo_f <= int(frame["frame_index"]) <= hi_f
                ],
            )
        else:
            graph_input = copy.deepcopy(baseline)
            for frame in graph_input.get("frames", []):
                frame["players"] = [
                    det
                    for det in frame.get("players", [])
                    if det.get("track_id") is not None and int(det["track_id"]) in source_ids
                ]
        try:
            graph = build_identity_graph_payload(
                graph_input,
                identity_segment,
                graph_config,
                identity_width=identity_width,
                player_ids=window.player_ids,
                frame_range=(window.frame_start, window.frame_end),
                roster_players=players,
            )
        except (ValueError, RuntimeError) as exc:
            diagnostic.update(status="graph_error", detail=str(exc))
            windows.append(diagnostic)
            continue
        candidate = overlay_graph_permutations(
            candidate,
            graph,
            window,
            min_track_confidence=product_config.permutation_min_confidence,
            min_anchor_frames=product_config.permutation_min_anchor_frames,
            min_run_frames=product_config.permutation_min_run_frames,
            min_accepted_frames=product_config.permutation_min_accepted_frames,
            max_source_join_purity=product_config.permutation_max_source_join_purity,
            inplace=use_fast,
        )
        overlay = (candidate.get("identity_graph_overlays") or [{}])[-1]
        diagnostic.update(
            status="applied" if int(overlay.get("accepted_frames", 0)) > 0 else "abstained",
            source_track_ids=sorted(source_ids),
            accepted_frames=int(overlay.get("accepted_frames", 0)),
            graph_diagnostics=(graph.get("identity_graph") or {}).get("diagnostics"),
        )
        windows.append(diagnostic)
        evaluated.append(window)

    candidate = recover_graph_freed_identities(
        baseline,
        candidate,
        recovery,
        evaluated,
        max_evidence_gap=product_config.recovery_max_evidence_gap,
        require_multi_player_window=True,
        inplace=use_fast,
    )
    candidate = stitch_reassigned_identity_tracks(candidate, inplace=use_fast)
    lineage = synchronize_detection_track_ids(candidate)
    before = _product_invariants(baseline)
    after = _product_invariants(candidate)
    invariant_errors = []
    if after["physical_track_frames"] != before["physical_track_frames"]:
        invariant_errors.append("physical_track_frame_count_changed")
    if after["named_observations"] < before["named_observations"]:
        invariant_errors.append("named_recall_decreased")
    if after["duplicate_names"] > before["duplicate_names"]:
        invariant_errors.append("duplicate_names_increased")
    if int(lineage["source_frame_collisions"]) > 0:
        invariant_errors.append("track_lineage_collision")
    diagnostics = {
        "version": "identity_graph_product_safe_v1",
        "router": router_diagnostic,
        "windows": windows,
        "routed_windows": len(routed),
        "evaluated_windows": len(evaluated),
        "accepted_frames": sum(int(row.get("accepted_frames", 0)) for row in windows),
        "invariants": {
            "before": before,
            "after": after,
            "named_observation_delta": after["named_observations"] - before["named_observations"],
            "duplicate_name_delta": after["duplicate_names"] - before["duplicate_names"],
            "errors": invariant_errors,
        },
        "track_lineage": lineage,
        "graph_config": asdict(graph_config),
        "router_config": asdict(router_config),
        "product_config": asdict(product_config),
    }
    if invariant_errors:
        fallback = copy.deepcopy(baseline)
        synchronize_detection_track_ids(fallback)
        diagnostics["status"] = "rejected_invariant"
        fallback["identity_graph_product"] = diagnostics
        return fallback, diagnostics
    diagnostics["status"] = "accepted"
    candidate["identity_graph_product"] = diagnostics
    return candidate, diagnostics
