"""Which track each detector box belongs to in a production track payload.

A track payload carries the per-frame detector boxes (``frames[].players``)
and the smoothed tracks (``tracks[].frames``) separately. The identity graph
may split or re-number a baseline trajectory while the boxes keep the
original ``track_id``, so a box is resolved through the per-frame
``source_track_id`` mapping. The viewer and the bundle export both use this,
so a box lands on the same track in both.

Moved verbatim from ``visualization.game_track_viewer._segment_data_from_payload``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Lineage:
    graph_lineage_safe: bool
    source_frame_to_track: dict[tuple[int, int], int] = field(default_factory=dict)
    candidate_frames: dict[int, set[int]] = field(default_factory=dict)
    compare_labels: dict[tuple[int, int], str] = field(default_factory=dict)
    has_compare: bool = False


def resolve(payload: dict, compare_payload: dict | None = None, label=None) -> Lineage:
    """The box -> track lineage of ``payload`` (``label`` names a compare track's identity)."""
    graph_lineage_safe = (
        not payload.get("identity_graph_product")
        or payload.get("track_lineage_version") == "stable_track_ids_v1"
    )
    source_frame_to_track: dict[tuple[int, int], int] = {}
    candidate_frames: dict[int, set[int]] = {}
    candidate_positions: dict[int, list[tuple[int, float, float]]] = {}
    for track in payload.get("tracks", []):
        track_id = int(track["track_id"])
        candidate_frames[track_id] = {
            int(frame["frame_index"]) for frame in track.get("frames", [])
        }
        default_source = track.get("source_track_id")
        for frame in track.get("frames", []):
            fi = int(frame["frame_index"])
            candidate_positions.setdefault(fi, []).append(
                (track_id, float(frame["x_in"]), float(frame["y_in"]))
            )
            source_id = frame.get("source_track_id", default_source)
            if source_id is not None:
                source_frame_to_track[(int(source_id), fi)] = track_id
            elif compare_payload is None and graph_lineage_safe:
                # Full-game legacy payloads retain track IDs end to end. Graph
                # artifacts may renumber them, so this fallback is unsafe when
                # a baseline payload is available for lineage reconstruction.
                source_frame_to_track[(track_id, fi)] = track_id

    compare_labels: dict[tuple[int, int], str] = {}
    if compare_payload is not None:
        for track in compare_payload.get("tracks", []):
            text = label(track.get("identity")) if label else None
            default_source = int(track.get("source_track_id", track["track_id"]))
            for frame in track.get("frames", []):
                source_id = int(frame.get("source_track_id", default_source))
                fi = int(frame["frame_index"])
                if text:
                    compare_labels[(source_id, fi)] = text
                if (source_id, fi) in source_frame_to_track:
                    continue
                # The safe graph preserves every physical coordinate but may
                # coalesce fragments and renumber track IDs. Exact position at
                # the same frame is therefore the authoritative lineage key.
                choices = sorted(
                    (
                        ((float(frame["x_in"]) - x) ** 2 + (float(frame["y_in"]) - y) ** 2, candidate_id)
                        for candidate_id, x, y in candidate_positions.get(fi, [])
                    ),
                    key=lambda row: row[0],
                )
                if choices and choices[0][0] <= 1e-6 and (
                    len(choices) == 1 or choices[1][0] - choices[0][0] > 1e-6
                ):
                    source_frame_to_track[(source_id, fi)] = choices[0][1]
    return Lineage(graph_lineage_safe, source_frame_to_track, candidate_frames, compare_labels,
                   has_compare=compare_payload is not None)


def box_track(lineage: Lineage, player: dict, fi: int) -> tuple[int | None, str | None]:
    """(the track a box belongs to or None, the compare label at that box or None)."""
    raw_track_id = player.get("track_id")
    source_track_id = player.get("source_track_id", raw_track_id)
    display_track_id = None
    compare_name = None
    if source_track_id is not None:
        source_key = (int(source_track_id), fi)
        display_track_id = lineage.source_frame_to_track.get(source_key)
        if (
            display_track_id is None
            and not lineage.has_compare
            and lineage.graph_lineage_safe
            and raw_track_id is not None
            and fi in lineage.candidate_frames.get(int(raw_track_id), set())
        ):
            display_track_id = int(raw_track_id)
        compare_name = lineage.compare_labels.get(source_key)
    return display_track_id, compare_name


def track_boxes(payload: dict) -> dict[tuple[int, int], list[float]]:
    """(frame_index, track_id) -> that track's detector box ``[x0, y0, x1, y1]`` (frame pixels)."""
    lineage = resolve(payload)
    out: dict[tuple[int, int], list[float]] = {}
    for frame in payload.get("frames", []):
        fi = int(frame["frame_index"])
        for player in frame.get("players", []):
            track_id, _ = box_track(lineage, player, fi)
            if track_id is not None and player.get("bbox") is not None:
                out[(fi, int(track_id))] = [float(v) for v in player["bbox"]]
    return out
