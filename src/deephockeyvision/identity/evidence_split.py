"""Evidence-driven tracklet splitting (the chimera fix).

The tracker sometimes jumps between players during a collision, producing a
*chimera* tracklet whose crops show one sweater number for a stretch and then
another (or unreadable backs). Pooled, the evidence is blended; worse, the
chimera temporally overlaps the real players' other fragments, and mutual
exclusion strands confident identities (observed: a tracklet reading
#21 @ 0.85 for twelve consecutive samples lost "Point" to its own
post-collision rival and fell to unknown).

The per-crop number posteriors make the switch points visible, so tracklets
are split there BEFORE assignment:

- **run-boundary split**: consecutive confident-read runs (conf >= 0.5) of
  *different* numbers, each with >= 3 confident reads, are different players
  -> split between the runs.
- **tail split**: a confident run followed by a sustained stretch that never
  re-reads the run's number (even weakly) is a switch onto an unreadable
  player -> split just after the run's last confident read. Over-splitting is
  cheap insurance: temporally disjoint pieces may share one identity, so a
  false split costs only fragmentation, while a missed split poisons
  assignment.

All functions are pure; the pipelines re-pool evidence per piece from the
already-computed per-crop outputs (no re-inference).
"""

from __future__ import annotations

from dataclasses import dataclass

from deephockeyvision.identity.tracker import Tracklet

SPLIT_CONF = 0.5  # a "confident" number read
RUN_MIN_READS = 3  # confident reads needed for a run to count as a player
TAIL_RECONFIRM_CONF = 0.3  # tail must re-read the run's number above this to stay attached
TAIL_MIN_SAMPLES = 4  # sustained-unreadable samples needed to split a tail

# Spatial-continuity guard: a true tracker switch needs a physical signature —
# a box jump, a detection gap (occlusion), or a merge/unmerge (box area spike)
# near the cut. A smoothly continuing box with an evidence switch is the net
# MISREADING one player (hard viewing angle), not a chimera; splitting there
# fragments a pure tracklet into wrong-number pieces (observed: Frederic #11
# read as #6 on a bad angle -> #6-only fragments assigned to an off-ice #6).
SPLIT_GUARD_IOU = 0.5  # flanking-box IoU at/above this = smooth continuation
SPLIT_GUARD_MAX_GAP_SEC = 0.5  # bigger time gap at the cut = occlusion, allow
SPLIT_GUARD_AREA_RATIO = 1.6  # area swing near the cut = merge/unmerge, allow
SPLIT_GUARD_WINDOW_SEC = 0.35  # neighborhood inspected for the merge signature

# Where a run-boundary cut goes, and which reads may veto it.
# "midpoint" (production until 2026-11-21; the rollback): halfway between the two
#   STRONG runs; the neighbour re-read veto looks at every read up to that point,
#   including the gap.
# "gap_aware" (production 2026-11-21 .. 2026-11-22): reads of either number in the
#   gap between the strong runs extend that side (a stray read can cut a run
#   short of RUN_MIN_READS), the cut goes between the left number's last
#   confident read and the right number's first (two cuts, around them, when
#   confident reads of other numbers sit in between), and the veto only looks
#   past those. Observed on 2024-25 val40: one stray #9 read inside a #24 run moved
#   the midpoint past the first #24 read, which then "re-confirmed" #24 on the
#   #10 side and vetoed a real 10->24 tracker switch (the chimera went unnamed).
#   Paired reads: helps or is neutral for both crop nets (v5 2026 test +0.4 pt,
#   e2e +0.5 pt; v6 2024-25 val40 +1.4 pt). Identity products stamp the rule
#   (``evidence_split_rule`` in game segments / goal-run tracks) and report STALE
#   when it differs.
# "crossing" (PRODUCTION since 2026-11-22; "gap_aware"
#   = rollback): "gap_aware", except
#   that ONE flicker where two players cross is not read as a misread. When the
#   new number shows once (or in one short burst) before the old number's last
#   read and the old number once after the new number's first read, all inside
#   CROSSING_MAX_READS sampled crops, the cut goes in the middle of that crossing
#   and the veto only looks past it. Whether the cut is real is still the spatial
#   guard's call. Observed: 2024020812_802 (GPU-preprocess boxes), #70 ... 352:#7
#   366:#70 ... #7: the tracker followed #70 onto #7 at a crossing and neither
#   rule cut it, so the merged track carried one name across both players.
#   Fires on ~1 in 25 clips and was never worse: 2026 frozen test (read #4) +13
#   named right with wrong unchanged; 812_802 frame-level misid 1.8% -> 0.4%.
BOUNDARY_RULE = "crossing"
CROSSING_MAX_READS = 4  # sampled crops (any confidence) a crossing flicker may span


def _single_crossing_flicker(reads, gap, left_number, right_number, right_start, left_end) -> bool:
    """True when the two numbers interleave in the gap only once each way, briefly.

    ``gap`` holds the confident reads between the two strong runs. Reading the
    old and new numbers in order (strong run, gap, strong run), a clean switch
    changes number once; one flicker each way at a crossing changes it three
    times; an oscillating misread changes it more often or over a longer span.
    """
    sequence = [left_number] + [r.number for r in gap if r.number in (left_number, right_number)] + [right_number]
    changes = sum(a != b for a, b in zip(sequence, sequence[1:]))
    span = sum(1 for r in reads if right_start <= r.frame_index <= left_end)
    return changes <= 3 and span <= CROSSING_MAX_READS


@dataclass(frozen=True)
class SampleRead:
    frame_index: int  # source-video frame of the sampled crop
    number: int  # argmax of the crop's number posterior
    conf: float  # its probability


def find_split_frames(reads: list[SampleRead]) -> list[int]:
    """Frame indices at which to cut a tracklet (each cut = between frames).

    A cut at frame f means: frames < f stay in the left piece, frames >= f go
    right.
    """
    confident = [r for r in reads if r.conf >= SPLIT_CONF]
    if not confident:
        return []

    # Group confident reads into runs of the same number (low-conf samples in
    # between do not break a run).
    runs: list[list[SampleRead]] = []
    for read in confident:
        if runs and runs[-1][-1].number == read.number:
            runs[-1].append(read)
        else:
            runs.append([read])
    strong_runs = [run for run in runs if len(run) >= RUN_MIN_READS]
    if not strong_runs:
        return []

    cuts: list[int] = []
    # Run-boundary splits: between consecutive strong runs of different
    # numbers — UNLESS the far side keeps re-reading the near side's number
    # (a true switch never flashes the old sweater confidently again; a hard
    # viewing angle does — observed: a #11 track reading #6 for 200 frames
    # with #11 @ 0.92 re-reads inside the stretch).
    for index, (left, right) in enumerate(zip(strong_runs, strong_runs[1:])):
        if left[-1].number == right[0].number:
            continue
        segment_end = (
            strong_runs[index + 2][0].frame_index if index + 2 < len(strong_runs) else float("inf")
        )
        segment_start = strong_runs[index - 1][-1].frame_index if index >= 1 else float("-inf")
        if BOUNDARY_RULE in ("gap_aware", "crossing"):
            gap = [
                r for r in confident
                if left[-1].frame_index < r.frame_index < right[0].frame_index
            ]
            left_end = max(
                [r.frame_index for r in gap if r.number == left[-1].number], default=left[-1].frame_index
            )
            right_start = min(
                [r.frame_index for r in gap if r.number == right[0].number], default=right[0].frame_index
            )
            if left_end > right_start:
                # The two numbers interleave in the gap: an oscillating misread,
                # unless (candidate "crossing") it is one brief flicker each way.
                if BOUNDARY_RULE != "crossing" or not _single_crossing_flicker(
                    reads, gap, left[-1].number, right[0].number, right_start, left_end
                ):
                    continue
                boundaries = [(right_start + left_end) // 2 + 1]
                veto_right_from, veto_left_to = left_end + 1, right_start - 1
            else:
                # Confident reads of OTHER numbers between the two players are a
                # third stretch (a passing player or a misread blur): cut it out at
                # both ends rather than once in its middle, where the box may move
                # smoothly and the spatial guard would drop the only cut.
                foreign = [r.frame_index for r in gap if left_end < r.frame_index < right_start]
                if foreign:
                    boundaries = [(left_end + foreign[0]) // 2 + 1, (foreign[-1] + right_start) // 2 + 1]
                else:
                    boundaries = [(left_end + right_start) // 2 + 1]
                veto_right_from, veto_left_to = right_start, left_end
        else:
            boundary = (left[-1].frame_index + right[0].frame_index) // 2 + 1
            boundaries = [boundary]
            veto_right_from, veto_left_to = boundary, boundary - 1
        right_reconfirms_left = any(
            r.number == left[-1].number and r.conf >= SPLIT_CONF
            for r in reads
            if veto_right_from <= r.frame_index < segment_end
        )
        left_reconfirms_right = any(
            r.number == right[0].number and r.conf >= SPLIT_CONF
            for r in reads
            if segment_start < r.frame_index <= veto_left_to
        )
        if right_reconfirms_left or left_reconfirms_right:
            continue
        cuts.extend(boundaries)

    # Tail split: after the LAST strong run, a sustained stretch that never
    # re-reads that number.
    last_run = strong_runs[-1]
    tail = [r for r in reads if r.frame_index > last_run[-1].frame_index]
    if len(tail) >= TAIL_MIN_SAMPLES and all(
        not (r.number == last_run[-1].number and r.conf >= TAIL_RECONFIRM_CONF) for r in tail
    ):
        cuts.append((last_run[-1].frame_index + tail[0].frame_index) // 2 + 1)

    # Head split (mirror): garbage before the FIRST strong run.
    first_run = strong_runs[0]
    head = [r for r in reads if r.frame_index < first_run[0].frame_index]
    if len(head) >= TAIL_MIN_SAMPLES and all(
        not (r.number == first_run[0].number and r.conf >= TAIL_RECONFIRM_CONF) for r in head
    ):
        cuts.append((head[-1].frame_index + first_run[0].frame_index) // 2 + 1)

    return sorted(set(cuts))


def _box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def cut_is_spatially_plausible(
    tracklet: Tracklet,
    cut_frame: int,
    *,
    iou_thresh: float = SPLIT_GUARD_IOU,
    max_gap_sec: float = SPLIT_GUARD_MAX_GAP_SEC,
    area_ratio: float = SPLIT_GUARD_AREA_RATIO,
    window_sec: float = SPLIT_GUARD_WINDOW_SEC,
) -> bool:
    """True when the boxes around ``cut_frame`` allow a player switch there."""
    real = [f for f in tracklet.frames if not f.interpolated]
    left = [f for f in real if f.frame_index < cut_frame]
    right = [f for f in real if f.frame_index >= cut_frame]
    if not left or not right:
        return True
    a, b = left[-1], right[0]
    if b.video_time_sec - a.video_time_sec > max_gap_sec:
        return True  # detection gap: occlusion handoff is possible
    if _box_iou(a.bbox, b.bbox) < iou_thresh:
        return True  # the box physically jumped
    window = [
        f
        for f in real
        if a.video_time_sec - window_sec <= f.video_time_sec <= b.video_time_sec + window_sec
    ]
    areas = [(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in window]
    if areas and max(areas) / max(min(areas), 1e-9) >= area_ratio:
        return True  # merge/unmerge signature right at the cut
    return False  # smooth box: evidence switch is a misread, keep the tracklet whole


def reads_are_decisive(reads: list[SampleRead], cut_frame: int) -> bool:
    """True when the reads around ``cut_frame`` prove a player switch on their
    own, overriding the spatial guard.

    A tracker can slide smoothly from one player onto another during a
    scramble (no box jump, no gap, no merge signature — observed: t650
    reading #9 x23 then a clean #37 run with zero #9 re-reads). When the far
    side has a sustained confident run of a DIFFERENT number and never
    re-reads the near side's number even weakly, the switch is real no
    matter how smooth the box path looks. (A misread stretch re-reads the
    true number intermittently — the neighbor-reconfirmation veto in
    ``find_split_frames`` already keeps those cuts from being proposed.)
    """
    left = [r for r in reads if r.frame_index < cut_frame]
    right = [r for r in reads if r.frame_index >= cut_frame]
    if not left or not right:
        return False
    left_conf = [r for r in left if r.conf >= SPLIT_CONF]
    right_conf = [r for r in right if r.conf >= SPLIT_CONF]
    if not left_conf or len(right_conf) < RUN_MIN_READS:
        return False
    old_number = left_conf[-1].number
    new_number = right_conf[0].number
    if old_number == new_number:
        return False
    new_run = sum(1 for r in right_conf if r.number == new_number)
    old_rereads = sum(
        1 for r in right if r.number == old_number and r.conf >= TAIL_RECONFIRM_CONF
    )
    # Mirror check: a true handoff never showed the NEW number before the
    # cut; an oscillating misread has it on both sides (its final flip
    # otherwise looks locally decisive).
    new_before = sum(
        1 for r in left if r.number == new_number and r.conf >= TAIL_RECONFIRM_CONF
    )
    return new_run >= RUN_MIN_READS and old_rereads == 0 and new_before == 0


def apply_evidence_splits(
    tracklets: list[Tracklet],
    crops: dict[int, list[tuple[int, "object"]]],
    outputs: dict[str, "object"],
    *,
    next_id: int,
    min_real_frames: int,
    max_rounds: int = 3,
) -> tuple[list[Tracklet], dict[int, list], dict[int, list[int]], int, int]:
    """Split chimera tracklets and re-partition their crops/net outputs.

    ``crops[tid]`` is the ordered (frame_index, crop) list; ``outputs`` holds
    flat per-crop arrays in the concatenation order of ``tracklets``. Returns
    (tracklets_out, crops_out, per-tracklet flat output indices, next_id,
    num_tracklets_split). Pieces below ``min_real_frames`` real frames are
    dropped (with their crops).

    Splitting is **iterated** (no re-inference — reads are re-partitioned):
    a piece produced by a coarse first-pass cut can itself contain a
    boundary the original's sparser sampling missed (observed: a piece with
    a garbage head over an earlier tracklet's tail, blocking assignment).
    """
    import numpy as np  # noqa: F401  local: keep module import-light for tests

    number_probs = outputs["number_probs"]

    # Initial flat-index bookkeeping in tracklets order.
    work: list[tuple[Tracklet, list, list[int]]] = []
    cursor = 0
    for tracklet in tracklets:
        crop_list = crops[tracklet.tracklet_id]
        flat = list(range(cursor, cursor + len(crop_list)))
        cursor += len(crop_list)
        work.append((tracklet, crop_list, flat))

    split_ids: set[int] = set()
    for _ in range(max_rounds):
        next_work: list[tuple[Tracklet, list, list[int]]] = []
        any_cut = False
        for tracklet, crop_list, flat in work:
            reads = [
                SampleRead(frame_index, int(number_probs[k].argmax()), float(number_probs[k].max()))
                for (frame_index, _), k in zip(crop_list, flat)
            ]
            cuts = find_split_frames(reads)
            cuts = [
                c
                for c in cuts
                if cut_is_spatially_plausible(tracklet, c) or reads_are_decisive(reads, c)
            ]
            if not cuts:
                next_work.append((tracklet, crop_list, flat))
                continue
            any_cut = True
            split_ids.add(tracklet.tracklet_id)
            pieces, next_id = split_tracklet(tracklet, cuts, next_id)
            for piece in pieces:
                real = sum(1 for f in piece.frames if not f.interpolated)
                if real < min_real_frames:
                    continue
                lo, hi = piece.start_index, piece.end_index
                piece_crops = [(fi, c) for fi, c in crop_list if lo <= fi <= hi]
                piece_flat = [k for (fi, _), k in zip(crop_list, flat) if lo <= fi <= hi]
                if piece_crops:
                    next_work.append((piece, piece_crops, piece_flat))
        work = next_work
        if not any_cut:
            break

    tracklets_out = [t for t, _, _ in work]
    crops_out = {t.tracklet_id: c for t, c, _ in work}
    indices_out = {t.tracklet_id: f for t, _, f in work}
    return tracklets_out, crops_out, indices_out, next_id, len(split_ids)


def split_tracklet(tracklet: Tracklet, cut_frames: list[int], next_id: int) -> tuple[list[Tracklet], int]:
    """Cut a tracklet at the given frame boundaries into new tracklets.

    Returns (pieces, next_id after allocation). Pieces keep frame order; ids
    are freshly allocated from ``next_id`` (the original id is retired to
    avoid any ambiguity about which piece "is" the original).
    """
    if not cut_frames:
        return [tracklet], next_id
    pieces: list[list] = [[] for _ in range(len(cut_frames) + 1)]
    for frame in tracklet.frames:
        slot = 0
        for cut in cut_frames:
            if frame.frame_index >= cut:
                slot += 1
        pieces[slot].append(frame)
    out: list[Tracklet] = []
    for piece_frames in pieces:
        if not piece_frames:
            continue
        piece = Tracklet(next_id)
        piece.frames = piece_frames
        next_id += 1
        out.append(piece)
    return out, next_id
