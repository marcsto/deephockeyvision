from deephockeyvision.identity.evidence_split import SampleRead, find_split_frames, split_tracklet
from deephockeyvision.identity.tracker import TrackFrame, Tracklet


def _reads(spec):
    """spec: list of (frame_index, number, conf)."""
    return [SampleRead(f, n, c) for f, n, c in spec]


def test_stable_tracklet_never_splits():
    reads = _reads([(i * 10, 21, 0.85) for i in range(12)])
    assert find_split_frames(reads) == []


def test_all_unreadable_never_splits():
    reads = _reads([(i * 10, (i * 7) % 90, 0.1) for i in range(12)])
    assert find_split_frames(reads) == []


def test_blip_does_not_split():
    spec = [(i * 10, 21, 0.8) for i in range(5)]
    spec += [(50, 93, 0.9)]  # single confident wrong read
    spec += [(60 + i * 10, 21, 0.8) for i in range(5)]
    assert find_split_frames(_reads(spec)) == []


def test_run_boundary_split_demidov_style():
    spec = [(i * 10, 20, 0.7) for i in range(3)]
    spec += [(30 + i * 10, 93, 0.6) for i in range(4)]
    spec += [(70 + i * 10, 48, 0.8) for i in range(3)]
    cuts = find_split_frames(_reads(spec))
    assert len(cuts) == 2
    assert 20 < cuts[0] <= 30 and 60 < cuts[1] <= 70


def test_reconfirmed_neighbor_vetoes_run_boundary_split():
    """Frederic pattern: a 200-frame #6 stretch that still re-reads #11 at 0.9
    inside it is a misread of one player, not a switch — no cuts."""
    spec = [(i * 12, 11, 0.85) for i in range(6)]  # strong 11 run
    spec += [(72 + i * 12, 6, 0.85) for i in range(3)]  # "6" begins
    spec += [(108, 11, 0.92)]  # ...but 11 flashes through mid-stretch
    spec += [(120 + i * 12, 6, 0.85) for i in range(4)]
    spec += [(168 + i * 12, 11, 0.85) for i in range(6)]  # 11 resumes
    assert find_split_frames(_reads(spec)) == []


def test_clean_switch_and_back_still_splits():
    """A|B|A with a clean B segment is a real double switch — both cuts stand."""
    spec = [(i * 12, 11, 0.85) for i in range(4)]
    spec += [(48 + i * 12, 6, 0.85) for i in range(4)]  # clean 6 segment
    spec += [(96 + i * 12, 11, 0.85) for i in range(4)]
    cuts = find_split_frames(_reads(spec))
    assert len(cuts) == 2


def test_tail_split_t4_point_style():
    # 12 confident #21 reads then a garbage tail that never re-reads 21.
    spec = [(i * 18, 21, 0.85) for i in range(12)]
    spec += [(216 + i * 18, n, 0.25) for i, n in enumerate([93, 25, 93, 55, 24, 27])]
    cuts = find_split_frames(_reads(spec))
    assert len(cuts) == 1
    assert 198 < cuts[0] <= 216


def test_tail_reconfirmation_prevents_split():
    # Tail is mostly unreadable but re-reads #21 weakly -> same player turning away.
    spec = [(i * 18, 21, 0.85) for i in range(12)]
    spec += [(216, 93, 0.2), (234, 21, 0.35), (252, 40, 0.15), (270, 8, 0.1)]
    assert find_split_frames(_reads(spec)) == []


def test_head_split_mirror():
    spec = [(i * 18, n, 0.22) for i, n in enumerate([93, 25, 55, 24])]
    spec += [(72 + i * 18, 21, 0.85) for i in range(8)]
    cuts = find_split_frames(_reads(spec))
    assert len(cuts) == 1
    assert 54 < cuts[0] <= 72


def test_split_tracklet_partitions_frames():
    t = Tracklet(7)
    t.frames = [TrackFrame(i, i / 30, (0, 0, 10, 10), 0.9) for i in range(0, 100, 2)]
    pieces, next_id = split_tracklet(t, [40, 80], next_id=100)
    assert [p.tracklet_id for p in pieces] == [100, 101, 102]
    assert next_id == 103
    assert [p.start_index for p in pieces] == [0, 40, 80]
    assert [p.end_index for p in pieces] == [38, 78, 98]
    assert sum(len(p.frames) for p in pieces) == len(t.frames)


def test_iterative_split_catches_missed_boundary():
    """A coarse first cut leaves a piece with a garbage head; round 2 fixes it."""
    import numpy as np

    from deephockeyvision.identity.evidence_split import apply_evidence_splits

    t = Tracklet(0)
    # Box jumps every frame (disjoint boxes) so every cut is spatially
    # plausible — this test exercises the split LOGIC, not the guard.
    t.frames = [TrackFrame(i * 6, i / 5, (i * 30, 0, i * 30 + 10, 10), 0.9) for i in range(40)]
    # Crops sampled every other frame; probs: strong #55 run, garbage, strong #78 run.
    crop_frames = [i * 12 for i in range(20)]
    probs = np.full((20, 100), 0.001)
    for k in range(0, 6):
        probs[k, 55] = 0.9  # run A
    for k in range(6, 14):
        probs[k, (k * 13) % 54] = 0.2  # 8-sample garbage stretch (low conf)
    for k in range(14, 20):
        probs[k, 78] = 0.9  # run B
    outputs = {"number_probs": probs}
    crops = {0: [(fi, None) for fi in crop_frames]}
    pieces, crops_out, idx_out, next_id, n_split = apply_evidence_splits(
        [t], crops, outputs, next_id=100, min_real_frames=3
    )
    # Run A piece, garbage piece(s), run B piece — the 78 piece must contain
    # ONLY 78 reads (its garbage head split away in a later round).
    piece_78 = max(pieces, key=lambda p: p.start_index)
    reads_78 = [int(probs[k].argmax()) for k in idx_out[piece_78.tracklet_id]]
    assert all(n == 78 for n in reads_78)
    piece_55 = min(pieces, key=lambda p: p.start_index)
    reads_55 = [int(probs[k].argmax()) for k in idx_out[piece_55.tracklet_id]]
    assert all(n == 55 for n in reads_55)


def test_split_tracklet_no_cuts_is_identity():
    t = Tracklet(7)
    t.frames = [TrackFrame(i, i / 30, (0, 0, 10, 10), 0.9) for i in range(10)]
    pieces, next_id = split_tracklet(t, [], next_id=100)
    assert pieces == [t] and next_id == 100


def _smooth_tracklet(n=40, box=(100, 100, 140, 200)):
    """Slow smooth drift: consecutive boxes overlap heavily (IoU >> 0.5)."""
    t = Tracklet(0)
    t.frames = [
        TrackFrame(i * 6, i / 5, (box[0] + i, box[1], box[2] + i, box[3]), 0.9) for i in range(n)
    ]
    return t


def test_guard_vetoes_cut_on_smooth_box():
    from deephockeyvision.identity.evidence_split import cut_is_spatially_plausible

    assert cut_is_spatially_plausible(_smooth_tracklet(), 120) is False


def test_guard_allows_cut_at_box_jump():
    from deephockeyvision.identity.evidence_split import cut_is_spatially_plausible

    t = _smooth_tracklet()
    for f in t.frames:
        if f.frame_index >= 120:
            f.bbox = (400, 100, 440, 200)  # box teleports at the cut
    assert cut_is_spatially_plausible(t, 120) is True


def test_guard_allows_cut_across_detection_gap():
    from deephockeyvision.identity.evidence_split import cut_is_spatially_plausible

    t = _smooth_tracklet()
    t.frames = [f for f in t.frames if not (114 <= f.frame_index <= 150)]  # 0.7s hole
    assert cut_is_spatially_plausible(t, 120) is True


def test_guard_allows_cut_at_merge_signature():
    from deephockeyvision.identity.evidence_split import cut_is_spatially_plausible

    t = _smooth_tracklet()
    for f in t.frames:
        if 114 <= f.frame_index <= 120:  # box briefly doubles: two players one box
            f.bbox = (f.bbox[0] - 20, f.bbox[1], f.bbox[2] + 20, f.bbox[3])
    assert cut_is_spatially_plausible(t, 120) is True


def test_decisive_reads_override_spatial_guard_t650_style():
    """t650: 23x #9 then a clean #37 run with ZERO #9 re-reads — a smooth
    box path must not veto this split (smooth handoff switches exist)."""
    import numpy as np

    from deephockeyvision.identity.evidence_split import apply_evidence_splits

    t = _smooth_tracklet(40)  # IoU-smooth throughout: spatial guard says veto
    crop_frames = [i * 12 for i in range(20)]
    probs = np.full((20, 100), 0.001)
    for k in range(14):
        probs[k, 9] = 0.9  # long #9 run
    probs[14, 40] = 0.47  # weak garbage
    for k in range(15, 20):
        probs[k, 37] = 0.7  # clean confident #37 run, no #9 re-reads
    crops = {0: [(fi, None) for fi in crop_frames]}
    pieces, _, idx_out, _, n_split = apply_evidence_splits(
        [t], crops, {"number_probs": probs}, next_id=100, min_real_frames=3
    )
    assert n_split == 1
    assert len(pieces) == 2
    first = min(pieces, key=lambda p: p.start_index)
    confident_first = [
        int(probs[k].argmax()) for k in idx_out[first.tracklet_id] if float(probs[k].max()) >= 0.5
    ]
    assert confident_first and all(n == 9 for n in confident_first)


def test_weak_reread_keeps_guard_in_charge():
    """If the far segment re-reads the old number at >=0.3, reads are NOT
    decisive — the smooth-box veto stands (misread territory)."""
    from deephockeyvision.identity.evidence_split import SampleRead, reads_are_decisive

    reads = [SampleRead(i * 12, 9, 0.9) for i in range(10)]
    reads += [SampleRead(120 + i * 12, 37, 0.7) for i in range(4)]
    assert reads_are_decisive(reads, 115) is True
    reads_with_echo = reads + [SampleRead(180, 9, 0.35)]
    assert reads_are_decisive(reads_with_echo, 115) is False


def test_misread_switch_on_smooth_box_does_not_split():
    """Frederic case: net oscillates 6<->11 on one smoothly tracked player."""
    import numpy as np

    from deephockeyvision.identity.evidence_split import apply_evidence_splits

    t = _smooth_tracklet(40)
    crop_frames = [i * 12 for i in range(20)]
    probs = np.full((20, 100), 0.001)
    for k in range(20):
        probs[k, 11 if (k // 5) % 2 == 0 else 6] = 0.8  # alternating confident runs
    crops = {0: [(fi, None) for fi in crop_frames]}
    pieces, _, idx_out, _, n_split = apply_evidence_splits(
        [t], crops, {"number_probs": probs}, next_id=100, min_real_frames=3
    )
    assert n_split == 0
    assert len(pieces) == 1 and pieces[0].tracklet_id == 0
    assert idx_out[0] == list(range(20))  # evidence pools over ALL reads


# --- BOUNDARY_RULE "gap_aware" (production 2026-11-21 .. 22; rollback) -----
# Real reads from the 2024-25 val40 regressions of the 3-season net; each is a
# real tracker switch (the frames on each side are different GT players) that
# the retired "midpoint" rule (the rollback) vetoes because of reads in the gap
# between the two strong runs.

import pytest  # noqa: E402

from deephockeyvision.identity import evidence_split as _es  # noqa: E402

# 2024021082_234: #10 then #24; a stray #9 read cuts the #24 run short, so the
# first #24 read (666) falls on the #10 side of the midpoint.
_STRAY_INSIDE_NEW_RUN = (
    [(36 + 24 * i, 10, 0.88) for i in range(25)]
    + [(642, 10, 0.509), (666, 24, 0.897), (690, 9, 0.729)]
    + [(714 + 24 * i, 24, 0.91) for i in range(12)]
)
# 2024020718_426: #93 then #25; the new player's first reads (226, 250) come
# before a stray #29 read, so the #25 strong run only starts at 292.
_EARLY_NEW_READS = (
    [(0, 93, 0.9), (24, 93, 0.9), (42, 93, 0.9), (66, 93, 0.9), (90, 97, 0.914)]
    + [(114 + 18 * i, 93, 0.91) for i in range(5)]
    + [(198, 93, 0.75), (226, 25, 0.567), (250, 25, 0.93), (274, 29, 0.696)]
    + [(292 + 24 * i, 25, 0.91) for i in range(20)]
)
# 2024020698_1084: #8 then #14; the old player's last reads (680, 686) come
# after two stray #3 reads, so they land on the #14 side of the midpoint.
_LATE_OLD_READS = (
    [(566, 8, 0.738), (578, 8, 0.829), (584, 8, 0.725), (602, 8, 0.875), (614, 11, 0.841)]
    + [(620, 8, 0.849), (626, 8, 0.853), (632, 8, 0.792), (662, 8, 0.815)]
    + [(668, 3, 0.934), (674, 3, 0.903), (680, 8, 0.665), (686, 8, 0.898)]
    + [(696, 14, 0.804), (702, 14, 0.561), (708, 14, 0.744), (714, 14, 0.825), (720, 14, 0.816)]
)


@pytest.fixture
def gap_aware(monkeypatch):
    monkeypatch.setattr(_es, "BOUNDARY_RULE", "gap_aware")


@pytest.fixture
def midpoint(monkeypatch):
    monkeypatch.setattr(_es, "BOUNDARY_RULE", "midpoint")


def test_production_rule_is_crossing():
    """"crossing" is production since 2026-11-22 ("gap_aware" = rollback)."""
    assert _es.BOUNDARY_RULE == "crossing"


@pytest.mark.parametrize("spec,lo,hi", [
    (_STRAY_INSIDE_NEW_RUN, 642, 666),
    (_EARLY_NEW_READS, 198, 226),
    (_LATE_OLD_READS, 686, 696),
])
def test_gap_reads_veto_real_switch_under_midpoint(midpoint, spec, lo, hi):
    assert find_split_frames(_reads(spec)) == []


@pytest.mark.parametrize("spec,lo,hi", [
    (_STRAY_INSIDE_NEW_RUN, 642, 666),
    (_EARLY_NEW_READS, 198, 226),
    (_LATE_OLD_READS, 686, 696),
])
def test_gap_aware_cuts_between_last_old_and_first_new_read(gap_aware, spec, lo, hi):
    cuts = find_split_frames(_reads(spec))
    assert len(cuts) == 1 and lo < cuts[0] <= hi


def test_gap_aware_interleaved_gap_is_a_misread(gap_aware):
    spec = [(i * 12, 11, 0.85) for i in range(5)]
    spec += [(60, 6, 0.8), (72, 13, 0.9), (84, 11, 0.8), (96, 40, 0.9)]  # 6 then 11 again in the gap
    spec += [(108 + i * 12, 6, 0.85) for i in range(5)]
    assert find_split_frames(_reads(spec)) == []


@pytest.mark.parametrize("name", [
    "test_stable_tracklet_never_splits", "test_all_unreadable_never_splits", "test_blip_does_not_split",
    "test_run_boundary_split_demidov_style", "test_reconfirmed_neighbor_vetoes_run_boundary_split",
    "test_clean_switch_and_back_still_splits", "test_tail_split_t4_point_style",
    "test_tail_reconfirmation_prevents_split", "test_head_split_mirror",
    "test_iterative_split_catches_missed_boundary", "test_misread_switch_on_smooth_box_does_not_split",
])
def test_existing_behaviour_holds_under_gap_aware(gap_aware, name):
    globals()[name]()


@pytest.mark.parametrize("name", [
    "test_stable_tracklet_never_splits", "test_all_unreadable_never_splits", "test_blip_does_not_split",
    "test_run_boundary_split_demidov_style", "test_reconfirmed_neighbor_vetoes_run_boundary_split",
    "test_clean_switch_and_back_still_splits", "test_tail_split_t4_point_style",
    "test_tail_reconfirmation_prevents_split", "test_head_split_mirror",
    "test_iterative_split_catches_missed_boundary", "test_misread_switch_on_smooth_box_does_not_split",
])
def test_existing_behaviour_holds_under_midpoint_rollback(midpoint, name):
    globals()[name]()


# 2024020718_426: #25, then a stretch of confident reads of other numbers
# (27/94/17/97: neither player), then #93. The single midpoint cut (312) fell
# where the box moves smoothly and the guard dropped it; cutting at both ends
# of the foreign stretch gives the guard the real switch points.
_FOREIGN_STRETCH = (
    [(12 + 22 * i, 25, 0.91) for i in range(10)]
    + [(236, 27, 0.915), (254, 94, 0.58), (278, 27, 0.891), (302, 94, 0.556), (320, 17, 0.561),
       (344, 28, 0.185), (368, 29, 0.102), (388, 97, 0.5)]
    + [(412 + 24 * i, 93, 0.9) for i in range(20)]
)


def test_gap_aware_cuts_out_a_foreign_stretch_at_both_ends(gap_aware):
    cuts = find_split_frames(_reads(_FOREIGN_STRETCH))
    assert len(cuts) == 2
    assert 210 < cuts[0] <= 236 and 388 < cuts[1] <= 412


def test_midpoint_cuts_a_foreign_stretch_once(midpoint):
    assert len(find_split_frames(_reads(_FOREIGN_STRETCH))) == 1


# --- BOUNDARY_RULE "crossing" (PRODUCTION since 2026-11-22) -----------------
# 2024020812_802 with GPU-preprocess boxes: the tracker followed #70 onto #7
# where the two players crossed; at the crossing the crop shows #7 once (352)
# and then #70 once more (366). Both earlier rules read that as an
# oscillating misread and kept the merged track whole.
_CROSSING_FLICKER = (
    [(46 + 12 * i, 70, 0.9) for i in range(7)]
    + [(130, 70, 0.35), (142, 39, 0.12), (154, 35, 0.20)]
    + [(166 + 12 * i, 70, 0.88) for i in range(7)]
    + [(260, 25, 0.50)]
    + [(272 + 12 * i, 70, 0.85) for i in range(6)]
    + [(352, 7, 0.66), (366, 70, 0.81), (382, 1, 0.33)]
    + [(396 + 12 * i, 7, 0.75) for i in range(8)]
    + [(496, 37, 0.60)]
    + [(508 + 12 * i, 7, 0.70) for i in range(3)]
)


@pytest.fixture
def crossing(monkeypatch):
    monkeypatch.setattr(_es, "BOUNDARY_RULE", "crossing")


def test_earlier_rules_keep_a_crossing_flicker_whole(gap_aware):
    assert find_split_frames(_reads(_CROSSING_FLICKER)) == []


def test_crossing_cuts_in_the_middle_of_a_single_flicker(crossing):
    cuts = find_split_frames(_reads(_CROSSING_FLICKER))
    assert len(cuts) == 1 and 352 < cuts[0] <= 366


def test_crossing_still_treats_repeated_oscillation_as_a_misread(crossing):
    spec = [(i * 12, 11, 0.85) for i in range(5)]
    spec += [(60, 6, 0.8), (72, 11, 0.8), (84, 6, 0.8), (96, 11, 0.8)]  # flips back and forth
    spec += [(108 + i * 12, 6, 0.85) for i in range(5)]
    assert find_split_frames(_reads(spec)) == []


def test_crossing_flicker_must_be_brief(crossing):
    spec = [(i * 12, 11, 0.85) for i in range(5)]
    spec += [(60, 6, 0.8)] + [(72 + 12 * i, 40, 0.2) for i in range(5)] + [(132, 11, 0.8)]  # 7 crops apart
    spec += [(144 + i * 12, 6, 0.85) for i in range(5)]
    assert find_split_frames(_reads(spec)) == []


def test_crossing_veto_still_sees_the_old_number_past_the_crossing(crossing):
    spec = list(_CROSSING_FLICKER) + [(490, 70, 0.9)]  # #70 again after the new run, well past the crossing
    spec = sorted(spec)
    assert find_split_frames(_reads(spec)) == []


@pytest.mark.parametrize("name", [
    "test_stable_tracklet_never_splits", "test_all_unreadable_never_splits", "test_blip_does_not_split",
    "test_run_boundary_split_demidov_style", "test_reconfirmed_neighbor_vetoes_run_boundary_split",
    "test_clean_switch_and_back_still_splits", "test_tail_split_t4_point_style",
    "test_tail_reconfirmation_prevents_split", "test_head_split_mirror",
    "test_iterative_split_catches_missed_boundary", "test_misread_switch_on_smooth_box_does_not_split",
])
def test_existing_behaviour_holds_under_crossing(crossing, name):
    globals()[name]()


@pytest.mark.parametrize("spec,lo,hi", [
    (_STRAY_INSIDE_NEW_RUN, 642, 666),
    (_EARLY_NEW_READS, 198, 226),
    (_LATE_OLD_READS, 686, 696),
])
def test_crossing_keeps_gap_aware_cuts(crossing, spec, lo, hi):
    cuts = find_split_frames(_reads(spec))
    assert len(cuts) == 1 and lo < cuts[0] <= hi


def test_crossing_keeps_the_foreign_stretch_cuts(crossing):
    cuts = find_split_frames(_reads(_FOREIGN_STRETCH))
    assert len(cuts) == 2 and 210 < cuts[0] <= 236 and 388 < cuts[1] <= 412
