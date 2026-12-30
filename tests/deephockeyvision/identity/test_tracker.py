from deephockeyvision.identity.tracker import OfflineTracker, TrackerConfig


def _run(frames, cfg=None):
    tracker = OfflineTracker(cfg or TrackerConfig(min_track_frames=3))
    for index, detections in enumerate(frames):
        tracker.update(index, index / 30.0, [{"bbox": b, "conf": 0.9} for b in detections])
    return tracker.finish()


def _moving_box(x0, y0, vx, vy, t, w=40.0, h=90.0):
    x, y = x0 + vx * t, y0 + vy * t
    return [x, y, x + w, y + h]


def test_single_smooth_track():
    frames = [[_moving_box(100, 100, 5, 0, t)] for t in range(20)]
    tracklets = _run(frames)
    assert len(tracklets) == 1
    assert len(tracklets[0].frames) == 20
    assert not any(f.interpolated for f in tracklets[0].frames)


def test_two_separated_players_keep_ids():
    frames = [
        [_moving_box(100, 100, 5, 0, t), _moving_box(600, 400, -5, 0, t)]
        for t in range(20)
    ]
    tracklets = _run(frames)
    assert len(tracklets) == 2
    for tracklet in tracklets:
        xs = [f.bbox[0] for f in tracklet.frames]
        deltas = [b - a for a, b in zip(xs, xs[1:])]
        # Monotone motion: one player only (a switch would flip the sign).
        assert all(d > 0 for d in deltas) or all(d < 0 for d in deltas)


def test_coasting_through_missed_detections():
    frames = [[_moving_box(100, 100, 5, 0, t)] for t in range(20)]
    frames[8] = []
    frames[9] = []
    tracklets = _run(frames)
    assert len(tracklets) == 1
    interpolated = [f for f in tracklets[0].frames if f.interpolated]
    assert len(interpolated) == 2  # coasted frames confirmed by the re-match
    assert len(tracklets[0].frames) == 20


def test_track_ends_after_max_coast():
    cfg = TrackerConfig(min_track_frames=3, max_coast_frames=2)
    frames = [[_moving_box(100, 100, 5, 0, t)] for t in range(6)]
    frames += [[] for _ in range(5)]
    frames += [[_moving_box(400, 100, 5, 0, t)] for t in range(6)]
    tracklets = _run(frames, cfg)
    assert len(tracklets) == 2
    # The dead track must not contain unconfirmed coasted frames.
    assert all(not f.interpolated for f in tracklets[0].frames)
    assert len(tracklets[0].frames) == 6


def test_short_blips_dropped():
    frames = [[] for _ in range(10)]
    frames[4] = [_moving_box(100, 100, 0, 0, 0)]
    frames[5] = [_moving_box(100, 100, 0, 0, 1)]
    tracklets = _run(frames)
    assert tracklets == []


def test_far_teleport_starts_new_track():
    frames = [[_moving_box(100, 100, 0, 0, 0)] for _ in range(5)]
    frames += [[_moving_box(900, 500, 0, 0, 0)] for _ in range(5)]
    tracklets = _run(frames)
    assert len(tracklets) == 2


def test_overlaps_helper():
    frames = [[_moving_box(100, 100, 0, 0, 0)] for _ in range(5)]
    frames += [[] for _ in range(10)]
    frames += [[_moving_box(100, 100, 0, 0, 0)] for _ in range(5)]
    a, b = _run(frames, TrackerConfig(min_track_frames=3, max_coast_frames=2))
    assert not a.overlaps(b)
    assert a.overlaps(a)


def test_hungarian_association_resolves_greedy_traps():
    # Two tracks and two detections where greedy's best single pair forces a
    # bad leftover; Hungarian should keep both tracks alive on the right boxes.
    cfg = TrackerConfig(min_track_frames=3, association="hungarian")
    frames = [
        [_moving_box(100, 100, 4, 0, t), _moving_box(150, 100, 4, 0, t)]
        for t in range(15)
    ]
    tracklets = _run(frames, cfg)
    assert len(tracklets) == 2
    for tracklet in tracklets:
        xs = [f.bbox[0] for f in tracklet.frames]
        deltas = [b - a for a, b in zip(xs, xs[1:])]
        assert all(abs(d - 4) < 1.0 for d in deltas)  # smooth, no swaps


def test_two_stage_low_conf_extends_but_never_starts():
    cfg = TrackerConfig(min_track_frames=3, two_stage=True, max_coast_frames=3)
    tracker = OfflineTracker(cfg)
    # 6 solid frames, then 4 frames where the box only exists at low conf.
    for t in range(6):
        tracker.update(t, t / 30, [{"bbox": _moving_box(100, 100, 5, 0, t), "conf": 0.9}])
    for t in range(6, 10):
        tracker.update(t, t / 30, [{"bbox": _moving_box(100, 100, 5, 0, t), "conf": 0.15}])
    # A lone low-conf box elsewhere must NOT create a track.
    tracker.update(10, 10 / 30, [{"bbox": _moving_box(600, 300, 0, 0, 0), "conf": 0.15}])
    tracklets = tracker.finish()
    assert len(tracklets) == 1
    real = [f for f in tracklets[0].frames if not f.interpolated]
    assert len(real) == 10  # low-conf frames extended the track


def test_stitching_merges_clean_gap():
    cfg = TrackerConfig(min_track_frames=3, max_coast_frames=2, stitch=True)
    frames = [[_moving_box(100, 100, 5, 0, t)] for t in range(8)]
    frames += [[] for _ in range(8)]  # gap > max_coast -> fragment break
    frames += [[_moving_box(100, 100, 5, 0, t)] for t in range(16, 24)]
    tracklets = _run(frames, cfg)
    assert len(tracklets) == 1
    bridged = [f for f in tracklets[0].frames if f.interpolated]
    assert len(bridged) == 8  # gap 7->16 bridges frames 8..15
    assert tracklets[0].frames[0].frame_index == 0
    assert tracklets[0].frames[-1].frame_index == 23


def test_stitching_merges_separated_parallel_players():
    # Two parallel players 40 px apart: each fragment has one clear successor,
    # so BOTH links are unambiguous and both merge.
    cfg = TrackerConfig(min_track_frames=3, max_coast_frames=2, stitch=True)
    frames = [
        [_moving_box(100, 100, 5, 0, t), _moving_box(100, 140, 5, 0, t)]
        for t in range(8)
    ]
    frames += [[] for _ in range(8)]
    frames += [
        [_moving_box(100, 100, 5, 0, t), _moving_box(100, 140, 5, 0, t)]
        for t in range(16, 24)
    ]
    tracklets = _run(frames, cfg)
    assert len(tracklets) == 2


def test_duplicate_spawn_suppression():
    # A second box (body + stick) appears for one frame around a tracked
    # player: with suppression it must NOT spawn a rival tracklet.
    cfg = TrackerConfig(min_track_frames=3, suppress_duplicate_spawns=True)
    tracker = OfflineTracker(cfg)
    for t in range(10):
        dets = [{"bbox": _moving_box(100, 100, 5, 0, t), "conf": 0.9}]
        if t == 5:  # duplicate: same body plus stick sticking out
            x, y = 100 + 5 * t, 100
            dets.append({"bbox": [x - 5, y - 5, x + 75, y + 95], "conf": 0.6})
        tracker.update(t, t / 30, dets)
    tracklets = tracker.finish()
    assert len(tracklets) == 1

    # Without suppression the duplicate spawns (and dies as a blip or rival).
    tracker2 = OfflineTracker(TrackerConfig(min_track_frames=1))
    for t in range(10):
        dets = [{"bbox": _moving_box(100, 100, 5, 0, t), "conf": 0.9}]
        if t == 5:
            x, y = 100 + 5 * t, 100
            dets.append({"bbox": [x - 5, y - 5, x + 75, y + 95], "conf": 0.6})
        tracker2.update(t, t / 30, dets)
    assert len(tracker2.finish()) == 2


def test_stitching_refuses_ambiguous_successors():
    # One ended fragment, two equidistant successors -> ambiguity guard
    # refuses the link; three tracklets survive.
    cfg = TrackerConfig(min_track_frames=3, max_coast_frames=2, stitch=True)
    frames = [[_moving_box(100, 100, 5, 0, t)] for t in range(8)]
    frames += [[] for _ in range(8)]
    frames += [
        [_moving_box(100, 90, 5, 0, t), _moving_box(100, 110, 5, 0, t)]
        for t in range(16, 24)
    ]
    tracklets = _run(frames, cfg)
    assert len(tracklets) == 3
    assert all(not f.interpolated for t in tracklets for f in t.frames)


# --- rink physical vetoes (flag-gated) ---------------------------------------


def test_rink_spawn_gate_vetoes_off_surface_detection():
    cfg = TrackerConfig(min_track_frames=3, rink_gates=True)
    tracker = OfflineTracker(cfg)
    for t in range(10):
        tracker.update(
            t,
            t / 30.0,
            [
                # A fan: box in the crowd projecting 60 in past the boards.
                {"bbox": _moving_box(100, 100, 0, 0, t), "conf": 0.9, "rink_xy": (700.0, 1080.0)},
                # A real player, on the ice.
                {"bbox": _moving_box(600, 400, 5, 0, t), "conf": 0.9, "rink_xy": (900.0, 500.0)},
            ],
        )
    tracklets = tracker.finish()
    assert len(tracklets) == 1  # only the on-ice player got a track


def test_rink_gates_stand_down_without_rink_xy():
    # Same off-surface-looking scene but no camera (rink_xy=None): behavior
    # must be identical to the ungated tracker.
    cfg = TrackerConfig(min_track_frames=3, rink_gates=True)
    frames = [[_moving_box(100, 100, 5, 0, t)] for t in range(10)]
    tracker = OfflineTracker(cfg)
    for t, boxes in enumerate(frames):
        tracker.update(t, t / 30.0, [{"bbox": b, "conf": 0.9, "rink_xy": None} for b in boxes])
    assert len(tracker.finish()) == 1


def test_rink_gates_off_by_default_reproducible():
    # Default config ignores rink_xy entirely (labels_v001/v002 reproducibility).
    tracker = OfflineTracker(TrackerConfig(min_track_frames=3))
    for t in range(10):
        tracker.update(t, t / 30.0, [{"bbox": _moving_box(100, 100, 0, 0, t), "conf": 0.9, "rink_xy": (700.0, 1080.0)}])
    assert len(tracker.finish()) == 1  # off-surface det still tracked when gates off


def test_rink_stitch_cap_blocks_cross_ice_bridge():
    # Fragment A ends at one end of the ice; fragment B starts 1200 in away
    # 0.27 s later — no skater covers 100 ft in a quarter second.
    cfg = TrackerConfig(min_track_frames=3, max_coast_frames=2, stitch=True, rink_gates=True)
    tracker = OfflineTracker(cfg)
    for t in range(8):
        tracker.update(t, t / 30.0, [{"bbox": _moving_box(100, 100, 5, 0, t), "conf": 0.9, "rink_xy": (400.0, 500.0)}])
    for t in range(16, 24):
        tracker.update(t, t / 30.0, [{"bbox": _moving_box(150, 100, 5, 0, t - 16), "conf": 0.9, "rink_xy": (1600.0, 500.0)}])
    tracklets = tracker.finish()
    assert len(tracklets) == 2  # link physically impossible -> stays split
    # Same geometry with gates off: image-space stitching happily bridges it.
    tracker2 = OfflineTracker(TrackerConfig(min_track_frames=3, max_coast_frames=2, stitch=True))
    for t in range(8):
        tracker2.update(t, t / 30.0, [{"bbox": _moving_box(100, 100, 5, 0, t), "conf": 0.9, "rink_xy": (400.0, 500.0)}])
    for t in range(16, 24):
        tracker2.update(t, t / 30.0, [{"bbox": _moving_box(150, 100, 5, 0, t - 16), "conf": 0.9, "rink_xy": (1600.0, 500.0)}])
    assert len(tracker2.finish()) == 1
