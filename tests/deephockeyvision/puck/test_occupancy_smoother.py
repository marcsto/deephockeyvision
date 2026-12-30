import numpy as np
import pytest

from deephockeyvision.puck.occupancy_smoother import (
    EvidenceConfig,
    OccupancyConfig,
    RinkGrid,
    _move,
    anchor_factor,
    estimate,
    evidence_factor,
    sightline_clearance_in,
    smooth,
)


def _small_grid():
    # 20 x 10 cells of 12 in: big enough for the motion kernel, small enough to enumerate
    return RinkGrid.build(cell_in=12.0, length_in=240.0, width_in=120.0)


def test_grid_matches_the_rink():
    grid = RinkGrid.build()
    assert grid.shape == (85, 200)
    assert grid.x_in[0, 0] == pytest.approx(6.0) and grid.x_in[0, -1] == pytest.approx(2394.0)
    assert grid.y_in[-1, 0] == pytest.approx(1014.0)


def test_motion_conserves_mass_and_is_symmetric():
    config = OccupancyConfig()
    grid = _small_grid()
    rng = np.random.default_rng(0)
    a, b = rng.random(grid.shape), rng.random(grid.shape)
    assert _move(a, config).sum() == pytest.approx(a.sum())
    # <K a, b> == <a, K b>: the backward pass may reuse the forward operator
    assert float((_move(a, config) * b).sum()) == pytest.approx(float((a * _move(b, config)).sum()))


def test_smoother_matches_exact_enumeration():
    config = OccupancyConfig(sigma_slow_in=14.0, sigma_fast_in=40.0, w_fast=0.2, teleport=1e-3)
    grid = RinkGrid.build(cell_in=12.0, length_in=72.0, width_in=36.0)  # 3 x 6 = 18 states
    n_states = grid.x_in.size
    kernel = np.zeros((n_states, n_states))
    for j in range(n_states):
        unit = np.zeros(n_states)
        unit[j] = 1.0
        kernel[:, j] = _move(unit.reshape(grid.shape), config).ravel()
    rng = np.random.default_rng(1)
    factors = [rng.random(grid.shape) + 0.05, None, rng.random(grid.shape) + 0.05, rng.random(grid.shape) + 0.05]
    flat = [np.ones(n_states) if f is None else f.ravel() for f in factors]
    # joint over 4 steps by brute force
    joint = np.einsum("a,ba,b,cb,c,dc,d->abcd", flat[0] / n_states, kernel, flat[1], kernel, flat[2], kernel, flat[3])
    joint /= joint.sum()
    exact = [joint.sum(axis=tuple(k for k in range(4) if k != i)) for i in range(4)]
    got = smooth(factors, config, grid.shape)
    for i in range(4):
        np.testing.assert_allclose(got[i].ravel(), exact[i], rtol=1e-9, atol=1e-12)


def test_puck_stays_between_two_agreeing_anchors():
    config = OccupancyConfig()
    grid = RinkGrid.build()
    anchor = anchor_factor(grid, 1200.0, 500.0, coasted=False, config=config)
    posterior = smooth([anchor] * 3 + [None] * 4 + [anchor] * 3, config, grid.shape)
    for step in posterior:
        est = estimate(step, grid, config)
        assert np.hypot(est.x_in - 1200.0, est.y_in - 500.0) < 12.0
        assert est.confidence > 0.75


def test_later_evidence_reaches_back_in_time():
    config = OccupancyConfig()
    grid = RinkGrid.build()
    start = anchor_factor(grid, 600.0, 300.0, coasted=False, config=config)
    seen = np.zeros(grid.shape)
    seen[np.hypot(grid.x_in - 1500.0, grid.y_in - 700.0) < 18.0] = 0.6
    everything = np.ones(grid.shape, bool)
    late = evidence_factor(seen, everything, ~everything, EvidenceConfig())
    posterior = smooth([start] * 3 + [None] * 12 + [late, late, late], config, grid.shape)
    first = estimate(posterior[0], grid, config)
    last = estimate(posterior[-1], grid, config)
    assert np.hypot(first.x_in - 600.0, first.y_in - 300.0) < 24.0
    assert np.hypot(last.x_in - 1500.0, last.y_in - 700.0) < 24.0
    # the forward pass alone could not know at the step before the sighting; the smoother does
    before = estimate(posterior[-4], grid, config)
    assert np.hypot(before.x_in - 1500.0, before.y_in - 700.0) < np.hypot(before.x_in - 600.0, before.y_in - 300.0)


def test_board_strip_is_not_penalised_for_showing_nothing():
    grid = RinkGrid.build()
    nothing = np.zeros(grid.shape)
    strip = grid.y_in > 940.0
    clear = ~strip
    factor = evidence_factor(nothing, clear, strip, EvidenceConfig(gain=100.0, miss=0.5, miss_strip=1.0))
    assert np.all(factor[strip] == 1.0) and np.all(factor[clear] == 0.5)
    # a puck last seen next to the strip, then nothing anywhere: belief drifts into the strip, not away from it
    config = OccupancyConfig()
    start = anchor_factor(grid, 1200.0, 925.0, coasted=False, config=config)
    posterior = smooth([start] * 3 + [factor] * 8, config, grid.shape)
    assert posterior[-1][strip].sum() > 0.6


def test_evidence_outside_the_picture_is_left_alone():
    grid = _small_grid()
    evidence = np.full(grid.shape, 0.3)
    outside = np.zeros(grid.shape, bool)
    factor = evidence_factor(evidence, outside, outside, EvidenceConfig())
    assert np.all(factor == 1.0)
    with pytest.raises(ValueError):
        evidence_factor(evidence, outside[:, :3], outside, EvidenceConfig())


def test_sightline_clearance_marks_the_near_strip():
    grid = RinkGrid.build()
    # broadcast-like camera: ~78 ft behind the y = 1020 boards, ~38 ft up (z points down)
    clearance = sightline_clearance_in((1200.0, 1950.0, -460.0), grid.x_in, grid.y_in)
    hidden = clearance < 42.0
    assert hidden[-1, 100] and not hidden[0, 100]
    width = (1020.0 - grid.y_in[hidden].min())
    assert 80.0 < width < 110.0            # about 8 ft of ice
    # a camera on the other side hides the other strip
    other = sightline_clearance_in((1200.0, -930.0, -460.0), grid.x_in, grid.y_in) < 42.0
    assert other[0, 100] and not other[-1, 100]


def test_config_validation():
    with pytest.raises(ValueError):
        OccupancyConfig(w_fast=1.5)
    with pytest.raises(ValueError):
        OccupancyConfig(sigma_slow_in=0.0)
    with pytest.raises(ValueError):
        OccupancyConfig(cell_in=0.0)


def test_smooth_lattice_rows_sources_and_interpolation():
    from deephockeyvision.puck.occupancy_inferred_pass import smooth_lattice

    config = OccupancyConfig()
    grid = RinkGrid.build()
    # detector lattice every 2 native frames from frame 10; tracker has the puck on the first 5 and last 5 frames
    lattice = [(fi, fi / 59.94) for fi in range(10, 71, 2)]
    emit = {fi: (900.0, 400.0, False) for fi in range(10, 20, 2)}
    emit.update({fi: (960.0, 430.0, fi > 66) for fi in range(62, 71, 2)})
    everything = np.ones(grid.shape, bool)
    seen = np.zeros(grid.shape, np.float32)
    seen[np.hypot(grid.x_in - 930.0, grid.y_in - 415.0) < 18.0] = 40.0
    # hop lattice = frames 10, 16, 22, ...; evidence on two of the silent hops, none on the others (no camera)
    evidence = {34: (seen, everything, ~everything), 40: (seen, everything, ~everything)}
    rows = smooth_lattice(lattice, emit, evidence, grid, config)
    by_fi = {r["fi"]: r for r in rows}
    silent = [fi for fi, _t in lattice if fi not in emit]
    assert sorted(by_fi) == silent                       # every silent lattice frame, and only those
    assert by_fi[34]["source"] == "occupancy" and by_fi[40]["source"] == "occupancy"
    assert by_fi[22]["source"] == "occupancy_blind" and by_fi[46]["source"] == "occupancy_blind"
    assert by_fi[36]["source"] == "occupancy_interp" and by_fi[20]["source"] == "occupancy_interp"
    for r in rows:                                       # the puck stays in the neighbourhood it was left in
        assert np.hypot(r["x"] - 930.0, r["y"] - 415.0) < 60.0
        assert 0.0 <= r["prob"] <= 1.0
    # an interpolated frame lies between its neighbours and takes the lower confidence
    a, b, mid = by_fi[34], by_fi[40], by_fi[36]
    assert min(a["x"], b["x"]) - 0.11 <= mid["x"] <= max(a["x"], b["x"]) + 0.11
    assert mid["prob"] == pytest.approx(min(a["prob"], b["prob"]), abs=1e-4)
    assert smooth_lattice([], {}, {}, grid, config) == []


def test_process_clip_reads_the_lattice_from_the_track_file(tmp_path):
    import json

    from deephockeyvision.puck.occupancy_inferred_pass import DEFAULT_MIN_PROB, PASS_VERSION, process_clip

    class NoEvidence:                      # stands in for the scene model: no camera anywhere
        def __init__(self):
            self.asked = None

        def for_clip(self, clip_id, season_start, base_directory, batch_dir, frames, grid, video_path=None):
            self.asked = list(frames)
            return {}

    tracks_dir = tmp_path / "puck_tracks"
    tracks_dir.mkdir()
    lattice = list(range(20, 81, 2))
    tracked = [fi for fi in lattice if fi < 30 or fi > 70]
    (tracks_dir / "clipA.json").write_text(json.dumps({
        "clip_id": "clipA", "camera_fingerprint": "cam1", "checkpoint_sha256": "det1",
        "frames": [{"fi": fi, "t": fi / 59.94, "x": 700.0, "y": 300.0, "state": "tracked"} for fi in tracked],
        "detector_frames": [{"fi": fi, "t": fi / 59.94, "peaks": []} for fi in lattice],
    }), encoding="utf-8")
    scene = NoEvidence()
    config = OccupancyConfig()
    report = process_clip("clipA", season_start=2025, base_directory=str(tmp_path), batch_dir=tmp_path / "cameras",
                          tracks_dir=tracks_dir, candidates_dir=None, scene=scene,
                          grid=RinkGrid.build(config.cell_in), config=config)
    silent = [fi for fi in lattice if fi not in tracked]
    assert report["version"] == PASS_VERSION and report["default_min_prob"] == DEFAULT_MIN_PROB
    assert report["camera_fingerprint"] == "cam1" and report["puck_checkpoint_sha256"] == "det1"
    assert report["n_tracker_frames"] == len(tracked) and report["n_silent_frames"] == len(silent)
    assert [r["fi"] for r in report["frames"]] == silent
    assert set(scene.asked) == {fi for fi in silent if (fi - lattice[0]) % 6 == 0}   # only the 0.1-s lattice is asked
    assert {r["source"] for r in report["frames"]} == {"occupancy_blind", "occupancy_interp"}
    assert process_clip("missing", season_start=2025, base_directory=str(tmp_path), batch_dir=tmp_path,
                        tracks_dir=tracks_dir, candidates_dir=None, scene=scene,
                        grid=RinkGrid.build(config.cell_in), config=config) is None
