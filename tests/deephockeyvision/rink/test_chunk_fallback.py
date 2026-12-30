"""Direct tests of RinkCameraPipeline._solve_chunk_frames fallback taxonomy.

The solver calls are scripted (monkeypatched), so these pin the STRUCTURE:
which frames get warm/cold solves, in what order, with which modes -- the
scene-cut pattern, the boundary-noise pattern, the persistent-failure escape,
and the clip-start cold. See rink_pipeline._solve_chunk_frames.
"""

from __future__ import annotations

import numpy as np
import pytest

from deephockeyvision.rink import rink_pipeline as rp

K = 8


class _Sol:
    """Minimal stand-in for FrameSolution (only the attrs the chunk logic reads)."""

    def __init__(self, ok: bool, tag: str):
        self.ok = ok
        self.tag = tag
        self.target_xy_inches = (1200.0, 500.0)
        self.roll_deg = 0.0
        self.fov_deg = 17.0
        self.center_inches = (1200.0, 1900.0, -500.0)
        self.median_residual_px = 1.0 if ok else 99.0  # _fit_ok: chamfer <= 8
        self.prior_deviation_px = 10.0
        self.homography_rink_to_image = np.eye(3)
        self.homography_image_to_rink = np.eye(3)


class _Script:
    """Scripted solver: per warm ROUND, which frame indices pass."""

    def __init__(self, pipe, round_outcomes):
        self.round_outcomes = list(round_outcomes)  # list of sets of PASSING frame ids
        self.warm_calls: list[list[int]] = []
        self.solo_cold: list[int] = []
        self.batch_cold: list[list[int]] = []
        self._round = 0

        def warm(finputs, centers, inits, cfg):
            ids = list(finputs)
            self.warm_calls.append(ids)
            passing = self.round_outcomes[min(self._round, len(self.round_outcomes) - 1)]
            self._round += 1
            return [_Sol(i in passing, f"warm{self._round}") for i in ids]

        def cold_batched(finputs, cfg, center_inits=None):
            ids = list(finputs)
            self.batch_cold.append(ids)
            return [_Sol(True, "coldbatch") for _ in ids]

        def cold_solo(finput, center_init=None, *, cfg=None, init=None):
            self.solo_cold.append(finput)
            return _Sol(True, "cold")

        self.warm = warm
        self.cold_batched = cold_batched
        self.cold_solo = cold_solo


@pytest.fixture()
def pipe(monkeypatch):
    p = rp.RinkCameraPipeline("nonexistent.pt")  # lazy loaders never fire here
    return p


def _run(monkeypatch, pipe, round_outcomes, *, warm_from=True):
    script = _Script(pipe, round_outcomes)
    monkeypatch.setattr(rp, "solve_frames_warm_batched", script.warm)
    monkeypatch.setattr(rp, "solve_frames_cold_batched", script.cold_batched)
    monkeypatch.setattr(rp, "solve_frame", script.cold_solo)
    solutions = [None] * K
    modes = [""] * K
    start = _Sol(True, "prev") if warm_from else None
    pipe._solve_chunk_frames(list(range(K)), solutions, modes, start, None)
    assert all(s is not None for s in solutions)
    return script, solutions, modes


def test_all_pass_single_batch(monkeypatch, pipe):
    script, _sols, modes = _run(monkeypatch, pipe, [set(range(K))])
    assert script.warm_calls == [list(range(K))]
    assert script.solo_cold == [] and script.batch_cold == []
    assert modes == ["chunk"] * K


def test_clip_start_cold_anchor(monkeypatch, pipe):
    script, _sols, modes = _run(monkeypatch, pipe, [set(range(K))], warm_from=False)
    assert script.solo_cold == [0]  # first frame cold: no chain exists yet
    assert script.warm_calls == [list(range(1, K))]
    assert modes[0] == "cold" and modes[1:] == ["chunk"] * (K - 1)


def test_leading_cut_cold_anchor_then_rewarm(monkeypatch, pipe):
    # Round 1 (stale pre-cut init): everything fails -> cut pattern. The first
    # frame cold-anchors the new shot; the rest re-warm from it and pass.
    script, _sols, modes = _run(monkeypatch, pipe, [set(), set(range(K))])
    assert script.solo_cold == [0]
    assert script.warm_calls == [list(range(K)), list(range(1, K))]
    assert script.batch_cold == []
    assert modes[0] == "chunk->cold" and modes[1:] == ["chunk"] * (K - 1)


def test_mid_chunk_cut(monkeypatch, pipe):
    # Frames 0-3 pass, 4-7 fail (cut at 4): accept the prefix, cold-anchor 4,
    # re-warm 5-7 from it.
    script, _sols, modes = _run(monkeypatch, pipe, [set(range(4)), set(range(K))])
    assert script.solo_cold == [4]
    assert script.warm_calls == [list(range(K)), [5, 6, 7]]
    assert modes == ["chunk"] * 4 + ["chunk->cold"] + ["chunk"] * 3


def test_boundary_noise_retry_then_pass(monkeypatch, pipe):
    # Frame 2 fails but later frames pass -> NOT a cut. Later passers are
    # accepted; frame 2 retries warm (from a neighbour) and passes: no cold.
    passing = set(range(K)) - {2}
    script, _sols, modes = _run(monkeypatch, pipe, [passing, {2}])
    assert script.warm_calls == [list(range(K)), [2]]
    assert script.solo_cold == [] and script.batch_cold == []
    assert modes == ["chunk"] * K


def test_boundary_noise_retry_fails_then_batched_cold(monkeypatch, pipe):
    passing = set(range(K)) - {2, 5}
    script, _sols, modes = _run(monkeypatch, pipe, [passing, set()])
    assert script.warm_calls == [list(range(K)), [2, 5]]
    assert script.batch_cold == [[2, 5]]
    assert script.solo_cold == []
    expected = ["chunk"] * K
    expected[2] = expected[5] = "chunk->cold"
    assert modes == expected


def test_persistent_failure_escape(monkeypatch, pipe):
    # Every warm round fails: two cold anchors, then the escape batches the rest cold.
    script, _sols, modes = _run(monkeypatch, pipe, [set()])
    assert script.solo_cold == [0, 1]
    assert script.warm_calls == [list(range(K)), list(range(1, K)), list(range(2, K))]
    assert script.batch_cold == [list(range(2, K))]
    assert all(m == "chunk->cold" for m in modes)
