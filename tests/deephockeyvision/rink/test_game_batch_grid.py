"""game_batch must solve the frames the identity stage cached, not a recomputed grid."""

from __future__ import annotations

from deephockeyvision.rink.game_batch import _cached_grid_start

FPS = 60.0
STRIDE = 4


def _identity_cache(start_sec: float, end_sec: float) -> set[int]:
    """The frame set identity.game_pipeline caches for one segment (unrounded times)."""
    detector_start = int(start_sec * FPS)
    identity = range(detector_start, int(end_sec * FPS) + 1, 2)
    camera = range(int((start_sec - 1.0) * FPS), int((end_sec + 1.0) * FPS) + 1, STRIDE)
    return set(identity) | set(camera)


def _grid(start: int, end: int) -> list[int]:
    return list(range(start, end + 1, STRIDE))


def test_rounded_span_one_frame_off_phase_uses_the_cached_phase():
    # 2026020251 seg 0: stored span 35.3 s, cache built from ~35.2967 s.
    cache = _identity_cache(35.2967, 134.2967)
    start = int((round(35.2967, 2) - 1.0) * FPS)
    end = int((round(134.2967, 2) + 1.0) * FPS)
    assert start not in cache  # the recomputed grid misses every cached row
    fixed = _cached_grid_start(cache, start, end, STRIDE)
    assert start <= fixed < start + STRIDE
    grid = _grid(fixed, end)
    assert set(grid) <= cache
    assert len(grid) >= (end - start) // STRIDE


def test_matching_grid_is_left_alone():
    cache = _identity_cache(35.0, 134.0)
    start, end = int(34.0 * FPS), int(135.0 * FPS)
    assert _cached_grid_start(cache, start, end, STRIDE) == start


def test_phase_one_frame_later_is_taken_as_is():
    cache = set(range(1001, 2001, STRIDE))
    assert _cached_grid_start(cache, 1000, 2000, STRIDE) == 1001


def test_unrelated_cache_falls_through_to_fail_closed():
    cache = set(range(5000, 6000, STRIDE))
    assert _cached_grid_start(cache, 1000, 2000, STRIDE) == 1000
