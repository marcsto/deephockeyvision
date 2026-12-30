"""Full-game identity writes rounded spans after caching exact source samples."""
import pytest

from deephockeyvision.detection.shared_cache import rows_for
from deephockeyvision.rink.game_batch import _cache_window_end


@pytest.mark.parametrize("end_sec,expected", [(526.4750000000233, 31617),
                                               (1919.8669500000003, 115137)])
def test_centisecond_rounding_removes_only_phantom_frame(end_sec, expected):
    fps = 60000 / 1001
    window_end = round(end_sec, 2) + 1
    end = int(window_end * fps)
    assert end == expected == int((end_sec + 1) * fps) + 1
    start = end - 32
    present = set(range(start, end, 4))
    hi = _cache_window_end(present, start, end, 4, window_end, fps)
    assert set(range(start, hi + 1, 4)) == present
    assert _cache_window_end(present | {end}, start, end, 4, window_end, fps) == end


def test_unexplained_missing_rows_still_fail():
    end, start, fps = 31617, 31585, 60000 / 1001
    present = set(range(start, end, 4))
    # A truncated tail, a different phase, or an end far from the rounding
    # boundary cannot justify changing the window.
    assert _cache_window_end(present - {end - 4}, start, end, 4, 527.48, fps) == end
    assert _cache_window_end(present, start + 1, end, 4, 527.48, fps) == end
    assert int(527.49 * fps) == end
    assert _cache_window_end(present, start, end, 4, 527.49, fps) == end
    present.remove(start + 8)
    hi = _cache_window_end(present, start, end, 4, 527.48, fps)
    with pytest.raises(ValueError, match="31593"):
        rows_for({"frames": [{"frame_index": i} for i in present]}, range(start, hi + 1, 4))
