"""Prefetcher ordering, bounding and failure isolation."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from deephockeyvision.video.clip_reader import DecodedClip, DecodeJob, prefetch_clips


class _CountingDecoder:
    """Records concurrency and can be told to fail or stall specific clips."""

    name = "counting"

    def __init__(self, fail: set[str] = frozenset(), delays: dict[str, float] | None = None) -> None:
        self.fail = set(fail)
        self.delays = delays or {}
        self.lock = threading.Lock()
        self.live = 0
        self.max_live = 0
        self.decoded: list[str] = []

    def decode(self, video_path: Path, wanted, *, clip_id: str = "") -> DecodedClip:
        with self.lock:
            self.live += 1
            self.max_live = max(self.max_live, self.live)
        try:
            time.sleep(self.delays.get(clip_id, 0.0))
            if clip_id in self.fail:
                raise RuntimeError("boom")
            want = sorted(wanted)
            frames = np.zeros((len(want), 4, 4, 3), np.uint8)
            with self.lock:
                self.decoded.append(clip_id)
            return DecodedClip(clip_id, frames, {f: i for i, f in enumerate(want)},
                               len(want), 0.0, self.name)
        finally:
            with self.lock:
                self.live -= 1


def _jobs(n: int) -> list[DecodeJob]:
    return [DecodeJob(f"c{i}", Path(f"{i}.mp4"), {0, 1, 2}) for i in range(n)]


def test_prefetch_yields_in_submission_order_despite_uneven_decode():
    # c0 is the slowest; in-order delivery must still put it first
    dec = _CountingDecoder(delays={"c0": 0.15})
    got = [job.clip_id for job, _clip in prefetch_clips(_jobs(6), dec, workers=3)]
    assert got == [f"c{i}" for i in range(6)]


def test_prefetch_bounds_concurrency_to_worker_count():
    dec = _CountingDecoder(delays={f"c{i}": 0.03 for i in range(8)})
    list(prefetch_clips(_jobs(8), dec, workers=2, max_in_flight=3))
    assert dec.max_live <= 2


def test_decode_failure_is_isolated_not_fatal():
    dec = _CountingDecoder(fail={"c2"})
    rows = list(prefetch_clips(_jobs(4), dec, workers=2))
    assert [j.clip_id for j, _ in rows] == ["c0", "c1", "c2", "c3"]
    bad = [c for j, c in rows if j.clip_id == "c2"][0]
    assert not bad.ok and "boom" in bad.error
    assert all(c.ok for j, c in rows if j.clip_id != "c2")


def test_frames_released_after_consumer_moves_on():
    """Pixel buffers must not accumulate: ~1.3 GB per clip at 720p."""
    dec = _CountingDecoder()
    seen = []
    for _job, clip in prefetch_clips(_jobs(3), dec, workers=2):
        assert clip.frames.size > 0  # live while the consumer holds it
        seen.append(clip)
    assert all(c.frames.size == 0 for c in seen)  # released on advance


def test_decoded_clip_lookup_and_geometry():
    frames = np.zeros((2, 8, 16, 3), np.uint8)
    frames[1, 0, 0, 0] = 7
    clip = DecodedClip("c", frames, {10: 0, 11: 1}, 2, 0.0, "stub")
    assert clip.height == 8 and clip.width == 16
    assert 10 in clip and 12 not in clip
    assert clip.get(11)[0, 0, 0] == 7
    assert clip.get(12) is None
