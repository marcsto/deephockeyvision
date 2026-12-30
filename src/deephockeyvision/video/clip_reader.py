"""Clip decoding for GPU-fed pipelines.

A *decoder* turns a clip plus a set of wanted frame indices into one
contiguous uint8 array. A *prefetcher* runs several decoders on threads so
decoding overlaps GPU work instead of alternating with it — the structural
fix for `puck.model_candidates`, where a serial decode-then-infer loop left
the 5090 idle for most of a projected 23 h corpus run.

The decoder interface is deliberately narrow (``decode(video_path, wanted)``
→ :class:`DecodedClip`) so the NVDEC implementation drops in
behind it unchanged, and so parity between the two is a single swap with
everything else held fixed.

Threads, not processes: a clip's wanted frames are ~1.3 GB at 720p, and
pickling that across a Windows spawn boundary costs more than the decode.
``cv2.VideoCapture.read`` releases the GIL, so threads scale here.
"""

from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Protocol

import cv2
import numpy as np

# Bumped whenever decoded pixels or their assembly change in a way that could
# move model scores. Recorded in candidate payloads so a corpus can never
# silently mix decoding paths.
PREPROC_VERSION = "v001"


@dataclass
class DecodedClip:
    """Wanted frames of one clip, contiguous and index-addressable."""

    clip_id: str
    frames: np.ndarray  # (n_decoded, H, W, 3) uint8 BGR
    index: dict[int, int]  # frame_index -> row in ``frames``
    n_requested: int
    decode_s: float = 0.0
    decoder: str = "?"
    error: str | None = None
    # First index the source could not produce (the clip ended), or None if
    # decoding stopped at the last wanted frame instead. Consumers need this
    # to tell "stack runs off the end of the clip" (expected) from "decoder
    # lost a frame" (a defect) — see model_candidates.plan_clip.
    end_index: int | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def height(self) -> int:
        return int(self.frames.shape[1]) if self.frames.size else 0

    @property
    def width(self) -> int:
        return int(self.frames.shape[2]) if self.frames.size else 0

    def __contains__(self, frame_index: int) -> bool:
        return frame_index in self.index

    def get(self, frame_index: int) -> np.ndarray | None:
        row = self.index.get(frame_index)
        return None if row is None else self.frames[row]

    def release(self) -> None:
        """Drop the pixel buffer; the row index stays for accounting."""
        self.frames = np.empty((0, 0, 0, 3), np.uint8)


class ClipDecoder(Protocol):
    name: str

    def decode(self, video_path: Path, wanted: Iterable[int], *, clip_id: str = "") -> DecodedClip:
        ...


@dataclass
class Cv2ClipDecoder:
    """Sequential OpenCV decode — the reference decoder.

    This is the decoder every existing puck result was produced with, so it
    stays the reference for gold eval and the parity target for NVDEC.

    ``threads_per_capture`` caps FFmpeg's internal decode threads per
    capture. With several prefetch threads each spawning a core-count-sized
    FFmpeg pool, oversubscription — not the GIL — is the expected first
    scaling failure, so the default is 1 and total parallelism is the
    prefetcher's worker count.
    """

    threads_per_capture: int | None = 1
    name: str = field(default="cv2", init=False)

    def decode(self, video_path: Path, wanted: Iterable[int], *, clip_id: str = "") -> DecodedClip:
        t0 = time.perf_counter()
        want = sorted(i for i in set(int(w) for w in wanted) if i >= 0)
        if not want:
            return DecodedClip(clip_id, np.empty((0, 0, 0, 3), np.uint8), {}, 0,
                               time.perf_counter() - t0, self.name)

        cap = cv2.VideoCapture(str(video_path))
        if self.threads_per_capture is not None and hasattr(cv2, "CAP_PROP_N_THREADS"):
            cap.set(cv2.CAP_PROP_N_THREADS, float(self.threads_per_capture))
        if not cap.isOpened():
            cap.release()
            return DecodedClip(clip_id, np.empty((0, 0, 0, 3), np.uint8), {}, len(want),
                               time.perf_counter() - t0, self.name, error="open_failed")

        wanted_set = set(want)
        hi = want[-1]
        frames: np.ndarray | None = None
        index: dict[int, int] = {}
        n = 0
        idx = 0
        end_index: int | None = None
        try:
            while idx <= hi:
                ok, frame = cap.read()
                if not ok:
                    end_index = idx  # source exhausted here
                    break
                if idx in wanted_set:
                    if frames is None:  # allocate once the geometry is known
                        h, w = frame.shape[:2]
                        frames = np.empty((len(want), h, w, 3), np.uint8)
                    np.copyto(frames[n], frame)
                    index[idx] = n
                    n += 1
                idx += 1
        finally:
            cap.release()

        if frames is None:
            return DecodedClip(clip_id, np.empty((0, 0, 0, 3), np.uint8), {}, len(want),
                               time.perf_counter() - t0, self.name, error="no_frames",
                               end_index=end_index)
        return DecodedClip(clip_id, frames[:n], index, len(want),
                           time.perf_counter() - t0, self.name, end_index=end_index)


@dataclass
class DecodeJob:
    clip_id: str
    video_path: Path
    wanted: set[int]
    payload: dict = field(default_factory=dict)  # caller context carried through


def prefetch_clips(
    jobs: Iterable[DecodeJob],
    decoder: ClipDecoder,
    *,
    workers: int = 4,
    max_in_flight: int | None = None,
) -> Iterator[tuple[DecodeJob, DecodedClip]]:
    """Decode clips on ``workers`` threads, yielding **in submission order**.

    In-order delivery costs some head-of-line blocking but makes progress,
    resume and parity comparison deterministic — worth it when the consumer
    is a single GPU that saturates well before decode order matters.

    Memory is bounded by ``max_in_flight`` clips (~1.3 GB each at 720p);
    a slot is only reclaimed once the consumer asks for the next clip, so
    the true ceiling is ``max_in_flight + 1``.
    """
    workers = max(1, int(workers))
    in_flight = max(1, int(max_in_flight if max_in_flight is not None else workers + 2))

    def _work(job: DecodeJob) -> DecodedClip:
        try:
            return decoder.decode(job.video_path, job.wanted, clip_id=job.clip_id)
        except Exception as exc:  # a bad file must not kill the corpus run
            return DecodedClip(job.clip_id, np.empty((0, 0, 0, 3), np.uint8), {},
                               len(job.wanted), 0.0, getattr(decoder, "name", "?"),
                               error=f"{type(exc).__name__}: {exc}")

    it = iter(jobs)
    exhausted = False
    pending: deque = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="decode") as pool:
        while True:
            while not exhausted and len(pending) < in_flight:
                try:
                    job = next(it)
                except StopIteration:
                    exhausted = True
                    break
                pending.append((job, pool.submit(_work, job)))
            if not pending:
                break
            job, fut = pending.popleft()
            clip = fut.result()
            yield job, clip
            clip.release()  # reclaim before refilling the window


