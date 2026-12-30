"""Reader for identity crop packs (index + image shards).

Moved verbatim from ``deephockeyvision.identity.crop_dataset`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np


_INDEX_FIELDS = (
    ("offset", np.uint64),
    ("length", np.uint32),
    ("clip_index", np.uint32),
    ("tracklet_id", np.uint32),
    ("frame_index", np.uint32),
    ("player_id", np.int64),
    ("sweater", np.int16),
    ("team_side", np.uint8),
    ("position", np.uint8),
    ("split", np.uint8),  # 0 train / 1 val
    ("bbox", np.float32),  # (n, 4)
    ("conf", np.float32),
    ("match_mean_in", np.float32),
    ("crop_h", np.uint16),
)


class CropReader:
    """Random access to built crops: ``reader[i] -> (bgr_image, row_dict)``.

    Open .bin handles are a bounded FIFO cache: with multi-pack training
    (two seasons ≈ 9k clips) an unbounded per-clip cache blows the
    Windows per-process fd limit inside every DataLoader worker (EMFILE).
    """

    MAX_OPEN_HANDLES = 200

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        self.index = dict(np.load(self.root / "index.npz"))
        self._handles: dict[int, object] = {}

    def __len__(self) -> int:
        return int(len(self.index["offset"]))

    def row(self, i: int) -> dict:
        return {name: self.index[name][i] for name, _ in _INDEX_FIELDS}

    def jpeg(self, i: int) -> bytes:
        clip_index = int(self.index["clip_index"][i])
        handle = self._handles.get(clip_index)
        if handle is None:
            while len(self._handles) >= self.MAX_OPEN_HANDLES:
                evict_key = next(iter(self._handles))
                self._handles.pop(evict_key).close()
            handle = open(self.root / f"{self.meta['clips'][clip_index]}.bin", "rb")
            self._handles[clip_index] = handle
        handle.seek(int(self.index["offset"][i]))
        return handle.read(int(self.index["length"][i]))

    def image(self, i: int) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpeg(i), dtype=np.uint8), cv2.IMREAD_COLOR)

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
