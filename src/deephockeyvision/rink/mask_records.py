"""Decoding stored per-feature mask records (RLE or packed arrays).

Moved verbatim from ``deephockeyvision.rink.sam_feature_filter`` on 2026-11-25
so the public runtime does not import that module, which re-exports these names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np


OCCLUDER_PROMPTS = frozenset({"person", "hockey stick"})


def _decode_rle_mask(segmentation: Mapping[str, Any]) -> np.ndarray:
    from pycocotools import mask as mask_utils

    size = segmentation.get("size") or []
    if len(size) != 2:
        raise ValueError("SAM RLE segmentation is missing size [height, width]")
    height, width = int(size[0]), int(size[1])
    counts = segmentation.get("counts")
    if isinstance(counts, list):
        rle = mask_utils.frPyObjects({"size": [height, width], "counts": counts}, height, width)
    else:
        rle = {"size": [height, width], "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
    decoded = mask_utils.decode(rle)
    if decoded.ndim == 3:
        decoded = decoded[:, :, 0]
    return np.asarray(decoded, dtype=bool)


def _decode_binary_npz(frame_json: Mapping[str, Any], mask_record: Mapping[str, Any], sam_root: Path) -> np.ndarray:
    rel_path = frame_json.get("binary_mask_path")
    if not rel_path:
        raise ValueError("binary_mask SAM record is missing frame binary_mask_path")
    segmentation = mask_record.get("segmentation") or {}
    shape = segmentation.get("shape") or []
    if len(shape) != 2:
        raise ValueError("binary_mask SAM record is missing shape")
    mask_index = int(segmentation.get("mask_index"))
    with np.load(sam_root / str(rel_path), allow_pickle=False) as npz:
        packed = npz["packed_masks"][mask_index]
    flat = np.unpackbits(packed, count=int(shape[0]) * int(shape[1]))
    return flat.reshape((int(shape[0]), int(shape[1]))).astype(bool)


def decode_sam_mask_record(
    frame_json: Mapping[str, Any], mask_record: Mapping[str, Any], sam_root: str | Path
) -> np.ndarray:
    """Decode a SAM sidecar mask record into a bool ``[H, W]`` array."""

    segmentation = mask_record.get("segmentation")
    if isinstance(segmentation, Mapping) and segmentation.get("encoding") == "np.packbits":
        return _decode_binary_npz(frame_json, mask_record, Path(sam_root))
    if isinstance(segmentation, Mapping):
        return _decode_rle_mask(segmentation)
    raise ValueError("Unsupported SAM segmentation record")
