"""Loading model checkpoints without running code from the file.

``torch.load(weights_only=False)`` unpickles arbitrary objects, so a tampered
checkpoint could execute code when loaded. Every production checkpoint holds
only tensors, plain containers and a few numpy scalars (training reports), so
the restricted loader reads them all. Verified 2026-11-25 on all 16 files in
``data/production_models``: identical contents.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_NUMPY_SCALAR_TYPES = [
    np._core.multiarray.scalar,
    np.dtype,
    *(getattr(np.dtypes, name) for name in (
        "Float64DType", "Float32DType", "Float16DType",
        "Int64DType", "Int32DType", "BoolDType") if hasattr(np.dtypes, name)),
]
torch.serialization.add_safe_globals(_NUMPY_SCALAR_TYPES)


def load_checkpoint(path: str | Path, map_location="cpu"):
    """``torch.load`` in weights-only mode (numpy scalars allowed)."""
    return torch.load(str(path), map_location=map_location, weights_only=True)
