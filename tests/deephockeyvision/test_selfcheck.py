"""`deephockeyvision check` runs every released model once on the CPU (and the Apple GPU)."""

import pytest
import torch

from deephockeyvision import model_registry as reg
from deephockeyvision import selfcheck


@pytest.mark.skipif(bool(reg.verify()), reason="needs the model files (DEEPHOCKEYVISION_MODELS)")
def test_every_model_runs_on_the_cpu(capsys):
    assert selfcheck.main(["--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert out.count("  ok   ") == len(selfcheck.CHECKS) and "check: PASS" in out


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.skipif(bool(reg.verify()), reason="needs the model files (DEEPHOCKEYVISION_MODELS)")
def test_every_model_runs_on_the_apple_gpu(capsys):
    # The Apple GPU has no float64 and is not CUDA: both broke models that ran on CUDA and the CPU.
    assert selfcheck.main(["--device", "mps"]) == 0
    out = capsys.readouterr().out
    assert out.count("  ok   ") == len(selfcheck.CHECKS) and "check: PASS" in out
