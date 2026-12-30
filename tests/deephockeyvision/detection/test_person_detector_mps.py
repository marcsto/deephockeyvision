"""RT-DETRv2's position table on the Apple GPU, which has no float64."""

import pytest
import torch

rt_detr = pytest.importorskip("transformers.models.rt_detr_v2.modeling_rt_detr_v2")

from deephockeyvision.detection.person_detector import build_position_tables_on_cpu_for_mps  # noqa: E402


@pytest.fixture
def wrapped(monkeypatch):
    original = rt_detr.build_2d_sinusoidal_position_embedding
    monkeypatch.setattr(rt_detr, "build_2d_sinusoidal_position_embedding", original)  # restored after the test
    build_position_tables_on_cpu_for_mps()
    build_position_tables_on_cpu_for_mps()  # idempotent: wraps once
    return original, rt_detr.build_2d_sinusoidal_position_embedding


def test_other_devices_get_the_original_table(wrapped):
    original, build = wrapped
    assert build is not original and build.builds_on_cpu_for_mps
    kwargs = dict(height=20, width=20, embed_dim=256, temperature=10000, dtype=torch.float32)
    assert torch.equal(build(device="cpu", **kwargs), original(device="cpu", **kwargs))
    assert torch.equal(build(device=None, **kwargs), original(device=None, **kwargs))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_the_apple_gpu_gets_the_cpu_table(wrapped):
    original, build = wrapped
    kwargs = dict(height=20, width=20, embed_dim=256, temperature=10000, dtype=torch.float32)
    table = build(device=torch.device("mps"), **kwargs)
    assert table.device.type == "mps" and table.dtype == torch.float32
    assert torch.equal(table.cpu(), original(device="cpu", **kwargs))
