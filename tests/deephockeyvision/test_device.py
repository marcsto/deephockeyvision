"""The default compute device: an override, else NVIDIA, else Apple, else CPU."""

from deephockeyvision import device


def test_the_environment_overrides_detection(monkeypatch):
    monkeypatch.setenv(device.DEVICE_ENV, "cpu")
    assert device.default_device() == "cpu"


def test_detection_falls_back_from_cuda_to_mps_to_cpu(monkeypatch):
    import torch

    monkeypatch.delenv(device.DEVICE_ENV, raising=False)
    for cuda, mps, expected in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
        device._detected.cache_clear()
        monkeypatch.setattr(torch.cuda, "is_available", lambda c=cuda: c)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda m=mps: m)
        assert device.default_device() == expected
    device._detected.cache_clear()


def test_device_type_drops_the_index():
    assert device.device_type("cuda:1") == "cuda" and device.device_type("mps") == "mps"
