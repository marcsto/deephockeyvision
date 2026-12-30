"""GPU preprocessing (production since 2026-11-22) keeps the rollback detector's identity intact."""
from deephockeyvision.detection import person_detector as pd


def test_gpupre_has_its_own_provenance_and_the_rollback_keeps_its_fields():
    production = pd.model_reference("rtdetr_v2_r50")  # the rollback (CPU preprocessing)
    candidate = pd.model_reference("rtdetr_v2_r50_gpupre")
    # stored detection caches compare this dict for equality: no new key may appear in it
    assert set(production) == {"provider", "repo", "revision", "image_size", "confidence", "precision",
                               "adapter_sha256", "fingerprint"}
    assert candidate["fingerprint"] != production["fingerprint"]
    assert candidate["preprocess"] == "torchvision_gpu_v1" and candidate["preprocess_sha256"]
    assert {k: candidate[k] for k in ("repo", "revision", "confidence")} == \
        {k: production[k] for k in ("repo", "revision", "confidence")}


def test_gpupre_uses_the_r50_checkpoint_and_is_the_default():
    assert pd.checkpoint_spec("rtdetr_v2_r50_gpupre") is pd.RTDETR_R50
    assert pd.DEFAULT_PERSON_MODEL == "rtdetr_v2_r50_gpupre"
    assert pd.model_reference() == pd.model_reference("rtdetr_v2_r50_gpupre")


def _devices():
    import torch

    return ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def test_each_image_in_a_batch_is_preprocessed_as_it_would_be_alone():
    """On an Apple GPU every image after the first in a batch once came out wrong."""
    import numpy as np
    import pytest
    import torch

    transformers = pytest.importorskip("transformers")
    from deephockeyvision.detection.alternative_detectors import DetectorSpec
    from deephockeyvision.detection.gpu_preprocess import GpuPreprocessPersonDetector

    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (360, 640, 3), dtype=np.uint8) for _ in range(4)]
    for device in _devices():
        detector = GpuPreprocessPersonDetector.__new__(GpuPreprocessPersonDetector)
        detector.spec = DetectorSpec("rtdetr_v2", "unused", 640, .5)
        detector.device = device
        detector.processor = transformers.RTDetrImageProcessor()
        with torch.inference_mode():
            batched = detector.inputs(frames)["pixel_values"].float().cpu()
            alone = [detector.inputs([frame])["pixel_values"][0].float().cpu() for frame in frames]
        worst = max(float((b - a).abs().max()) for b, a in zip(batched, alone, strict=True))
        assert worst < 1e-4, f"{device}: batched preprocessing differs from one at a time by {worst}"
