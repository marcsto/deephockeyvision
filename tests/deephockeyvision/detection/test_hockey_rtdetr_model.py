"""Unit tests for opt-in hockey-adapted Stage-1 RT-DETRv2-R50 model wiring."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from deephockeyvision.detection import person_detector as pd


def test_default_person_model_unchanged() -> None:
    assert pd.DEFAULT_PERSON_MODEL == "rtdetr_v2_r50_gpupre"
    assert pd.HOCKEY_RTDETR_MODEL in pd.RTDETR_CONFIDENCES
    assert pd.HOCKEY_RTDETR_MODEL in pd.GPU_PREPROCESS_MODELS
    assert pd.RTDETR_CONFIDENCES[pd.HOCKEY_RTDETR_MODEL] == 0.5


def test_hockey_rtdetr_model_reference_stamps_checkpoint_sha(tmp_path: Path, monkeypatch) -> None:
    ckpt = tmp_path / "rtdetr_v2_r50_hockey_v1"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"id2label": {"0": "person"}}), encoding="utf-8")
    (ckpt / "preprocessor_config.json").write_text(json.dumps({"size": {"height": 640, "width": 640}}), encoding="utf-8")
    (ckpt / "model.safetensors").write_bytes(b"fake-safetensors-payload")

    monkeypatch.setenv("HOCKEYVISION_HOCKEY_RTDETR_DIR", str(ckpt))
    ref = pd.model_reference(pd.HOCKEY_RTDETR_MODEL)
    assert ref["provider"] == "rtdetr_v2"
    assert ref["model"] == pd.HOCKEY_RTDETR_MODEL
    assert ref["precision"] == "float32"
    assert ref["image_size"] == 640
    assert ref["confidence"] == 0.5
    assert ref["preprocess"] == "torchvision_gpu_v1"
    assert len(ref["checkpoint_sha256"]) == 64

    # Distinct from baseline rtdetr_v2_r50_gpupre provenance
    base_ref = pd.model_reference("rtdetr_v2_r50_gpupre")
    assert ref["fingerprint"] != base_ref["fingerprint"]


def test_hockey_rtdetr_missing_dir_fails_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOCKEYVISION_HOCKEY_RTDETR_DIR", str(tmp_path / "does_not_exist"))
    with pytest.raises(FileNotFoundError):
        pd.resolve_hockey_rtdetr_dir()
