from __future__ import annotations

import numpy as np

from deephockeyvision.alignment.temporal.data_models import write_json
from deephockeyvision.detection import yolo_person_detector
from deephockeyvision.detection.yolo_person_detector import run_yolo_person_detection_for_manifest


class FakeBox:
    def __init__(self) -> None:
        self.xyxy = np.asarray([[10.0, 20.0, 30.0, 40.0]])
        self.cls = np.asarray([0])
        self.conf = np.asarray([0.91])


class FakePrediction:
    names = {0: "person"}

    def __init__(self) -> None:
        self.boxes = [FakeBox()]


class FakeModel:
    def predict(self, **kwargs):
        return [FakePrediction() for _ in kwargs["source"]]


def test_run_yolo_person_detection_for_manifest_writes_scorer_schema(tmp_path, monkeypatch) -> None:
    manifest_path = tmp_path / "manifest.json"
    image_path = tmp_path / "frame_000000.jpg"
    image_path.write_bytes(b"not-used-by-fake-model")
    write_json(
        manifest_path,
        {
            "clip_id": "2024020001_123",
            "sample_fps": 2.0,
            "source_width": 1280,
            "source_height": 720,
            "frames": [
                {
                    "frame_id": "frame_000000",
                    "video_time_sec": 1.5,
                    "path": str(image_path),
                    "status": "ok",
                }
            ],
        },
    )
    monkeypatch.setattr(yolo_person_detector, "_load_yolo_model", lambda model, **kwargs: FakeModel())

    payload = run_yolo_person_detection_for_manifest(
        clip_id="2024020001_123",
        season_start=2024,
        frame_manifest_path=manifest_path,
        output_path=tmp_path / "detections.json",
        model="fake-yolo.pt",
        overwrite=True,
    )

    assert payload["model"] == "fake-yolo.pt"
    assert payload["width"] == 1280
    assert payload["frames"][0]["video_time_sec"] == 1.5
    assert payload["frames"][0]["detections"][0]["bbox_xyxy"] == [10.0, 20.0, 30.0, 40.0]
    assert payload["frames"][0]["detections"][0]["class"] == "person"
