from __future__ import annotations

import cv2
import numpy as np

from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.detection.team_classification import (
    classify_detection_payload,
    normalize_old_classifier_label,
    run_team_classification_for_detections,
)


class FakePlayerTypeClassifier:
    def __init__(self, labels: list[tuple[str, float]]) -> None:
        self.labels = iter(labels)
        self.crop_shapes: list[tuple[int, int, int]] = []

    def classify_crop(self, crop_bgr: np.ndarray) -> tuple[str, float | None]:
        self.crop_shapes.append(crop_bgr.shape)
        return next(self.labels)


def test_normalize_old_classifier_label_inverts_home_away() -> None:
    assert normalize_old_classifier_label("away") == "home"
    assert normalize_old_classifier_label("home") == "away"
    assert normalize_old_classifier_label("ref") == "ref"
    assert normalize_old_classifier_label("not_on_rink") == "not_on_rink"
    assert normalize_old_classifier_label("unexpected") == "unknown"


def test_classify_detection_payload_updates_detection_team_labels(tmp_path) -> None:
    image_path = tmp_path / "frame.jpg"
    cv2.imwrite(str(image_path), np.full((100, 120, 3), 255, dtype=np.uint8))
    payload = {
        "clip_id": "2024020001_123",
        "fps": 3.0,
        "width": 120,
        "height": 100,
        "frames": [
            {
                "frame_id": "frame_000000",
                "video_time_sec": 1.5,
                "image_path": str(image_path),
                "detections": [
                    {"det_id": "d1", "class": "person", "bbox_xyxy": [10.0, 20.0, 30.0, 60.0], "team": "unknown"},
                    {"det_id": "d2", "class": "person", "bbox_xyxy": [40.0, 20.0, 70.0, 70.0], "team": "unknown"},
                    {"det_id": "d3", "class": "person", "bbox_xyxy": [80.0, 20.0, 100.0, 80.0], "team": "unknown"},
                ],
            }
        ],
    }
    classifier = FakePlayerTypeClassifier([("away", 0.8), ("home", 0.7), ("ref", 0.9)])

    annotated, sidecar = classify_detection_payload(payload, classifier=classifier)

    detections = annotated["frames"][0]["detections"]
    assert [row["team"] for row in detections] == ["home", "away", "ref"]
    assert [row["raw_player_type_label"] for row in detections] == ["away", "home", "ref"]
    assert detections[0]["team_confidence"] == 0.8
    assert detections[0]["team_label_source"] == "old_hockey_player_type_classifier5"
    assert sidecar["counts"]["detections_total"] == 3
    assert sidecar["counts"]["classified"] == 3
    assert sidecar["counts"]["home"] == 1
    assert sidecar["counts"]["away"] == 1
    assert sidecar["counts"]["ref"] == 1
    assert classifier.crop_shapes == [(40, 20, 3), (50, 30, 3), (60, 20, 3)]


def test_run_team_classification_writes_annotated_detections_and_sidecar(tmp_path) -> None:
    image_path = tmp_path / "frame.jpg"
    cv2.imwrite(str(image_path), np.full((50, 50, 3), 128, dtype=np.uint8))
    detections_path = tmp_path / "detections.json"
    labels_path = tmp_path / "labels.json"
    write_json(
        detections_path,
        {
            "clip_id": "2024020001_123",
            "fps": 3.0,
            "width": 50,
            "height": 50,
            "frames": [
                {
                    "frame_id": "frame_000000",
                    "video_time_sec": 0.0,
                    "image_path": str(image_path),
                    "detections": [
                        {"det_id": "d1", "class": "person", "bbox_xyxy": [5.0, 5.0, 20.0, 25.0], "team": "unknown"}
                    ],
                }
            ],
        },
    )

    sidecar = run_team_classification_for_detections(
        clip_id="2024020001_123",
        season_start=2024,
        detections_path=detections_path,
        labels_output_path=labels_path,
        classifier=FakePlayerTypeClassifier([("not_on_rink", 0.6)]),
        overwrite=True,
    )

    annotated = read_json(detections_path)
    assert annotated["frames"][0]["detections"][0]["team"] == "not_on_rink"
    assert labels_path.exists()
    assert sidecar["counts"]["not_on_rink"] == 1
