"""Team/ref/not-on-rink classification for detection JSON payloads."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from deephockeyvision import settings
from deephockeyvision.alignment.temporal import config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.detection.person_detection import validate_detection_payload
from deephockeyvision.detection.yolo_person_detector import detections_output_path


# The legacy TFLite player-type model (a rollback path only; not distributed):
# the ``legacy_team_model`` setting.
DEFAULT_PLAYER_TYPE_MODEL = Path(settings.get("legacy_team_model"))
IMAGE_SIZE = (224, 224)
OLD_CLASS_NAMES = ("away", "home", "not_on_rink", "ref")

# The old classifier was trained with the pre-2017 NHL convention where home
# jerseys were white. Current broadcast labels need home/away inverted.
OLD_CLASSIFIER_TO_CURRENT_TEAM = {
    "away": "home",
    "home": "away",
    "not_on_rink": "not_on_rink",
    "ref": "ref",
}


class PlayerTypeClassifier(Protocol):
    def classify_crop(self, crop_bgr: np.ndarray) -> tuple[str, float | None]:
        ...


class OldHockeyTFLitePlayerTypeClassifier:
    """Small runtime wrapper around the legacy player-type TFLite model."""

    class_names = OLD_CLASS_NAMES

    def __init__(self, model_path: str | Path = DEFAULT_PLAYER_TYPE_MODEL):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Player type classifier model does not exist: {self.model_path}")
        interpreter_cls = _load_tflite_interpreter()
        self.interpreter = interpreter_cls(model_path=str(self.model_path))
        self.interpreter.allocate_tensors()
        self.input_detail = self.interpreter.get_input_details()[0]
        self.output_detail = self.interpreter.get_output_details()[0]

    def classify_crop(self, crop_bgr: np.ndarray) -> tuple[str, float | None]:
        if crop_bgr.size == 0:
            return "unknown", None
        img_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        img = (img_rgb.astype(np.float32) / 255.0)[None, ...]
        tensor = _quantize_if_needed(img, self.input_detail)
        self.interpreter.set_tensor(self.input_detail["index"], tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_detail["index"])
        probs = _dequantize_if_needed(np.asarray(output), self.output_detail).reshape(-1)
        if probs.size == 0:
            return "unknown", None
        index = int(np.argmax(probs))
        if index >= len(self.class_names):
            return "unknown", None
        return self.class_names[index], float(probs[index])


def _load_tflite_interpreter():
    try:
        import tensorflow as tf  # type: ignore

        return tf.lite.Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore

        return Interpreter
    except ImportError as exc:
        raise RuntimeError(
            "Team classification requires TensorFlow or tflite_runtime to run the "
            "old hockey player_type_classifier5.tflite model."
        ) from exc


def _quantize_if_needed(img: np.ndarray, input_detail: dict) -> np.ndarray:
    dtype = input_detail.get("dtype", np.float32)
    if dtype == np.float32:
        return img.astype(np.float32)
    scale, zero_point = input_detail.get("quantization", (0.0, 0))
    if not scale:
        return img.astype(dtype)
    return np.clip(np.rint(img / scale + zero_point), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)


def _dequantize_if_needed(output: np.ndarray, output_detail: dict) -> np.ndarray:
    dtype = output_detail.get("dtype", output.dtype)
    if dtype == np.float32:
        return output.astype(np.float32)
    scale, zero_point = output_detail.get("quantization", (0.0, 0))
    if not scale:
        return output.astype(np.float32)
    return (output.astype(np.float32) - float(zero_point)) * float(scale)


def normalize_old_classifier_label(raw_label: str | None) -> str:
    if raw_label is None:
        return "unknown"
    return OLD_CLASSIFIER_TO_CURRENT_TEAM.get(str(raw_label), "unknown")


def team_labels_output_path(
    clip_id: str,
    season_start: int,
    *,
    base_directory: str | Path = config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return config.intermediate_path(season_start, "team_labels", clip_id, base_directory=base_directory)


def _clamped_bbox(
    bbox_xyxy: list[float] | tuple[float, float, float, float],
    *,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    if len(bbox_xyxy) != 4:
        return None
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    left = max(0, min(width, int(np.floor(min(x1, x2)))))
    right = max(0, min(width, int(np.ceil(max(x1, x2)))))
    top = max(0, min(height, int(np.floor(min(y1, y2)))))
    bottom = max(0, min(height, int(np.ceil(max(y1, y2)))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _classifiable_detection(detection: dict) -> bool:
    return detection.get("class") in (None, "person", "player")


def classify_detection_payload(
    detection_data: dict,
    *,
    classifier: PlayerTypeClassifier,
    source: str = "old_hockey_player_type_classifier5",
) -> tuple[dict, dict]:
    """Annotate detections with current home/away/ref/not_on_rink labels."""
    errors = validate_detection_payload(detection_data)
    if errors:
        raise ValueError(f"Invalid detection payload: {errors}")

    annotated = json.loads(json.dumps(detection_data))
    frames = []
    counts = {
        "detections_total": 0,
        "classified": 0,
        "unknown": 0,
        "home": 0,
        "away": 0,
        "ref": 0,
        "not_on_rink": 0,
        "missing_image_frames": 0,
        "invalid_crop_detections": 0,
    }

    for frame in annotated.get("frames", []):
        image_path = frame.get("image_path") or frame.get("path")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if image_path else None
        frame_labels = []
        if image is None:
            counts["missing_image_frames"] += 1
            for detection in frame.get("detections", []):
                if not _classifiable_detection(detection):
                    continue
                counts["detections_total"] += 1
                counts["unknown"] += 1
                detection["team"] = detection.get("team") or "unknown"
                detection.setdefault("team_confidence", None)
                detection["team_label_source"] = source
                detection["team_label_status"] = "missing_image"
                frame_labels.append(
                    {
                        "det_id": str(detection.get("det_id") or counts["detections_total"] - 1),
                        "team": detection["team"],
                        "team_confidence": detection.get("team_confidence"),
                        "raw_player_type_label": detection.get("raw_player_type_label"),
                        "status": "missing_image",
                    }
                )
            frames.append(
                {
                    "frame_id": frame.get("frame_id"),
                    "video_time_sec": frame.get("video_time_sec"),
                    "image_path": image_path,
                    "status": "missing_image",
                    "labels": frame_labels,
                }
            )
            continue

        height, width = image.shape[:2]
        for detection in frame.get("detections", []):
            if not _classifiable_detection(detection):
                continue
            counts["detections_total"] += 1
            det_id = str(detection.get("det_id") or counts["detections_total"] - 1)
            box = _clamped_bbox(detection.get("bbox_xyxy") or [], width=width, height=height)
            if box is None:
                counts["invalid_crop_detections"] += 1
                team = "unknown"
                raw_label = "unknown"
                confidence = None
                status = "invalid_crop"
            else:
                left, top, right, bottom = box
                raw_label, confidence = classifier.classify_crop(image[top:bottom, left:right])
                team = normalize_old_classifier_label(raw_label)
                status = "ok" if team != "unknown" else "unknown"

            detection["team"] = team
            detection["team_confidence"] = confidence
            detection["raw_player_type_label"] = raw_label
            detection["team_label_source"] = source
            detection["team_label_status"] = status
            if team in counts:
                counts[team] += 1
            if team != "unknown":
                counts["classified"] += 1
            frame_labels.append(
                {
                    "det_id": det_id,
                    "team": team,
                    "team_confidence": confidence,
                    "raw_player_type_label": raw_label,
                    "status": status,
                }
            )

        frames.append(
            {
                "frame_id": frame.get("frame_id"),
                "video_time_sec": frame.get("video_time_sec"),
                "image_path": image_path,
                "status": "ok",
                "labels": frame_labels,
            }
        )

    sidecar = {
        "clip_id": annotated.get("clip_id"),
        "source": source,
        "model_label_convention": "old_hockey_classifier_white_home_inverted_to_current_home_away",
        "counts": counts,
        "frames": frames,
    }
    return annotated, sidecar


def run_team_classification_for_detections(
    *,
    clip_id: str,
    season_start: int,
    base_directory: str | Path = config.DEFAULT_BASE_DIRECTORY,
    detections_path: str | Path | None = None,
    output_path: str | Path | None = None,
    labels_output_path: str | Path | None = None,
    model_path: str | Path = DEFAULT_PLAYER_TYPE_MODEL,
    classifier: PlayerTypeClassifier | None = None,
    overwrite: bool = False,
) -> dict:
    """Classify detections and write annotated detections plus a label sidecar."""
    detections_path = Path(detections_path) if detections_path else detections_output_path(clip_id, season_start, base_directory=base_directory)
    output_path = Path(output_path) if output_path else detections_path
    labels_output_path = (
        Path(labels_output_path)
        if labels_output_path
        else team_labels_output_path(clip_id, season_start, base_directory=base_directory)
    )
    if labels_output_path.exists() and output_path.exists() and not overwrite:
        return read_json(labels_output_path)

    if classifier is None:
        classifier = OldHockeyTFLitePlayerTypeClassifier(model_path)
    annotated, sidecar = classify_detection_payload(read_json(detections_path), classifier=classifier)
    sidecar["input_detections_path"] = str(detections_path)
    sidecar["output_detections_path"] = str(output_path)
    sidecar["model_path"] = str(model_path)
    write_json(output_path, annotated)
    write_json(labels_output_path, sidecar)
    return sidecar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify detected people as home/away/ref/not_on_rink.")
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--season-start", type=int, default=config.DEFAULT_SEASON_START)
    parser.add_argument("--base-directory", default=str(config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--detections")
    parser.add_argument("--output")
    parser.add_argument("--labels-output")
    parser.add_argument("--model-path", default=str(DEFAULT_PLAYER_TYPE_MODEL))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    result = run_team_classification_for_detections(
        clip_id=args.clip_id,
        season_start=args.season_start,
        base_directory=args.base_directory,
        detections_path=args.detections,
        output_path=args.output,
        labels_output_path=args.labels_output,
        model_path=args.model_path,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "clip_id": args.clip_id,
                "counts": result.get("counts"),
                "labels_output_path": str(args.labels_output or team_labels_output_path(args.clip_id, args.season_start, base_directory=args.base_directory)),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
