"""YOLO person-detection pre-run for temporal alignment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from threading import Lock
from typing import Any

from deephockeyvision.alignment.temporal import config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.detection.person_detection import validate_detection_payload


DEFAULT_YOLO_MODEL = "yolo26n.pt"
COCO_PERSON_CLASS_ID = 0
_YOLO_MODEL_LOAD_LOCK = Lock()


def detections_output_path(
    clip_id: str,
    season_start: int,
    *,
    base_directory: str | Path = config.DEFAULT_BASE_DIRECTORY,
) -> Path:
    return config.intermediate_path(season_start, "detections", clip_id, base_directory=base_directory)


def _to_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _device_arg(device: str | None) -> str | None:
    if device in (None, "", "auto"):
        return None
    return device


def _is_bare_pt_name(model: str) -> bool:
    path = Path(model)
    return path.name == model and path.suffix == ".pt"


def _load_yolo_model(model: str, *, model_cache_dir: str | Path | None = None):
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - covered by integration environment.
        raise RuntimeError("Ultralytics is not installed. Run `pip install -e .` in the project .venv.") from exc
    if model_cache_dir is not None and _is_bare_pt_name(model):
        model_cache_dir = Path(model_cache_dir)
        model_cache_dir.mkdir(parents=True, exist_ok=True)
        cached_model = model_cache_dir / model
        if cached_model.exists():
            return YOLO(str(cached_model))
        with _YOLO_MODEL_LOAD_LOCK:
            if cached_model.exists():
                return YOLO(str(cached_model))
            previous_cwd = Path.cwd()
            try:
                os.chdir(model_cache_dir)
                return YOLO(model)
            finally:
                os.chdir(previous_cwd)
    return YOLO(model)


def run_yolo_person_detection_for_manifest(
    *,
    clip_id: str,
    season_start: int,
    frame_manifest_path: str | Path,
    base_directory: str | Path = config.DEFAULT_BASE_DIRECTORY,
    model: str = DEFAULT_YOLO_MODEL,
    output_path: str | Path | None = None,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.6,
    image_size: int = 1280,
    device: str | None = None,
    max_frames: int | None = None,
    model_cache_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Run YOLO person detection on sampled frames and write scorer-ready detections."""
    output_path = Path(output_path) if output_path else detections_output_path(clip_id, season_start, base_directory=base_directory)
    if output_path.exists() and not overwrite:
        return read_json(output_path)

    manifest = read_json(frame_manifest_path)
    frame_rows = [row for row in manifest.get("frames", []) if row.get("status") == "ok" and row.get("path")]
    if max_frames is not None:
        frame_rows = frame_rows[:max_frames]

    image_paths = [str(row["path"]) for row in frame_rows]
    width = int(manifest.get("source_width") or 0)
    height = int(manifest.get("source_height") or 0)
    if model_cache_dir is None:
        model_cache_dir = config.temporal_intermediate_dir(season_start, base_directory) / "model_cache" / "yolo"
    yolo = _load_yolo_model(model, model_cache_dir=model_cache_dir)

    result_frames = []
    if image_paths:
        predictions = yolo.predict(
            source=image_paths,
            conf=confidence_threshold,
            iou=iou_threshold,
            imgsz=image_size,
            classes=[COCO_PERSON_CLASS_ID],
            device=_device_arg(device),
            verbose=False,
        )
    else:
        predictions = []

    for index, (row, prediction) in enumerate(zip(frame_rows, predictions, strict=True)):
        detections = []
        names = getattr(prediction, "names", {}) or {}
        boxes = getattr(prediction, "boxes", None)
        if boxes is not None:
            for det_index, box in enumerate(boxes):
                xyxy = box.xyxy[0].tolist()
                class_id = int(box.cls[0].item()) if box.cls is not None else COCO_PERSON_CLASS_ID
                class_name = names.get(class_id, str(class_id))
                detections.append(
                    {
                        "det_id": f"{row['frame_id']}:{det_index}",
                        "track_id": None,
                        "bbox_xyxy": [float(value) for value in xyxy],
                        "class": "person",
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": _to_optional_float(box.conf[0].item() if box.conf is not None else None),
                        "team": "unknown",
                        "team_confidence": None,
                    }
                )
        result_frames.append(
            {
                "frame_index": index,
                "frame_id": row["frame_id"],
                "video_time_sec": float(row["video_time_sec"]),
                "image_path": row["path"],
                "detections": detections,
            }
        )

    payload = {
        "clip_id": clip_id,
        "source": "ultralytics_yolo",
        "model": model,
        "frame_manifest_path": str(frame_manifest_path),
        "fps": manifest.get("sample_fps"),
        "width": width,
        "height": height,
        "confidence_threshold": confidence_threshold,
        "iou_threshold": iou_threshold,
        "image_size": image_size,
        "device": device or "auto",
        "model_cache_dir": str(model_cache_dir),
        "frames": result_frames,
    }
    errors = validate_detection_payload(payload)
    if errors:
        raise ValueError(f"Invalid YOLO detection payload: {errors}")
    write_json(output_path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run YOLO person detection on sampled clip frames.")
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--season-start", type=int, default=config.DEFAULT_SEASON_START)
    parser.add_argument("--base-directory", default=str(config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--frame-manifest", required=True)
    parser.add_argument("--model", default=DEFAULT_YOLO_MODEL)
    parser.add_argument("--output")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--model-cache-dir")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    payload = run_yolo_person_detection_for_manifest(
        clip_id=args.clip_id,
        season_start=args.season_start,
        frame_manifest_path=args.frame_manifest,
        base_directory=args.base_directory,
        model=args.model,
        output_path=args.output,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        image_size=args.imgsz,
        device=args.device,
        max_frames=args.max_frames,
        model_cache_dir=args.model_cache_dir,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "clip_id": args.clip_id,
                "model": payload["model"],
                "frames": len(payload["frames"]),
                "detections": sum(len(frame["detections"]) for frame in payload["frames"]),
                "output_path": str(args.output or detections_output_path(args.clip_id, args.season_start, base_directory=args.base_directory)),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
