"""Experimental person-box providers for a matched replacement benchmark.

No production default is changed. External source trees and checkpoints must
be provided explicitly; this module never downloads or installs packages.
All providers return original-image XYXY boxes and scores, independent of
Ultralytics' Results classes. Only the baseline imports Ultralytics.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class DetectorSpec:
    provider: str
    checkpoint: str
    image_size: int
    confidence: float = 0.25
    iou: float = 0.6
    source_dir: str | None = None


def validate_boxes(boxes: np.ndarray, scores: np.ndarray, shape: tuple) -> list[dict]:
    """Validate/clip an adapter result, preserving confidence and box order."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError("detector box/score cardinality mismatch")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("non-finite detector output")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("detector scores must be probabilities")
    h, w = shape[:2]
    boxes[:, (0, 2)] = boxes[:, (0, 2)].clip(0, w)
    boxes[:, (1, 3)] = boxes[:, (1, 3)].clip(0, h)
    return [
        {"bbox": box.tolist(), "conf": float(score)}
        for box, score in zip(boxes, scores, strict=True)
        if box[2] > box[0] and box[3] > box[1]
    ]


def yolox_preprocess(frame: np.ndarray, image_size: int) -> tuple[np.ndarray, float]:
    """YOLOX's BGR 0..255, upper-left letterbox; stride-aligned rectangle.

    Match the official non-legacy demo preprocessing (no RGB swap/normalizing).
    Dynamic rectangular inference avoids charging square padding at 1280.
    """
    h, w = frame.shape[:2]
    ratio = image_size / max(h, w)
    rh, rw = int(h * ratio), int(w * ratio)
    ph, pw = math.ceil(rh / 32) * 32, math.ceil(rw / 32) * 32
    padded = np.full((ph, pw, 3), 114, dtype=np.uint8)
    padded[:rh, :rw] = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32), ratio


class PersonDetector:
    def __init__(self, spec: DetectorSpec, device: str = "cuda"):
        self.spec, self.device = spec, device
        self.input_shapes: set[tuple[int, ...]] = set()
        if spec.provider == "ultralytics":
            from ultralytics import YOLO

            self.model = YOLO(spec.checkpoint)
        elif spec.provider == "yolox":
            if not spec.source_dir:
                raise ValueError("YOLOX requires an explicit upstream source checkout")
            sys.path.insert(0, str(Path(spec.source_dir).resolve()))
            from yolox.exp import get_exp

            self.model = get_exp(None, "yolox-s").get_model()
            state = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state["model"], strict=True)
            self.model.eval().to(device)
        elif spec.provider == "rtdetr_v2":
            from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

            self.processor = RTDetrImageProcessor.from_pretrained(
                spec.checkpoint, local_files_only=True
            )
            self.model = RTDetrV2ForObjectDetection.from_pretrained(
                spec.checkpoint, local_files_only=True
            ).eval().to(device)
            people = [int(k) for k, v in self.model.config.id2label.items() if v.lower() == "person"]
            if len(people) != 1:
                raise ValueError("RT-DETR checkpoint has no unique person label")
            self.person_id = people[0]
        else:
            raise ValueError(f"unknown detector provider: {spec.provider}")

    @torch.inference_mode()
    def predict(self, frames: list[np.ndarray]) -> list[list[dict]]:
        if not frames:
            return []
        s = self.spec
        if s.provider == "ultralytics":
            preds = self.model.predict(
                source=frames, conf=s.confidence, iou=s.iou,
                imgsz=s.image_size, classes=[0], device=self.device,
                verbose=False, half=False,
            )
            return [
                validate_boxes(p.boxes.xyxy.cpu().numpy(), p.boxes.conf.cpu().numpy(), f.shape)
                for p, f in zip(preds, frames, strict=True)
            ]
        if s.provider == "yolox":
            from yolox.utils.boxes import postprocess

            prepared = [yolox_preprocess(f, s.image_size) for f in frames]
            pixels = torch.from_numpy(np.stack([p[0] for p in prepared])).to(self.device)
            self.input_shapes.add(tuple(pixels.shape[1:]))
            preds = postprocess(
                self.model(pixels), num_classes=80, conf_thre=s.confidence,
                nms_thre=s.iou, class_agnostic=False,
            )
            out = []
            for pred, frame, (_, ratio) in zip(preds, frames, prepared, strict=True):
                if pred is None:
                    out.append([])
                    continue
                person = pred[pred[:, 6] == 0].detach().cpu().numpy()
                out.append(validate_boxes(person[:, :4] / ratio, person[:, 4] * person[:, 5], frame.shape))
            return out
        # Published processor: RGB, scale to 0..1, square bilinear resize.
        inputs = self.processor(
            images=[cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames],
            size={"height": s.image_size, "width": s.image_size}, return_tensors="pt",
        ).to(self.device)
        self.input_shapes.add(tuple(inputs["pixel_values"].shape[1:]))
        outputs = self.model(**inputs)
        sizes = torch.tensor([f.shape[:2] for f in frames], device=self.device)
        preds = self.processor.post_process_object_detection(
            outputs, threshold=s.confidence, target_sizes=sizes
        )
        out = []
        for pred, frame in zip(preds, frames, strict=True):
            use = pred["labels"] == self.person_id
            out.append(validate_boxes(
                pred["boxes"][use].cpu().numpy(), pred["scores"][use].cpu().numpy(), frame.shape
            ))
        return out

    def metadata(self) -> dict:
        return {**asdict(self.spec), "precision": "float32", "device": self.device,
                "observed_input_shapes": sorted(self.input_shapes)}
