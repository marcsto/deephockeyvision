"""Camera-evidence inference providers for the rink camera pipeline.

The camera optimizer is CPU/Python-dispatch bound, while YOLO and feature
segmentation own most of a worker's private commit and CUDA state. Historical
A/B runs may additionally load the legacy player-type classifier. Keeping
those models inside every clip worker prevents us from using the otherwise-idle
CPU cores.

This module separates the two concerns without changing their data contract:

* :class:`LocalEvidenceProvider` is the reference implementation.  It owns the
  same models and calls the same inference functions as the historical fused
  ``RinkCameraPipeline`` path.
* :class:`SharedEvidenceProviderClient` sends exactly one existing clip chunk
  to a single model-owning process.  Frames and packed boolean masks travel via
  reusable shared-memory buffers; queues carry only small metadata.
* The shared model process overlaps four independent CPU mask-cleanup tasks with
  the next unchanged GPU sub-batch. The local topology remains the sequential
  value reference.

Requests are deliberately never coalesced across clips.  ``sub_batch=8`` and
its final partial batch are preserved exactly, so the topology change cannot
alter GPU batching or the ordered camera state.
"""

from __future__ import annotations

import atexit
import math
import os
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping, Protocol, Sequence

import numpy as np

from deephockeyvision.alignment.temporal.bbox_anchors import AnchorMode, bbox_anchor
from deephockeyvision.detection import team_classification as teamcls
from deephockeyvision.detection.person_detector import (
    DEFAULT_PERSON_MODEL as DEFAULT_YOLO_MODEL, load_person_detector as _load_yolo_model, predict_people, model_reference,
)
from deephockeyvision.detection.yolo_person_detector import (
    COCO_PERSON_CLASS_ID,
    _device_arg,
)
from deephockeyvision.rink.feature_seg import infer
from deephockeyvision.rink.feature_seg.spec import FEATURE_NAMES
from deephockeyvision.rink.provenance import file_reference, stamp


EVIDENCE_PROVIDER_CONTRACT = "rink_camera_evidence_v1"
LOCAL_EVIDENCE_TOPOLOGY = "local"
SHARED_EVIDENCE_TOPOLOGY = "shared_process"

# These are the Stage-1 production detector settings.  They intentionally live
# with the provider now; rink_pipeline re-exports them for compatibility.
STAGE1_YOLO_CONF = 0.25
STAGE1_YOLO_IOU = 0.6
STAGE1_YOLO_IMGSZ = 1280
# Promoted after a matched live-play val40 A/B (2026-08-02): 11.68 ->
# 14.97 frames/sec (+28.2%) while camera error against reference positions improved at p50/p90/p95.
# Peak VRAM remained below 30% on the production RTX 5090.
GPU_SUB_BATCH = 8
# GPU sub-batch size is execution tuning, not a camera-generation boundary.
# Keep the pre-promotion value in the value stamp so sub-batch-4 artifacts stay
# resume-compatible; metadata below records the actual execution value.
VALUE_PROVENANCE_SUB_BATCH = 4
# The shared actor has one CPU stage for mask post-processing. Four workers
# measured best on the 5950X: enough to overlap connected-component cleanup
# with the next unchanged GPU sub-batch without turning the memory-bandwidth
# pass into a second source of contention (eight workers were slower).
SHARED_MASK_CLEAN_WORKERS = 4
_RESPONSE_PUT_TIMEOUT_SEC = 5.0
# Pipelined shared actor (promoted 2026-12-12, Tier A auto-promote;
# HOCKEYVISION_PIPELINED_EVIDENCE_ACTOR=0 rolls back to sequential actor service).
DEFAULT_PIPELINED_ACTOR = True
_PIPELINED_ACTOR_ENV = "HOCKEYVISION_PIPELINED_EVIDENCE_ACTOR"
_MAX_IN_FLIGHT_POSTPROCESS = 2


def pipelined_actor_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_PIPELINED_ACTOR_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_PIPELINED_ACTOR)


class EvidenceProviderError(RuntimeError):
    """Evidence inference failed or its shared actor became unavailable."""


@dataclass(frozen=True)
class CameraPlayerTypeSelection:
    """Resolved camera-stage classifier policy shared by every entry point."""

    enabled: bool
    backend: str
    model_path: str | None


def resolve_camera_player_type_selection(
    *,
    legacy_team_classify: bool = False,
    no_team_classify: bool = False,
    legacy_model_path: str | os.PathLike[str] = teamcls.DEFAULT_PLAYER_TYPE_MODEL,
) -> CameraPlayerTypeSelection:
    """Production is classifier-free; legacy TFLite requires explicit opt-in."""
    if legacy_team_classify and no_team_classify:
        raise ValueError("legacy and disabled camera-classifier modes are mutually exclusive")
    if legacy_team_classify:
        return CameraPlayerTypeSelection(True, "legacy_tflite", str(legacy_model_path))
    return CameraPlayerTypeSelection(False, "none", None)


@dataclass(frozen=True)
class EvidenceProviderConfig:
    model_path: str
    device: str
    yolo_model: str = DEFAULT_YOLO_MODEL
    yolo_cache_dir: str | None = None
    # The legacy TFLite home/away/ref/not-on-rink model is superseded by
    # identity.nonplayer_clf (npclf_v1) in production.  Keep this opt-in only
    # for historical A/Bs; camera evidence must not silently load it.
    team_classify: bool = False
    team_model_path: str = str(teamcls.DEFAULT_PLAYER_TYPE_MODEL)
    team_backend: str = "none"  # none | legacy_tflite
    sub_batch: int = GPU_SUB_BATCH
    team_workers: int = 1

    def __post_init__(self) -> None:
        allowed = {"none", "legacy_tflite"}
        if self.team_backend not in allowed:
            raise ValueError(f"unknown team backend: {self.team_backend!r}")
        if bool(self.team_classify) != (self.team_backend != "none"):
            raise ValueError(
                "team_classify and team_backend disagree; use backend='none' when disabled"
            )
        if self.team_backend == "none" and int(self.team_workers) != 1:
            raise ValueError("team_workers only applies to the legacy TFLite backend")


@dataclass
class EvidenceBatch:
    predictions: list[dict[str, Any]]
    detections: list[list[dict[str, Any]]]
    timings_ms: dict[str, float]
    metadata: dict[str, Any]


class EvidenceProvider(Protocol):
    topology: str
    config_fingerprint: str
    team_status: str

    def infer(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        detections_per_frame: Sequence[Sequence[Mapping[str, Any]]] | None = None,
        classify_teams: bool = True,
        single_frame: bool = False,
        viewport: tuple[int, int, int, int] | None = None,
    ) -> EvidenceBatch: ...

    def close(self) -> None: ...


def _config_stamp(config: EvidenceProviderConfig, topology: str) -> dict[str, Any]:
    """Stable identity for evidence values plus their execution topology.

    ``sub_batch`` is normalized to the legacy value after matched fast12 and
    val40 A/Bs established quality equivalence. The actual value remains
    in provider/payload execution metadata, but changing it does not force a
    corpus rebuild.
    """
    return stamp(
        {
            "contract": EVIDENCE_PROVIDER_CONTRACT,
            "topology": str(topology),
            "feature_seg": file_reference(config.model_path),
            "person_detector": model_reference(config.yolo_model),
            "team_classify": bool(config.team_classify),
            "team_model": file_reference(config.team_model_path) if config.team_classify else None,
            "team_backend": str(config.team_backend) if config.team_classify else "none",
            "device": str(config.device),
            "sub_batch": VALUE_PROVENANCE_SUB_BATCH,
            "team_workers": int(config.team_workers),
        }
    )


def evidence_config_fingerprint(config: EvidenceProviderConfig, topology: str) -> str:
    return str(_config_stamp(config, topology)["fingerprint"])


def make_detection(bbox: Iterable[float], *, conf: float | None = None, team: str | None = None) -> dict:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    u, v = bbox_anchor([x1, y1, x2, y2], AnchorMode.ICE_FOOTPOINT)
    return {
        "bbox": [x1, y1, x2, y2],
        "conf": conf,
        "team": team,
        "team_conf": None,
        "u": float(u),
        "v": float(v),
    }


def normalize_detections(detections: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for det in detections:
        bbox = det.get("bbox_xyxy") or det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        out.append(
            make_detection(
                bbox,
                conf=det.get("confidence", det.get("conf")),
                team=det.get("team"),
            )
        )
    return out


def _cuda_sync(device: str) -> None:
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def _prepare_seg_frames(
    frames: Sequence[np.ndarray],
    viewport: tuple[int, int, int, int],
) -> list[np.ndarray]:
    """Crop each frame to ``viewport`` and resize to HRNet native ``(TRAIN_W, TRAIN_H)``."""
    import cv2
    from deephockeyvision.tracking.viewport_crop import crop_and_resize_to_frame

    x0, y0, x1, y1 = (int(v) for v in viewport)
    interp = cv2.INTER_AREA if (x1 - x0) > infer.TRAIN_W else cv2.INTER_LINEAR
    return [
        crop_and_resize_to_frame(
            frame, (x0, y0, x1, y1), infer.TRAIN_W, infer.TRAIN_H, interpolation=interp
        )
        for frame in frames
    ]


def _unmap_prediction_to_full_frame(
    prediction: Mapping[str, Any],
    viewport: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
) -> dict[str, Any]:
    """Embed one viewport-space prediction's masks back into ``(full_h, full_w)``."""
    from deephockeyvision.tracking.viewport_crop import unmap_masks_to_full_frame

    mapped = dict(prediction)
    mapped["masks"] = unmap_masks_to_full_frame(prediction["masks"], viewport, full_w, full_h)
    mapped["width"] = int(full_w)
    mapped["height"] = int(full_h)
    return mapped


def _clean_prediction_masks(
    prediction: Mapping[str, Any],
    *,
    viewport: tuple[int, int, int, int] | None = None,
    full_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Clean one frame's masks without mutating the inference record."""
    cleaned = dict(prediction)
    cleaned["masks"] = infer.clean_masks(prediction["masks"])
    if viewport is not None and full_shape is not None:
        full_h, full_w = int(full_shape[0]), int(full_shape[1])
        cleaned = _unmap_prediction_to_full_frame(cleaned, viewport, full_w, full_h)
    return cleaned


class LocalEvidenceProvider:
    """Reference evidence implementation with lazy, process-local models."""

    topology = LOCAL_EVIDENCE_TOPOLOGY

    def __init__(self, config: EvidenceProviderConfig, *, topology: str = LOCAL_EVIDENCE_TOPOLOGY) -> None:
        self.config = config
        self.topology = str(topology)
        self.config_fingerprint = evidence_config_fingerprint(config, self.topology)
        self.team_status = "on" if config.team_classify else "off"
        self._model = None
        self._yolo = None
        self._classifier = None
        self._classifier_loaded = False
        self._classifier_pool: list[Any] = []
        self._classifier_queue: queue.Queue | None = None
        self._team_executor: ThreadPoolExecutor | None = None
        self._mask_clean_executor: ThreadPoolExecutor | None = None
        self._mask_clean_lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            self._model = infer.load(self.config.model_path, device=self.config.device)
        return self._model

    def _get_yolo(self):
        if self._yolo is None:
            self._yolo = _load_yolo_model(
                self.config.yolo_model,
                model_cache_dir=Path(self.config.yolo_cache_dir) if self.config.yolo_cache_dir else None,
                device=self.config.device,
            )
        return self._yolo

    def _get_classifier(self):
        if self._classifier_loaded:
            return self._classifier
        self._classifier_loaded = True
        if not self.config.team_classify:
            self.team_status = "off"
            return None
        if self.config.team_backend != "legacy_tflite":
            raise RuntimeError(
                f"legacy classifier requested for team backend {self.config.team_backend!r}"
            )
        try:
            self._classifier = teamcls.OldHockeyTFLitePlayerTypeClassifier(self.config.team_model_path)
            self.team_status = "on"
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"[team] disabled: {exc}", flush=True)
            self._classifier = None
            self.team_status = f"unavailable ({exc})"
        return self._classifier

    def _ensure_classifier_pool(self) -> list[Any]:
        classifier = self._get_classifier()
        if classifier is None:
            return []
        wanted = max(1, int(self.config.team_workers))
        if not self._classifier_pool:
            self._classifier_pool = [classifier]
        while len(self._classifier_pool) < wanted:
            self._classifier_pool.append(
                teamcls.OldHockeyTFLitePlayerTypeClassifier(self.config.team_model_path)
            )
        if len(self._classifier_pool) > 1 and self._classifier_queue is None:
            self._classifier_queue = queue.Queue(maxsize=len(self._classifier_pool))
            for item in self._classifier_pool:
                self._classifier_queue.put(item)
            self._team_executor = ThreadPoolExecutor(
                max_workers=len(self._classifier_pool),
                thread_name_prefix="camera-team",
            )
        return self._classifier_pool

    def warm_load(self) -> None:
        """Load the one shared copy before declaring the actor ready."""
        self._get_model()
        if self.config.team_classify:
            if self.config.team_backend == "legacy_tflite":
                self._ensure_classifier_pool()
            else:
                raise ValueError(f"unknown team backend: {self.config.team_backend!r}")

    def _detect_one(self, frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        return [make_detection(d["bbox"], conf=d["conf"]) for d in
                predict_people(self._get_yolo(), [frame_bgr], self.config.device)[0]]

    @staticmethod
    def _detections_from_predictions(predictions) -> list[list[dict[str, Any]]]:
        out: list[list[dict[str, Any]]] = []
        for prediction in predictions:
            dets: list[dict[str, Any]] = []
            boxes = getattr(prediction, "boxes", None)
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    conf = float(box.conf[0].item()) if box.conf is not None else None
                    dets.append(make_detection([x1, y1, x2, y2], conf=conf))
            out.append(dets)
        return out

    def _detect_batch(self, frames_bgr: list[np.ndarray]) -> list[list[dict[str, Any]]]:
        out: list[list[dict[str, Any]]] = []
        for start in range(0, len(frames_bgr), self.config.sub_batch):
            rows = predict_people(self._get_yolo(), list(frames_bgr[start:start + self.config.sub_batch]), self.config.device)
            out.extend([[make_detection(d["bbox"], conf=d["conf"]) for d in row] for row in rows])
        return out

    def _predict_frames_raw(self, frames: list[np.ndarray]) -> list[dict[str, Any]]:
        """GPU-only feature segmentation without CPU mask cleanup (for pipelined actor)."""
        step = int(self.config.sub_batch)
        if step <= 0:
            step = len(frames)
        raw_all: list[dict[str, Any]] = []
        for start in range(0, len(frames), step):
            raw_all.extend(
                infer.predict_frames(
                    self._get_model(),
                    frames[start : start + step],
                    device=self.config.device,
                    clean=False,
                    sub_batch=0,
                )
            )
        return raw_all

    def _ensure_mask_clean_executor(self) -> ThreadPoolExecutor:
        executor = self._mask_clean_executor
        if executor is not None:
            return executor
        with self._mask_clean_lock:
            if self._mask_clean_executor is None:
                self._mask_clean_executor = ThreadPoolExecutor(
                    max_workers=SHARED_MASK_CLEAN_WORKERS,
                    thread_name_prefix="camera-mask-clean",
                )
            return self._mask_clean_executor

    def _clean_raw_predictions(
        self,
        raw: Sequence[Mapping[str, Any]],
        *,
        viewport: tuple[int, int, int, int] | None = None,
        full_shape: tuple[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        executor = self._ensure_mask_clean_executor()
        futures = [
            executor.submit(_clean_prediction_masks, rec, viewport=viewport, full_shape=full_shape)
            for rec in raw
        ]
        return [future.result() for future in futures]

    def _infer_gpu_only(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        detections_per_frame: Sequence[Sequence[Mapping[str, Any]]] | None = None,
        classify_teams: bool = True,
        single_frame: bool = False,
        viewport: tuple[int, int, int, int] | None = None,
    ) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], dict[str, float]]:
        """Run detection, optional team classification, and GPU feature_seg without mask cleanup."""
        frames = list(frames_bgr)
        if not frames:
            return [], [], {"detect": 0.0, "team": 0.0, "seg_gpu": 0.0}
        shape = frames[0].shape
        if any(frame.shape != shape or frame.dtype != np.uint8 for frame in frames):
            raise ValueError("evidence inference requires equally-sized uint8 BGR frames")
        if single_frame and len(frames) != 1:
            raise ValueError("single_frame evidence mode requires exactly one frame")
        if detections_per_frame is not None and len(detections_per_frame) != len(frames):
            raise ValueError("detections_per_frame must align with frames")

        timings: dict[str, float] = {}
        _cuda_sync(self.config.device)
        started = perf_counter()
        if detections_per_frame is None:
            detections = [self._detect_one(frames[0])] if single_frame else self._detect_batch(frames)
        else:
            detections = [[dict(det) for det in frame_dets] for frame_dets in detections_per_frame]
        _cuda_sync(self.config.device)
        timings["detect"] = (perf_counter() - started) * 1000.0

        started = perf_counter()
        if classify_teams and self.config.team_classify:
            self._classify_batch(frames, detections)
        else:
            for dets in detections:
                for det in dets:
                    det.setdefault("team", "unknown")
        timings["team"] = (perf_counter() - started) * 1000.0

        seg_frames = frames if viewport is None else _prepare_seg_frames(frames, viewport)
        _cuda_sync(self.config.device)
        started = perf_counter()
        if single_frame:
            raw_preds = [
                infer.predict_frame(
                    self._get_model(), seg_frames[0], device=self.config.device, clean=False
                )
            ]
        else:
            raw_preds = self._predict_frames_raw(seg_frames)
        _cuda_sync(self.config.device)
        timings["seg_gpu"] = (perf_counter() - started) * 1000.0
        return raw_preds, detections, timings

    def _predict_frames(self, frames: list[np.ndarray]) -> list[dict[str, Any]]:
        """Run feature segmentation, pipelining shared-actor CPU cleanup.

        The local topology remains the bit-for-bit reference call. The shared
        actor keeps the same GPU sub-batches (including the final tail), but
        asks inference for raw boolean masks and cleans each frame on a bounded
        persistent CPU pool while the actor launches the next GPU sub-batch.
        Futures are collected in submission order, so frame ordering and the
        returned data contract are unchanged.
        """
        if self.topology != SHARED_EVIDENCE_TOPOLOGY:
            return infer.predict_frames(
                self._get_model(),
                frames,
                device=self.config.device,
                sub_batch=self.config.sub_batch,
            )

        if self._mask_clean_executor is None:
            self._mask_clean_executor = ThreadPoolExecutor(
                max_workers=SHARED_MASK_CLEAN_WORKERS,
                thread_name_prefix="camera-mask-clean",
            )
        step = int(self.config.sub_batch)
        if step <= 0:
            step = len(frames)
        futures = []
        for start in range(0, len(frames), step):
            # sub_batch=0 is deliberate: this slice is already exactly one
            # established GPU sub-batch, so infer must not split it again.
            raw = infer.predict_frames(
                self._get_model(),
                frames[start : start + step],
                device=self.config.device,
                clean=False,
                sub_batch=0,
            )
            futures.extend(self._mask_clean_executor.submit(_clean_prediction_masks, rec) for rec in raw)
        return [future.result() for future in futures]

    def _classify(self, frame_bgr: np.ndarray, dets: list[dict[str, Any]]) -> None:
        classifiers = self._ensure_classifier_pool()
        classifier = classifiers[0] if classifiers else None
        if classifier is None:
            for det in dets:
                if det.get("team") in (None, "unknown"):
                    det["team"] = "unknown"
            return
        height, width = frame_bgr.shape[:2]
        for det in dets:
            if det.get("team") not in (None, "unknown"):
                continue
            box = teamcls._clamped_bbox(det["bbox"], width=width, height=height)
            if box is None:
                det["team"] = "unknown"
                continue
            left, top, right, bottom = box
            raw_label, conf = classifier.classify_crop(frame_bgr[top:bottom, left:right])
            det["team"] = teamcls.normalize_old_classifier_label(raw_label)
            det["team_conf"] = conf

    def _classify_batch(self, frames: list[np.ndarray], detections: list[list[dict[str, Any]]]) -> None:
        classifiers = self._ensure_classifier_pool()
        if len(classifiers) <= 1:
            for frame, dets in zip(frames, detections):
                self._classify(frame, dets)
            return
        assert self._classifier_queue is not None and self._team_executor is not None
        jobs: list[tuple[dict[str, Any], np.ndarray]] = []
        for frame, dets in zip(frames, detections):
            height, width = frame.shape[:2]
            for det in dets:
                if det.get("team") not in (None, "unknown"):
                    continue
                box = teamcls._clamped_bbox(det["bbox"], width=width, height=height)
                if box is None:
                    det["team"] = "unknown"
                    continue
                left, top, right, bottom = box
                jobs.append((det, frame[top:bottom, left:right]))

        def _run(job):
            det, crop = job
            classifier = self._classifier_queue.get()
            try:
                raw_label, conf = classifier.classify_crop(crop)
                return det, raw_label, conf
            finally:
                self._classifier_queue.put(classifier)

        for det, raw_label, conf in self._team_executor.map(_run, jobs):
            det["team"] = teamcls.normalize_old_classifier_label(raw_label)
            det["team_conf"] = conf

    def infer(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        detections_per_frame: Sequence[Sequence[Mapping[str, Any]]] | None = None,
        classify_teams: bool = True,
        single_frame: bool = False,
        viewport: tuple[int, int, int, int] | None = None,
    ) -> EvidenceBatch:
        total_started = perf_counter()
        frames = list(frames_bgr)
        if not frames:
            return EvidenceBatch(
                [],
                [],
                {
                    "detect": 0.0,
                    "team": 0.0,
                    "seg": 0.0,
                    "actor_service": 0.0,
                    "queue_wait": 0.0,
                    "pack": 0.0,
                    "unpack": 0.0,
                    "roundtrip": 0.0,
                    "transport": 0.0,
                    "ipc_other": 0.0,
                },
                self.metadata(),
            )
        shape = frames[0].shape
        if any(frame.shape != shape or frame.dtype != np.uint8 for frame in frames):
            raise ValueError("evidence inference requires equally-sized uint8 BGR frames")
        if single_frame and len(frames) != 1:
            raise ValueError("single_frame evidence mode requires exactly one frame")
        if detections_per_frame is not None and len(detections_per_frame) != len(frames):
            raise ValueError("detections_per_frame must align with frames")

        timings: dict[str, float] = {}
        _cuda_sync(self.config.device)
        started = perf_counter()
        if detections_per_frame is None:
            detections = [self._detect_one(frames[0])] if single_frame else self._detect_batch(frames)
        else:
            detections = [[dict(det) for det in frame_dets] for frame_dets in detections_per_frame]
        _cuda_sync(self.config.device)
        timings["detect"] = (perf_counter() - started) * 1000.0

        started = perf_counter()
        if classify_teams and self.config.team_classify:
            self._classify_batch(frames, detections)
        else:
            for dets in detections:
                for det in dets:
                    det.setdefault("team", "unknown")
        timings["team"] = (perf_counter() - started) * 1000.0

        _cuda_sync(self.config.device)
        started = perf_counter()
        seg_frames = frames if viewport is None else _prepare_seg_frames(frames, viewport)
        if single_frame:
            predictions = [infer.predict_frame(self._get_model(), seg_frames[0], device=self.config.device)]
        else:
            predictions = self._predict_frames(seg_frames)
        if viewport is not None:
            full_h, full_w = int(shape[0]), int(shape[1])
            predictions = [
                _unmap_prediction_to_full_frame(pred, viewport, full_w, full_h)
                for pred in predictions
            ]
        _cuda_sync(self.config.device)
        timings["seg"] = (perf_counter() - started) * 1000.0
        timings["actor_service"] = timings["detect"] + timings["team"] + timings["seg"]
        timings["queue_wait"] = 0.0
        timings["pack"] = 0.0
        timings["unpack"] = 0.0
        timings["roundtrip"] = (perf_counter() - total_started) * 1000.0
        timings["transport"] = max(0.0, timings["roundtrip"] - timings["actor_service"])
        timings["ipc_other"] = 0.0
        return EvidenceBatch(predictions, detections, timings, self.metadata())

    def metadata(self) -> dict[str, Any]:
        return {
            "contract": EVIDENCE_PROVIDER_CONTRACT,
            "topology": self.topology,
            "config_fingerprint": self.config_fingerprint,
            "mask_dtype": "bool",
            "sub_batch": int(self.config.sub_batch),
            "team_status": self.team_status,
            "team_workers": int(self.config.team_workers),
            "team_backend": str(self.config.team_backend) if self.config.team_classify else "none",
            "mask_cleanup_workers": (
                SHARED_MASK_CLEAN_WORKERS if self.topology == SHARED_EVIDENCE_TOPOLOGY else 1
            ),
        }

    def close(self) -> None:
        if self._team_executor is not None:
            self._team_executor.shutdown(wait=True)
            self._team_executor = None
        if self._mask_clean_executor is not None:
            self._mask_clean_executor.shutdown(wait=True)
            self._mask_clean_executor = None


def _write_packed_predictions(predictions: Sequence[Mapping[str, Any]], output: memoryview) -> dict[str, Any]:
    """Pack boolean masks into a caller-owned shared-memory buffer."""
    if not predictions:
        return {"count": 0, "feature_names": [], "height": 0, "width": 0, "bytes_used": 0, "poses": []}
    names = list(predictions[0]["feature_names"])
    height = int(predictions[0]["height"])
    width = int(predictions[0]["width"])
    bytes_per_mask = math.ceil(height * width / 8)
    needed = len(predictions) * len(names) * bytes_per_mask
    if needed > len(output):
        raise EvidenceProviderError(f"packed mask output needs {needed} bytes; slot has {len(output)}")
    target = np.ndarray((len(output),), dtype=np.uint8, buffer=output)
    offset = 0
    poses: list[list[float]] = []
    for prediction in predictions:
        if list(prediction["feature_names"]) != names:
            raise EvidenceProviderError("feature channel order changed within one evidence request")
        if int(prediction["height"]) != height or int(prediction["width"]) != width:
            raise EvidenceProviderError("mask shape changed within one evidence request")
        poses.append([float(v) for v in prediction["pose"]])
        for name in names:
            mask = np.asarray(prediction["masks"][name], dtype=bool)
            if mask.shape != (height, width):
                raise EvidenceProviderError(f"mask {name!r} has shape {mask.shape}, expected {(height, width)}")
            packed = np.packbits(mask.reshape(-1), bitorder="little")
            target[offset : offset + len(packed)] = packed
            if len(packed) < bytes_per_mask:
                target[offset + len(packed) : offset + bytes_per_mask] = 0
            offset += bytes_per_mask
    return {
        "count": len(predictions),
        "feature_names": names,
        "height": height,
        "width": width,
        "mask_dtype": "bool",
        "bitorder": "little",
        "bytes_per_mask": bytes_per_mask,
        "bytes_used": needed,
        "poses": poses,
    }


def _read_packed_predictions(meta: Mapping[str, Any], output: memoryview) -> list[dict[str, Any]]:
    from deephockeyvision.rink.sam_camera.objective import fast_sam_camera_enabled

    count = int(meta["count"])
    names = list(meta["feature_names"])
    height, width = int(meta["height"]), int(meta["width"])
    bytes_per_mask = int(meta["bytes_per_mask"]) if count else 0
    bitorder = str(meta.get("bitorder", "little"))
    use_fast = fast_sam_camera_enabled()
    n_pix = height * width
    source = np.ndarray((len(output),), dtype=np.uint8, buffer=output)
    predictions: list[dict[str, Any]] = []
    offset = 0
    for row in range(count):
        masks: dict[str, np.ndarray] = {}
        for name in names:
            packed = source[offset : offset + bytes_per_mask]
            if use_fast:
                # np.unpackbits always allocates a brand-new owned uint8 array of {0, 1};
                # .view(bool) is zero-copy and fully decoupled from the shared-memory slot.
                masks[name] = (
                    np.unpackbits(packed, count=n_pix, bitorder=bitorder)
                    .reshape(height, width)
                    .view(bool)
                )
            else:
                masks[name] = np.unpackbits(
                    packed,
                    count=n_pix,
                    bitorder=bitorder,
                ).reshape(height, width).astype(bool, copy=False)
                # The slot is reused by the next request; results must own their data.
                masks[name] = masks[name].copy()
            offset += bytes_per_mask
        predictions.append(
            {
                "masks": masks,
                "feature_names": list(names),
                "pose": tuple(float(v) for v in meta["poses"][row]),
                "width": width,
                "height": height,
            }
        )
    return predictions


def _actor_main(config: EvidenceProviderConfig, request_queue, response_queues, ready_queue) -> None:
    """Single model-owning actor.  One request is always one clip chunk."""
    try:
        provider = LocalEvidenceProvider(config, topology=SHARED_EVIDENCE_TOPOLOGY)
        provider.warm_load()
        actor_metadata = provider.metadata()
        ready_queue.put({"status": "ready", "metadata": actor_metadata})
    except BaseException as exc:  # noqa: BLE001 - parent must learn startup failed
        ready_queue.put({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        return

    use_pipeline = pipelined_actor_enabled()
    if use_pipeline:
        provider._ensure_mask_clean_executor()
    post_pool = (
        ThreadPoolExecutor(max_workers=_MAX_IN_FLIGHT_POSTPROCESS, thread_name_prefix="camera-post")
        if use_pipeline
        else None
    )
    in_flight_sem = threading.Semaphore(_MAX_IN_FLIGHT_POSTPROCESS) if use_pipeline else None

    def _postprocess_and_reply(
        *,
        slot: int,
        request_id: str,
        output_shm_name: str,
        raw_preds: list[dict[str, Any]],
        detections: list[list[dict[str, Any]]],
        gpu_timings: dict[str, float],
        queue_wait_ms: float,
        gpu_service_ms: float,
        viewport: tuple[int, int, int, int] | None = None,
        full_shape: tuple[int, int] | None = None,
    ) -> None:
        try:
            output_shm = shared_memory.SharedMemory(name=output_shm_name)
            try:
                clean_started = perf_counter()
                predictions = provider._clean_raw_predictions(
                    raw_preds, viewport=viewport, full_shape=full_shape
                )
                clean_ms = (perf_counter() - clean_started) * 1000.0
                pack_started = perf_counter()
                packed = _write_packed_predictions(predictions, output_shm.buf)
                pack_ms = (perf_counter() - pack_started) * 1000.0
                actor_timings = {
                    "detect": float(gpu_timings.get("detect", 0.0)),
                    "team": float(gpu_timings.get("team", 0.0)),
                    "seg": float(gpu_timings.get("seg_gpu", 0.0)) + clean_ms,
                    "queue_wait": queue_wait_ms,
                    "pack": pack_ms,
                    # Serialized GPU lane service is what gates actor throughput
                    # when CPU cleanup/pack overlaps the next request.
                    "actor_service": gpu_service_ms,
                }
                response = {
                    "status": "ok",
                    "request_id": request_id,
                    "predictions": packed,
                    "detections": detections,
                    "timings_ms": actor_timings,
                    "metadata": dict(actor_metadata),
                }
            finally:
                output_shm.close()
        except BaseException as exc:  # noqa: BLE001
            response = {
                "status": "error",
                "request_id": request_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            if in_flight_sem is not None:
                in_flight_sem.release()
        _put_actor_response(response_queues[slot], response)

    while True:
        request = request_queue.get()
        if request.get("op") == "shutdown":
            if post_pool is not None:
                post_pool.shutdown(wait=True)
            provider.close()
            return
        slot = int(request["reply_slot"])
        request_id = str(request["request_id"])
        if use_pipeline and post_pool is not None and in_flight_sem is not None:
            in_flight_sem.acquire()
            try:
                actor_started_ns = time.perf_counter_ns()
                queued_at_ns = int(request.get("queued_at_ns") or actor_started_ns)
                queue_wait_ms = max(0.0, (actor_started_ns - queued_at_ns) / 1_000_000.0)
                actor_started = perf_counter()
                input_shm = shared_memory.SharedMemory(name=request["input_shm"])
                try:
                    shape = tuple(int(v) for v in request["input_shape"])
                    req_viewport = request.get("viewport")
                    from deephockeyvision.rink.sam_camera.objective import fast_sam_camera_enabled

                    if fast_sam_camera_enabled():
                        # Client blocks on response_queue until _postprocess_and_reply finishes,
                        # and _postprocess_and_reply never touches input_shm, so a direct view
                        # across _infer_gpu_only is safe and avoids a 22 MB chunk copy.
                        frames_view = np.ndarray(shape, dtype=np.uint8, buffer=input_shm.buf)
                        frames = [frames_view[i] for i in range(shape[0])]
                    else:
                        frames_copy = np.array(
                            np.ndarray(shape, dtype=np.uint8, buffer=input_shm.buf), copy=True
                        )
                        frames = [frames_copy[i] for i in range(shape[0])]
                    raw_preds, detections, gpu_timings = provider._infer_gpu_only(
                        frames,
                        detections_per_frame=request.get("detections_per_frame"),
                        classify_teams=bool(request.get("classify_teams", True)),
                        single_frame=bool(request.get("single_frame", False)),
                        viewport=req_viewport,
                    )
                finally:
                    input_shm.close()
                gpu_service_ms = (perf_counter() - actor_started) * 1000.0
                post_pool.submit(
                    _postprocess_and_reply,
                    slot=slot,
                    request_id=request_id,
                    output_shm_name=str(request["output_shm"]),
                    raw_preds=raw_preds,
                    detections=detections,
                    gpu_timings=gpu_timings,
                    queue_wait_ms=queue_wait_ms,
                    gpu_service_ms=gpu_service_ms,
                    viewport=req_viewport,
                    full_shape=(int(shape[1]), int(shape[2])),
                )
            except BaseException as exc:  # noqa: BLE001
                in_flight_sem.release()
                _put_actor_response(
                    response_queues[slot],
                    {
                        "status": "error",
                        "request_id": request_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
            continue
        try:
            actor_started_ns = time.perf_counter_ns()
            queued_at_ns = int(request.get("queued_at_ns") or actor_started_ns)
            queue_wait_ms = max(0.0, (actor_started_ns - queued_at_ns) / 1_000_000.0)
            actor_started = perf_counter()
            input_shm = shared_memory.SharedMemory(name=request["input_shm"])
            output_shm = shared_memory.SharedMemory(name=request["output_shm"])
            try:
                shape = tuple(int(v) for v in request["input_shape"])
                frames_view = np.ndarray(shape, dtype=np.uint8, buffer=input_shm.buf)
                frames = [frames_view[i] for i in range(shape[0])]
                result = provider.infer(
                    frames,
                    detections_per_frame=request.get("detections_per_frame"),
                    classify_teams=bool(request.get("classify_teams", True)),
                    single_frame=bool(request.get("single_frame", False)),
                    viewport=request.get("viewport"),
                )
                pack_started = perf_counter()
                packed = _write_packed_predictions(result.predictions, output_shm.buf)
                pack_ms = (perf_counter() - pack_started) * 1000.0
                actor_service_ms = (perf_counter() - actor_started) * 1000.0
                actor_timings = {
                    name: float(result.timings_ms.get(name, 0.0))
                    for name in ("detect", "team", "seg")
                }
                actor_timings.update(
                    queue_wait=queue_wait_ms,
                    pack=pack_ms,
                    actor_service=actor_service_ms,
                )
                response = {
                    "status": "ok",
                    "request_id": request_id,
                    "predictions": packed,
                    "detections": result.detections,
                    "timings_ms": actor_timings,
                    "metadata": dict(actor_metadata),
                }
            finally:
                input_shm.close()
                output_shm.close()
        except BaseException as exc:  # noqa: BLE001 - one bad request must not kill the fleet
            response = {
                "status": "error",
                "request_id": request_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
        # A solver can die after submitting a request (for example, from a
        # native optimizer crash).  Its single-slot reply queue may therefore
        # remain full forever.  Never let that abandoned slot wedge the one
        # shared actor and starve every healthy worker.
        _put_actor_response(response_queues[slot], response)


def _put_actor_response(response_queue: Any, response: Mapping[str, Any]) -> bool:
    """Reply without allowing an abandoned worker slot to wedge the actor."""
    try:
        response_queue.put(response, timeout=_RESPONSE_PUT_TIMEOUT_SEC)
        return True
    except queue.Full:
        return False


class SharedEvidenceProviderClient:
    """Worker-side provider using reusable shared-memory request/reply slots."""

    topology = SHARED_EVIDENCE_TOPOLOGY

    def __init__(self, spec: Mapping[str, Any], reply_slot: int) -> None:
        self._request_queue = spec["request_queue"]
        self._response_queue = spec["response_queues"][reply_slot]
        self._reply_slot = int(reply_slot)
        self._timeout_sec = float(spec["timeout_sec"])
        self._config = spec["config"]
        # Actor identity is execution metadata only.  It lets timing reports
        # reconstruct the real parallel service lanes without making actor
        # count (a throughput knob) part of camera value provenance.
        self.actor_index = int(spec.get("actor_index", 0))
        self.actor_count = int(spec.get("actor_count", 1))
        self.config_fingerprint = str(
            spec.get("config_fingerprint")
            or evidence_config_fingerprint(self._config, self.topology)
        )
        self.team_status = "on" if self._config.team_classify else "off"
        self._input: shared_memory.SharedMemory | None = None
        self._output: shared_memory.SharedMemory | None = None
        self._input_capacity = 0
        self._output_capacity = 0
        self._counter = 0
        self._closed = False
        atexit.register(self.close)

    def _ensure_buffer(self, kind: str, needed: int) -> shared_memory.SharedMemory:
        attr = "_input" if kind == "input" else "_output"
        cap_attr = "_input_capacity" if kind == "input" else "_output_capacity"
        current = getattr(self, attr)
        capacity = int(getattr(self, cap_attr))
        if current is not None and capacity >= needed:
            return current
        if current is not None:
            current.close()
            try:
                current.unlink()
            except FileNotFoundError:
                pass
        created = shared_memory.SharedMemory(create=True, size=max(1, int(needed)))
        setattr(self, attr, created)
        setattr(self, cap_attr, max(1, int(needed)))
        return created

    def infer(
        self,
        frames_bgr: Sequence[np.ndarray],
        *,
        detections_per_frame: Sequence[Sequence[Mapping[str, Any]]] | None = None,
        classify_teams: bool = True,
        single_frame: bool = False,
        viewport: tuple[int, int, int, int] | None = None,
    ) -> EvidenceBatch:
        total_started = perf_counter()
        frames = list(frames_bgr)
        if not frames:
            return EvidenceBatch(
                [],
                [],
                {
                    "detect": 0.0,
                    "team": 0.0,
                    "seg": 0.0,
                    "actor_service": 0.0,
                    "queue_wait": 0.0,
                    "pack": 0.0,
                    "unpack": 0.0,
                    "roundtrip": 0.0,
                    "transport": 0.0,
                    "ipc_other": 0.0,
                },
                self.metadata(),
            )
        shape = frames[0].shape
        if any(frame.shape != shape or frame.dtype != np.uint8 for frame in frames):
            raise ValueError("evidence inference requires equally-sized uint8 BGR frames")
        if single_frame and len(frames) != 1:
            raise ValueError("single_frame evidence mode requires exactly one frame")
        if detections_per_frame is not None and len(detections_per_frame) != len(frames):
            raise ValueError("detections_per_frame must align with frames")

        input_shape = (len(frames), *shape)
        input_nbytes = int(np.prod(input_shape, dtype=np.int64))
        height, width = int(shape[0]), int(shape[1])
        output_nbytes = len(frames) * len(FEATURE_NAMES) * math.ceil(height * width / 8)
        input_shm = self._ensure_buffer("input", input_nbytes)
        output_shm = self._ensure_buffer("output", output_nbytes)
        target = np.ndarray(input_shape, dtype=np.uint8, buffer=input_shm.buf)
        for row, frame in enumerate(frames):
            target[row] = frame

        self._counter += 1
        request_id = f"{os.getpid()}-{self._counter}-{uuid.uuid4().hex[:8]}"
        request = {
            "op": "infer",
            "request_id": request_id,
            "reply_slot": self._reply_slot,
            "input_shm": input_shm.name,
            "input_shape": input_shape,
            "output_shm": output_shm.name,
            "output_capacity": self._output_capacity,
            "detections_per_frame": (
                [[dict(det) for det in frame_dets] for frame_dets in detections_per_frame]
                if detections_per_frame is not None
                else None
            ),
            "classify_teams": bool(classify_teams),
            "single_frame": bool(single_frame),
            "viewport": tuple(int(v) for v in viewport) if viewport is not None else None,
        }
        request["queued_at_ns"] = time.perf_counter_ns()
        try:
            self._request_queue.put(request, timeout=self._timeout_sec)
        except queue.Full as exc:
            raise EvidenceProviderError(
                f"shared evidence request queue remained full for {self._timeout_sec:.1f}s"
            ) from exc
        deadline = time.monotonic() + self._timeout_sec
        response = None
        while response is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EvidenceProviderError(
                    f"shared evidence actor did not answer {request_id} within {self._timeout_sec:.1f}s"
                )
            try:
                candidate = self._response_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise EvidenceProviderError(
                    f"shared evidence actor did not answer {request_id} within {self._timeout_sec:.1f}s"
                ) from exc
            if candidate.get("request_id") == request_id:
                response = candidate
        if response.get("status") != "ok":
            raise EvidenceProviderError(f"shared evidence request {request_id} failed: {response.get('error')}")
        unpack_started = perf_counter()
        predictions = _read_packed_predictions(response["predictions"], output_shm.buf)
        unpack_ms = (perf_counter() - unpack_started) * 1000.0
        timings = {str(k): float(v) for k, v in response["timings_ms"].items()}
        timings["unpack"] = unpack_ms
        timings["roundtrip"] = (perf_counter() - total_started) * 1000.0
        model_ms = sum(timings.get(name, 0.0) for name in ("detect", "team", "seg"))
        timings["transport"] = max(0.0, timings["roundtrip"] - model_ms)
        timings["ipc_other"] = max(
            0.0,
            timings["roundtrip"]
            - timings.get("queue_wait", 0.0)
            - timings.get("actor_service", model_ms + timings.get("pack", 0.0))
            - timings["unpack"],
        )
        return EvidenceBatch(predictions, response["detections"], timings, response["metadata"])

    def metadata(self) -> dict[str, Any]:
        return {
            "contract": EVIDENCE_PROVIDER_CONTRACT,
            "topology": self.topology,
            "config_fingerprint": self.config_fingerprint,
            "mask_dtype": "bool",
            "sub_batch": int(self._config.sub_batch),
            "team_status": self.team_status,
            "team_workers": int(self._config.team_workers),
            "team_backend": str(self._config.team_backend) if self._config.team_classify else "none",
            "mask_cleanup_workers": SHARED_MASK_CLEAN_WORKERS,
            "actor_index": self.actor_index,
            "actor_count": self.actor_count,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for shm in (self._input, self._output):
            if shm is None:
                continue
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


def claim_shared_evidence_client(spec: Mapping[str, Any]) -> SharedEvidenceProviderClient:
    """Claim one reply slot in a pool initializer (safe under ``spawn``)."""
    with spec["slot_lock"]:
        slot = int(spec["slot_counter"].value)
        spec["slot_counter"].value += 1
    slot %= len(spec["response_queues"])
    return SharedEvidenceProviderClient(spec, slot)


def claim_shared_evidence_pool_client(
    specs: Sequence[Mapping[str, Any]],
    actor_counter: Any,
    actor_lock: Any,
) -> SharedEvidenceProviderClient:
    """Pin one solver worker to a shared-evidence actor, round-robin.

    A worker stays on the selected actor for its lifetime.  This preserves the
    existing one-request/one-clip-chunk contract and its warm-start chain while
    allowing independent GPU evidence lanes to serve disjoint workers.
    """
    if not specs:
        raise ValueError("at least one shared evidence actor spec is required")
    with actor_lock:
        actor_index = int(actor_counter.value) % len(specs)
        actor_counter.value += 1
    return claim_shared_evidence_client(specs[actor_index])


class SharedEvidenceServer:
    """Parent-owned lifecycle wrapper for the single evidence actor."""

    def __init__(
        self,
        config: EvidenceProviderConfig,
        *,
        client_slots: int,
        mp_context,
        timeout_sec: float = 180.0,
    ) -> None:
        self.config = config
        self.timeout_sec = float(timeout_sec)
        self._ctx = mp_context
        self._request_queue = mp_context.Queue(maxsize=max(2, int(client_slots)))
        self._response_queues = [mp_context.Queue(maxsize=1) for _ in range(max(1, int(client_slots)))]
        self._ready_queue = mp_context.Queue(maxsize=1)
        self._slot_counter = mp_context.Value("i", 0)
        self._slot_lock = mp_context.Lock()
        self._process = mp_context.Process(
            target=_actor_main,
            args=(config, self._request_queue, self._response_queues, self._ready_queue),
            name="hockeyvision-camera-evidence",
        )
        self._started = False
        self.metadata: dict[str, Any] | None = None

    def start(self) -> None:
        if self._started:
            return
        self._process.start()
        try:
            ready = self._ready_queue.get(timeout=self.timeout_sec)
        except queue.Empty as exc:
            self.close()
            raise EvidenceProviderError(
                f"shared evidence actor did not initialize within {self.timeout_sec:.1f}s"
            ) from exc
        if ready.get("status") != "ready":
            self.close()
            raise EvidenceProviderError(f"shared evidence actor failed to initialize: {ready.get('error')}")
        self.metadata = dict(ready["metadata"])
        self._started = True

    def client_spec(self, *, actor_index: int = 0, actor_count: int = 1) -> dict[str, Any]:
        if not self._started:
            raise RuntimeError("start the shared evidence server before requesting clients")
        return {
            "config": self.config,
            "request_queue": self._request_queue,
            "response_queues": self._response_queues,
            "slot_counter": self._slot_counter,
            "slot_lock": self._slot_lock,
            "timeout_sec": self.timeout_sec,
            "config_fingerprint": str(self.metadata["config_fingerprint"]),
            "actor_index": int(actor_index),
            "actor_count": int(actor_count),
        }

    @property
    def is_alive(self) -> bool:
        return bool(self._process.is_alive())

    @property
    def pid(self) -> int | None:
        return self._process.pid

    def close(self) -> None:
        if self._process.is_alive():
            try:
                self._request_queue.put({"op": "shutdown"}, timeout=1.0)
            except queue.Full:
                pass
            self._process.join(timeout=5.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5.0)
        self._started = False

    def __enter__(self) -> "SharedEvidenceServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
