"""Production person boxes, with an explicit legacy YOLO rollback.

The RT-DETR code and checkpoint are Apache-2.0. No Ultralytics import is
required unless a caller explicitly selects a .pt model.
"""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

from deephockeyvision.detection.alternative_detectors import DetectorSpec, PersonDetector
from deephockeyvision.rink.provenance import sha256_file, source_sha256, stamp
from deephockeyvision.device import default_device

# PRODUCTION since 2026-11-22 : the RT-DETRv2-R50
# checkpoint of 2026-09-21 with its image
# processor on the GPU (detection/gpu_preprocess.py): 1.46x detection on a GTX 1080 Ti machine,
# boxes 99.5% IoU-matched, camera / identity / product inside real-box noise
# controls. "rtdetr_v2_r50" (CPU preprocessing) = rollback; its own name and
# provenance keep the stored caches it made valid for that rollback.
DEFAULT_PERSON_MODEL = "rtdetr_v2_r50_gpupre"
HOCKEY_RTDETR_MODEL = "rtdetr_v2_r50_hockey_v1"
_HOCKEY_RTDETR_DIR_ENV = "HOCKEYVISION_HOCKEY_RTDETR_DIR"
_DEFAULT_HOCKEY_RTDETR_REL = Path("data/production_models/person/rtdetr_v2_r50_hockey_v1")
RTDETR_CONFIDENCES = {"rtdetr_v2_r18": .5, "rtdetr_v2_r18_c25": .25, "rtdetr_v2_r18_c35": .35,
                      "rtdetr_v2_r50": .5, "rtdetr_v2_r50_gpupre": .5,
                      HOCKEY_RTDETR_MODEL: .5}
GPU_PREPROCESS_MODELS = {"rtdetr_v2_r50_gpupre": "rtdetr_v2_r50",
                         HOCKEY_RTDETR_MODEL: HOCKEY_RTDETR_MODEL}
RTDETR_REPO = "PekingU/rtdetr_v2_r18vd"
RTDETR_REVISION = "5650961749fa93567c0d46fc7f43ea4f9e914107"
RTDETR_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
RTDETR_SHA256 = {
    "config.json": "ed051ec77cb41c5d9d5e3af21a979b1e890599dfd68434d7636ff82ded4c1527",
    "preprocessor_config.json": "cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
    "model.safetensors": "d18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115",
}
RTDETR_R50 = {
    "repo": "PekingU/rtdetr_v2_r50vd",
    "revision": "282494075698cab9faa1096ae26856890030c817",
    "sha256": {
        "config.json": "d754c04c9a4c6d015d8393fa2dae4c63f4a9f0ba173c3d1a66e55cff59d8f060",
        "preprocessor_config.json": "cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
        "model.safetensors": "3331d977dbc0c7a6cdae9ec0b0b6ad156eb6720d65b7cf0fa710dcc541d88d71",
    },
}


def resolve_hockey_rtdetr_dir(model: str = HOCKEY_RTDETR_MODEL) -> Path:
    """Resolve the local checkpoint directory for an opt-in hockey-adapted RT-DETRv2 model."""
    override = os.environ.get(_HOCKEY_RTDETR_DIR_ENV)
    if override and override.strip():
        cand = Path(override.strip()).expanduser()
    else:
        repo_root = Path(__file__).resolve().parents[3]
        cand = repo_root / _DEFAULT_HOCKEY_RTDETR_REL
        if not cand.is_dir():
            cand = Path.cwd() / _DEFAULT_HOCKEY_RTDETR_REL
    missing = [name for name in RTDETR_FILES if not (cand / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Hockey RT-DETR checkpoint directory {cand} is missing required files: {missing} "
            f"(set {_HOCKEY_RTDETR_DIR_ENV} to override)"
        )
    return cand


def checkpoint_spec(model):
    model = GPU_PREPROCESS_MODELS.get(model, model)
    return (RTDETR_R50 if model == "rtdetr_v2_r50" else
            {"repo": RTDETR_REPO, "revision": RTDETR_REVISION, "sha256": RTDETR_SHA256})


def model_reference(model: str = DEFAULT_PERSON_MODEL) -> dict:
    if model == HOCKEY_RTDETR_MODEL:
        ckpt_dir = resolve_hockey_rtdetr_dir(model)
        from deephockeyvision.detection.gpu_preprocess import PREPROCESS

        reference = {
            "provider": "rtdetr_v2",
            "model": HOCKEY_RTDETR_MODEL,
            "base_repo": RTDETR_R50["repo"],
            "base_revision": RTDETR_R50["revision"],
            "checkpoint_sha256": sha256_file(ckpt_dir / "model.safetensors"),
            "config_sha256": sha256_file(ckpt_dir / "config.json"),
            "image_size": 640,
            "confidence": RTDETR_CONFIDENCES[model],
            "precision": "float32",
            "adapter_sha256": source_sha256(Path(__file__).with_name("alternative_detectors.py")),
            "preprocess": PREPROCESS,
            "preprocess_sha256": source_sha256(Path(__file__).with_name("gpu_preprocess.py")),
        }
        return stamp(reference)
    if model in RTDETR_CONFIDENCES:
        checkpoint = checkpoint_spec(model)
        reference = {"provider": "rtdetr_v2", "repo": checkpoint["repo"],
                     "revision": checkpoint["revision"], "image_size": 640,
                     "confidence": RTDETR_CONFIDENCES[model], "precision": "float32",
                     "adapter_sha256": source_sha256(Path(__file__).with_name("alternative_detectors.py"))}
        if model in GPU_PREPROCESS_MODELS:
            from deephockeyvision.detection.gpu_preprocess import PREPROCESS
            reference.update(preprocess=PREPROCESS,
                             preprocess_sha256=source_sha256(Path(__file__).with_name("gpu_preprocess.py")))
        return stamp(reference)
    path = Path(model)
    return stamp({"provider": "ultralytics", "model": model,
                  "sha256": sha256_file(path) if path.is_file() else None,
                  "image_size": 1280, "confidence": .25, "iou": .6})


@lru_cache(maxsize=4)
def resolve_checkpoint(cache_dir: str, model: str = "rtdetr_v2_r18") -> str:
    if model == HOCKEY_RTDETR_MODEL:
        return str(resolve_hockey_rtdetr_dir(model))
    from huggingface_hub import snapshot_download
    spec = checkpoint_spec(model)
    checkpoint = snapshot_download(spec["repo"], revision=spec["revision"],
                                   cache_dir=cache_dir, allow_patterns=list(RTDETR_FILES))
    for name, expected in spec["sha256"].items():
        if sha256_file(Path(checkpoint) / name) != expected:
            raise ValueError(f"RT-DETR checkpoint checksum mismatch: {name}")
    return checkpoint


def build_position_tables_on_cpu_for_mps() -> None:
    """Let RT-DETRv2 run on the Apple GPU (MPS), which has no float64.

    transformers builds the encoder's sinusoidal position table in float64 on
    the model's device. For an MPS device the wrapped builder computes the
    same table on the CPU and moves the float32 result over; for any other
    device it calls the original unchanged. Idempotent.
    """
    import torch
    from transformers.models.rt_detr_v2 import modeling_rt_detr_v2 as rt_detr

    original = rt_detr.build_2d_sinusoidal_position_embedding
    if getattr(original, "builds_on_cpu_for_mps", False):
        return

    def build(*args, device=None, dtype=torch.float32, **kwargs):
        if device is None or torch.device(device).type != "mps":
            return original(*args, device=device, dtype=dtype, **kwargs)
        return original(*args, device="cpu", dtype=dtype, **kwargs).to(device)

    build.builds_on_cpu_for_mps = True
    rt_detr.build_2d_sinusoidal_position_embedding = build


def unmap_person_boxes(
    boxes: list[dict],
    viewport_native: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
) -> list[dict]:
    """Shift viewport-cropped XYXY boxes back into full-frame native coordinates."""
    x0, y0, _x1, _y1 = (float(v) for v in viewport_native)
    fw, fh = float(full_w), float(full_h)
    out: list[dict] = []
    for det in boxes:
        bx1, by1, bx2, by2 = (float(v) for v in det["bbox"])
        ux1 = max(0.0, min(fw, bx1 + x0))
        uy1 = max(0.0, min(fh, by1 + y0))
        ux2 = max(0.0, min(fw, bx2 + x0))
        uy2 = max(0.0, min(fh, by2 + y0))
        if ux2 > ux1 and uy2 > uy1:
            out.append({**det, "bbox": [ux1, uy1, ux2, uy2]})
    return out


class ProductionPersonDetector:
    """Lazy loading also makes an all-cached resume independent of CUDA."""
    def __init__(self, model=DEFAULT_PERSON_MODEL, *, model_cache_dir=None, device=None):
        device = device or default_device()
        self.name = str(model)
        self.cache_dir = Path(model_cache_dir or Path.home() / ".cache/hockeyvision/person")
        self.device = device
        self.reference = model_reference(self.name)
        self._detector = None

    def _ensure_loaded(self):
        if self._detector is not None:
            return self._detector
        if self.name in RTDETR_CONFIDENCES:
            if str(self.device).startswith("mps"):
                build_position_tables_on_cpu_for_mps()
            checkpoint = (
                str(resolve_hockey_rtdetr_dir(self.name))
                if self.name == HOCKEY_RTDETR_MODEL
                else resolve_checkpoint(str(self.cache_dir / "huggingface"), self.name)
            )
            spec = DetectorSpec("rtdetr_v2", checkpoint, 640, RTDETR_CONFIDENCES[self.name])
            if self.name in GPU_PREPROCESS_MODELS:
                from deephockeyvision.detection.gpu_preprocess import GpuPreprocessPersonDetector
                self._detector = GpuPreprocessPersonDetector(spec, self.device)
            else:
                self._detector = PersonDetector(spec, self.device)
            if self.name == HOCKEY_RTDETR_MODEL:
                import torch
                # Weights may be stored on disk as fp16 safetensors (<= 90 MB); always execute
                # in float32 compute so Pascal SM < 7.0 (GTX 1080 Ti) never hits fp16 slowdown.
                if any(p.dtype != torch.float32 for p in self._detector.model.parameters()):
                    self._detector.model.float()
        else:
            from deephockeyvision.detection.yolo_person_detector import _load_yolo_model
            # Preserve the existing explicit-rollback loader and cache.
            self._detector = _load_yolo_model(self.name, model_cache_dir=self.cache_dir)
        return self._detector

    def predict_people(self, frames):
        det = self._ensure_loaded()
        if isinstance(det, PersonDetector):
            # Match the validated batch-8 recipe even when identity requests 48.
            out = []
            for start in range(0, len(frames), 8):
                out.extend(det.predict(frames[start:start + 8]))
            return out
        return predict_people(det, frames, self.device)

    def predict_people_with_low_conf(
        self,
        frames,
        *,
        low_conf_threshold: float = 0.25,
    ) -> tuple[list[list[dict]], list[list[dict]]]:
        """Single-pass RT-DETR inference returning ``(primary_boxes, low_conf_boxes)``.

        Primary boxes (``conf >= spec.confidence``) match :meth:`predict_people`
        bit-identically without editing SHA-pinned ``alternative_detectors.py``
        or ``gpu_preprocess.py``; ``low_conf_boxes`` hold ``[low_conf_threshold,
        spec.confidence)`` candidates from the exact same 300-query forward pass.
        """
        if not frames:
            return [], []
        det = self._ensure_loaded()
        if not isinstance(det, PersonDetector) or det.spec.provider != "rtdetr_v2":
            primary = self.predict_people(frames)
            return primary, [[] for _ in primary]

        import cv2
        import torch
        from deephockeyvision.detection.alternative_detectors import validate_boxes

        hi_thr = float(det.spec.confidence)
        lo_thr = min(float(low_conf_threshold), hi_thr)
        primary_all: list[list[dict]] = []
        low_all: list[list[dict]] = []
        with torch.inference_mode():
            for start in range(0, len(frames), 8):
                batch = frames[start:start + 8]
                if hasattr(det, "inputs"):
                    inputs = det.inputs(batch)
                else:
                    inputs = det.processor(
                        images=[cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in batch],
                        size={"height": det.spec.image_size, "width": det.spec.image_size},
                        return_tensors="pt",
                    ).to(det.device)
                det.input_shapes.add(tuple(inputs["pixel_values"].shape[1:]))
                outputs = det.model(**inputs)
                sizes = torch.tensor([f.shape[:2] for f in batch], device=det.device)
                preds = det.processor.post_process_object_detection(
                    outputs, threshold=lo_thr, target_sizes=sizes
                )
                for pred, frame in zip(preds, batch, strict=True):
                    use = pred["labels"] == det.person_id
                    boxes_np = pred["boxes"][use].cpu().numpy()
                    scores_np = pred["scores"][use].cpu().numpy()
                    all_boxes = validate_boxes(boxes_np, scores_np, frame.shape)
                    primary_all.append([b for b in all_boxes if b["conf"] >= hi_thr])
                    low_all.append([b for b in all_boxes if lo_thr <= b["conf"] < hi_thr])
        return primary_all, low_all


def load_person_detector(model=DEFAULT_PERSON_MODEL, *, model_cache_dir=None, device=None):
    device = device or default_device()
    return ProductionPersonDetector(model, model_cache_dir=model_cache_dir, device=device)


def predict_people(detector, frames, device=None):
    """Neutral box contract; the compatibility branch is for explicit YOLO runs."""
    device = device or default_device()
    if hasattr(detector, "predict_people"):
        if isinstance(detector, ProductionPersonDetector) and detector._detector is None and device:
            detector.device = device
        return detector.predict_people(frames)
    predictions = detector.predict(source=frames, conf=.25, iou=.6, imgsz=1280,
                                   classes=[0], device=device, verbose=False)
    return [[{"bbox": [float(v) for v in box.xyxy[0].tolist()],
              "conf": float(box.conf[0].item()) if box.conf is not None else None}
             for box in (getattr(pred, "boxes", None) or [])] for pred in predictions]
