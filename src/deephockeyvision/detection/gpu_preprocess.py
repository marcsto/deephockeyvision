"""Production (since 2026-11-22): RT-DETR person boxes with the published
image processor run on the GPU.

The production adapter (``alternative_detectors.PersonDetector``) hands the
processor numpy frames, so its torchvision resize to 640x640 runs on the CPU:
203 ms per 8-frame 1080p batch against 61 ms for the model on the GPU (measured on a
GTX 1080 Ti machine, 2026-11-19). Person detection is therefore CPU-bound on both
machines. This class runs the same processor, same settings, on CUDA tensors.
Outputs differ only by floating-point effects of the GPU resize, so it is a
separate detector name (``rtdetr_v2_r50_gpupre``) with its own provenance:
promoting it made products of the CPU-preprocessing ``rtdetr_v2_r50`` (the
rollback) STALE without touching their caches.

It lives in its own file on purpose: the production detector reference hashes
``alternative_detectors.py``, so editing that file would mark every stored
detection cache stale, including those of runs in flight.
"""
from __future__ import annotations

import numpy as np
import torch

from deephockeyvision.detection.alternative_detectors import PersonDetector, validate_boxes

PREPROCESS = "torchvision_gpu_v1"


class GpuPreprocessPersonDetector(PersonDetector):
    """RT-DETR only; frames in one call share a size (they come from one video)."""

    @torch.inference_mode()
    def predict(self, frames: list[np.ndarray]) -> list[list[dict]]:
        if not frames:
            return []
        if self.spec.provider != "rtdetr_v2":
            raise ValueError("GPU preprocessing is implemented for RT-DETR only")
        s = self.spec
        inputs = self.inputs(frames)
        self.input_shapes.add(tuple(inputs["pixel_values"].shape[1:]))
        outputs = self.model(**inputs)
        sizes = torch.tensor([f.shape[:2] for f in frames], device=self.device)
        preds = self.processor.post_process_object_detection(outputs, threshold=s.confidence, target_sizes=sizes)
        out = []
        for pred, frame in zip(preds, frames, strict=True):
            use = pred["labels"] == self.person_id
            out.append(validate_boxes(pred["boxes"][use].cpu().numpy(), pred["scores"][use].cpu().numpy(),
                                      frame.shape))
        return out

    def inputs(self, frames: list[np.ndarray]):
        """The processor's model inputs for one batch of frames, on the device."""
        s = self.spec
        # BGR HxWx3 uint8 -> RGB 3xHxW on the device; the processor then resizes and rescales there.
        batch = torch.from_numpy(np.stack(frames)).to(self.device, non_blocking=True)
        images = list(batch.flip(-1).permute(0, 3, 1, 2))
        if batch.device.type == "mps":
            # On an Apple GPU the resize misreads an image that is a view into
            # the middle of the batch: every image after the first came out
            # wrong (measured on torch 2.12). Give each image its own memory
            # there. Other devices run exactly as before.
            images = [image.contiguous() for image in images]
        return self.processor(
            images=images, size={"height": s.image_size, "width": s.image_size},
            return_tensors="pt", device=self.device,
        ).to(self.device)

    def metadata(self) -> dict:
        return {**super().metadata(), "preprocess": PREPROCESS}
