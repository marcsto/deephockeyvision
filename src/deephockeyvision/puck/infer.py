"""Full-frame puck_net inference (speed-optimised).

The net is fully convolutional: production runs it on whole frames
(1280×720, padded to a /16 multiple), not crops. Consumes ``n_frames``
consecutive BGR frames centred on the query frame and returns top-K peaks
(full-resolution u, v, score) — the §6 export contract (the tracker
chooses; never argmax).

Transport is uint8 all the way to the device: a 9-channel
1280×720 stack is 8.3 MB as uint8 against 33 MB as float32, and the
normalise/pad/layout work costs a few GPU microseconds instead of a CPU
pass competing with decode for cores. Channel order and pad semantics are
what the float32-on-CPU path produced — see :func:`preprocess_uint8`.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from deephockeyvision.puck.model import (
    PuckNet,
    PuckNetConfig,
    decode_peaks,
    peak_tensors,
    peaks_from_tensors,
)
from deephockeyvision.puck.score_calibration_apply import CHECKPOINT_KEY, ScoreCalibration, calibrate_peaks
from deephockeyvision.video.clip_reader import PREPROC_VERSION
from deephockeyvision.device import default_device

# Promoted 2026-12-13 (Tier A auto-promote, shared across production_game_run
# and production_goal_run): hardware-aware AMP + fast Stage 4 puck inference
# (HOCKEYVISION_FAST_PUCK_INFER=0 rolls back bit-identically).
DEFAULT_FAST_PUCK_INFER = True
_FAST_PUCK_INFER_ENV = "HOCKEYVISION_FAST_PUCK_INFER"

__all__ = [
    "PuckInferencer",
    "PinnedStackRing",
    "preprocess_uint8",
    "PREPROC_VERSION",
    "DEFAULT_FAST_PUCK_INFER",
    "fast_puck_infer_enabled",
    "select_puck_autocast",
]


def fast_puck_infer_enabled(explicit: bool | None = None) -> bool:
    """Resolve fast Stage 4 puck inference mode (explicit > env > default)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_PUCK_INFER_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_PUCK_INFER)


def select_puck_autocast(
    device: str | torch.device,
    *,
    use_amp: bool = True,
    fast: bool | None = None,
) -> tuple[str, torch.dtype, bool]:
    """Select ``(device_type, dtype, enabled)`` for ``torch.amp.autocast``.

    - Legacy (``fast=False``): ``("cuda", float16, use_amp and dev_type == "cuda")``.
    - Fast CUDA SM >= 7.0 (Volta/Turing/Ampere/Ada/Blackwell): ``float16`` (bit-identical to legacy).
    - Fast CUDA SM < 7.0 (Pascal GTX 1080 Ti): fp32 disabled (avoids 1/64 fp16 throughput cliff).
    - Fast Apple Silicon ``mps``: ``float16`` (avoids 100% fp32 execution on Mac).
    - CPU or ``use_amp=False``: disabled.
    """
    dev_type = str(device).split(":")[0]
    if not use_amp or dev_type == "cpu":
        return "cpu", torch.float32, False
    if not fast_puck_infer_enabled(fast):
        if dev_type == "cuda":
            return "cuda", torch.float16, True
        return dev_type, torch.float32, False
    if dev_type == "mps":
        return "mps", torch.float16, True
    if dev_type == "cuda":
        try:
            major, _minor = torch.cuda.get_device_capability(torch.device(device))
            if major >= 7:
                return "cuda", torch.float16, True
            return "cuda", torch.float32, False
        except Exception:  # noqa: BLE001
            return "cuda", torch.float32, False
    return dev_type, torch.float32, False


def preprocess_uint8(batch: torch.Tensor) -> torch.Tensor:
    """(B, n_frames, H, W, 3) uint8 BGR → (B, 3n, H_pad, W_pad) float, channels_last.

    Channel order is ``[B0,G0,R0, B1,G1,R1, ...]`` — identical to the
    ``np.concatenate(frames, axis=2)`` the CPU path used, which is what the
    net was trained on. Normalisation happens before padding so the pad
    value stays 0.0 in normalised space, again matching the old path.

    Dividing on device is not bit-identical to dividing on CPU: CUDA lowers
    ``/255`` to a reciprocal multiply, which is 1 ULP off correctly-rounded
    for 126 of the 256 possible byte values. Measured on the v6 checkpoint
    (2026-07-18), that difference does not survive the fp16 autocast — peaks
    were bit-identical to the old path at matched batch size, so the parity
    gate holds the batch size fixed and demands exact equality.
    Changing batch size *does* move scores (~1e-4) via cuDNN kernel choice,
    equally for the old path, so batching is gated separately.
    """
    if batch.dim() != 5 or batch.shape[-1] != 3:
        raise ValueError(f"expected (B, n_frames, H, W, 3) uint8, got {tuple(batch.shape)}")
    b, n, h, w, _ = batch.shape
    # (B,n,H,W,3) -> (B,H,W,n,3) -> (B,H,W,3n): one coalescing copy on device.
    # The trailing permute is then a free view whose strides ARE channels_last.
    x = batch.permute(0, 2, 3, 1, 4).reshape(b, h, w, n * 3).permute(0, 3, 1, 2)
    x = x.float().div_(255.0).to(memory_format=torch.channels_last)
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    return x


class PinnedStackRing:
    """Recycled pinned staging buffers for (B, n, H, W, 3) uint8 batches.

    A single pinned buffer plus ``non_blocking=True`` is a correctness bug:
    the CPU would refill it while its copy is still in flight. Rotating over
    a few slots, each gated on an event recorded immediately after its own
    copy, lets the CPU assemble batch N+1 while the GPU works on batch N —
    which is where most of the transfer win comes from.
    """

    def __init__(self, batch: int, n_frames: int, height: int, width: int,
                 *, device: str | None = None, slots: int = 3) -> None:
        device = device or default_device()
        self.device = device
        self.shape = (batch, n_frames, height, width, 3)
        self._buffers = [torch.empty(self.shape, dtype=torch.uint8).pin_memory()
                         for _ in range(max(2, slots))]
        self._events = [torch.cuda.Event() for _ in self._buffers]
        for ev in self._events:
            ev.record()
        self._i = 0

    def acquire(self) -> tuple[int, torch.Tensor]:
        """Next slot, once its previous copy has drained."""
        i = self._i
        self._i = (i + 1) % len(self._buffers)
        self._events[i].synchronize()
        return i, self._buffers[i]

    def buffer_numpy(self, slot: int) -> np.ndarray:
        """Zero-copy numpy view of a slot, for ``np.copyto`` frame writes."""
        return self._buffers[slot].numpy()

    def upload(self, slot: int, count: int) -> torch.Tensor:
        """Async H2D of the first ``count`` rows; records the slot's event."""
        gpu = self._buffers[slot][:count].to(self.device, non_blocking=True)
        self._events[slot].record()
        return gpu


class PuckInferencer:
    def __init__(
        self,
        net: torch.nn.Module,
        cfg,
        device: str | None = None,
        *,
        use_amp: bool = True,
        fast: bool | None = None,
    ) -> None:
        device = device or default_device()
        self.net = net.to(device).eval()
        if device == "cuda":
            self.net = self.net.to(memory_format=torch.channels_last)
        self.cfg = cfg
        self.device = device
        # Preserve exact fingerprint()["amp"] contract across existing games (zero staleness);
        # hardware-aware precision for MPS / Pascal SM < 7.0 is routed via select_puck_autocast.
        self.use_amp = use_amp and device == "cuda"
        self._requested_use_amp = bool(use_amp)
        self._amp_device, self._amp_dtype, self._amp_enabled = select_puck_autocast(
            device, use_amp=bool(use_amp), fast=fast
        )
        self.checkpoint: str | None = None
        self._ckpt_sha: str | None = None
        # Optional monotone map from this checkpoint's scores to the units the
        # tracker constants were tuned in (puck.score_calibration). None for
        # every checkpoint that does not carry one, which leaves decoding
        # bit-identical.
        self.score_calibration = None

    @classmethod
    def load(cls, checkpoint: str | Path, device: str | None = None, **kwargs) -> "PuckInferencer":
        device = device or default_device()
        from deephockeyvision.model_io import load_checkpoint
        ckpt = load_checkpoint(checkpoint, map_location=device)
        architecture = ckpt.get("architecture")
        if architecture is None:
            cfg = PuckNetConfig(**ckpt["config"])
            net = PuckNet(cfg)
            net.load_state_dict(ckpt["model"])
        else:
            from deephockeyvision.puck.temporal_residual import (
                TEMPORAL_RESIDUAL_ARCHITECTURE,
                load_temporal_residual_checkpoint,
            )
            from deephockeyvision.puck.temporal_heatmap import (
                TEMPORAL_HEATMAP_ARCHITECTURE,
                load_temporal_heatmap_checkpoint,
            )

            if architecture == TEMPORAL_RESIDUAL_ARCHITECTURE:
                net, cfg = load_temporal_residual_checkpoint(ckpt)
            elif architecture == TEMPORAL_HEATMAP_ARCHITECTURE:
                net, cfg = load_temporal_heatmap_checkpoint(ckpt)
            else:
                raise ValueError(f"unsupported puck checkpoint architecture {architecture!r}")
        inst = cls(net, cfg, device, **kwargs)
        inst.checkpoint = str(checkpoint)  # provenance for candidate payloads etc.
        if ckpt.get(CHECKPOINT_KEY) is not None:
            inst.score_calibration = ScoreCalibration.from_payload(ckpt[CHECKPOINT_KEY])
        return inst

    @property
    def n_frames(self) -> int:
        return self.cfg.n_frames

    @property
    def temporal_offsets(self) -> tuple[int, ...]:
        """Native-frame offsets, in input-channel order, required by the checkpoint."""
        return self.cfg.resolved_temporal_offsets

    def checkpoint_sha256(self) -> str | None:
        """Weight-file digest — the fingerprint that makes a corpus auditable.
        A release copy reports its original's digest (same weights)."""
        if self._ckpt_sha is None and self.checkpoint and Path(self.checkpoint).exists():
            from deephockeyvision.model_registry import original_sha256

            h = hashlib.sha256()
            with open(self.checkpoint, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            self._ckpt_sha = original_sha256(h.hexdigest())
        return self._ckpt_sha

    def fingerprint(self) -> dict:
        """Identity of everything that can move a score, for the run manifest."""
        fingerprint = {
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256(),
            "architecture": getattr(self.cfg, "architecture", "puck_net_v1"),
            "preproc_version": PREPROC_VERSION,
            "n_frames": self.n_frames,
            "temporal_offsets": list(self.temporal_offsets),
            "amp": bool(self.use_amp),
        }
        # Only present when a map is active: adding a null key would change the
        # fingerprint of every existing uncalibrated corpus and mark it stale.
        if self.score_calibration is not None:
            fingerprint["score_calibration"] = self.score_calibration.digest()
        return fingerprint

    @torch.no_grad()
    def forward_uint8(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        """Enqueue the net on a (B, n_frames, H, W, 3) uint8 batch. Does NOT sync.

        Split out from :meth:`infer_uint8` so a caller can assemble the next
        batch on the CPU while this one runs: peak decoding is what forces
        the sync, so deferring it by one batch overlaps the two. Measured on
        20 clips, assembly and GPU work were 7.8 s and 10.5 s of a 22.9 s
        wall — strictly alternating.
        """
        if batch.device.type != torch.device(self.device).type:  # CPU or pinned batch, GPU net
            batch = batch.to(self.device, non_blocking=batch.is_pinned())
        x = preprocess_uint8(batch)
        if self._amp_enabled:
            with torch.amp.autocast(self._amp_device, dtype=self._amp_dtype):
                return self.net(x)
        return self.net(x)

    @torch.no_grad()
    def submit_peaks(self, pred: dict[str, torch.Tensor], *, k: int = 5,
                     min_separation: int = 4) -> dict:
        """Enqueue peak extraction + readback; returns a handle for :meth:`collect_peaks`.

        The readback is timed by its own event, so waiting on it does not wait
        for whatever was queued afterwards. Calling ``.cpu()`` instead would:
        the copy is enqueued behind the next batch's forward pass, which is
        why simply deferring ``decode_peaks`` by one batch bought nothing.
        """
        scores, idx, duv, w = peak_tensors(pred["heatmap"].float(), pred["offset"].float(),
                                           k=k, min_separation=min_separation)
        host = {
            "scores": torch.empty_like(scores, device="cpu", pin_memory=True),
            "idx": torch.empty_like(idx, device="cpu", pin_memory=True),
            "duv": torch.empty_like(duv, device="cpu", pin_memory=True),
        }
        host["scores"].copy_(scores, non_blocking=True)
        host["idx"].copy_(idx, non_blocking=True)
        host["duv"].copy_(duv, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        return {**host, "event": event, "width": w}

    def collect_peaks(self, handle: dict, *, height: int, width: int) -> list[list[dict]]:
        """Wait for a submitted readback and build the peak dicts."""
        handle["event"].synchronize()
        peaks = peaks_from_tensors(handle["scores"], handle["idx"], handle["duv"],
                                   handle["width"])
        peaks = [[r for r in rows if r["u"] < width and r["v"] < height] for rows in peaks]
        return calibrate_peaks(peaks, self.score_calibration)

    @torch.no_grad()
    def finish_peaks(self, pred: dict[str, torch.Tensor], *, height: int, width: int,
                     k: int = 5, min_separation: int = 4) -> list[list[dict]]:
        """Decode peaks from a queued forward pass. Syncs on that batch."""
        peaks = decode_peaks(pred["heatmap"].float(), pred["offset"].float(),
                             k=k, min_separation=min_separation)
        peaks = [[r for r in rows if r["u"] < width and r["v"] < height] for rows in peaks]
        return calibrate_peaks(peaks, self.score_calibration)

    @torch.no_grad()
    def infer_uint8(self, batch: torch.Tensor, *, height: int, width: int, k: int = 5,
                    min_separation: int = 4) -> list[list[dict]]:
        """Peaks for a preassembled (B, n_frames, H, W, 3) uint8 batch.

        Accepts an already-uploaded device tensor or a CPU/pinned one.
        ``height``/``width`` are the *unpadded* frame size, used to drop
        peaks that landed in the pad region.
        """
        pred = self.forward_uint8(batch)
        return self.finish_peaks(pred, height=height, width=width, k=k,
                                 min_separation=min_separation)

    @torch.no_grad()
    def infer(self, stacks: list[list[np.ndarray]], *, k: int = 5, min_separation: int = 4,
              batch_size: int = 8) -> list[list[dict]]:
        """Peaks per stack; each stack is n_frames consecutive full BGR frames."""
        out: list[list[dict]] = []
        for start in range(0, len(stacks), batch_size):
            chunk = stacks[start : start + batch_size]
            h, w = chunk[0][0].shape[:2]
            arr = np.stack([np.stack(frames) for frames in chunk])  # B,n,H,W,3
            out.extend(self.infer_uint8(torch.from_numpy(arr), height=h, width=w,
                                        k=k, min_separation=min_separation))
        return out
