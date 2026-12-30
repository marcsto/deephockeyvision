"""Single-pass fused ``prior_inferred`` + ``occupancy_inferred`` sidecar runner.

Both sidecar stages consume the same immutable puck tracks, candidate caches,
smoothed cameras, and ``occlusion_prior_v2b`` scene model. Running them as two
separate passes decodes the source video twice and evaluates ``v2b`` twice over
overlapping frames (on full-game active-play segments, 100% of occupancy hop
frames are already a subset of the prior-inferred silent lattice).

This module runs ONE video decode pass (reusing one ``cv2.VideoCapture`` across
segments of the same source video and skipping unwanted frames via
``cap.grab()``), pipelines decode/resize/coordinate preparation on background
threads, normalizes and masks on-device, and executes ONE ``v2b`` forward
pass over the union of needed frames to emit both ``prior_inferred`` and
``occupancy_inferred`` outputs with exact schema and provenance parity.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from deephockeyvision.device import default_device
from deephockeyvision.puck import occupancy_inferred_pass as _occ
from deephockeyvision.puck import prior_inferred_pass as _pip
from deephockeyvision.puck.occlusion_prior_model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_model,
    cell_centre_uv,
    compute_ice_coord_channels,
)
from deephockeyvision.puck.occupancy_smoother import (
    BOARD_HEIGHT_IN,
    OccupancyConfig,
    RinkGrid,
    sightline_clearance_in,
)
from deephockeyvision.puck.selector_features import (
    build_proposals,
    check_manifest,
    coast_from_history,
    featurize_frame,
    manifest as feature_manifest,
)

# Promoted 2026-12-12 (Tier A auto-promote); HOCKEYVISION_FAST_SIDECAR_VIDEO=0 rolls back.
DEFAULT_FAST_VIDEO_READ = True
_FAST_VIDEO_ENV = "HOCKEYVISION_FAST_SIDECAR_VIDEO"
_V2B_BATCH_SIZE = 24


def fast_video_read_enabled(explicit: bool | None = None) -> bool:
    """Resolve fast video-read mode (explicit arg > env var > module default)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_FAST_VIDEO_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_FAST_VIDEO_READ)


def open_video_capture(video_path: str | Path, *, fast_read: bool = False) -> cv2.VideoCapture:
    """Open ``video_path``, passing multi-thread FFmpeg hint when ``fast_read``."""
    path_str = str(video_path)
    if fast_read and hasattr(cv2, "CAP_FFMPEG") and hasattr(cv2, "CAP_PROP_N_THREADS"):
        n_threads = min(8, max(2, os.cpu_count() or 4))
        try:
            cap = cv2.VideoCapture(path_str, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, n_threads])
            if cap.isOpened():
                return cap
            cap.release()
        except Exception:  # noqa: BLE001 — fall back to default constructor
            pass
    return cv2.VideoCapture(path_str)


class SharedVideoCapturePool:
    """Keep a single ``cv2.VideoCapture`` open across consecutive clips of one video."""

    def __init__(self, *, fast_read: bool = False) -> None:
        self.fast_read = bool(fast_read)
        self._path: str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._fps: float | None = None
        self._size: tuple[int, int] | None = None

    def get(self, video_path: str | Path) -> cv2.VideoCapture:
        resolved = str(Path(video_path))
        if self._cap is not None and self._path == resolved and self._cap.isOpened():
            return self._cap
        self.close()
        cap = open_video_capture(resolved, fast_read=self.fast_read)
        self._path = resolved
        self._cap = cap
        self._fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 59.94
        self._size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280,
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720,
        )
        return cap

    def fps(self, video_path: str | Path) -> float:
        self.get(video_path)
        assert self._fps is not None
        return self._fps

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self._path = None
        self._fps = None
        self._size = None

    def __enter__(self) -> "SharedVideoCapturePool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def read_selected_frames(
    cap: cv2.VideoCapture,
    want: list[int],
    *,
    width: int,
    height: int,
    fast_read: bool = True,
) -> dict[int, np.ndarray]:
    """Decode only ``want`` frames at ``(width, height)`` BGR uint8.

    When ``fast_read`` is enabled, unwanted frames inside ``[want[0], want[-1]]``
    advance with ``cap.grab()`` (skipping YUV->BGR conversion and array allocation),
    and ``cap.retrieve()`` runs solely on requested frames.
    """
    if not want:
        return {}
    sorted_want = sorted(set(want))
    cap.set(cv2.CAP_PROP_POS_FRAMES, sorted_want[0])
    pos = sorted_want[0]
    remaining = set(sorted_want)
    last = sorted_want[-1]
    out: dict[int, np.ndarray] = {}
    while remaining and pos <= last:
        if fast_read:
            if not cap.grab():
                break
            if pos in remaining:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                out[pos] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                remaining.discard(pos)
        else:
            ok, frame = cap.read()
            if not ok:
                break
            if pos in remaining:
                out[pos] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                remaining.discard(pos)
        pos += 1
    return out


def iter_selected_frames_pipelined(
    cap: cv2.VideoCapture,
    want: list[int],
    *,
    cameras,
    nat_w: int,
    nat_h: int,
    width: int,
    height: int,
    pix_h: np.ndarray,
    grid_w: int,
    grid_h: int,
    fast_read: bool = True,
    batch_size: int = _V2B_BATCH_SIZE,
    prefetch: int = 3,
    vp_nat: tuple[int, int, int, int] | None = None,
    vp_affine_nat: np.ndarray | None = None,
):
    """Yield prepared ``(bgr_u8_batch, coords_f32_batch, keep_f32_batch, meta_batch)``
    from a bounded background producer thread while the caller runs GPU forward.

    ``meta_batch`` carries ``(frame_index, cam, h_i2r_3x3_f64)`` for each item.
    """
    if not want:
        return
    sorted_want = sorted(set(want))
    # Pre-filter frames that have a valid camera before touching the decoder.
    cam_by_fi: dict[int, tuple[object, np.ndarray]] = {}
    decode_want: list[int] = []
    for fi in sorted_want:
        cam = cameras.camera_at_frame(fi, nat_w, nat_h)
        if cam is not None:
            cam_by_fi[fi] = (cam, np.asarray(cam.h_image_to_rink, dtype=np.float32).reshape(9))
            decode_want.append(fi)
    if not decode_want:
        return

    out_q: queue.Queue = queue.Queue(maxsize=max(1, prefetch))
    stop = threading.Event()

    def _put(item) -> bool:
        while not stop.is_set():
            try:
                out_q.put(item, timeout=0.25)
                return True
            except queue.Full:
                continue
        return False

    def _prep_one(fi: int, frame_bgr: np.ndarray):
        cam, h_i2r = cam_by_fi[fi]
        src = frame_bgr
        h_use = h_i2r
        if vp_nat is not None and vp_affine_nat is not None:
            x0, y0, x1, y1 = vp_nat
            src = frame_bgr[y0:y1, x0:x1]
            h_f64 = h_i2r.reshape(3, 3).astype(np.float64) @ vp_affine_nat
            h_f64 = h_f64 / h_f64[2, 2]
            h_use = h_f64.astype(np.float32).reshape(9)
        else:
            h_f64 = h_i2r.reshape(3, 3).astype(np.float64)
        small = cv2.resize(src, (width, height), interpolation=cv2.INTER_AREA)
        coords, keep = compute_ice_coord_channels(h_use, pix_h, width, height, grid_w, grid_h)
        return fi, small, coords, keep, cam, h_f64

    def _producer() -> None:
        from deephockeyvision.puck.infer import fast_puck_infer_enabled

        fast_puck = fast_puck_infer_enabled()
        pool = ThreadPoolExecutor(max_workers=4 if fast_puck else 2, thread_name_prefix="v2b-prep")
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, decode_want[0])
            pos = decode_want[0]
            want_idx = 0
            n_want = len(decode_want)
            remaining = set(decode_want)
            last = decode_want[-1]
            pending_futs = []

            def _flush_futs() -> bool:
                if not pending_futs:
                    return True
                bgr_list = []
                coords_list = []
                keep_list = []
                meta_list = []
                for fut in pending_futs:
                    fi, small, coords, keep, cam, h_f64 = fut.result()
                    bgr_list.append(small)
                    coords_list.append(coords)
                    keep_list.append(keep)
                    meta_list.append((fi, cam, h_f64))
                pending_futs.clear()
                return _put(
                    (
                        "batch",
                        np.stack(bgr_list),
                        np.stack(coords_list),
                        np.stack(keep_list),
                        meta_list,
                    )
                )

            while remaining and pos <= last and not stop.is_set():
                if fast_puck and fast_read:
                    while want_idx < n_want and decode_want[want_idx] < pos:
                        want_idx += 1
                    if want_idx >= n_want:
                        break
                    next_target = decode_want[want_idx]
                    if next_target - pos > 180:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(next_target))
                        actual_pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                        if actual_pos == next_target:
                            pos = next_target
                        else:
                            # Seek landed elsewhere; resume cleanly from actual position.
                            cap.set(cv2.CAP_PROP_POS_FRAMES, float(pos))
                if fast_read:
                    if not cap.grab():
                        break
                    if pos in remaining:
                        ok, frame = cap.retrieve()
                        if not ok:
                            break
                        remaining.discard(pos)
                        pending_futs.append(pool.submit(_prep_one, pos, frame))
                        if len(pending_futs) >= batch_size:
                            if not _flush_futs():
                                return
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if pos in remaining:
                        remaining.discard(pos)
                        pending_futs.append(pool.submit(_prep_one, pos, frame))
                        if len(pending_futs) >= batch_size:
                            if not _flush_futs():
                                return
                pos += 1
            if not stop.is_set():
                _flush_futs()
                _put(("done",))
        except BaseException as exc:  # noqa: BLE001
            _put(("error", exc))
        finally:
            pool.shutdown(wait=True)

    worker = threading.Thread(target=_producer, name="v2b-decode", daemon=True)
    worker.start()
    try:
        while True:
            msg = out_q.get()
            kind = msg[0]
            if kind == "done":
                break
            if kind == "error":
                raise msg[1]
            yield msg[1], msg[2], msg[3], msg[4]
    finally:
        stop.set()
        worker.join(timeout=5.0)


class FusedSceneRunner:
    """Single ``v2b`` model producing BOTH prior-inferred modes and occupancy evidence."""

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        device = device or default_device()
        import torch
        from deephockeyvision.model_io import load_checkpoint

        self.torch = torch
        self.device = device
        self.model = build_model(backbone="resnet50", pretrained=False)
        ck = load_checkpoint(str(checkpoint), map_location="cpu")
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.checkpoint_step = ck.get("step")
        self._mean = torch.as_tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.as_tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def _build_device_input(
        self,
        bgr_u8: np.ndarray,
        coords_f32: np.ndarray,
        keep_f32: np.ndarray,
    ):
        """Assemble the 5-channel fp32 input tensor on-device (matches CPU math)."""
        torch = self.torch
        # BGR uint8 (B, H, W, 3) -> RGB float32 (B, 3, H, W)
        img = torch.from_numpy(bgr_u8).to(self.device)
        img = img.flip(-1).permute(0, 3, 1, 2).float() / 255.0
        img = (img - self._mean) / self._std
        keep = torch.from_numpy(keep_f32).to(self.device).unsqueeze(1)
        img = img * keep
        coords = torch.from_numpy(coords_f32).to(self.device)
        return torch.cat([img, coords], dim=1)

    def run_for_clip(
        self,
        clip_id: str,
        *,
        cameras,
        video_path: Path,
        mode_frames: list[int],
        occ_frames: list[int],
        grid: RinkGrid | None,
        shared_pool: SharedVideoCapturePool | None = None,
        fast_read: bool = True,
        viewport_960: tuple[int, int, int, int] | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """Run one video pass + one ``v2b`` forward pass for the union of frame sets."""
        mode_set = set(mode_frames)
        occ_set = set(occ_frames)
        union_frames = sorted(mode_set | occ_set)
        if not union_frames or cameras is None:
            return {}, {}

        own_cap = None
        if shared_pool is not None:
            cap = shared_pool.get(video_path)
        else:
            own_cap = open_video_capture(video_path, fast_read=fast_read)
            cap = own_cap

        try:
            nat_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            nat_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            width = _pip.STORE_WIDTH
            height = int(round(width * nat_h / nat_w))
            grid_w, grid_h = width // 8, height // 8
            sx, sy = width / nat_w, height / nat_h
            us = (np.arange(grid_w, dtype=np.float32) + 0.5) * (width / grid_w) / sx
            vs = (np.arange(grid_h, dtype=np.float32) + 0.5) * (height / grid_h) / sy
            uu, vv = np.meshgrid(us, vs)
            pix_h = np.stack([uu, vv, np.ones_like(uu)], axis=0).reshape(3, -1)
            cell_w, cell_h = width / grid_w, height / grid_h
            n_cells = grid_w * grid_h
            cells = (
                np.stack([grid.x_in, grid.y_in], -1).reshape(-1, 1, 2)
                if (grid is not None and occ_set)
                else None
            )

            modes_out: dict[int, np.ndarray] = {}
            occ_out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            torch = self.torch
            from deephockeyvision.puck.infer import select_puck_autocast

            amp_dev, amp_dtype, amp_enabled = select_puck_autocast(self.device, use_amp=True)
            vp_nat = None
            vp_affine_nat = None
            vp_affine_inv = None
            if viewport_960 is not None:
                from deephockeyvision.tracking.viewport_crop import (
                    AGREE_H,
                    AGREE_W,
                    scale_viewport,
                    viewport_affine_matrix,
                )

                vp_nat = scale_viewport(viewport_960, AGREE_W, AGREE_H, nat_w, nat_h)
                vp_affine_nat = viewport_affine_matrix(vp_nat, nat_w, nat_h)
                vp_affine_inv = np.linalg.inv(vp_affine_nat)

            for bgr_u8, coords_f32, keep_f32, meta_list in iter_selected_frames_pipelined(
                cap,
                union_frames,
                cameras=cameras,
                nat_w=nat_w,
                nat_h=nat_h,
                width=width,
                height=height,
                pix_h=pix_h,
                grid_w=grid_w,
                grid_h=grid_h,
                fast_read=fast_read,
                vp_nat=vp_nat,
                vp_affine_nat=vp_affine_nat,
            ):
                x = self._build_device_input(bgr_u8, coords_f32, keep_f32)
                with torch.no_grad():
                    if amp_enabled:
                        with torch.amp.autocast(amp_dev, dtype=amp_dtype):
                            logits, offsets = self.model(x)
                    else:
                        logits, offsets = self.model(x)
                logits_cells = logits[:, :n_cells].float()
                need_modes = any(fi in mode_set for fi, _cam, _H in meta_list)
                need_occ = cells is not None and any(fi in occ_set for fi, _cam, _H in meta_list)

                grid_np = logits_cells.cpu().numpy() if need_modes else None
                offs_np = offsets.float().cpu().numpy() if need_modes else None
                prob_np = (
                    torch.softmax(logits_cells, dim=1).cpu().numpy().reshape(-1, grid_h, grid_w)
                    if need_occ
                    else None
                )

                for b, (fi, cam, H) in enumerate(meta_list):
                    if need_modes and fi in mode_set:
                        assert grid_np is not None and offs_np is not None
                        order = np.argsort(-grid_np[b])
                        picks: list[tuple[float, float, float]] = []
                        for cell in order:
                            if len(picks) == _pip.K_MODES:
                                break
                            cy, cx = divmod(int(cell), grid_w)
                            u, v = cell_centre_uv(int(cell), width, height, grid_w, grid_h)
                            u += float(np.clip(offs_np[b, 0, cy, cx], -1, 1)) * cell_w
                            v += float(np.clip(offs_np[b, 1, cy, cx], -1, 1)) * cell_h
                            q = H @ np.array([u / sx, v / sy, 1.0])
                            xy = q[:2] / q[2]
                            if any(
                                np.hypot(xy[0] - p[0], xy[1] - p[1]) < _pip.NMS_IN
                                for p in picks
                            ):
                                continue
                            picks.append((float(xy[0]), float(xy[1]), float(grid_np[b, cell])))
                        arr = np.zeros((_pip.K_MODES, 3), np.float32)
                        if picks:
                            arr[: len(picks)] = np.array(picks, np.float32)
                        modes_out[fi] = arr

                    if need_occ and fi in occ_set:
                        assert prob_np is not None and grid is not None and cells is not None
                        h_r2i = np.asarray(cam.h_rink_to_image, dtype=np.float64).reshape(3, 3)
                        if vp_affine_inv is not None:
                            h_r2i = vp_affine_inv @ h_r2i
                            h_r2i = h_r2i / h_r2i[2, 2]
                        uv = cv2.perspectiveTransform(cells, h_r2i).reshape(*grid.shape, 2)
                        inside = (
                            (uv[..., 0] >= 0)
                            & (uv[..., 0] < nat_w)
                            & (uv[..., 1] >= 0)
                            & (uv[..., 1] < nat_h)
                        )
                        clear = (
                            sightline_clearance_in(cam.camera.center_xyz, grid.x_in, grid.y_in)
                            >= BOARD_HEIGHT_IN
                        )
                        iu = np.clip((uv[..., 0] * sx / 8).astype(int), 0, grid_w - 1)
                        iv = np.clip((uv[..., 1] * sy / 8).astype(int), 0, grid_h - 1)
                        ratio = prob_np[b] * n_cells
                        occ_out[fi] = (
                            np.where(inside, ratio[iv, iu], 0.0).astype(np.float32),
                            inside & clear,
                            inside & ~clear,
                        )
            return modes_out, occ_out
        finally:
            if own_cap is not None:
                own_cap.release()


def process_clip_fused(
    clip_id: str,
    *,
    season_start: int,
    base_directory: str,
    batch_dir: Path,
    tracks_dir: Path,
    candidates_dir: Path | None,
    runner: FusedSceneRunner,
    selector=None,
    tau: float = _pip.DEFAULT_TAU,
    occ_grid: RinkGrid | None = None,
    occ_config: OccupancyConfig | None = None,
    run_prior: bool = True,
    run_occupancy: bool = True,
    save_maps: bool = True,
    video_path: Path | None = None,
    tracks_suffix: str = ".json",
    shared_pool: SharedVideoCapturePool | None = None,
    fast_read: bool = True,
    viewport_960: tuple[int, int, int, int] | None = None,
) -> tuple[dict | None, dict | None, dict[str, np.ndarray] | None]:
    """Compute both ``prior_inferred`` and ``occupancy_inferred`` for one clip in one pass."""
    from deephockeyvision.alignment.temporal import config as t_config
    from deephockeyvision.alignment.temporal.clock_window import load_clock_window
    from deephockeyvision.puck.camera_interp import BatchCameraSource
    from deephockeyvision.tracking.camera_validity import CameraValidity

    tracks_path = tracks_dir / f"{clip_id}{tracks_suffix}"
    if not tracks_path.exists():
        return None, None, None
    tracks = json.loads(tracks_path.read_text(encoding="utf-8"))

    cand_path = (candidates_dir / f"{clip_id}.json") if candidates_dir is not None else None
    cache = json.loads(cand_path.read_text(encoding="utf-8")) if (cand_path is not None and cand_path.exists()) else None

    camera_path = Path(batch_dir) / f"{clip_id}.json"
    cam_payload = json.loads(camera_path.read_text(encoding="utf-8")) if camera_path.exists() else {}
    validity = CameraValidity(cam_payload)
    cameras = BatchCameraSource(cam_payload) if cam_payload else None

    video = (
        Path(video_path)
        if video_path is not None
        else t_config.goal_videos_dir(season_start, base_directory) / f"{clip_id}.mp4"
    )

    # Prior-inferred targets
    prior_lattice = None
    prior_silent = None
    prior_lo = prior_hi = 0
    mode_frames: list[int] = []
    prior_emit_by_fi: dict[int, tuple[float, float]] = {}
    if run_prior and selector is not None and cache is not None:
        prior_emit_by_fi = {int(f["fi"]): (float(f["x"]), float(f["y"])) for f in tracks.get("frames", [])}
        prior_lattice = [
            (
                int(fr["fi"]),
                float(fr["t"]),
                [(float(c["x_in"]), float(c["y_in"]), float(c["score"])) for c in fr["candidates"]],
            )
            for fr in cache.get("frames", [])
        ]
        prior_lattice.sort(key=lambda r: r[1])
        if prior_lattice:
            prior_silent = [(fi, t, cands) for fi, t, cands in prior_lattice if fi not in prior_emit_by_fi]
            try:
                window = load_clock_window(
                    clip_id, season_start=season_start, base_directory=base_directory
                )
            except Exception:  # noqa: BLE001 — full-game segments have no clock sidecar
                window = None
            if window:
                if shared_pool is not None:
                    fps = shared_pool.fps(video)
                else:
                    cap_tmp = open_video_capture(video, fast_read=fast_read)
                    fps = float(cap_tmp.get(cv2.CAP_PROP_FPS) or 0.0) or 59.94
                    cap_tmp.release()
                prior_lo = int(round(float(window[0]) * fps))
                prior_hi = int(round(float(window[1]) * fps))
            else:
                prior_lo, prior_hi = prior_lattice[0][0], prior_lattice[-1][0]
            mode_frames = sorted(
                {
                    m
                    for fi, _t, _c in prior_silent
                    if not validity.blocked_at_frame(fi)
                    and (m := _pip.resolver_lattice_frame(fi, prior_lo, prior_hi)) is not None
                }
            )
        else:
            prior_lattice = None

    # Occupancy-inferred targets
    occ_lattice = None
    occ_emit_by_fi: dict[int, tuple[float, float, bool]] = {}
    occ_want: list[int] = []
    if run_occupancy and occ_grid is not None and occ_config is not None:
        lattice_rows = (
            cache.get("frames", [])
            if cache is not None
            else (tracks.get("detector_frames") or [])
        )
        occ_emit_by_fi = {
            int(f["fi"]): (float(f["x"]), float(f["y"]), f.get("state") == "coasted")
            for f in tracks.get("frames", [])
        }
        occ_lattice = sorted((int(fr["fi"]), float(fr["t"])) for fr in lattice_rows)
        if occ_lattice:
            hops = set(range(occ_lattice[0][0], occ_lattice[-1][0] + 1, _occ.HOP_FRAMES))
            occ_want = [
                fi
                for fi, _t in occ_lattice
                if fi in hops and fi not in occ_emit_by_fi and not validity.blocked_at_frame(fi)
            ]
        else:
            occ_lattice = None

    modes_by_frame, evidence = runner.run_for_clip(
        clip_id,
        cameras=cameras,
        video_path=video,
        mode_frames=mode_frames,
        occ_frames=occ_want,
        grid=occ_grid,
        shared_pool=shared_pool,
        fast_read=fast_read,
        viewport_960=viewport_960,
    )

    # Finalize prior_inferred report
    prior_report: dict | None = None
    if prior_lattice is not None and prior_silent is not None and selector is not None and cache is not None:
        zero_modes = np.zeros((_pip.K_MODES, 3), np.float32)
        hist: list[tuple[float, tuple[float, float]]] = []
        rows = []
        n_scored = 0
        for fi, t, cands in prior_lattice:
            if validity.blocked_at_frame(fi):
                hist.clear()
                continue
            emit = prior_emit_by_fi.get(fi)
            if emit is None:
                coast_xy, coast_age = coast_from_history(hist, t)
                mf = _pip.resolver_lattice_frame(fi, prior_lo, prior_hi)
                modes = modes_by_frame.get(mf, zero_modes) if mf is not None else zero_modes
                props = build_proposals(cands, modes, coast_xy)
                if props:
                    X = featurize_frame(props, modes, coast_xy, coast_age, None)
                    prob = selector.predict_proba(X)[:, 1]
                    j = int(np.argmax(prob))
                    n_scored += 1
                    if prob[j] >= tau:
                        p = props[j]
                        src = "candidate" if p.is_candidate else "mode" if p.is_mode else "coast"
                        rows.append(
                            {
                                "fi": fi,
                                "t": round(t, 4),
                                "x": round(p.x, 1),
                                "y": round(p.y, 1),
                                "prob": round(float(prob[j]), 4),
                                "source": src,
                            }
                        )
            else:
                hist.append((t, emit))
                hist = hist[-2:]
        prior_report = {
            "clip_id": clip_id,
            "version": _pip.PASS_VERSION,
            "tau": tau,
            "n_lattice_frames": len(prior_lattice),
            "n_silent_frames": len(prior_silent),
            "n_scored": n_scored,
            "n_inferred": len(rows),
            "camera_fingerprint": tracks.get("camera_fingerprint"),
            "extraction_k": cache.get("k"),
            "frames": rows,
        }

    # Finalize occupancy_inferred report + maps
    occ_report: dict | None = None
    maps_out: dict[str, np.ndarray] | None = ({} if save_maps else None) if occ_lattice is not None else None
    if occ_lattice is not None and occ_grid is not None and occ_config is not None:
        posteriors: dict[int, np.ndarray] = {}
        occ_rows = _occ.smooth_lattice(
            occ_lattice, occ_emit_by_fi, evidence, occ_grid, occ_config, posterior_out=posteriors
        )
        if maps_out is not None:
            steps = np.array(sorted(posteriors), dtype=np.int64)
            lattice_fi = np.array([fi for fi, _t in occ_lattice], dtype=np.int64)
            lattice_t = np.array([t for _fi, t in occ_lattice], dtype=np.float64)
            j = np.clip(np.searchsorted(lattice_fi, steps), 0, len(lattice_fi) - 1)
            gap = np.minimum(
                np.abs(lattice_fi[j] - steps),
                np.abs(lattice_fi[np.maximum(j - 1, 0)] - steps),
            )
            valid = [
                bool(g <= _occ.HOP_FRAMES // 2) and not validity.blocked_at_frame(int(fi))
                for g, fi in zip(gap, steps)
            ]
            maps_out.update(
                _occ.pack_maps(
                    steps,
                    np.interp(steps, lattice_fi, lattice_t),
                    valid,
                    [posteriors[int(fi)] for fi in steps],
                )
            )
        n_before = len(occ_rows)
        occ_rows = [row for row in occ_rows if not validity.blocked_at_frame(row["fi"])]
        occ_report = {
            "clip_id": clip_id,
            "version": _occ.PASS_VERSION,
            "n_lattice_frames": len(occ_lattice),
            "n_silent_frames": sum(1 for fi, _t in occ_lattice if fi not in occ_emit_by_fi),
            "n_evidence_frames": len(evidence),
            "n_scored": len(evidence),
            "n_inferred": len(occ_rows),
            "n_blocked_frames": n_before - len(occ_rows),
            "default_min_prob": _occ.DEFAULT_MIN_PROB,
            "camera_fingerprint": tracks.get("camera_fingerprint"),
            "puck_checkpoint_sha256": tracks.get("checkpoint_sha256"),
            "n_tracker_frames": len(tracks.get("frames") or []),
            "maps": (
                {
                    "file": f"{clip_id}{_occ.MAPS_SUFFIX}",
                    "encoding": _occ.MAPS_ENCODING,
                    "n_steps": int(len(maps_out["fi"])),
                }
                if maps_out
                else None
            ),
            "frames": occ_rows,
        }

    return prior_report, occ_report, maps_out


def main(argv: list[str] | None = None) -> int:
    from deephockeyvision.alignment.temporal import config as t_config
    from deephockeyvision.tree_ensemble import load_one

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", default=None)
    ap.add_argument("--clips-file", default=None)
    ap.add_argument("--batch-dir", required=True)
    ap.add_argument("--tracks-dir", required=True)
    ap.add_argument("--candidates-dir", default=None)
    ap.add_argument("--prior-out-dir", default=None)
    ap.add_argument("--occupancy-out-dir", default=None)
    ap.add_argument("--tracks-suffix", default=".json")
    ap.add_argument("--video-file", default=None)
    ap.add_argument("--selector", default=_pip.DEFAULT_SELECTOR)
    ap.add_argument("--v2b-checkpoint", default=_pip.DEFAULT_V2B)
    ap.add_argument("--tau", type=float, default=_pip.DEFAULT_TAU)
    ap.add_argument("--season-start", type=int, default=t_config.DEFAULT_SEASON_START)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--maps", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fast-read", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--viewport-normalize", dest="viewport_normalize",
                    action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--viewport", default=None)
    args = ap.parse_args(argv)
    from deephockeyvision.tracking.viewport_crop import (
        detect_active_viewport,
        parse_viewport_arg,
        viewport_normalize_enabled,
    )

    use_vp_norm = viewport_normalize_enabled(args.viewport_normalize)
    vp_specified, explicit_vp = parse_viewport_arg(args.viewport)

    if args.clips_file:
        clips = [c.strip() for c in Path(args.clips_file).read_text().splitlines() if c.strip()]
    elif args.clips:
        clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    else:
        raise SystemExit("provide --clips or --clips-file")

    run_prior = bool(args.prior_out_dir)
    run_occ = bool(args.occupancy_out_dir)
    if not run_prior and not run_occ:
        raise SystemExit("provide --prior-out-dir and/or --occupancy-out-dir")

    v2b_sha = _pip._sha256(args.v2b_checkpoint)
    selector = None
    prior_prov = None
    prior_out_dir = Path(args.prior_out_dir) if run_prior else None
    if run_prior:
        selector = load_one(args.selector)
        man_path = Path(args.selector).with_suffix(".manifest.json")
        check_manifest(json.loads(man_path.read_text()))
        prior_prov = {
            "version": _pip.PASS_VERSION,
            "selector": str(args.selector),
            "selector_sha256": _pip._sha256(args.selector),
            "feature_manifest": feature_manifest(),
            "v2b_checkpoint": str(args.v2b_checkpoint),
            "v2b_sha256": v2b_sha,
            "tau": args.tau,
            "batch_dir": str(args.batch_dir),
        }
        assert prior_out_dir is not None
        prior_out_dir.mkdir(parents=True, exist_ok=True)
        (prior_out_dir / "provenance.json").write_text(json.dumps(prior_prov, indent=1), encoding="utf-8")

    occ_config = None
    occ_grid = None
    occ_prov = None
    occ_out_dir = Path(args.occupancy_out_dir) if run_occ else None
    if run_occ:
        occ_config = OccupancyConfig()
        occ_grid = RinkGrid.build(occ_config.cell_in)
        occ_prov = {
            "version": _occ.PASS_VERSION,
            "v2b_checkpoint": str(args.v2b_checkpoint),
            "v2b_sha256": v2b_sha,
            "config": asdict(occ_config),
            "scene_evidence": asdict(_occ.SCENE_EVIDENCE),
            "hop_frames": _occ.HOP_FRAMES,
            "default_min_prob": _occ.DEFAULT_MIN_PROB,
            "maps": _occ.MAPS_ENCODING if args.maps else None,
            "batch_dir": str(args.batch_dir),
        }
        assert occ_out_dir is not None
        occ_out_dir.mkdir(parents=True, exist_ok=True)
        (occ_out_dir / "provenance.json").write_text(json.dumps(occ_prov, indent=1), encoding="utf-8")

    runner = FusedSceneRunner(args.v2b_checkpoint, device=args.device)
    t0 = time.time()
    n_prior_total = n_occ_total = 0
    vp_cache: dict[str, tuple[int, int, int, int] | None] = {}
    with SharedVideoCapturePool(fast_read=args.fast_read) as pool:
        for i, cid in enumerate(clips, 1):
            clip_vp: tuple[int, int, int, int] | None = None
            if use_vp_norm:
                if vp_specified:
                    clip_vp = explicit_vp
                else:
                    vpath = (
                        Path(args.video_file)
                        if args.video_file
                        else t_config.goal_videos_dir(args.season_start, args.base_directory) / f"{cid}.mp4"
                    )
                    vkey = str(vpath)
                    if vkey not in vp_cache:
                        cap = pool.get(vpath)
                        vp_cache[vkey] = detect_active_viewport(cap) if cap.isOpened() else None
                    clip_vp = vp_cache[vkey]
            prior_rep, occ_rep, maps = process_clip_fused(
                cid,
                season_start=args.season_start,
                base_directory=args.base_directory,
                batch_dir=Path(args.batch_dir),
                tracks_dir=Path(args.tracks_dir),
                candidates_dir=Path(args.candidates_dir) if args.candidates_dir else None,
                runner=runner,
                selector=selector,
                tau=args.tau,
                occ_grid=occ_grid,
                occ_config=occ_config,
                run_prior=run_prior,
                run_occupancy=run_occ,
                save_maps=args.maps,
                video_path=Path(args.video_file) if args.video_file else None,
                tracks_suffix=args.tracks_suffix,
                shared_pool=pool,
                fast_read=args.fast_read,
                viewport_960=clip_vp,
            )
            if prior_rep is not None and prior_out_dir is not None and prior_prov is not None:
                prior_rep["provenance"] = prior_prov
                (prior_out_dir / f"{cid}.json").write_text(
                    json.dumps(prior_rep, indent=1), encoding="utf-8"
                )
                n_prior_total += prior_rep["n_inferred"]
            if occ_rep is not None and occ_out_dir is not None and occ_prov is not None:
                occ_rep["provenance"] = occ_prov
                if maps:
                    tmp = occ_out_dir / f"{cid}.maps.tmp.npz"
                    np.savez_compressed(tmp, **maps)
                    tmp.replace(occ_out_dir / f"{cid}{_occ.MAPS_SUFFIX}")
                (occ_out_dir / f"{cid}.json").write_text(
                    json.dumps(occ_rep, indent=1), encoding="utf-8"
                )
                n_occ_total += occ_rep["n_inferred"]
            p_inf = prior_rep["n_inferred"] if prior_rep is not None else "-"
            o_inf = occ_rep["n_inferred"] if occ_rep is not None else "-"
            print(
                f"[fused {i}/{len(clips)}] {cid} prior_inferred={p_inf} "
                f"occ_inferred={o_inf} ({(time.time() - t0) / 60:.1f} min)",
                flush=True,
            )
    print(f"DONE {len(clips)} clips, prior={n_prior_total}, occupancy={n_occ_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
