"""The occupancy-smoother inferred pass.

A default-on sidecar stage of ``production_goal_run`` since 2026-11-14; it runs strictly
after the unchanged puck tracker and never writes into the puck track. It reads the same immutable outputs as
the shipped ``prior_inferred`` pass — puck tracks (whose recorded detector
lattice is used when no candidate cache is given) and the camera batch — and
writes a sidecar in the same shape, so a consumer of ``prior_inferred`` can be pointed at it:

    {"fi", "t", "x", "y", "prob", "source"}   one row per silent lattice frame

``prob`` is the smoother's confidence (posterior mass within 72 in of the
point). ``source`` is ``occupancy`` on the smoother's own 0.1-s lattice,
``occupancy_interp`` on the lattice frames in between (linear between the
neighbouring estimates or tracker outputs, with the lower confidence of the
two), and ``occupancy_blind`` where the frame had no trusted camera and the
answer is prediction only. Nothing is thresholded here: the consumer chooses
its confidence cut.

Beside each sidecar the pass stores the probability maps themselves,
``<clip>.maps.npz`` (:func:`pack_maps` / :func:`load_maps`): one map per
smoother step, so a consumer can ask a question a single point cannot answer
— possession asks how much of the map lies within reach of each player.

Evidence is the SHIPPED scene model (``occlusion_prior_v2b``): its softmax
over image cells, expressed as a ratio to uniform, resampled onto the rink
grid. No new model is involved. The tracker's own frames are never changed
and reference data is never read.

Run::

    python -m deephockeyvision.puck.occupancy_inferred_pass \
        --clips-file clips.txt --batch-dir <camera_dir> \
        --tracks-dir <puck_tracks> --candidates-dir <puck_candidates> \
        --out-dir <run>/occupancy_inferred
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from deephockeyvision.model_registry import path as model_path

from deephockeyvision.puck.occupancy_smoother import (
    BOARD_HEIGHT_IN,
    EvidenceConfig,
    OccupancyConfig,
    RinkGrid,
    anchor_factor,
    estimate,
    evidence_factor,
    sightline_clearance_in,
    smooth,
)
from deephockeyvision.device import default_device

PASS_VERSION = "occupancy_inferred_v002"   # v002: the maps are stored beside the sidecar
MAPS_SUFFIX = ".maps.npz"
MAPS_ENCODING = "u8_sqrt_v1"
DEFAULT_V2B = str(model_path("puck/occlusion_prior_v2b.pt"))
STORE_WIDTH = 768
HOP_FRAMES = 6            # native frames between smoother steps (0.1 s at 59.94 fps)
SCENE_EVIDENCE = EvidenceConfig(gain=1.0, miss=10.0, miss_strip=10.0)
# The confidence at which the pass answers about as many silent frames as the
# prior_inferred lane did (2025-26 ruler 0.81, 2024-25 ruler 0.80-0.85).
# Recorded in every sidecar; consumers apply it, the pass writes every row.
DEFAULT_MIN_PROB = 0.8


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SceneEvidence:
    """The shipped scene model's per-frame belief, resampled onto the rink grid.

    Input preparation follows ``prior_inferred_pass.ModeComputer`` (decode ->
    INTER_AREA resize to the 768-wide store size -> RGB -> ImageNet normalise
    -> ice-coordinate channels + crowd mask).
    """

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        device = device or default_device()
        import torch

        from deephockeyvision.puck.occlusion_prior_model import build_model

        self.torch = torch
        self.device = device
        self.model = build_model(backbone="resnet50", pretrained=False)  # every weight comes from the checkpoint
        from deephockeyvision.model_io import load_checkpoint
        state = load_checkpoint(str(checkpoint), map_location="cpu")
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()

    def for_clip(self, clip_id: str, season_start: int, base_directory: str,
                 batch_dir: Path, frames: list[int], grid: RinkGrid,
                 video_path: Path | None = None,
                 *,
                 shared_pool=None,
                 fast_read: bool | None = None) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """``{frame: (evidence, clear_view, board_strip)}`` on the rink grid."""
        import cv2

        from deephockeyvision.alignment.temporal import config as t_config
        from deephockeyvision.puck.camera_interp import BatchCameraSource
        from deephockeyvision.puck.fused_inferred_pass import (
            fast_video_read_enabled,
            iter_selected_frames_pipelined,
            open_video_capture,
        )
        from deephockeyvision.puck.occlusion_prior_model import (
            IMAGENET_MEAN, IMAGENET_STD, compute_ice_coord_channels)

        if not frames:
            return {}
        cameras = BatchCameraSource.load(batch_dir, clip_id)
        if cameras is None:
            return {}
        video = (Path(video_path) if video_path is not None else
                 t_config.goal_videos_dir(season_start, base_directory) / f"{clip_id}.mp4")
        use_fast = fast_video_read_enabled(fast_read)
        own_cap = None
        if shared_pool is not None:
            cap = shared_pool.get(video)
        else:
            own_cap = open_video_capture(video, fast_read=use_fast)
            cap = own_cap
        try:
            nat_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            nat_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            width = STORE_WIDTH
            height = int(round(width * nat_h / nat_w))
            grid_w, grid_h = width // 8, height // 8
            sx, sy = width / nat_w, height / nat_h
            us = (np.arange(grid_w, dtype=np.float32) + 0.5) * (width / grid_w) / sx
            vs = (np.arange(grid_h, dtype=np.float32) + 0.5) * (height / grid_h) / sy
            uu, vv = np.meshgrid(us, vs)
            pix_h = np.stack([uu, vv, np.ones_like(uu)], axis=0).reshape(3, -1)
            n_cells = grid_w * grid_h

            want = sorted(set(frames))
            cells = np.stack([grid.x_in, grid.y_in], -1).reshape(-1, 1, 2)
            out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            torch = self.torch

            if use_fast:
                from deephockeyvision.device import pascal_native_fp32_enabled
                from deephockeyvision.puck.infer import select_puck_autocast

                mean_t = torch.as_tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
                std_t = torch.as_tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
                if pascal_native_fp32_enabled():
                    amp_dev, amp_dtype, amp_on = select_puck_autocast(self.device, use_amp=True)
                else:
                    amp_dev, amp_dtype, amp_on = "cuda", torch.float16, str(self.device).startswith("cuda")
                for bgr_u8, coords_f32, keep_f32, meta_list in iter_selected_frames_pipelined(
                    cap, want, cameras=cameras, nat_w=nat_w, nat_h=nat_h,
                    width=width, height=height, pix_h=pix_h, grid_w=grid_w,
                    grid_h=grid_h, fast_read=True,
                ):
                    img = torch.from_numpy(bgr_u8).to(self.device)
                    img = img.flip(-1).permute(0, 3, 1, 2).float() / 255.0
                    img = (img - mean_t) / std_t
                    img = img * torch.from_numpy(keep_f32).to(self.device).unsqueeze(1)
                    x = torch.cat([img, torch.from_numpy(coords_f32).to(self.device)], dim=1)
                    with torch.no_grad():
                        if amp_on:
                            with torch.amp.autocast(amp_dev, dtype=amp_dtype):
                                logits, _offsets = self.model(x)
                        else:
                            logits, _offsets = self.model(x)
                    prob = torch.softmax(logits[:, :n_cells].float(), dim=1)
                    prob = prob.cpu().numpy().reshape(-1, grid_h, grid_w)
                    for b, (fi, cam, _h_f64) in enumerate(meta_list):
                        h_r2i = np.asarray(cam.h_rink_to_image, dtype=np.float64).reshape(3, 3)
                        uv = cv2.perspectiveTransform(cells, h_r2i).reshape(*grid.shape, 2)
                        inside = ((uv[..., 0] >= 0) & (uv[..., 0] < nat_w)
                                  & (uv[..., 1] >= 0) & (uv[..., 1] < nat_h))
                        clear = sightline_clearance_in(
                            cam.camera.center_xyz, grid.x_in, grid.y_in) >= BOARD_HEIGHT_IN
                        iu = np.clip((uv[..., 0] * sx / 8).astype(int), 0, grid_w - 1)
                        iv = np.clip((uv[..., 1] * sy / 8).astype(int), 0, grid_h - 1)
                        ratio = prob[b] * n_cells
                        out[fi] = (np.where(inside, ratio[iv, iu], 0.0).astype(np.float32),
                                   inside & clear, inside & ~clear)
                return out

            batch_x: list[np.ndarray] = []
            batch_meta: list[tuple[int, object]] = []

            def flush() -> None:
                if not batch_x:
                    return
                x = torch.from_numpy(np.stack(batch_x)).to(self.device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")):
                    logits, _offsets = self.model(x)
                prob = torch.softmax(logits[:, :n_cells].float(), dim=1)
                prob = prob.cpu().numpy().reshape(-1, grid_h, grid_w)
                for b, (fi, cam) in enumerate(batch_meta):
                    h_r2i = np.asarray(cam.h_rink_to_image, dtype=np.float64).reshape(3, 3)
                    uv = cv2.perspectiveTransform(cells, h_r2i).reshape(*grid.shape, 2)
                    inside = ((uv[..., 0] >= 0) & (uv[..., 0] < nat_w)
                              & (uv[..., 1] >= 0) & (uv[..., 1] < nat_h))
                    clear = sightline_clearance_in(
                        cam.camera.center_xyz, grid.x_in, grid.y_in) >= BOARD_HEIGHT_IN
                    iu = np.clip((uv[..., 0] * sx / 8).astype(int), 0, grid_w - 1)
                    iv = np.clip((uv[..., 1] * sy / 8).astype(int), 0, grid_h - 1)
                    ratio = prob[b] * n_cells          # 1.0 == the uniform level
                    out[fi] = (np.where(inside, ratio[iv, iu], 0.0).astype(np.float32),
                               inside & clear, inside & ~clear)
                batch_x.clear()
                batch_meta.clear()

            # one sequential decode, frames scored as they arrive: a full-game
            # segment can run for minutes, so nothing is held beyond one batch
            cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
            pos, remaining = want[0], set(want)
            while remaining and pos <= want[-1]:
                ok, frame = cap.read()
                if not ok:
                    break
                if pos in remaining:
                    remaining.discard(pos)
                    cam = cameras.camera_at_frame(pos, nat_w, nat_h)
                    if cam is not None:
                        small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                        h_i2r = np.asarray(cam.h_image_to_rink, dtype=np.float32).reshape(9)
                        img = (small[:, :, ::-1].astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                        coords, keep = compute_ice_coord_channels(
                            h_i2r, pix_h, width, height, grid_w, grid_h)
                        img *= keep[:, :, None]
                        batch_x.append(np.concatenate([img.transpose(2, 0, 1), coords], axis=0))
                        batch_meta.append((pos, cam))
                        if len(batch_x) == 24:
                            flush()
                pos += 1
            flush()
            return out
        finally:
            if own_cap is not None:
                own_cap.release()


def pack_maps(steps, times, valid, posteriors) -> dict[str, np.ndarray]:
    """Compact form of the posterior maps of one clip.

    Each map is scaled to its own peak and square-root companded to 8 bits
    (about 60 kB per clip compressed; the total-variation error against the
    float map is under one percent). ``valid`` marks the steps a consumer may
    use: inside the solved window and outside non-broadcast camera intervals.
    """
    post = np.stack([np.asarray(m, dtype=np.float64) for m in posteriors])
    peak = np.maximum(post.max(axis=(1, 2), keepdims=True), 1e-300)
    return {
        "fi": np.asarray(steps, dtype=np.int32),
        "t": np.asarray(times, dtype=np.float64),
        "valid": np.asarray(valid, dtype=bool),
        "q": np.round(255.0 * np.sqrt(post / peak)).astype(np.uint8),
        "encoding": np.array(MAPS_ENCODING),
    }


def unpack_maps(arrays) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(fi, t, valid, maps)`` from :func:`pack_maps` arrays; every map sums to 1."""
    if str(arrays["encoding"]) != MAPS_ENCODING:
        raise ValueError(f"Unknown occupancy map encoding {arrays['encoding']!r}")
    q = arrays["q"].astype(np.float32) / 255.0
    post = q * q
    post /= np.maximum(post.sum(axis=(1, 2), keepdims=True), 1e-30)
    return arrays["fi"], arrays["t"], arrays["valid"], post


def load_maps(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """The stored maps of one clip (``None`` when the file does not exist)."""
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as arrays:
        return unpack_maps(arrays)


def lattice_posterior(lattice: list[tuple[int, float]],
                      emit_by_fi: dict[int, tuple[float, float, bool]],
                      evidence: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
                      grid: RinkGrid, config: OccupancyConfig,
                      evidence_config: EvidenceConfig = SCENE_EVIDENCE,
                      hop_frames: int = HOP_FRAMES) -> tuple[list[int], list[np.ndarray]]:
    """The smoother's step frames (every ``hop_frames`` from the first lattice
    frame to the last) and the posterior map of the puck at each of them."""
    lattice = sorted(lattice)
    first, last = lattice[0][0], lattice[-1][0]
    hops = list(range(first, last + 1, hop_frames))
    factors: list[np.ndarray | None] = []
    for fi in hops:
        emit = emit_by_fi.get(fi)
        if emit is not None:
            factors.append(anchor_factor(grid, emit[0], emit[1], coasted=emit[2], config=config))
        elif fi in evidence:
            factors.append(evidence_factor(*evidence[fi], evidence_config))
        else:
            factors.append(None)
    return hops, smooth(factors, config, grid.shape)


def smooth_lattice(lattice: list[tuple[int, float]],
                   emit_by_fi: dict[int, tuple[float, float, bool]],
                   evidence: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
                   grid: RinkGrid, config: OccupancyConfig,
                   evidence_config: EvidenceConfig = SCENE_EVIDENCE,
                   hop_frames: int = HOP_FRAMES,
                   posterior_out: dict[int, np.ndarray] | None = None) -> list[dict]:
    """Rows for every silent lattice frame.

    ``lattice`` is the detector lattice ``(frame, time)``; ``emit_by_fi`` maps
    tracker frames to ``(x, y, coasted)``; ``evidence`` holds the rink-grid
    evidence of the silent frames on the hop lattice that have a camera. With
    ``posterior_out``, the posterior map of every smoother step is also handed
    back, keyed by frame.
    """
    if not lattice:
        return []
    lattice = sorted(lattice)
    time_of = dict(lattice)
    on_lattice = set(time_of)
    hops, posterior = lattice_posterior(lattice, emit_by_fi, evidence, grid, config,
                                        evidence_config, hop_frames)
    if posterior_out is not None:
        posterior_out.update(zip(hops, posterior))
    known: dict[int, tuple[float, float, float, str]] = {
        fi: (x, y, 1.0, "tracker") for fi, (x, y, _coasted) in emit_by_fi.items()}
    for fi, post in zip(hops, posterior):
        if fi in on_lattice and fi not in emit_by_fi:
            est = estimate(post, grid, config)
            known[fi] = (est.x_in, est.y_in, est.confidence,
                         "occupancy" if fi in evidence else "occupancy_blind")
    known_frames = np.array(sorted(known))
    rows: list[dict] = []
    for fi, t in lattice:
        if fi in emit_by_fi:
            continue
        if fi in known:
            x, y, conf, source = known[fi]
        else:
            j = int(np.searchsorted(known_frames, fi))
            before = int(known_frames[j - 1]) if j > 0 else None
            after = int(known_frames[j]) if j < len(known_frames) else None
            if before is not None and after is not None and after - before <= hop_frames:
                u = (fi - before) / (after - before)
                a, b = known[before], known[after]
                x, y, conf = a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), min(a[2], b[2])
            elif before is not None and fi - before <= hop_frames:
                x, y, conf = known[before][:3]
            elif after is not None and after - fi <= hop_frames:
                x, y, conf = known[after][:3]
            else:
                continue
            source = "occupancy_interp"
        rows.append({"fi": fi, "t": round(float(t), 4), "x": round(float(x), 1),
                     "y": round(float(y), 1), "prob": round(float(conf), 4), "source": source})
    return rows


def process_clip(clip_id: str, *, season_start: int, base_directory: str,
                 batch_dir: Path, tracks_dir: Path, candidates_dir: Path | None,
                 scene: SceneEvidence, grid: RinkGrid, config: OccupancyConfig,
                 video_path: Path | None = None,
                 tracks_suffix: str = ".json",
                 posterior_out: dict[int, np.ndarray] | None = None,
                 maps_out: dict[str, np.ndarray] | None = None,
                 shared_pool=None,
                 fast_read: bool | None = None) -> dict | None:
    from deephockeyvision.tracking.camera_validity import CameraValidity

    tracks_path = tracks_dir / f"{clip_id}{tracks_suffix}"
    if not tracks_path.exists():
        return None
    tracks = json.loads(tracks_path.read_text(encoding="utf-8"))
    # the detector lattice: the candidate cache when there is one, else the
    # lattice the tracks file itself records
    cand_path = (candidates_dir / f"{clip_id}.json") if candidates_dir is not None else None
    if cand_path is not None and cand_path.exists():
        lattice_rows = json.loads(cand_path.read_text(encoding="utf-8")).get("frames", [])
    else:
        lattice_rows = tracks.get("detector_frames") or []
    camera_path = Path(batch_dir) / f"{clip_id}.json"
    validity = CameraValidity(json.loads(camera_path.read_text(encoding="utf-8"))
                              if camera_path.exists() else {})
    emit_by_fi = {int(f["fi"]): (float(f["x"]), float(f["y"]), f.get("state") == "coasted")
                  for f in tracks.get("frames", [])}
    lattice = sorted((int(fr["fi"]), float(fr["t"])) for fr in lattice_rows)
    if not lattice:
        return None
    hops = set(range(lattice[0][0], lattice[-1][0] + 1, HOP_FRAMES))
    want = [fi for fi, _t in lattice
            if fi in hops and fi not in emit_by_fi and not validity.blocked_at_frame(fi)]
    extra_scene_kwargs = {}
    if shared_pool is not None:
        extra_scene_kwargs["shared_pool"] = shared_pool
    if fast_read is not None:
        extra_scene_kwargs["fast_read"] = fast_read
    evidence = scene.for_clip(clip_id, season_start, base_directory, batch_dir, want, grid,
                              video_path=video_path, **extra_scene_kwargs)
    posteriors: dict[int, np.ndarray] = {} if posterior_out is None else posterior_out
    rows = smooth_lattice(lattice, emit_by_fi, evidence, grid, config,
                          posterior_out=posteriors)
    if maps_out is not None:
        steps = np.array(sorted(posteriors), dtype=np.int64)
        lattice_fi = np.array([fi for fi, _t in lattice], dtype=np.int64)
        lattice_t = np.array([t for _fi, t in lattice], dtype=np.float64)
        j = np.clip(np.searchsorted(lattice_fi, steps), 0, len(lattice_fi) - 1)
        gap = np.minimum(np.abs(lattice_fi[j] - steps),
                         np.abs(lattice_fi[np.maximum(j - 1, 0)] - steps))
        valid = [bool(g <= HOP_FRAMES // 2) and not validity.blocked_at_frame(int(fi))
                 for g, fi in zip(gap, steps)]
        maps_out.update(pack_maps(steps, np.interp(steps, lattice_fi, lattice_t), valid,
                                  [posteriors[int(fi)] for fi in steps]))
    # Guard: an explicit non-broadcast camera interval is never filled
    n_before = len(rows)
    rows = [row for row in rows if not validity.blocked_at_frame(row["fi"])]
    return {
        "clip_id": clip_id,
        "version": PASS_VERSION,
        "n_lattice_frames": len(lattice),
        "n_silent_frames": sum(1 for fi, _t in lattice if fi not in emit_by_fi),
        "n_evidence_frames": len(evidence),
        "n_scored": len(evidence),
        "n_inferred": len(rows),
        "n_blocked_frames": n_before - len(rows),
        "default_min_prob": DEFAULT_MIN_PROB,
        "camera_fingerprint": tracks.get("camera_fingerprint"),
        "puck_checkpoint_sha256": tracks.get("checkpoint_sha256"),
        "n_tracker_frames": len(tracks.get("frames") or []),
        "maps": ({"file": f"{clip_id}{MAPS_SUFFIX}", "encoding": MAPS_ENCODING,
                  "n_steps": int(len(maps_out["fi"]))} if maps_out else None),
        "frames": rows,
    }


def _all_outputs(directory: Path, clips: list[str], suffix: str) -> bool:
    return all((directory / f"{clip}{suffix}").exists() for clip in clips)


# Resume check for this pass's outputs. Moved from production_goal_run on
# 2026-11-23 so the full-game puck stage need not import the goal-clip
# orchestrator; production_goal_run delegates here.
def occupancy_inferred_ready(
    directory: Path,
    clips: list[str],
    *,
    expected_provenance: dict,
    puck_tracks_dir: Path,
    expected_camera_fingerprints: dict[str, str] | None = None,
    tracks_suffix: str = ".json",
) -> bool:
    """Resume check for the occupancy sidecars.

    Stale when the pass, its settings or the scene model changed, when a
    clip's camera generation moved, or when its puck track was rebuilt with
    a different detector (the sidecar records the track it was derived from).
    Every sidecar must have its stored probability maps beside it.
    """
    from deephockeyvision.alignment.temporal.data_models import read_json

    prov_path = directory / "provenance.json"
    if (not prov_path.exists() or not _all_outputs(directory, clips, ".json")
            or not _all_outputs(directory, clips, MAPS_SUFFIX)):
        return False
    prov = read_json(prov_path)
    for key in ("version", "v2b_sha256", "config", "scene_evidence", "hop_frames",
                "default_min_prob", "maps"):
        if prov.get(key) != expected_provenance.get(key):
            return False
    for clip in clips:
        payload = read_json(directory / f"{clip}.json")
        if payload.get("version") != expected_provenance.get("version"):
            return False
        if (
            expected_camera_fingerprints is not None
            and payload.get("camera_fingerprint")
            != expected_camera_fingerprints.get(clip)
        ):
            return False
        track_path = puck_tracks_dir / f"{clip}{tracks_suffix}"
        if not track_path.exists():
            return False
        track = read_json(track_path)
        if payload.get("puck_checkpoint_sha256") != track.get("checkpoint_sha256"):
            return False
        if payload.get("n_tracker_frames") != len(track.get("frames") or []):
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    from deephockeyvision.alignment.temporal import config as t_config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", default=None)
    ap.add_argument("--clips-file", default=None)
    ap.add_argument("--batch-dir", required=True)
    ap.add_argument("--tracks-dir", required=True)
    ap.add_argument("--candidates-dir", default=None,
                    help="candidate caches (only their frame lattice is read); "
                         "default: the lattice recorded in each tracks file")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tracks-suffix", default=".json")
    ap.add_argument("--video-file", default=None)
    ap.add_argument("--v2b-checkpoint", default=DEFAULT_V2B)
    ap.add_argument("--season-start", type=int, default=t_config.DEFAULT_SEASON_START)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--maps", action=argparse.BooleanOptionalAction, default=True,
                    help="store the probability maps beside each sidecar (default on)")
    args = ap.parse_args(argv)

    if args.clips_file:
        clips = [c.strip() for c in Path(args.clips_file).read_text().splitlines() if c.strip()]
    elif args.clips:
        clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    else:
        raise SystemExit("provide --clips or --clips-file")
    config = OccupancyConfig()
    grid = RinkGrid.build(config.cell_in)
    provenance = {
        "version": PASS_VERSION,
        "v2b_checkpoint": str(args.v2b_checkpoint),
        "v2b_sha256": _sha256(args.v2b_checkpoint),
        "config": asdict(config),
        "scene_evidence": asdict(SCENE_EVIDENCE),
        "hop_frames": HOP_FRAMES,
        "default_min_prob": DEFAULT_MIN_PROB,
        "maps": MAPS_ENCODING if args.maps else None,
        "batch_dir": str(args.batch_dir),
    }
    scene = SceneEvidence(args.v2b_checkpoint, device=args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=1))

    from deephockeyvision.puck.fused_inferred_pass import (
        SharedVideoCapturePool,
        fast_video_read_enabled,
    )

    use_fast = fast_video_read_enabled()
    t0 = time.time()
    total = 0
    pool_ctx = SharedVideoCapturePool(fast_read=True) if use_fast else None
    try:
        for i, clip_id in enumerate(clips, 1):
            maps: dict[str, np.ndarray] | None = {} if args.maps else None
            report = process_clip(
                clip_id, season_start=args.season_start, base_directory=args.base_directory,
                batch_dir=Path(args.batch_dir), tracks_dir=Path(args.tracks_dir),
                candidates_dir=Path(args.candidates_dir) if args.candidates_dir else None,
                scene=scene, grid=grid, config=config,
                video_path=Path(args.video_file) if args.video_file else None,
                tracks_suffix=args.tracks_suffix, maps_out=maps,
                shared_pool=pool_ctx, fast_read=use_fast)
            if report is None:
                print(f"[{i}/{len(clips)}] {clip_id} SKIP (missing tracks or lattice)", flush=True)
                continue
            report["provenance"] = provenance
            if maps:
                # the maps land before the sidecar that names them
                tmp = out_dir / f"{clip_id}.maps.tmp.npz"
                np.savez_compressed(tmp, **maps)
                tmp.replace(out_dir / f"{clip_id}{MAPS_SUFFIX}")
            (out_dir / f"{clip_id}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
            total += report["n_inferred"]
            print(f"[{i}/{len(clips)}] {clip_id} silent={report['n_silent_frames']} "
                  f"evidence={report['n_evidence_frames']} inferred={report['n_inferred']} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    finally:
        if pool_ctx is not None:
            pool_ctx.close()
    print(f"DONE {len(clips)} clips, {total} inferred points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
