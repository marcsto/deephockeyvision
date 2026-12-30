"""Lane A: the production ``prior_inferred`` pass.

Consumes the immutable production outputs of one run — puck tracks
(baseline emissions), the K=20 candidate caches, and the camera batch —
and emits a per-clip ``prior_inferred`` sidecar report: for every silent
lattice frame where the frozen selector's top-1 probability clears the
calib-frozen ``tau``, one inferred rink point at the 72-in report grade.
The product table is untouched by construction: this pass never writes
into tracks, never feeds tracker state, and runs strictly after all
emission policies (codex P3 r1 f1 immutable-baseline contract; the val40
efficacy gate for this surface passed 2026-08-10: 52.5% of silence at
71.1% within-72).

Bit-parity with the training/dump surface (r1 f4, r2):

- features go through the ONE canonical builder (`selector_features`),
  which re-quantizes candidate xy/score to the dump's 0.1 in / 4 dp;
- baseline emissions are read at the tracks-file 0.1-in precision — the
  same rounding the dump recorded;
- v2b modes are computed at the SUPERVISION-lattice frame nearest each
  funnel frame (<= 2 native frames; the lattices are phase-offset), with
  the store builder's exact decode->resize->RGB path and the training
  input math shared via ``compute_ice_coord_channels`` — NOT at the
  funnel frame itself, which would silently skew inputs off the training
  distribution;
- Reference data is never read here (r2: the pass must be production-computable on
  every frame; scoring against reference data happens only in eval harnesses).

Run::

    python -m deephockeyvision.puck.prior_inferred_pass \
        --clips-file clips.txt --batch-dir <camera_dir> \
        --tracks-dir <puck_tracks> --candidates-dir <puck_candidates> \
        --window-file windows.json --out-dir <run>/prior_inferred
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from deephockeyvision.model_registry import path as model_path
import time
from pathlib import Path

import numpy as np

from deephockeyvision.puck.selector_features import (
    build_proposals, check_manifest, coast_from_history, featurize_frame,
    manifest)
from deephockeyvision.device import default_device

PASS_VERSION = "prior_inferred_v001"
DEFAULT_SELECTOR = str(model_path("puck/prior_selector_v1.npz"))
# The selector moved from a pickle (.joblib) to plain arrays (.npz, read by
# ``deephockeyvision.tree_ensemble``) on 2026-11-26 with bit-identical
# probabilities. Sidecars that recorded the pickled
# file's hash are therefore still current: resume checks compare identities.
SELECTOR_SHA256_ALIASES = {
    "d8c8794eb98278dde6e0a715b1ef6c6ca2c1360d2986330e3477e052e2cf96c2":
        "784136f34cab175a23a181cf68b6153bc5fa8c0b2604f73b8a294afad5a795df",
}


def selector_identity(sha256: str | None) -> str | None:
    """The selector a hash stands for (the converted file maps to its source)."""
    return SELECTOR_SHA256_ALIASES.get(sha256, sha256)
DEFAULT_V2B = str(model_path("puck/occlusion_prior_v2b.pt"))
DEFAULT_TAU = 0.26
STORE_WIDTH = 768
NMS_IN = 36.0
K_MODES = 5


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolver_lattice_frame(fi: int, lo: int, hi: int) -> int | None:
    """Nearest supervision-lattice frame (lo + 2n within [lo, hi]) to ``fi``,
    at distance <= 2; earlier frame wins ties (the dump join's rule)."""
    if hi < lo:
        return None
    p0 = lo + 2 * ((fi - lo) // 2)
    best, bd = None, 3
    for p in (p0, p0 + 2):
        if lo <= p <= hi and abs(p - fi) < bd:
            best, bd = p, abs(p - fi)
    return best


class ModeComputer:
    """v2b top-5 rink-NMS modes at supervision-lattice frames.

    Replicates the store pipeline bit-for-bit: cv2 seek/decode -> INTER_AREA
    resize to the 768-wide store size -> BGR->RGB -> ImageNet normalize ->
    shared ice-coord channels + crowd mask -> v2b -> the modes readout used
    for training dumps (argsort cells, clipped offsets, 36-in NMS).
    """

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        device = device or default_device()
        import torch
        from deephockeyvision.puck.occlusion_prior_model import build_model

        self.torch = torch
        self.device = device
        self.model = build_model(backbone="resnet50", pretrained=False)  # every weight comes from the checkpoint
        from deephockeyvision.model_io import load_checkpoint
        ck = load_checkpoint(str(checkpoint), map_location="cpu")
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.checkpoint_step = ck.get("step")

    def modes_for_clip(self, clip_id: str, season_start: int,
                       base_directory: str, batch_dir: Path,
                       frames: list[int],
                       video_path: Path | None = None,
                       *,
                       shared_pool=None,
                       fast_read: bool | None = None) -> dict[int, np.ndarray]:
        import cv2

        from deephockeyvision.alignment.temporal import config as t_config
        from deephockeyvision.puck.camera_interp import BatchCameraSource
        from deephockeyvision.puck.fused_inferred_pass import (
            fast_video_read_enabled,
            iter_selected_frames_pipelined,
            open_video_capture,
        )
        from deephockeyvision.puck.occlusion_prior_model import (
            IMAGENET_MEAN, IMAGENET_STD, cell_centre_uv,
            compute_ice_coord_channels)

        if not frames:
            return {}
        cameras = BatchCameraSource.load(batch_dir, clip_id)
        if cameras is None:
            return {}
        video = (Path(video_path) if video_path is not None else
                 t_config.goal_videos_dir(season_start, base_directory)
                 / f"{clip_id}.mp4")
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
            cell_w, cell_h = width / grid_w, height / grid_h
            n_cells = grid_w * grid_h

            want = sorted(set(frames))
            out: dict[int, np.ndarray] = {}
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
                                logits, offsets = self.model(x)
                        else:
                            logits, offsets = self.model(x)
                    grid = logits[:, :n_cells].float().cpu().numpy()
                    offs = offsets.float().cpu().numpy()
                    for b, (fi, _cam, H) in enumerate(meta_list):
                        order = np.argsort(-grid[b])
                        picks: list[tuple[float, float, float]] = []
                        for cell in order:
                            if len(picks) == K_MODES:
                                break
                            cy, cx = divmod(int(cell), grid_w)
                            u, v = cell_centre_uv(int(cell), width, height,
                                                  grid_w, grid_h)
                            u += float(np.clip(offs[b, 0, cy, cx], -1, 1)) * cell_w
                            v += float(np.clip(offs[b, 1, cy, cx], -1, 1)) * cell_h
                            q = H @ np.array([u / sx, v / sy, 1.0])
                            xy = q[:2] / q[2]
                            if any(np.hypot(xy[0] - p[0], xy[1] - p[1]) < NMS_IN
                                   for p in picks):
                                continue
                            picks.append((float(xy[0]), float(xy[1]),
                                          float(grid[b, cell])))
                        arr = np.zeros((K_MODES, 3), np.float32)
                        if picks:
                            arr[: len(picks)] = np.array(picks, np.float32)
                        out[fi] = arr
                return out

            decoded: dict[int, np.ndarray] = {}
            cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
            pos = want[0]
            remaining = set(want)
            while remaining and pos <= want[-1]:
                ok, frame = cap.read()
                if not ok:
                    break
                if pos in remaining:
                    small = cv2.resize(frame, (width, height),
                                       interpolation=cv2.INTER_AREA)
                    decoded[pos] = small[:, :, ::-1].copy()  # BGR -> RGB
                    remaining.discard(pos)
                pos += 1

            batch_x, batch_meta = [], []

            def flush():
                if not batch_x:
                    return
                x = torch.from_numpy(np.stack(batch_x)).to(self.device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")):
                    logits, offsets = self.model(x)
                grid = logits[:, :n_cells].float().cpu().numpy()
                offs = offsets.float().cpu().numpy()
                for b, (fi, H) in enumerate(batch_meta):
                    order = np.argsort(-grid[b])
                    picks: list[tuple[float, float, float]] = []
                    for cell in order:
                        if len(picks) == K_MODES:
                            break
                        cy, cx = divmod(int(cell), grid_w)
                        u, v = cell_centre_uv(int(cell), width, height,
                                              grid_w, grid_h)
                        u += float(np.clip(offs[b, 0, cy, cx], -1, 1)) * cell_w
                        v += float(np.clip(offs[b, 1, cy, cx], -1, 1)) * cell_h
                        q = H @ np.array([u / sx, v / sy, 1.0])
                        xy = q[:2] / q[2]
                        if any(np.hypot(xy[0] - p[0], xy[1] - p[1]) < NMS_IN
                               for p in picks):
                            continue
                        picks.append((float(xy[0]), float(xy[1]),
                                      float(grid[b, cell])))
                    arr = np.zeros((K_MODES, 3), np.float32)
                    if picks:
                        arr[: len(picks)] = np.array(picks, np.float32)
                    out[fi] = arr
                batch_x.clear()
                batch_meta.clear()

            for fi in want:
                img_u8 = decoded.get(fi)
                cam = cameras.camera_at_frame(fi, nat_w, nat_h)
                if img_u8 is None or cam is None:
                    continue
                h_i2r = np.asarray(cam.h_image_to_rink,
                                   dtype=np.float32).reshape(9)
                img = img_u8.astype(np.float32) / 255.0
                img = (img - IMAGENET_MEAN) / IMAGENET_STD
                coords, keep = compute_ice_coord_channels(
                    h_i2r, pix_h, width, height, grid_w, grid_h)
                img *= keep[:, :, None]
                x = np.concatenate([img.transpose(2, 0, 1), coords], axis=0)
                batch_x.append(x)
                batch_meta.append((fi, h_i2r.reshape(3, 3).astype(np.float64)))
                if len(batch_x) == 24:
                    flush()
            flush()
            return out
        finally:
            if own_cap is not None:
                own_cap.release()


def process_clip(clip_id: str, *, season_start: int, base_directory: str,
                 batch_dir: Path, tracks_dir: Path, candidates_dir: Path,
                 selector, tau: float,
                 mode_computer: ModeComputer,
                 video_path: Path | None = None,
                 tracks_suffix: str = ".json",
                 shared_pool=None,
                 fast_read: bool | None = None) -> dict | None:
    import cv2

    from deephockeyvision.alignment.temporal import config as t_config
    from deephockeyvision.alignment.temporal.clock_window import load_clock_window

    cand_path = candidates_dir / f"{clip_id}.json"
    tracks_path = tracks_dir / f"{clip_id}{tracks_suffix}"
    if not cand_path.exists() or not tracks_path.exists():
        return None
    cache = json.loads(cand_path.read_text(encoding="utf-8"))
    tracks = json.loads(tracks_path.read_text(encoding="utf-8"))
    from deephockeyvision.tracking.camera_validity import CameraValidity
    camera_path = Path(batch_dir) / f"{clip_id}.json"
    validity = CameraValidity(json.loads(camera_path.read_text(encoding="utf-8"))
                              if camera_path.exists() else {})
    emit_by_fi = {int(f["fi"]): (float(f["x"]), float(f["y"]))
                  for f in tracks.get("frames", [])}
    lattice = [(int(fr["fi"]), float(fr["t"]),
                [(float(c["x_in"]), float(c["y_in"]), float(c["score"]))
                 for c in fr["candidates"]])
               for fr in cache.get("frames", [])]
    lattice.sort(key=lambda r: r[1])
    if not lattice:
        return None
    silent = [(fi, t, cands) for fi, t, cands in lattice
              if fi not in emit_by_fi]

    # supervision-lattice targets for the mode pass: the training modes were
    # computed on the RESOLVER's clock-window lattice (phase-offset from the
    # funnel lattice by up to one native frame), so reconstruct that lattice
    # with the resolver's own window source — production-computable (clock,
    # no reference data).
    try:
        window = load_clock_window(clip_id, season_start=season_start,
                                   base_directory=base_directory)
    except Exception:  # full-game segments have no clock sidecar
        window = None
    video = (Path(video_path) if video_path is not None else
             t_config.goal_videos_dir(season_start, base_directory)
             / f"{clip_id}.mp4")
    if window:
        if shared_pool is not None:
            fps = shared_pool.fps(video)
        else:
            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
            cap.release()
        lo = int(round(float(window[0]) * fps))
        hi = int(round(float(window[1]) * fps))
    else:  # no clock window: fall back to the funnel lattice bounds
        lo, hi = lattice[0][0], lattice[-1][0]
    mode_frames = sorted({
        m for fi, _t, _c in silent
        if not validity.blocked_at_frame(fi)
        and (m := resolver_lattice_frame(fi, lo, hi)) is not None
    })
    extra_mode_kwargs = {}
    if shared_pool is not None:
        extra_mode_kwargs["shared_pool"] = shared_pool
    if fast_read is not None:
        extra_mode_kwargs["fast_read"] = fast_read
    modes_by_frame = mode_computer.modes_for_clip(
        clip_id, season_start, base_directory, batch_dir, mode_frames,
        video_path=video_path, **extra_mode_kwargs)
    zero_modes = np.zeros((K_MODES, 3), np.float32)

    hist: list[tuple[float, tuple[float, float]]] = []
    rows = []
    n_scored = 0
    for fi, t, cands in lattice:
        if validity.blocked_at_frame(fi):
            hist.clear()
            continue
        emit = emit_by_fi.get(fi)
        if emit is None:
            coast_xy, coast_age = coast_from_history(hist, t)
            mf = resolver_lattice_frame(fi, lo, hi)
            modes = modes_by_frame.get(mf, zero_modes) if mf is not None \
                else zero_modes
            props = build_proposals(cands, modes, coast_xy)
            if props:
                X = featurize_frame(props, modes, coast_xy, coast_age, None)
                prob = selector.predict_proba(X)[:, 1]
                j = int(np.argmax(prob))
                n_scored += 1
                if prob[j] >= tau:
                    p = props[j]
                    src = ("candidate" if p.is_candidate
                           else "mode" if p.is_mode else "coast")
                    rows.append({"fi": fi, "t": round(t, 4),
                                 "x": round(p.x, 1), "y": round(p.y, 1),
                                 "prob": round(float(prob[j]), 4),
                                 "source": src})
        else:
            hist.append((t, emit))          # baseline history ONLY (f1)
            hist = hist[-2:]
    return {
        "clip_id": clip_id,
        "version": PASS_VERSION,
        "tau": tau,
        "n_lattice_frames": len(lattice),
        "n_silent_frames": len(silent),
        "n_scored": n_scored,
        "n_inferred": len(rows),
        "camera_fingerprint": tracks.get("camera_fingerprint"),
        "extraction_k": cache.get("k"),
        "frames": rows,
    }


def main(argv: list[str] | None = None) -> int:
    from deephockeyvision.alignment.temporal import config as t_config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", default=None)
    ap.add_argument("--clips-file", default=None)
    ap.add_argument("--batch-dir", required=True)
    ap.add_argument("--tracks-dir", required=True)
    ap.add_argument("--candidates-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window-file", default=None,
                    help="accepted for orchestrator compatibility; the mode "
                         "lattice derives from load_clock_window (the "
                         "resolver's window source), not this file")
    ap.add_argument("--tracks-suffix", default=".json",
                    help="tracks filename suffix after the clip id "
                         "(full-game layout: '.puck.json')")
    ap.add_argument("--video-file", default=None,
                    help="single source video for EVERY clip (full-game "
                         "segment layout: candidate fi values are native "
                         "game-video frames). Default: goal_videos/{clip}.mp4")
    ap.add_argument("--selector", default=DEFAULT_SELECTOR)
    ap.add_argument("--v2b-checkpoint", default=DEFAULT_V2B)
    ap.add_argument("--tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--season-start", type=int,
                    default=t_config.DEFAULT_SEASON_START)
    ap.add_argument("--base-directory",
                    default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args(argv)

    if args.clips_file:
        clips = [c.strip() for c in Path(args.clips_file).read_text().splitlines()
                 if c.strip()]
    elif args.clips:
        clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    else:
        raise SystemExit("provide --clips or --clips-file")
    from deephockeyvision.tree_ensemble import load_one
    selector = load_one(args.selector)
    man_path = Path(args.selector).with_suffix(".manifest.json")
    check_manifest(json.loads(man_path.read_text()))  # fail closed (f4)
    provenance = {
        "version": PASS_VERSION,
        "selector": str(args.selector),
        "selector_sha256": _sha256(args.selector),
        "feature_manifest": manifest(),
        "v2b_checkpoint": str(args.v2b_checkpoint),
        "v2b_sha256": _sha256(args.v2b_checkpoint),
        "tau": args.tau,
        "batch_dir": str(args.batch_dir),
    }
    mode_computer = ModeComputer(args.v2b_checkpoint, device=args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=1))

    from deephockeyvision.puck.fused_inferred_pass import (
        SharedVideoCapturePool,
        fast_video_read_enabled,
    )

    use_fast = fast_video_read_enabled()
    t0 = time.time()
    n_rows_total = 0
    pool_ctx = SharedVideoCapturePool(fast_read=True) if use_fast else None
    try:
        for i, cid in enumerate(clips, 1):
            rep = process_clip(
                cid, season_start=args.season_start,
                base_directory=args.base_directory, batch_dir=Path(args.batch_dir),
                tracks_dir=Path(args.tracks_dir),
                candidates_dir=Path(args.candidates_dir),
                selector=selector, tau=args.tau,
                mode_computer=mode_computer,
                video_path=Path(args.video_file) if args.video_file else None,
                tracks_suffix=args.tracks_suffix,
                shared_pool=pool_ctx,
                fast_read=use_fast)
            if rep is None:
                print(f"[{i}/{len(clips)}] {cid} SKIP (missing tracks/candidates)",
                      flush=True)
                continue
            rep["provenance"] = provenance
            (out_dir / f"{cid}.json").write_text(json.dumps(rep, indent=1),
                                                 encoding="utf-8")
            n_rows_total += rep["n_inferred"]
            print(f"[{i}/{len(clips)}] {cid} silent={rep['n_silent_frames']} "
                  f"inferred={rep['n_inferred']} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    finally:
        if pool_ctx is not None:
            pool_ctx.close()
    print(f"DONE {len(clips)} clips, {n_rows_total} inferred points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
