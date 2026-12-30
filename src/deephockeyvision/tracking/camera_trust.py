"""Non-broadcast camera runs: detect, untrust, and re-smooth around them.

Broadcasts cut away from the game camera (replays, on-glass and
reverse angles, bench/crowd shots); the solver keeps explaining those
pictures from the pinned broadcast mount and the smoother — which
deliberately distrusts the raw gate because 81-87% of raw failures are
recoverable template-prior errors — rescues and interpolates straight
through them. Measured on 2025030315: 21.1% of frames raw-fail, 65.8% of
those end final-trusted, and ~38k player-XY samples + 40 entry claims rode
on distrusted runs.

The detector is a segmentation-agreement feature: project the rink
model through the smoothed camera and score it against the feature_seg
masks. Per-frame confidence cannot see this failure (an underdetermined
2-3-feature fit scores chamfer ~0 while pointing at the wrong ice; the
on-glass specimen fit 0.0 px on FIVE features); agreement makes the
dropped features and the unexplained segmentation testify.

Hand-labeled provenance for every constant (three corpora
measured 2026-08-03..04):

* rule ``sustained AND raw_pass<0.30 AND model_covered<0.60``: 15/15
  confirmed flags, 0 false flags (incl. ~40 runs inside labeled
  broadcast spans); control cov p10 0.73-0.80 vs candidate p50 0.18-0.31
  on all three corpora (dead zone 0.48-0.80).
* the raw-distrust conjunct is what keeps SMOOTHER CONTAMINATION out of
  the veto: a smoother segment spanning a cut blends rescued wrong-camera
  observations with genuine broadcast solves, so the segment tail carries
  good raw solves (prior-dev 8-19 px) under a poisoned smoothed camera
  (cov 0.054) until the next segment split. The remedy is not to untrust
  the tail but to RE-SMOOTH with the flagged observations excluded — the
  exclusion creates the segment split at the cut, and the tail recovers
  from its own good solves.
* run unit = (smoother segment) x raw-gate-state sub-runs with <=3-frame
  blip hysteresis; segment_id alone left wrong-camera stretches embedded
  in mostly-good segments (seg47: 72% good frames). Two unit refinements
  from the labels: agreement CHANGE-POINT sub-splits (a fused
  on-glass+broadcast run diluted its median to 0.605 and dodged the
  threshold at fin_pass 0.97; per-frame cov separates 0.28-0.47 vs
  0.81-0.85 at exactly the labeled boundary) and STUB ABSORPTION
  (sub-gate runs of 5-11 samples contiguous with flagged runs, cov
  <=0.09, all final-trusted before this stage).
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from deephockeyvision.rink.provenance import source_sha256
from deephockeyvision.tracking.camera_geometry import CameraParams

# ---------------------------------------------------------------- constants
SUSTAINED_MIN_SAMPLES = 12       # ~0.8 s at stride 4 / 60 fps
RAW_DISTRUST_MAX = 0.30
COVERED_VETO_MAX = 0.60          # dead zone 0.48-0.80 on three corpora
STATE_BLIP_SAMPLES = 3
AGREE_W, AGREE_H = 960, 540
AGREE_TOL_PX = 12.0              # ~1.2% of width at the agreement resolution
FRAMES_PER_RUN = 3
# change-point sub-split: densify when a run's sampled covs straddle the
# threshold by this much, split where consecutive covs jump by it
SPLIT_DELTA = 0.30
DENSIFY_STEP = 3                 # every 3rd payload sample when densifying
CAMERA_TRUST_CONTRACT = "camera_trust_v001"


def production_trust_config() -> dict:
    """Pin every run-selection setting and its implementation in provenance."""
    return {"contract": CAMERA_TRUST_CONTRACT,
            "sustained": SUSTAINED_MIN_SAMPLES,
            "raw_distrust_max": RAW_DISTRUST_MAX, "covered_veto_max": COVERED_VETO_MAX,
            "state_blip_samples": STATE_BLIP_SAMPLES, "frames_per_run": FRAMES_PER_RUN,
            "split_delta": SPLIT_DELTA, "densify_step": DENSIFY_STEP,
            "agreement_size": [AGREE_W, AGREE_H], "agreement_tol_px": AGREE_TOL_PX,
            "source_sha256": source_sha256(Path(__file__))}


def trust_payload_valid(payload: dict) -> bool:
    """A stamp alone cannot bless missing verdicts or re-trusted bad frames."""
    stage = payload.get("camera_trust_stage") or {}
    frames = payload.get("frames") or []
    return (stage.get("contract") == CAMERA_TRUST_CONTRACT and bool(frames)
            and all(f.get("camera_trust") in ("broadcast", "non_broadcast") for f in frames)
            and all(not f.get("passed_gate") for f in frames
                    if f.get("camera_trust") == "non_broadcast")
            and stage.get("n_flagged_frames") == sum(
                f.get("camera_trust") == "non_broadcast" for f in frames))


# ------------------------------------------------------------- agreement
def frame_agreement(masks: dict, camera: dict, *, width: int = AGREE_W,
                    height: int = AGREE_H, tol_px: float = AGREE_TOL_PX) -> dict:
    """Two-way agreement between the projected rink model and seg masks.

    ``model_covered``: fraction of in-view projected curve points whose
    same-feature mask lies within ``tol_px``  (low = the camera does not
    look at what it claims). ``seg_explained``: fraction of mask pixels
    within ``tol_px`` of the projected same-feature curve. ``masks`` are
    booleans at (height, width), keyed by feature name (feature_seg
    output); ``camera`` is a ``frames[i]["camera"]`` record.
    """
    from deephockeyvision.alignment.temporal import config as t_config
    from deephockeyvision.rink.sam_camera import rink_primitives as prim
    from deephockeyvision.rink.sam_camera.camera_model import project_points
    from deephockeyvision.rink.sam_camera.rink_primitives import goal_lines

    geometry = t_config.rink_geometry()
    params = CameraParams.from_record(camera)
    try:
        hom = params.rink_to_image(width, height)
        curves = dict(prim.focus_primitives(hom, geometry=geometry))
        curves["red_goal_line"] = goal_lines(geometry)
    except Exception:
        return {"seg_px": 0, "seg_explained": None, "model_covered": None}

    def project(world):
        t = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
        px, depth = project_points(
            t(params.center), t([params.target[0], params.target[1], 0.0]),
            t(np.deg2rad(params.roll_deg)), t(np.deg2rad(params.fov_deg)),
            t(np.asarray(world, dtype=float)), width, height)
        return px.numpy(), depth.numpy()

    seg_px = 0
    explained = 0.0
    covered_n = covered_hit = 0
    for name, world in curves.items():
        mask = masks.get(name)
        px, depth = project(world)
        ok = ((depth > 0)
              & (px[:, 0] > -40) & (px[:, 0] < width + 40)
              & (px[:, 1] > -40) & (px[:, 1] < height + 40))
        pts = px[ok]
        if mask is not None and mask.any():
            seg_px += int(mask.sum())
            if len(pts):
                canvas = np.zeros((height, width), np.uint8)
                p = np.clip(pts, [0, 0], [width - 1, height - 1]).astype(int)
                canvas[p[:, 1], p[:, 0]] = 1
                canvas = cv2.dilate(canvas, np.ones((3, 3), np.uint8))
                dist = cv2.distanceTransform(1 - canvas, cv2.DIST_L2, 3)
                explained += float((dist[mask] <= tol_px).sum())
        if len(pts) and mask is not None:
            inv = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
            pi = np.clip(pts, [0, 0], [width - 1, height - 1]).astype(int)
            covered_n += len(pi)
            covered_hit += int((inv[pi[:, 1], pi[:, 0]] <= tol_px).sum())
    return {
        "seg_px": int(seg_px),
        "seg_explained": None if seg_px == 0 else round(explained / seg_px, 4),
        "model_covered": None if covered_n == 0 else round(covered_hit / covered_n, 4),
    }


# ------------------------------------------------------------- run mining
@dataclass
class Run:
    lo: int                      # payload frame INDEXES (not source frames)
    hi: int                      # inclusive
    sid: int
    raw_pass: float
    cov: float | None = None     # median sampled model_covered
    cov_samples: list = field(default_factory=list)  # (payload_idx, cov)
    flagged: bool = False
    absorbed_into: int | None = None
    split_from: int | None = None

    @property
    def n(self) -> int:
        return self.hi - self.lo + 1


def mine_state_runs(frames: list[dict]) -> list[Run]:
    """(segment_id x raw-gate-state) runs with blip hysteresis."""
    sids = [f.get("segment_id", -1) for f in frames]
    raw = [bool(f.get("passed_gate_raw", f.get("passed_gate"))) for f in frames]
    runs: list[Run] = []
    start = 0
    for seg_start in range(1, len(frames) + 1):
        if seg_start == len(frames) or sids[seg_start] != sids[start]:
            states = raw[start:seg_start]
            i = 0
            while i < len(states):     # absorb blips inside the segment
                j = i
                while j < len(states) and states[j] == states[i]:
                    j += 1
                if j - i <= STATE_BLIP_SAMPLES and i > 0 and j < len(states):
                    for k in range(i, j):
                        states[k] = states[i - 1]
                i = j
            run_start = 0
            for i in range(1, len(states) + 1):
                if i == len(states) or states[i] != states[run_start]:
                    lo, hi = start + run_start, start + i - 1
                    n_pass = sum(raw[lo:hi + 1])
                    runs.append(Run(lo=lo, hi=hi, sid=sids[start],
                                    raw_pass=n_pass / (hi - lo + 1)))
                    run_start = i
            start = seg_start
    return runs


def sample_indices(run: Run, k: int = FRAMES_PER_RUN) -> list[int]:
    if run.n <= k:
        return list(range(run.lo, run.hi + 1))
    return sorted({run.lo + round((run.n - 1) * i / (k - 1)) for i in range(k)})


def split_on_change_points(run: Run, covs: list[tuple[int, float]]) -> list[Run]:
    """Sub-split a run where densified agreement jumps by SPLIT_DELTA.

    The fused on-glass+broadcast specimen: one 94-sample run, on-glass covs
    0.28-0.47 then broadcast 0.81-0.85 — the fused median 0.605 dodged the
    veto while the smoother trusted 97% of it.
    """
    covs = sorted(c for c in covs if c[1] is not None)
    if len(covs) < 4:
        return [run]
    cuts = []
    for (i0, c0), (i1, c1) in zip(covs, covs[1:]):
        if abs(c1 - c0) >= SPLIT_DELTA:
            cuts.append((i0 + i1 + 1) // 2)
    if not cuts:
        return [run]
    bounds = [run.lo] + cuts + [run.hi + 1]
    out = []
    for lo, hi in zip(bounds, bounds[1:]):
        if hi <= lo:
            continue
        sub = Run(lo=lo, hi=hi - 1, sid=run.sid, raw_pass=run.raw_pass,
                  split_from=run.lo)
        sub.cov_samples = [(i, c) for i, c in covs if lo <= i < hi]
        vals = [c for _i, c in sub.cov_samples]
        sub.cov = float(np.median(vals)) if vals else None
        out.append(sub)
    return out


# ------------------------------------------------------------ refinement
def refine_smoothed(raw_payload: dict, smoothed_payload: dict, *,
                    score_frame, smooth_kwargs: dict | None = None,
                    reuse_runs: list[dict] | None = None) -> tuple[dict, list[dict]]:
    """Flag non-broadcast runs on a smoothed payload and re-smooth without them.

    ``score_frame(payload_index) -> cov | None`` supplies per-frame
    agreement against the PASS-1 smoothed camera (decode + feature_seg live
    with the caller: offline it reads the video; inside the batch pipeline
    the masks are already in memory). Returns the refined payload and the
    runs table. The refined payload carries per-frame ``camera_trust``,
    ``passed_gate`` forced False on flagged runs, and ``camera_runs``.
    """
    from deephockeyvision.tracking.camera_smooth import smooth_cameras_p1

    frames = smoothed_payload["frames"]
    if reuse_runs is not None:
        # resume path: verdicts were already computed (and possibly
        # audited); only the re-smooth + serialization re-runs
        runs = [Run(lo=r["lo"], hi=r["hi"], sid=r.get("sid", -1),
                    raw_pass=float(r["raw_pass"]), cov=r.get("model_covered"),
                    flagged=bool(r["flagged"]),
                    absorbed_into=-1 if r.get("absorbed") else None,
                    split_from=-1 if r.get("split") else None)
                for r in reuse_runs]
        return _finish(raw_payload, frames, runs, smooth_kwargs)
    runs = mine_state_runs(frames)

    # score veto-eligible runs (and keep their samples for splitting)
    for run in runs:
        if run.raw_pass >= RAW_DISTRUST_MAX:
            continue
        for i in sample_indices(run):
            cov = score_frame(i)
            if cov is not None:
                run.cov_samples.append((i, cov))
        vals = [c for _i, c in run.cov_samples]
        run.cov = float(np.median(vals)) if vals else None

    # densify + sub-split runs whose samples straddle the threshold.
    # A split exists to rescue SUSTAINED broadcast tails (the fused
    # on-glass+broadcast specimen); sub-gate fragments carry 1-2 noisy
    # samples and must INHERIT the parent's verdict — without this, 3-5
    # sample fragments escaped inside labeled non-broadcast spans
    # (seg01 f7340: n=3, one 0.63 sample inside a cov-0.0 run).
    def _veto(n, raw_pass, cov):
        return bool(n >= SUSTAINED_MIN_SAMPLES and raw_pass < RAW_DISTRUST_MAX
                    and cov is not None and cov < COVERED_VETO_MAX)

    final_runs: list[Run] = []
    for run in runs:
        vals = [c for _i, c in run.cov_samples]
        if (run.raw_pass < RAW_DISTRUST_MAX and len(vals) >= 2
                and run.n >= SUSTAINED_MIN_SAMPLES
                and (max(vals) - min(vals) >= SPLIT_DELTA)):
            dense = list(run.cov_samples)
            for i in range(run.lo, run.hi + 1, DENSIFY_STEP):
                if all(i != j for j, _c in dense):
                    cov = score_frame(i)
                    if cov is not None:
                        dense.append((i, cov))
            parent_vals = [c for _i, c in dense if c is not None]
            parent_cov = float(np.median(parent_vals)) if parent_vals else None
            parent_flag = _veto(run.n, run.raw_pass, parent_cov)
            for part in split_on_change_points(run, dense):
                if part.n < SUSTAINED_MIN_SAMPLES:
                    part.flagged = parent_flag
                    if parent_flag:
                        part.absorbed_into = run.lo
                final_runs.append(part)
        else:
            final_runs.append(run)
    runs = sorted(final_runs, key=lambda r: r.lo)

    # veto (fragments that inherited a parent flag keep it)
    for run in runs:
        run.flagged = run.flagged or _veto(run.n, run.raw_pass, run.cov)

    # stub absorption: sub-gate distrusted runs contiguous with a flagged
    # run, agreement-consistent (three labeled specimens: n=5/6/11, cov<=0.09,
    # every one final-trusted before this stage)
    for k, run in enumerate(runs):
        if run.flagged or run.raw_pass >= RAW_DISTRUST_MAX or run.n >= SUSTAINED_MIN_SAMPLES:
            continue
        for nb in (k - 1, k + 1):
            if 0 <= nb < len(runs) and runs[nb].flagged and abs(
                    (runs[nb].lo - run.hi if nb > k else run.lo - runs[nb].hi)) <= 1:
                if run.cov is None:
                    for i in sample_indices(run, 2):
                        cov = score_frame(i)
                        if cov is not None:
                            run.cov_samples.append((i, cov))
                    vals = [c for _i, c in run.cov_samples]
                    run.cov = float(np.median(vals)) if vals else None
                if run.cov is not None and run.cov < COVERED_VETO_MAX:
                    run.flagged = True
                    run.absorbed_into = runs[nb].lo
                break

    return _finish(raw_payload, frames, runs, smooth_kwargs)


def _finish(raw_payload: dict, frames: list[dict], runs: list[Run],
            smooth_kwargs: dict | None) -> tuple[dict, list[dict]]:
    from deephockeyvision.tracking.camera_smooth import smooth_cameras_p1

    excluded = np.zeros(len(frames), dtype=bool)
    for run in runs:
        if run.flagged:
            excluded[run.lo:run.hi + 1] = True

    # pass 2: re-smooth without the flagged observations. The exclusion
    # leaves a solve gap at the cut, so segmentation splits there and the
    # contaminated tail re-anchors on its own good solves.
    result = smooth_cameras_p1(raw_payload, exclude_observations=excluded,
                               **(smooth_kwargs or {}))
    refined = result.reproject_payload(raw_payload)
    for i, frame in enumerate(refined["frames"]):
        frame["camera_trust"] = "non_broadcast" if excluded[i] else "broadcast"
        if excluded[i]:
            frame["passed_gate"] = False
    src_fi = [f["frame_index"] for f in frames]
    table = [{
        "f_lo": src_fi[r.lo], "f_hi": src_fi[r.hi], "n": r.n, "sid": r.sid,
        "raw_pass": round(r.raw_pass, 3),
        "model_covered": None if r.cov is None else round(r.cov, 4),
        "flagged": r.flagged,
        "absorbed": r.absorbed_into is not None,
        "split": r.split_from is not None,
    } for r in runs]
    refined["camera_trust_stage"] = {
        "contract": CAMERA_TRUST_CONTRACT,
        "constants": {"sustained": SUSTAINED_MIN_SAMPLES,
                      "raw_distrust_max": RAW_DISTRUST_MAX,
                      "covered_veto_max": COVERED_VETO_MAX},
        "n_flagged_runs": int(sum(r.flagged for r in runs)),
        "n_flagged_frames": int(excluded.sum()),
    }
    refined["camera_runs"] = table
    return refined, table


# ------------------------------------------------------------------- CLI
def _score_frame_factory(smoothed_payload: dict, model, device: str):
    """Offline scorer: decode from the payload's own video, feature_seg, agree."""
    from deephockeyvision.rink.feature_seg import infer as fs_infer

    cap = cv2.VideoCapture(smoothed_payload["video_path"])
    frames = smoothed_payload["frames"]
    cache: dict[int, float | None] = {}

    def score(i: int):
        if i in cache:
            return cache[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frames[i]["frame_index"])
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"camera trust: failed to decode frame {frames[i]['frame_index']}")
        if not frames[i].get("camera"):
            cache[i] = None
            return None
        pred = fs_infer.predict_frames(
            model, [cv2.resize(img, (AGREE_W, AGREE_H))], device=device, sub_batch=1)[0]
        cov = frame_agreement(pred["masks"], frames[i]["camera"])["model_covered"]
        cache[i] = cov
        return cov

    score.close = cap.release
    return score


def main(argv: list[str] | None = None) -> int:
    from dataclasses import asdict

    from deephockeyvision.alignment.temporal import config as t_config
    from deephockeyvision.rink.feature_seg import infer as fs_infer
    from deephockeyvision.rink.feature_seg import production_checkpoint
    from deephockeyvision.rink.provenance import (camera_smoother_provenance,
                                              is_valid_stamp)
    from deephockeyvision.tracking.camera_smooth import CameraSmoothP1Config

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", required=True, help="pre-smooth camera payloads")
    ap.add_argument("--smoothed-dir", required=True, help="pass-1 smoothed payloads")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--clips", default=None, help="comma list; default: all in smoothed-dir")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--season-start", type=int, default=t_config.DEFAULT_SEASON_START)
    ap.add_argument("--reuse-runs-from", default=None,
                    help="prior out-dir: reuse its camera_runs (skip agreement "
                         "scoring) and only re-smooth + stamp")
    args = ap.parse_args(argv)

    raw_dir, smoothed_dir = Path(args.raw_dir), Path(args.smoothed_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_dir = Path(args.reuse_runs_from) if args.reuse_runs_from else None
    model = None
    if reuse_dir is None:
        model_path = args.model or str(production_checkpoint(args.season_start))
        model = fs_infer.load(model_path, device=args.device)

    # the re-smooth runs the CURRENT production smoother config (the shipped
    # full-game generation predates the cold-veto default; promotion is to
    # "current config + trust", both independently validated)
    cfg = CameraSmoothP1Config()

    names = (args.clips.split(",") if args.clips
             else [p.stem for p in sorted(smoothed_dir.glob("*.json"))])
    total_flagged = 0
    for name in names:
        smoothed = json.loads((smoothed_dir / f"{name}.json").read_text(encoding="utf-8"))
        raw = json.loads((raw_dir / f"{name}.json").read_text(encoding="utf-8"))
        raw_prov = raw.get("camera_provenance")
        if not is_valid_stamp(raw_prov):
            raise RuntimeError(f"{name}: raw camera payload has no valid provenance")
        sm_prov = (smoothed.get("camera_smooth") or {}).get("provenance") or {}
        diag = smoothed.get("camera_smooth") or {}
        smooth_kwargs = {"config": cfg}
        if diag.get("center_source") in ("game_bundle", "override") and diag.get("center_inches"):
            smooth_kwargs["center_override"] = tuple(diag["center_inches"])
        if diag.get("mount_inconsistent"):
            smooth_kwargs["mount_inconsistent"] = True

        if reuse_dir is not None:
            prior = json.loads((reuse_dir / f"{name}.json").read_text(encoding="utf-8"))
            fi_to_idx = {f["frame_index"]: i for i, f in enumerate(smoothed["frames"])}
            cov_by_span = {}

            def score(_i):  # scoring is skipped entirely on reuse
                return None

            refined, table = refine_smoothed(
                copy.deepcopy(raw), smoothed, score_frame=score,
                smooth_kwargs=smooth_kwargs,
                reuse_runs=[{**r,
                             "lo": fi_to_idx[r["f_lo"]],
                             "hi": fi_to_idx[r["f_hi"]]}
                            for r in prior.get("camera_runs", [])])
            del cov_by_span
        else:
            score = _score_frame_factory(smoothed, model, args.device)
            refined, table = refine_smoothed(copy.deepcopy(raw), smoothed,
                                             score_frame=score,
                                             smooth_kwargs=smooth_kwargs)
        refined["camera_smooth"]["provenance"] = camera_smoother_provenance(
            source_camera_fingerprint=raw_prov["fingerprint"],
            config={**asdict(cfg),
                    "camera_trust": {"contract": CAMERA_TRUST_CONTRACT,
                                     "sustained": SUSTAINED_MIN_SAMPLES,
                                     "raw_distrust_max": RAW_DISTRUST_MAX,
                                     "covered_veto_max": COVERED_VETO_MAX}},
            game_lock=bool(sm_prov.get("game_lock")),
            game_lock_members=sm_prov.get("game_lock_members") or [],
        )
        flagged = refined["camera_trust_stage"]["n_flagged_frames"]
        total_flagged += flagged
        out = out_dir / f"{name}.json"
        out.write_text(json.dumps(refined), encoding="utf-8")
        print(f"[camera_trust] {name}: {refined['camera_trust_stage']['n_flagged_runs']} "
              f"flagged runs / {flagged} frames -> {out}", flush=True)
    print(f"[camera_trust] done: {len(names)} clips, {total_flagged} flagged frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
