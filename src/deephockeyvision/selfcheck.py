"""Can this machine run DeepHockeyVision? ``deephockeyvision check``.

Reports the platform, the compute device the pipeline will use
(``device.default_device``), the external tools (ffmpeg; NVIDIA video decode;
the optional clock reader), verifies the model files, and runs every released
model once on synthetic input on that device, timing each. Nothing needs a
recording or the network. ``--detector`` also loads and runs the third-party
person detector (downloaded from Hugging Face the first time).

A model that fails here will fail in a real run: on a new platform this is the
first thing to try.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

from deephockeyvision import model_registry as reg
from deephockeyvision.device import default_device


def _frame(height: int = 720, width: int = 1280, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (height, width, 3), dtype=np.uint8)


def _crops(n: int = 4) -> list[np.ndarray]:
    return [_frame(120, 48, seed=i) for i in range(n)]


def _camera(device):
    from deephockeyvision.rink.feature_seg import infer
    model = infer.load(reg.path("rink/hrnet_w18_v3_multiseason.pt"), device=device)
    out = infer.predict_frame(model, _frame(), device=device)
    return f"{len(out)} outputs"


def _players(device):
    from deephockeyvision.identity.model import infer
    net = infer.load(reg.path("identity/convnext_tiny_v6_frozen/best.pt"), device=device)
    out = infer.predict(net, _crops(), device=device, preprocess_workers=1)
    return f"{len(net.player_ids)} players known; outputs {sorted(out)[:3]}"


def _numbers(device):
    from deephockeyvision.identity.number_reader import load_reader, tracklet_number_logp
    reader = load_reader(str(reg.path("identity/number_reader_v2/best.pt")), device=device)
    logp = tracklet_number_logp(reader, _crops(), device=device)
    return f"number posterior over {len(logp)} values"


def _roles(device):
    from deephockeyvision.identity.nonplayer_clf import CLASSES, load_classifier, predict_crops
    net = load_classifier(reg.path("identity/npclf_v1.pt"), device=device)
    probs = predict_crops(net, _crops(), device=device)
    return f"{probs.shape[0]} crops x {len(CLASSES)} classes"


def _ground_point(device):
    import torch

    from deephockeyvision.playerxy.infer import load_model
    from deephockeyvision.playerxy.model import N_SCALARS
    model = load_model(reg.path("playerxy/v003.pt"), device=device)
    n_scalars = int(getattr(model, "n_scalars", N_SCALARS))
    with torch.no_grad():
        channels = next(w for w in model.parameters() if w.dim() == 4).shape[1]  # image + mask channels
        out = model(torch.rand(2, channels, 256, 128, device=device), torch.rand(2, n_scalars, device=device))
    return f"outputs {sorted(out)}"


def _puck(device):
    from deephockeyvision.puck.infer import PuckInferencer
    inferencer = PuckInferencer.load(reg.path("puck/puck_net_v012.pt"), device=device)
    peaks = inferencer.infer([[_frame(seed=i) for i in range(inferencer.n_frames)]])
    return f"{inferencer.n_frames}-frame stacks; {len(peaks[0])} peaks"


def _puck_scene(device):
    import torch

    from deephockeyvision.puck.occupancy_inferred_pass import SceneEvidence
    scene = SceneEvidence(reg.path("puck/occlusion_prior_v2b.pt"), device=device)
    with torch.no_grad():
        logits, _ = scene.model(torch.rand(1, 5, 256, 448, device=device))
    return f"{logits.shape[1]} grid cells"


def _analytics(_device):
    from deephockeyvision.tree_ensemble import load_one
    model = load_one(reg.path("possession/gapfill_v002.npz"))
    probs = model.predict_proba(np.random.default_rng(0).normal(size=(10, model.n_features)))
    return f"{model.n_features} features -> {probs.shape[1]} classes (CPU)"


def _entity_puck(device):
    import torch

    from deephockeyvision.puck_entity import runtime as ep_rt
    from deephockeyvision.puck_entity.visual import StreamingDinoV2Extractor

    dev = torch.device(device)
    vis = StreamingDinoV2Extractor(dev, batch_size=2)
    crops = np.zeros((1, 196, 196, vis.in_chans), dtype=np.uint8)
    emb = vis._encode_batch_u8(crops)

    models, _ = ep_rt.load_production_models(device=dev, checkpoints=[reg.path(ep_rt.PRODUCTION_ENTITY_PUCK_P6_FILES[0])])
    m = models[0]
    B, T, K = 1, 4, 3
    with torch.no_grad():
        player_feat = torch.zeros(B, T, K, m.cfg.player_feat_dim, device=dev)
        global_feat = torch.zeros(B, T, m.cfg.global_feat_dim, device=dev)
        player_xy = torch.full((B, T, K, 2), 500.0, device=dev)
        player_present = torch.ones(B, T, K, dtype=torch.bool, device=dev)
        player_team = torch.tensor([[0, 0, 1]], dtype=torch.long, device=dev)
        time_mask = torch.ones(B, T, dtype=torch.bool, device=dev)
        player_vis = torch.zeros(B, T, K, m.cfg.vis_dim, device=dev)
        player_vis_valid = torch.ones(B, T, K, dtype=torch.bool, device=dev)
        out = m(player_feat, global_feat, player_xy, player_present, player_team, time_mask,
                player_vis=player_vis, player_vis_valid=player_vis_valid)
        ent_valid = torch.cat([time_mask.unsqueeze(-1), player_present], dim=2)

        ctrl = ep_rt.load_production_ctrl_heads(device=dev, checkpoints=[reg.path(ep_rt.PRODUCTION_CTRL_TO_FILES[0])])[0]
        ctrl_out, _ = ctrl(out["h"], out["owner_logits"], out["release_logits"], out["receive_logits"], ent_valid)

        t3d = ep_rt.load_production_traj3d_models(device=dev, checkpoints=[reg.path(ep_rt.PRODUCTION_TRAJ3D_FILES[0])])[0]
        L = 8
        t3d_out = t3d(
            torch.zeros(1, L, t3d.cfg.in_dim, device=dev),
            torch.full((1, L, 2), 500.0, device=dev),
            torch.full((1, L, 2), 500.0, device=dev),
            torch.zeros(1, L, 2, device=dev),
            torch.ones(1, L, dtype=torch.bool, device=dev),
        )

        ps = ep_rt.load_production_pre_shot_heads(device=dev, checkpoints=[reg.path(ep_rt.PRODUCTION_PRE_SHOT_FILES[0])])[0]
        W_ps = ps.cfg.lookback
        ps(torch.zeros(1, W_ps + 1, ps.cfg.time_feat_dim, device=dev),
           torch.zeros(1, W_ps, K, ps.cfg.cand_feat_dim, device=dev),
           torch.ones(1, W_ps, K, dtype=torch.bool, device=dev))

        ap = ep_rt.load_production_all_pass_heads(device=dev, checkpoints=[reg.path(ep_rt.PRODUCTION_ALL_PASS_FILES[0])])[0]
        W_ap = ap.cfg.lookback
        ap(torch.zeros(1, W_ap + 1 + ap.cfg.post_frames, ap.cfg.time_feat_dim, device=dev),
           torch.zeros(1, W_ap, K, ap.cfg.cand_feat_dim, device=dev),
           torch.ones(1, W_ap, K, dtype=torch.bool, device=dev))

        to_heads, _ = ep_rt.load_production_turnover_heads(device=dev)
        to = to_heads[0]
        L_to = to.cfg.pre_frames + to.cfg.post_frames
        to(torch.zeros(1, L_to, to.cfg.seq_feat_dim, device=dev),
           torch.zeros(1, to.cfg.ev_feat_dim, device=dev))

    return f"vis {emb.shape[-1]}d, p6+ctrl {tuple(ctrl_out.shape)}, traj3d {len(t3d_out)} outputs, ps+ap+to ok"


def _detector(device):
    from deephockeyvision.detection.person_detector import load_person_detector
    detector = load_person_detector(device=device)
    frames = [_frame(seed=i) for i in range(4)]
    boxes = detector.predict_people(frames)
    inner = detector._detector
    if not hasattr(inner, "inputs"):
        return f"{len(boxes)} frame(s) detected"
    # A device can get the first image of a batch right and the rest wrong:
    # every image must preprocess as it would alone.
    import torch
    with torch.inference_mode():
        batched = inner.inputs(frames)["pixel_values"].float().cpu()
        alone = [inner.inputs([frame])["pixel_values"][0].float().cpu() for frame in frames]
    worst = max(float((b - a).abs().max()) for b, a in zip(batched, alone, strict=True))
    if worst > 1e-4:
        raise RuntimeError(f"a batch preprocesses differently from one frame at a time (max {worst:.3f})")
    return f"{len(boxes)} frame(s) detected; batches preprocess as single frames"


CHECKS = (
    ("DeepHockeyVision-Camera", _camera),
    ("DeepHockeyVision-Players", _players),
    ("DeepHockeyVision-Numbers", _numbers),
    ("DeepHockeyVision-HomeAwayRef", _roles),
    ("DeepHockeyVision-GroundPoint", _ground_point),
    ("DeepHockeyVision-Puck", _puck),
    ("DeepHockeyVision-PuckScene", _puck_scene),
    ("DeepHockeyVision-Analytics", _analytics),
    ("DeepHockeyVision-EntityPuck", _entity_puck),
)


def _tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        return "MISSING (install it and put it on PATH)"
    try:
        first = subprocess.run([name, "-version"], capture_output=True, text=True, timeout=30).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        first = []
    return f"{first[0][:70] if first else 'found'} ({path})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default=None, help="the device to test (default: the pipeline's default)")
    ap.add_argument("--detector", action="store_true",
                    help="also run the third-party person detector (downloads it the first time)")
    args = ap.parse_args(argv)

    import torch

    device = args.device or default_device()
    print(f"platform  {platform.system()} {platform.release()} ({platform.machine()}), Python {platform.python_version()}")
    gpu = (torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available()
           else "Apple GPU" if device == "mps" else "none")
    print(f"torch     {torch.__version__}; device {device} ({gpu})")
    print(f"ffmpeg    {_tool('ffmpeg')}")
    print(f"ffprobe   {_tool('ffprobe')}")
    from deephockeyvision.clock.runner import nvidia_decode_available
    print(f"decode    {'NVIDIA GPU' if nvidia_decode_available() else 'CPU'}")
    try:
        import paddleocr  # noqa: F401
        clock = "installed"
    except ImportError:
        clock = "not installed (pip install -e '.[clock]' to read the game clock)"
    print(f"clock OCR {clock}")
    problems = reg.verify()
    print(f"models    {reg.models_dir()}: " + ("verified" if not problems else f"{len(problems)} problem(s)"))
    for problem in problems:
        print(f"          {problem}")

    failed = 0
    checks = CHECKS + ((("RT-DETRv2 person detector", _detector),) if args.detector else ())
    for name, run in checks:
        start = time.perf_counter()
        try:
            note = run(device)
            status = "ok  "
        except Exception as exc:  # noqa: BLE001 - every failure is reported
            note, status = f"{type(exc).__name__}: {exc}"[:300], "FAIL"
            failed += 1
        print(f"  {status} {name:30s} {time.perf_counter() - start:6.1f} s  {note}")
    ok = not failed and not problems
    print("check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
