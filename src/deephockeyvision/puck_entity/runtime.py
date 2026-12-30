"""Production inference runtime for the EntityPuckTransformer ensemble.

Loads the registered two-seed visual (Phase 2, default) or kinematics-only
(Phase 1, explicit fallback) ensemble from ``model_registry``, runs tiled 10 Hz
inference over arbitrarily long live-play segments, queries the spatiotemporal
pass-origin pointer head, and converts entity ownership streams into the
possession segment/turnover structure consumed by full-game products.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields, replace as dataclass_replace
import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from deephockeyvision.model_io import load_checkpoint
from deephockeyvision.model_registry import (
    TURNOVER_FILES, TURNOVER_VERSION as PRODUCTION_TURNOVER_VERSION, original_sha256, path as model_path,
    turnover_sha256,
)
from deephockeyvision.possession import config as p_config
from deephockeyvision.possession.heuristic import STEP_S, V0, _segments, _turnovers, attach_teams
from deephockeyvision.possession.occupancy_who import ClipMaps
from deephockeyvision.possession.sampling import _Sampler
from deephockeyvision.puck_entity.airborne_3d import (
    apply_airborne_height_3d,
    extract_camera_centers,
    load_airborne_models,
    prelift_candidates_3d,
)
from deephockeyvision.puck_entity.all_pass_head import (
    AllPassHeadConfig,
    AllPassProposalConfig,
    AllPassRefiner,
    DEFAULT_ALL_PASS_PROP_CFG,
    decode_window_passes_refined,
    load_all_pass_heads,
)
from deephockeyvision.puck_entity.all_passes import (
    AllPassDecodeConfig,
    DEFAULT_ALL_PASS_CFG,
    decode_window_passes_pointer,
    nms_passes,
)
from deephockeyvision.puck_entity.entity_retrack import (
    EntityRetrackConfig,
    retrack_clip_with_entity,
    retrack_result_to_puck_doc,
    sample_retracked_10hz,
)
from deephockeyvision.puck_entity.features import (
    DEFAULT_FAST_ENTITY_PUCK,
    MAX_PLAYERS,
    RINK_L,
    RINK_W,
    build_grid_evidence_u8,
    build_puck_sampler,
    extract_window_features,
    fast_entity_puck_enabled,
    refresh_window_puck_features,
    select_ep_amp,
)
from deephockeyvision.puck_entity.model import ControlTurnoverHead, EntityPuckTransformer, ModelConfig
from deephockeyvision.puck_entity.pre_shot_head import (
    PRE_SHOT_LOOKBACK,
    PreShotPassRefiner,
    estimate_causal_onset,
    extract_preshot_query_features,
    infer_pre_shot_heads,
    load_pre_shot_heads,
)
from deephockeyvision.puck_entity.traj3d import (
    DEFAULT_TRAJ3D_CUTAWAY_GUARD,
    DEFAULT_TRAJ3D_EMITTED_GUARD,
    DEFAULT_TRAJ3D_GOAL_CAGE_GUARD,
    DEFAULT_TRAJ3D_SIL_TAU,
    apply_traj3d_to_retrack,
    compute_traj3d_guard_masks,
    extract_traj3d_features_30hz,
    guard_traj3d_emitted_outputs,
    guard_traj3d_goal_cage_outputs,
    infer_traj3d_tiled,
    load_traj3d_models,
    project_xy_to_rounded_rink_np,
    traj3d_emitted_guard_enabled,
    traj3d_goal_cage_guard_enabled,
)
from deephockeyvision.puck_entity.unified_xy import (
    DEFAULT_GOAL_CAGE_GUARD,
    DEFAULT_HMM_CORRIDOR_CFG,
    DEFAULT_ROUNDED_RINK_XY,
    DEFAULT_UNIFIED_CFG,
    GOAL_LINE_LEFT_X,
    GOAL_LINE_RIGHT_X,
    HMMCorridorConfig,
    compute_hmm_corridor_gates,
    goal_cage_guard_enabled,
    guard_10hz_boundary_teleports,
    is_cross_mesh_owner,
    project_xy_array_to_rounded_rink,
    reconstruct_unified_xy,
    resolve_viterbi_path_gate,
    rounded_rink_xy_enabled,
)
from deephockeyvision.puck_entity.visual import PRODUCTION_VISUAL_BACKBONE_FILE
from deephockeyvision.tracking.camera_validity import CameraValidity
from deephockeyvision.tracking.puck_track import PuckCandidateObs, PuckTrackConfig, PuckTrackResult

PRODUCTION_ENTITY_PUCK_P7_VERSION = "entity_puck_p7_v001"
PRODUCTION_TRAJ3D_VERSION = "traj3d_v001"
PRODUCTION_TRAJ3D_FILES: tuple[str, ...] = (
    "puck_entity/traj3d_v001_s1.pt",
    "puck_entity/traj3d_v001_s2.pt",
)
PRODUCTION_CTRL_TO_VERSION = "ctrl_to_v001"
PRODUCTION_CTRL_TO_FILES: tuple[str, ...] = (
    "puck_entity/ctrl_to_v001_s1.pt",
    "puck_entity/ctrl_to_v001_s2.pt",
)
PRODUCTION_PRE_SHOT_VERSION = "pre_shot_v001"
PRODUCTION_PRE_SHOT_FILES: tuple[str, ...] = (
    "puck_entity/pre_shot_v001_s1.pt",
    "puck_entity/pre_shot_v001_s2.pt",
)


def load_production_turnover_heads(device):
    """Require the two approved seeds and their locked proposal settings."""
    from deephockeyvision.puck_entity.turnover_head import load_turnover_heads

    paths = [model_path(rel) for rel in TURNOVER_FILES]
    heads = load_turnover_heads(paths, device=device)
    if heads[0].cfg != heads[1].cfg or heads[0].proposal_cfg != heads[1].proposal_cfg:
        raise ValueError("Inconsistent TurnoverRefiner ensemble settings")
    return heads, turnover_sha256()


def refine_segment_turnovers(heads, tiles, baseline, team_of, traj3d, device):
    """Decode each retained Pass-2 core against the same segment-wide baseline."""
    from deephockeyvision.puck_entity.turnover_head import decode_window_turnovers_refined, nms_turnovers

    events = []
    for tile in tiles:
        win = tile["win"]
        events.extend(decode_window_turnovers_refined(
            heads, win, own_probs=tile["op"], rel_probs=tile["rp"],
            rec_probs=tile["cp"], stick_off=tile["so"], video_times=tile["vt"],
            baseline_events=baseline, team_of=team_of, device=device,
            ctrl_probs=tile["ctrl_probs"], to_probs=tile["to_probs"],
            free_grid_probs=tile["fg_probs"], traj3d_30hz=traj3d,
            puck_xy_10hz=win["raw_puck_xy"], puck_state_10hz=win["raw_puck_state"],
            prop_cfg=heads[0].proposal_cfg, head_cfg=heads[0].cfg,
            keep_lo_local=tile["k_lo"] - tile["w_lo"],
            keep_hi_local=tile["k_hi"] - tile["w_lo"],
        ))
    cfg = heads[0].cfg
    return nms_turnovers(events, nms_tol_s=cfg.nms_tol_s, nms_any_dir_tol_s=cfg.nms_any_dir_tol_s)


PRODUCTION_ALL_PASS_VERSION = "all_pass_v002"
PRODUCTION_ALL_PASS_FILES: tuple[str, ...] = (
    "puck_entity/all_pass_v002_s1.pt",
    "puck_entity/all_pass_v002_s2.pt",
)
PRODUCTION_ENTITY_PUCK_P6_VERSION = "entity_puck_p6_v001"
PRODUCTION_ENTITY_PUCK_P6_FILES: tuple[str, ...] = (
    "puck_entity/entity_puck_p6_v001_s1.pt",
    "puck_entity/entity_puck_p6_v001_s2.pt",
)
PRODUCTION_AIRBORNE_3D_VERSION = "airborne_3d_v001"
PRODUCTION_AIRBORNE_3D_FILES: tuple[str, ...] = (
    "puck_entity/airborne_3d_v001_s1.pt",
    "puck_entity/airborne_3d_v001_s2.pt",
)
PRODUCTION_ENTITY_PUCK_P5_VERSION = "entity_puck_p5_v001"
PRODUCTION_ENTITY_PUCK_P5_FILES: tuple[str, ...] = (
    "puck_entity/entity_puck_p5_v001_s1.pt",
    "puck_entity/entity_puck_p5_v001_s2.pt",
)
PRODUCTION_ENTITY_PUCK_P4_VERSION = "entity_puck_p4_v001"
PRODUCTION_ENTITY_PUCK_P4_FILES: tuple[str, ...] = (
    "puck_entity/entity_puck_p4_v001_s1.pt",
    "puck_entity/entity_puck_p4_v001_s2.pt",
)
PRODUCTION_ENTITY_PUCK_P3_VERSION = "entity_puck_p3_v001"
PRODUCTION_ENTITY_PUCK_P3_FILES: tuple[str, ...] = (
    "puck_entity/entity_puck_p3_v001_s1.pt",
    "puck_entity/entity_puck_p3_v001_s2.pt",
)
PRODUCTION_ENTITY_PUCK_P2_VERSION = "entity_puck_p2_v001"
PRODUCTION_ENTITY_PUCK_P2_FILES: tuple[str, ...] = (
    "puck_entity/entity_puck_p2_v001_s1.pt",
    "puck_entity/entity_puck_p2_v001_s2.pt",
)
PRODUCTION_ENTITY_PUCK_P1_VERSION = "entity_puck_p1_v001"
PRODUCTION_ENTITY_PUCK_P1_FILES: tuple[str, ...] = (
    "puck_entity/entity_puck_p1_v001_s1.pt",
    "puck_entity/entity_puck_p1_v001_s2.pt",
)
PRODUCTION_ENTITY_PUCK_VERSION = PRODUCTION_ENTITY_PUCK_P7_VERSION
PRODUCTION_ENTITY_PUCK_FILES = PRODUCTION_ENTITY_PUCK_P6_FILES
OWNER_PROB_THRESHOLD = 0.45
CTRL_FRAME_THRESH = 0.45
CTRL_MIN_MASS = 1.3
CTRL_MIN_FRAMES = 2
CTRL_TO_THRESH = 0.45
CTRL_TO_FRAME_BOOST = 0.05
CTRL_TO_MIN_MASS = 0.80
CTRL_TO_WINDOW_PAD = 2
PTR_PASS_THRESH_DEFAULT = 0.50
PTR_PASS_THRESH_FREE_GRID = 0.30
TILE_FRAMES = 160      # 16.0 s window (matches training clip lengths)
TILE_STRIDE = 80       # 8.0 s step (keeps center 8.0 s well contextualized)
TILE_MARGIN = 40       # 4.0 s context on each side for interior tiles


def production_version(*, visual: bool = True) -> str:
    return PRODUCTION_ENTITY_PUCK_P7_VERSION if visual else PRODUCTION_ENTITY_PUCK_P1_VERSION


def production_checkpoints(*, visual: bool = True) -> list[Path]:
    files = PRODUCTION_ENTITY_PUCK_P6_FILES if visual else PRODUCTION_ENTITY_PUCK_P1_FILES
    return [model_path(rel) for rel in files]


def production_airborne_checkpoints() -> list[Path]:
    return [model_path(rel) for rel in PRODUCTION_AIRBORNE_3D_FILES]


def production_traj3d_checkpoints() -> list[Path]:
    return [model_path(rel) for rel in PRODUCTION_TRAJ3D_FILES]


def production_ctrl_checkpoints() -> list[Path]:
    return [model_path(rel) for rel in PRODUCTION_CTRL_TO_FILES]


def production_pre_shot_checkpoints() -> list[Path]:
    return [model_path(rel) for rel in PRODUCTION_PRE_SHOT_FILES]


def production_pre_shot_sha256(checkpoints: list[Path] | None = None) -> str | None:
    """Combined SHA-256 over the detached PreShotPassRefiner ensemble checkpoints."""
    ckpts = [Path(p) for p in (checkpoints if checkpoints is not None else production_pre_shot_checkpoints())]
    avail = [p for p in ckpts if p.is_file()]
    if not avail:
        return None
    h = hashlib.sha256()
    for p in avail:
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return original_sha256(h.hexdigest())


def production_all_pass_checkpoints() -> list[Path]:
    return [model_path(rel) for rel in PRODUCTION_ALL_PASS_FILES]


def production_all_pass_sha256(checkpoints: list[Path] | None = None) -> str | None:
    """Combined SHA-256 over the detached AllPassRefiner ensemble checkpoints."""
    ckpts = [Path(p) for p in (checkpoints if checkpoints is not None else production_all_pass_checkpoints())]
    avail = [p for p in ckpts if p.is_file()]
    if not avail:
        return None
    h = hashlib.sha256()
    for p in avail:
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return original_sha256(h.hexdigest())


def production_model_sha256(checkpoints: list[Path] | None = None, *, visual: bool = True) -> str:
    """Combined SHA-256 over the active ensemble checkpoints (visual + traj3d + ctrl_to when visual=True)."""
    ckpts = list(checkpoints) if checkpoints is not None else production_checkpoints(visual=visual)
    if checkpoints is None and visual:
        extra: list[Path] = []
        vit_path = model_path(PRODUCTION_VISUAL_BACKBONE_FILE)
        if vit_path.is_file():
            extra.append(vit_path)
        for t3d_p in production_traj3d_checkpoints():
            if t3d_p.is_file():
                extra.append(t3d_p)
        for ct_p in production_ctrl_checkpoints():
            if ct_p.is_file():
                extra.append(ct_p)
        ckpts = [*extra, *ckpts]
    h = hashlib.sha256()
    for p in ckpts:
        with Path(p).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return str(original_sha256(h.hexdigest()))


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def load_production_models(
    device: str | torch.device = "auto",
    checkpoints: list[Path] | None = None,
    *,
    visual: bool = True,
) -> tuple[list[EntityPuckTransformer], torch.device]:
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpts = checkpoints or production_checkpoints(visual=visual)
    models: list[EntityPuckTransformer] = []
    for p in ckpts:
        raw = load_checkpoint(p, map_location=dev)
        mcfg = ModelConfig(**raw["config"])
        m = EntityPuckTransformer(mcfg).to(dev)
        m.load_state_dict(raw["state_dict"])
        m.eval()
        models.append(m)
    return models, dev


def load_production_airborne_models(
    device: str | torch.device = "auto",
    checkpoints: list[Path] | None = None,
) -> list[Any]:
    """Load the registered two-seed monocular 3D AirborneHeightNet ensemble."""
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpts = checkpoints or production_airborne_checkpoints()
    avail = [p for p in ckpts if p.is_file()]
    if not avail:
        return []
    return load_airborne_models(avail, device=dev)


def load_production_traj3d_models(
    device: str | torch.device = "auto",
    checkpoints: list[Path] | None = None,
) -> list[Any]:
    """Load the registered two-seed 30 Hz PuckTrajNet3D ensemble."""
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpts = checkpoints or production_traj3d_checkpoints()
    avail = [p for p in ckpts if p.is_file()]
    if not avail:
        return []
    return load_traj3d_models(avail, device=dev)


def load_production_ctrl_heads(
    device: str | torch.device = "auto",
    checkpoints: list[Path] | None = None,
) -> list[ControlTurnoverHead]:
    """Load the registered two-seed detached ControlTurnoverHead ensemble."""
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpts = checkpoints or production_ctrl_checkpoints()
    heads: list[ControlTurnoverHead] = []
    for p in ckpts:
        if not p.is_file():
            continue
        raw = load_checkpoint(p, map_location=dev)
        h = ControlTurnoverHead(
            d_model=int(raw["d_model"]),
            dropout=float(raw.get("dropout", 0.15)),
            hidden=int(raw.get("hidden", 128)),
        ).to(dev)
        h.load_state_dict(raw["state_dict"], strict=True)
        h.eval()
        heads.append(h)
    return heads


def load_production_pre_shot_heads(
    device: str | torch.device = "auto",
    checkpoints: list[Path] | None = None,
) -> list[PreShotPassRefiner]:
    """Load the registered two-seed detached PreShotPassRefiner ensemble."""
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpts = checkpoints or production_pre_shot_checkpoints()
    avail = [p for p in ckpts if p.is_file()]
    if not avail:
        return []
    return load_pre_shot_heads(avail, device=dev)


def load_production_all_pass_heads(
    device: str | torch.device = "auto",
    checkpoints: list[Path] | None = None,
) -> list[AllPassRefiner]:
    """Load the registered two-seed detached 30 Hz physics & control AllPassRefiner ensemble."""
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpts = checkpoints or production_all_pass_checkpoints()
    avail = [p for p in ckpts if p.is_file()]
    if not avail:
        return []
    return load_all_pass_heads(avail, device=dev)


def _amp_dtype(device: torch.device) -> torch.dtype | None:
    spec = select_ep_amp(device)
    return None if spec is None else spec[1]


@torch.no_grad()
def infer_window_ensemble(
    models: list[EntityPuckTransformer],
    win: dict[str, Any],
    device: torch.device,
    *,
    vis_store: Any | None = None,
    player_vis: np.ndarray | None = None,
    player_vis_valid: np.ndarray | None = None,
    grid_evidence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, torch.Tensor]]]:
    """Run all models in ``models`` on one extracted window ``win``.

    Returns ``(owner_probs, release_probs, receive_probs, stick_offset, free_xy, raw_outputs)``.
    """
    pf = torch.from_numpy(win["player_feat"]).unsqueeze(0).to(device)
    gf = torch.from_numpy(win["global_feat"]).unsqueeze(0).to(device)
    xy = torch.from_numpy(win["player_xy"]).unsqueeze(0).to(device)
    pm = torch.from_numpy(win["player_present"]).unsqueeze(0).to(device)
    tm = torch.from_numpy(win["player_team"]).long().unsqueeze(0).to(device)
    fm = torch.from_numpy(~win["non_broadcast"]).unsqueeze(0).to(device)

    need_vis = any(m.cfg.vis_dim > 0 for m in models)
    pv_t = pvv_t = None
    if need_vis:
        if player_vis is None and vis_store is not None:
            player_vis, player_vis_valid = vis_store.fill_window(win)
        if player_vis is not None and player_vis_valid is not None:
            pv_t = torch.from_numpy(player_vis).unsqueeze(0).to(device)
            pvv_t = torch.from_numpy(player_vis_valid).unsqueeze(0).to(device)

    ge_t = None
    if grid_evidence is not None and any(m.cfg.spacetime_grid for m in models):
        ge_raw = torch.from_numpy(np.ascontiguousarray(grid_evidence)).unsqueeze(0).to(device)
        ge_t = ge_raw.float().mul_(1.0 / 255.0) if grid_evidence.dtype == np.uint8 else ge_raw.float()

    owner_sum = rel_sum = rec_sum = off_sum = free_sum = None
    out_list: list[dict[str, torch.Tensor]] = []

    amp_spec = select_ep_amp(device)
    for m in models:
        kw: dict[str, Any] = {}
        if m.cfg.vis_dim > 0 and pv_t is not None and pvv_t is not None:
            kw["player_vis"] = pv_t
            kw["player_vis_valid"] = pvv_t
        if m.cfg.spacetime_grid and ge_t is not None:
            kw["grid_evidence"] = ge_t
        if amp_spec is not None:
            with torch.amp.autocast(amp_spec[0], dtype=amp_spec[1]):
                out = m(pf, gf, xy, pm, tm, fm, **kw)
        else:
            out = m(pf, gf, xy, pm, tm, fm, **kw)
        op = torch.softmax(out["owner_logits"][0].float(), dim=-1).cpu().numpy()
        rp = torch.sigmoid(out["release_logits"][0].float()).cpu().numpy()
        cp = torch.sigmoid(out["receive_logits"][0].float()).cpu().numpy()
        so = out["stick_offset"][0].float().cpu().numpy()
        fx = out["free_xy"][0].float().cpu().numpy()
        out_list.append(
            {
                k: ({sk: sv.float() for sk, sv in v.items()} if isinstance(v, dict) else v.float())
                for k, v in out.items()
            }
        )
        if owner_sum is None:
            owner_sum, rel_sum, rec_sum, off_sum, free_sum = op, rp, cp, so, fx
        else:
            owner_sum += op
            rel_sum += rp
            rec_sum += cp
            off_sum += so
            free_sum += fx

    n = float(len(models))
    return owner_sum / n, rel_sum / n, rec_sum / n, off_sum / n, free_sum / n, out_list


def ensemble_free_grid_probs(out_list: list[dict[str, torch.Tensor]]) -> np.ndarray | None:
    """Average 34x80 spatial puck-density probabilities across models with ``free_grid_logits``."""
    g_sum = None
    n_g = 0
    for out in out_list:
        gl = out.get("free_grid_logits")
        if gl is None:
            continue
        gl0 = gl[0]  # (T, H, W)
        T = gl0.shape[0]
        gp = torch.softmax(gl0.reshape(T, -1), dim=-1).reshape_as(gl0).cpu().numpy()
        g_sum = gp if g_sum is None else (g_sum + gp)
        n_g += 1
    if n_g == 0 or g_sum is None:
        return None
    return (g_sum / float(n_g)).astype(np.float32)


@torch.no_grad()
def query_pointer_ensemble(
    models: list[EntityPuckTransformer],
    out_list: list[dict[str, torch.Tensor]],
    win: dict[str, Any],
    t_query: int,
    rec_slot: int,
    device: torch.device,
    *,
    i_shot: int | None = None,
    pass_prob_thresh: float | None = None,
) -> dict[str, Any]:
    """Ensemble-averaged pass-origin pointer query over onset window ``[t_query-1 .. min(i_shot, t_query+2)]``."""
    T = int(win["player_xy"].shape[0])
    hi_q = min(T - 1, (i_shot if i_shot is not None else t_query + 2), t_query + 2)
    lo_q = max(1, t_query - 1)
    q_frames = [t for t in range(lo_q, hi_q + 1) if bool(win["player_present"][t, rec_slot])]
    if not q_frames:
        return {"pass_prob": 0.0, "has_pass": False}

    xy_t = torch.from_numpy(win["player_xy"]).unsqueeze(0).to(device)
    pm_t = torch.from_numpy(win["player_present"]).unsqueeze(0).to(device)
    tm_t = torch.from_numpy(win["player_team"]).long().unsqueeze(0).to(device)
    queries = torch.tensor([[0, int(tq), int(rec_slot)] for tq in q_frames], dtype=torch.long, device=device)

    prob_sum = None
    n_valid = 0
    for m, out in zip(models, out_list):
        logits, valid_full = m.score_pass_queries(out, xy_t, pm_t, tm_t, queries)
        if logits.shape[0] == 0:
            continue
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        has_any = valid_full[:, 1:].any(dim=-1).cpu().numpy()
        probs[~has_any, 0] = 1.0
        probs[~has_any, 1:] = 0.0
        prob_sum = probs if prob_sum is None else (prob_sum + probs)
        n_valid += 1

    if n_valid == 0 or prob_sum is None:
        return {"pass_prob": 0.0, "has_pass": False}

    probs_avg = prob_sum / float(n_valid)
    pass_probs = 1.0 - probs_avg[:, 0]
    best_qi = int(np.argmax(pass_probs))
    tq_best = q_frames[best_qi]
    pass_prob = float(pass_probs[best_qi])
    cand_probs = probs_avg[best_qi, 1:]
    best_flat = int(np.argmax(cand_probs))
    dt_idx = best_flat // MAX_PLAYERS
    passer_k = best_flat % MAX_PLAYERS
    t_rel = int(tq_best) - (dt_idx + 1)
    if t_rel < 0:
        return {"pass_prob": 0.0, "has_pass": False}
    thresh = (
        float(pass_prob_thresh)
        if pass_prob_thresh is not None
        else (PTR_PASS_THRESH_FREE_GRID if any(m.cfg.free_grid for m in models) else PTR_PASS_THRESH_DEFAULT)
    )
    return {
        "pass_prob": pass_prob,
        "has_pass": bool(pass_prob >= thresh),
        "passer_slot": passer_k,
        "t_release_i": t_rel,
        "t_query_i": tq_best,
        "pointer_peak_prob": float(cand_probs[best_flat]),
    }


@torch.no_grad()
def _score_pointer_frames_detail(
    models: list[EntityPuckTransformer],
    out_list: list[dict[str, torch.Tensor]],
    xy_t: torch.Tensor,
    pm_t: torch.Tensor,
    tm_t: torch.Tensor,
    q_frames: list[int],
    rec_slot: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    queries = torch.tensor([[0, int(tq), int(rec_slot)] for tq in q_frames], dtype=torch.long, device=device)
    prob_sum = None
    diff_sum = None
    n_valid = 0
    n_diff = 0
    for m, out in zip(models, out_list):
        logits, valid_full = m.score_pass_queries(out, xy_t, pm_t, tm_t, queries, blend_stage1=True)
        if logits.shape[0] == 0:
            continue
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        has_any = valid_full[:, 1:].any(dim=-1).cpu().numpy()
        probs[~has_any, 0] = 1.0
        probs[~has_any, 1:] = 0.0
        prob_sum = probs if prob_sum is None else (prob_sum + probs)
        n_valid += 1
        if "stage1" in out:
            l2, _ = m.score_pass_queries(out, xy_t, pm_t, tm_t, queries, blend_stage1=False)
            l1, _ = m.score_pass_queries(out["stage1"], xy_t, pm_t, tm_t, queries, blend_stage1=False)
            d12 = np.abs(torch.softmax(l2.float(), dim=-1).cpu().numpy() - torch.softmax(l1.float(), dim=-1).cpu().numpy())
            diff_sum = d12 if diff_sum is None else (diff_sum + d12)
            n_diff += 1
    if n_valid == 0 or prob_sum is None:
        empty = np.zeros((1 + 36 * MAX_PLAYERS,), dtype=np.float32)
        empty[0] = 1.0
        return empty, None, int(q_frames[0])
    p_avg = prob_sum / float(n_valid)
    best_i = int(np.argmax(1.0 - p_avg[:, 0]))
    d_avg = (diff_sum[best_i] / float(n_diff)) if (diff_sum is not None and n_diff > 0) else None
    return p_avg[best_i].astype(np.float32), (d_avg.astype(np.float32) if d_avg is not None else None), int(q_frames[best_i])


@torch.no_grad()
def query_pre_shot_ensemble(
    models: list[EntityPuckTransformer],
    out_list: list[dict[str, torch.Tensor]],
    win: dict[str, Any],
    i_shot: int,
    shooter_slot: int,
    device: torch.device,
    pre_shot_heads: Sequence[PreShotPassRefiner],
    *,
    owner_probs: np.ndarray,
    release_probs: np.ndarray,
    receive_probs: np.ndarray,
    stick_off: np.ndarray,
    ctrl_heads: Sequence[ControlTurnoverHead] | None = None,
    traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None,
    t_rec_est: int | None = None,
    ctrl_probs: np.ndarray | None = None,
    to_probs: np.ndarray | None = None,
    free_grid_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run strictly causal shot-anchored PreShotPassRefiner fusion for one shot."""
    T = int(win["player_xy"].shape[0])
    if not pre_shot_heads or not (0 <= i_shot < T) or not bool(win["player_present"][i_shot, shooter_slot]):
        return {"pass_prob": 0.0, "has_pass": False}

    xy_t = torch.from_numpy(win["player_xy"]).unsqueeze(0).to(device)
    pm_t = torch.from_numpy(win["player_present"]).unsqueeze(0).to(device)
    tm_t = torch.from_numpy(win["player_team"]).long().unsqueeze(0).to(device)

    ptr_shot_p, ptr_diff, _ = _score_pointer_frames_detail(
        models, out_list, xy_t, pm_t, tm_t, [int(i_shot)], int(shooter_slot), device
    )
    i_rec = (
        int(t_rec_est)
        if t_rec_est is not None
        else estimate_causal_onset(owner_probs, win["player_present"], int(shooter_slot), int(i_shot), rec_probs=receive_probs)
    )
    i_rec = int(np.clip(i_rec, 0, i_shot))
    rec_win = [
        t for t in range(max(1, i_rec - 1), min(i_shot, i_rec + 2) + 1)
        if bool(win["player_present"][t, shooter_slot])
    ]
    if rec_win and rec_win != [int(i_shot)]:
        ptr_recv_p, _, ptr_recv_tq = _score_pointer_frames_detail(
            models, out_list, xy_t, pm_t, tm_t, rec_win, int(shooter_slot), device
        )
    else:
        ptr_recv_p, ptr_recv_tq = ptr_shot_p, int(i_shot)

    ctrl_p = ctrl_probs
    to_p = to_probs
    if ctrl_p is None and ctrl_heads:
        ct_out = infer_ctrl_heads_window(ctrl_heads, out_list, win, device)
        if ct_out is not None:
            ctrl_p, to_p = ct_out

    fg_p = free_grid_probs if free_grid_probs is not None else ensemble_free_grid_probs(out_list)
    h_sum = None
    n_h = 0
    for out in out_list:
        h_t = out.get("h")
        if h_t is not None:
            hf = h_t[0].float()
            h_sum = hf if h_sum is None else (h_sum + hf)
            n_h += 1
    if h_sum is not None and n_h > 0:
        h_np = (h_sum / float(n_h)).cpu().numpy()
    else:
        h_np = np.zeros((T, MAX_PLAYERS + 1, 192), dtype=np.float32)

    qf = extract_preshot_query_features(
        player_xy=win["player_xy"],
        player_present=win["player_present"],
        player_team=win["player_team"],
        player_is_goalie=win["player_is_goalie"],
        non_broadcast=win["non_broadcast"],
        video_times=win["video_times"],
        own_probs=owner_probs,
        rel_probs=release_probs,
        rec_probs=receive_probs,
        stick_off=stick_off,
        h_emb=h_np,
        t_q=int(i_shot),
        rec_slot=int(shooter_slot),
        t_rec_est=i_rec,
        free_grid_probs=fg_p,
        ctrl_probs=ctrl_p,
        to_probs=to_p,
        ptr_shot_probs=ptr_shot_p,
        ptr_recv_probs=ptr_recv_p,
        ptr_recv_t_q=ptr_recv_tq,
        ptr_s1_s2_diff=ptr_diff,
        traj3d_30hz=traj3d_30hz,
        puck_xy_10hz=win.get("raw_puck_xy"),
        puck_state_10hz=win.get("raw_puck_state"),
        lookback=PRE_SHOT_LOOKBACK,
    )
    return infer_pre_shot_heads(
        pre_shot_heads,
        qf,
        device,
        t_q=int(i_shot),
        player_ids=win.get("player_ids"),
        ptr_shot_probs=ptr_shot_p,
    )


def _decode_window_owners_and_xy(
    win: dict[str, Any],
    owner_probs: np.ndarray,
    stick_off: np.ndarray,
    free_xy: np.ndarray,
    *,
    owner_prob_thresh: float = OWNER_PROB_THRESHOLD,
) -> tuple[list[str | None], np.ndarray, np.ndarray]:
    """Decode per-frame owner entity id, owner probability, and hybrid puck XY."""
    T = int(win["T"])
    K_act = int(win["K_act"])
    pids = win["player_ids"]
    nb = win["non_broadcast"]
    pres = win["player_present"]
    pxy = win["player_xy"]
    rps = win["raw_puck_state"]
    rxy = win["raw_puck_xy"]
    oxy = win["occ_peak_xy"]

    owners: list[str | None] = [None] * T
    probs = np.zeros((T,), dtype=np.float32)
    xy_out = np.full((T, 2), np.nan, dtype=np.float32)

    for t in range(T):
        if bool(nb[t]):
            continue
        p_t = owner_probs[t]
        best_c = int(np.argmax(p_t))
        if best_c > 0 and (best_c - 1) < K_act and float(p_t[best_c]) >= owner_prob_thresh and bool(pres[t, best_c - 1]):
            k = best_c - 1
            owners[t] = pids[k]
            probs[t] = float(p_t[best_c])
        else:
            probs[t] = float(p_t[0])

        # Hybrid continuous XY: raw tracked/coasted > carried stick > occupancy/free blend
        if int(rps[t]) in (1, 2) and np.isfinite(rxy[t, 0]):
            xy_out[t] = rxy[t]
        elif owners[t] is not None:
            k = best_c - 1
            sx = float(np.clip(pxy[t, k, 0] + stick_off[t, k, 0], 0.0, RINK_L))
            sy = float(np.clip(pxy[t, k, 1] + stick_off[t, k, 1], 0.0, RINK_W))
            xy_out[t] = (sx, sy)
        elif np.isfinite(oxy[t, 0]):
            xy_out[t] = 0.70 * oxy[t] + 0.30 * free_xy[t]
        else:
            xy_out[t] = free_xy[t]

    return owners, probs, xy_out


@torch.no_grad()
def infer_ctrl_heads_window(
    ctrl_heads: Sequence[ControlTurnoverHead],
    out_list: Sequence[dict[str, torch.Tensor]],
    win: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run detached ControlTurnoverHead ensemble over ensemble-averaged backbone outputs.

    Averages ``(h, owner_logits, release_logits, receive_logits)`` across all
    backbone seeds in ``out_list`` (matching ``ControlTurnoverHead`` training),
    runs every head in ``ctrl_heads`` on that averaged representation, and
    averages the resulting softmax/sigmoid probabilities.
    """
    if not ctrl_heads or not out_list:
        return None
    pm = torch.from_numpy(win["player_present"]).unsqueeze(0).to(device)
    fm = torch.from_numpy(~win["non_broadcast"]).unsqueeze(0).to(device)
    ent_valid = torch.cat([fm.unsqueeze(-1), pm & fm.unsqueeze(-1)], dim=-1)

    h_sum = ol_sum = rl_sum = cl_sum = None
    n_out = 0
    for out in out_list:
        h = out.get("h")
        ol = out.get("owner_logits")
        rl = out.get("release_logits")
        cl = out.get("receive_logits")
        if h is None or ol is None or rl is None or cl is None:
            continue
        hf, olf, rlf, clf = h.float(), ol.float(), rl.float(), cl.float()
        h_sum = hf if h_sum is None else (h_sum + hf)
        ol_sum = olf if ol_sum is None else (ol_sum + olf)
        rl_sum = rlf if rl_sum is None else (rl_sum + rlf)
        cl_sum = clf if cl_sum is None else (cl_sum + clf)
        n_out += 1
    if n_out == 0 or h_sum is None or ol_sum is None or rl_sum is None or cl_sum is None:
        return None
    inv_out = 1.0 / float(n_out)
    h_m, ol_m, rl_m, cl_m = h_sum * inv_out, ol_sum * inv_out, rl_sum * inv_out, cl_sum * inv_out

    cp_sum = None
    tp_sum = None
    for head in ctrl_heads:
        c_log, t_log = head(h_m, ol_m, rl_m, cl_m, ent_valid)
        cp = torch.softmax(c_log[0].float(), dim=-1).cpu().numpy()
        tp = torch.sigmoid(t_log[0].float()).cpu().numpy()
        cp_sum = cp if cp_sum is None else (cp_sum + cp)
        tp_sum = tp if tp_sum is None else (tp_sum + tp)
    if cp_sum is None or tp_sum is None:
        return None
    inv_h = 1.0 / float(len(ctrl_heads))
    return (cp_sum * inv_h).astype(np.float32), (tp_sum * inv_h).astype(np.float32)


def _decode_window_ctrl_owners(
    win: dict[str, Any],
    ctrl_probs: np.ndarray,
    *,
    frame_thresh: float = CTRL_FRAME_THRESH,
    to_probs: np.ndarray | None = None,
    to_thresh: float = CTRL_TO_THRESH,
    to_frame_boost: float = CTRL_TO_FRAME_BOOST,
) -> tuple[list[str | None], np.ndarray]:
    """Decode per-frame controlled owner id and probability, pooling duplicate player_ids.

    When ``to_probs`` is supplied, frames with predicted turnover probability
    ``>= to_thresh`` relax the frame control threshold by ``to_frame_boost``
    (still requiring ``best_p > p_free``) so brief turnover pickups are retained.
    """
    T = int(win["T"])
    K_act = int(win["K_act"])
    pids = win["player_ids"]
    nb = win["non_broadcast"]
    pres = win["player_present"]

    owners: list[str | None] = [None] * T
    probs = np.zeros((T,), dtype=np.float32)
    for t in range(T):
        if bool(nb[t]):
            continue
        p_t = ctrl_probs[t]
        p_free = float(p_t[0])
        by_pid: dict[str, float] = {}
        for k in range(K_act):
            if bool(pres[t, k]) and pids[k]:
                pid = str(pids[k])
                by_pid[pid] = by_pid.get(pid, 0.0) + float(p_t[1 + k])
        if by_pid:
            best_pid, best_p = max(by_pid.items(), key=lambda kv: kv[1])
            eff_th = frame_thresh - (
                to_frame_boost
                if (to_probs is not None and to_frame_boost > 0.0 and float(to_probs[t]) >= to_thresh)
                else 0.0
            )
            if best_p >= eff_th and best_p > p_free:
                owners[t] = best_pid
                probs[t] = float(best_p)
                continue
        probs[t] = p_free
    return owners, probs


def apply_cross_mesh_owner_veto(
    win: dict[str, Any],
    puck_xy_win: np.ndarray,
    owner_probs_win: np.ndarray,
    owners_out: list[str | None],
    owner_probs_out: np.ndarray,
    *,
    owner_prob_thresh: float = OWNER_PROB_THRESHOLD,
    ctrl_probs_win: np.ndarray | None = None,
    to_probs_win: np.ndarray | None = None,
    ctrl_owners_out: list[str | None] | None = None,
    ctrl_owner_probs_out: np.ndarray | None = None,
    ctrl_frame_thresh: float = CTRL_FRAME_THRESH,
    ctrl_to_guided: bool = True,
    ctrl_to_thresh: float = CTRL_TO_THRESH,
    ctrl_to_frame_boost: float = CTRL_TO_FRAME_BOOST,
    puck_dh_win: np.ndarray | None = None,
    max_dh_in: float = 42.0,
    max_puck_speed_in_s: float = 360.0,
    loc_lo: int = 0,
    loc_hi: int | None = None,
    global_offset: int = 0,
) -> int:
    """Veto physically impossible cross-mesh behind-net ownership assignments.

    For each frame in ``[loc_lo, loc_hi)`` where the resolved on-ice puck sits
    strictly behind either goal line (outside the goal-cage interior, not airborne
    ``dh >= max_dh_in``, and not flying at shot speed ``>= max_puck_speed_in_s``),
    masks any player slot whose segment to the puck crosses the solid goal-cage
    mesh, transfers blocked probability mass to ``free`` (slot 0), and re-decodes
    both backbone and ``ControlTurnoverHead`` ownership using the exact production
    decision rules.

    Mutates ``owners_out`` / ``owner_probs_out`` (and ``ctrl_*`` when supplied);
    returns the number of frames where any owner changed.
    """
    T = int(win["T"])
    hi = T if loc_hi is None else min(T, int(loc_hi))
    K_act = int(win["K_act"])
    if K_act <= 0 or loc_lo >= hi:
        return 0
    pids = win["player_ids"]
    nb = win["non_broadcast"]
    pres = win["player_present"]
    pxy = win["player_xy"]
    is_g = win.get("player_is_goalie")
    vt = win.get("video_times")
    n_changed = 0

    for loc in range(loc_lo, hi):
        if bool(nb[loc]):
            continue
        g_i = global_offset + loc
        px = float(puck_xy_win[loc, 0])
        py = float(puck_xy_win[loc, 1])
        if not (np.isfinite(px) and np.isfinite(py)):
            continue
        if (GOAL_LINE_LEFT_X - 6.0) <= px <= (GOAL_LINE_RIGHT_X + 6.0):
            continue
        dh_loc: float | None = None
        if puck_dh_win is not None and loc < len(puck_dh_win):
            dh_v = float(puck_dh_win[loc])
            if np.isfinite(dh_v):
                dh_loc = dh_v
                if dh_loc >= max_dh_in:
                    continue
        # Guard against high-speed airborne shots whose 2D un-lifted projection
        # lands behind the goal line while the puck is flying into/across the crease.
        if max_puck_speed_in_s > 0.0 and T >= 2:
            spd = 0.0
            if loc > 0 and np.isfinite(puck_xy_win[loc - 1, 0]) and not bool(nb[loc - 1]):
                dt_p = float(vt[loc] - vt[loc - 1]) if vt is not None else 0.1
                if dt_p > 1e-4:
                    spd = max(spd, float(np.hypot(px - float(puck_xy_win[loc - 1, 0]), py - float(puck_xy_win[loc - 1, 1]))) / dt_p)
            if loc + 1 < T and np.isfinite(puck_xy_win[loc + 1, 0]) and not bool(nb[loc + 1]):
                dt_n = float(vt[loc + 1] - vt[loc]) if vt is not None else 0.1
                if dt_n > 1e-4:
                    spd = max(spd, float(np.hypot(float(puck_xy_win[loc + 1, 0]) - px, float(puck_xy_win[loc + 1, 1]) - py)) / dt_n)
            if spd >= max_puck_speed_in_s:
                continue
        blocked: set[int] = set()
        for k in range(K_act):
            if not bool(pres[loc, k]):
                continue
            goalie_k = bool(is_g[k]) if is_g is not None else False
            if is_cross_mesh_owner(
                px, py, float(pxy[loc, k, 0]), float(pxy[loc, k, 1]),
                is_goalie=goalie_k, puck_dh_in=dh_loc, max_dh_in=max_dh_in,
            ):
                blocked.add(k)
        if not blocked:
            continue

        # 1. Re-decode backbone ownership with blocked slots transferred to free
        p_t = owner_probs_win[loc].astype(np.float32, copy=True)
        for k in blocked:
            p_t[0] += p_t[1 + k]
            p_t[1 + k] = 0.0
        best_c = int(np.argmax(p_t))
        if best_c > 0 and (best_c - 1) < K_act and float(p_t[best_c]) >= owner_prob_thresh and bool(pres[loc, best_c - 1]):
            new_o: str | None = pids[best_c - 1]
            new_p = float(p_t[best_c])
        else:
            new_o = None
            new_p = float(p_t[0])
        changed_here = new_o != owners_out[g_i]
        owners_out[g_i] = new_o
        owner_probs_out[g_i] = new_p

        # 2. Re-decode ControlTurnoverHead ownership with blocked slots transferred to free
        if ctrl_probs_win is not None and ctrl_owners_out is not None and ctrl_owner_probs_out is not None:
            c_t = ctrl_probs_win[loc]
            p_free = float(c_t[0])
            by_pid: dict[str, float] = {}
            for k in range(K_act):
                if not bool(pres[loc, k]) or not pids[k]:
                    continue
                if k in blocked:
                    p_free += float(c_t[1 + k])
                else:
                    pid = str(pids[k])
                    by_pid[pid] = by_pid.get(pid, 0.0) + float(c_t[1 + k])
            new_co: str | None = None
            new_cp = p_free
            if by_pid:
                best_pid, best_p = max(by_pid.items(), key=lambda kv: kv[1])
                eff_th = ctrl_frame_thresh - (
                    ctrl_to_frame_boost
                    if (
                        ctrl_to_guided
                        and to_probs_win is not None
                        and ctrl_to_frame_boost > 0.0
                        and float(to_probs_win[loc]) >= ctrl_to_thresh
                    )
                    else 0.0
                )
                if best_p >= eff_th and best_p > p_free:
                    new_co = best_pid
                    new_cp = float(best_p)
            if new_co != ctrl_owners_out[g_i]:
                changed_here = True
            ctrl_owners_out[g_i] = new_co
            ctrl_owner_probs_out[g_i] = new_cp

        if changed_here:
            n_changed += 1
    return n_changed


def _track_config_from_pdoc(pdoc: dict[str, Any]) -> PuckTrackConfig:
    tc_raw = pdoc.get("track_config")
    if isinstance(tc_raw, dict):
        valid_fields = {f.name for f in dataclass_fields(PuckTrackConfig)}
        return PuckTrackConfig(**{k: v for k, v in tc_raw.items() if k in valid_fields})
    return PuckTrackConfig()


def _extract_camera_targets_10hz(
    cam_source: Any | None,
    video_times: np.ndarray,
    *,
    max_dt_sec: float = 0.25,
) -> np.ndarray | None:
    """Sample broadcast camera aim ``(target_x, target_y)`` in rink inches at 10 Hz."""
    by_idx = getattr(cam_source, "_by_index", None)
    if not isinstance(by_idx, dict) or not by_idx or len(video_times) == 0:
        return None
    ts_list: list[float] = []
    xy_list: list[tuple[float, float]] = []
    for params, t_vid in by_idx.values():
        tgt = getattr(params, "target", None)
        if tgt is None or len(tgt) < 2:
            continue
        tx, ty = float(tgt[0]), float(tgt[1])
        if np.isfinite(tx) and np.isfinite(ty):
            ts_list.append(float(t_vid))
            xy_list.append((tx, ty))
    if not ts_list:
        return None
    ct = np.asarray(ts_list, dtype=np.float64)
    cxy = np.asarray(xy_list, dtype=np.float32)
    order = np.argsort(ct)
    ct = ct[order]
    cxy = cxy[order]

    vt64 = np.asarray(video_times, dtype=np.float64)
    pos = np.searchsorted(ct, vt64)
    n_c = len(ct)
    i_hi = np.clip(pos, 0, n_c - 1)
    i_lo = np.clip(pos - 1, 0, n_c - 1)
    d_hi = np.abs(ct[i_hi] - vt64)
    d_lo = np.abs(ct[i_lo] - vt64)
    use_hi = d_hi < d_lo
    best_i = np.where(use_hi, i_hi, i_lo)
    best_d = np.where(use_hi, d_hi, d_lo)

    out = np.full((len(vt64), 2), np.nan, dtype=np.float32)
    ok = best_d <= max_dt_sec
    if bool(ok.any()):
        out[ok] = cxy[best_i[ok]]
    return out


def infer_segment_tiled(
    *,
    models: list[EntityPuckTransformer],
    tdoc: dict[str, Any],
    pdoc: dict[str, Any],
    cand_ts: list[float],
    cand_lists: list[list[tuple[float, float, float]]],
    maps: ClipMaps | None,
    video_times: np.ndarray,
    shoots_map: dict[str, str | None],
    device: torch.device,
    validity: CameraValidity | None = None,
    puck_sampler: _Sampler | None = None,
    puck_obs_ts: list[float] | None = None,
    segment_id: int | None = None,
    owner_prob_thresh: float = OWNER_PROB_THRESHOLD,
    vis_store: Any | None = None,
    cand_frames: Sequence[tuple[int, float, Sequence[PuckCandidateObs]]] | None = None,
    blocked_frame_indices: Sequence[int] = (),
    retrack: bool = True,
    retrack_cfg: EntityRetrackConfig | None = None,
    closed_loop_pass2: bool = True,
    cam_source: Any | None = None,
    airborne_models: Sequence[Any] | None = None,
    airborne_3d: bool = True,
    traj3d_models: Sequence[Any] | None = None,
    traj3d: bool = True,
    traj3d_sil_tau: float = DEFAULT_TRAJ3D_SIL_TAU,
    ctrl_heads: Sequence[ControlTurnoverHead] | None = None,
    ctrl_frame_thresh: float = CTRL_FRAME_THRESH,
    ctrl_to_guided: bool = True,
    ctrl_to_thresh: float = CTRL_TO_THRESH,
    ctrl_to_frame_boost: float = CTRL_TO_FRAME_BOOST,
    decode_passes: bool = False,
    return_turnover_tiles: bool = False,
    all_pass_cfg: AllPassDecodeConfig | None = None,
    all_pass_heads: Sequence[AllPassRefiner] | None = None,
    all_pass_head_cfg: AllPassHeadConfig | None = None,
    all_pass_prop_cfg: AllPassProposalConfig | None = None,
    silent_corridor_guard: bool = True,
    hmm_corridor_cfg: HMMCorridorConfig | None = None,
    cutaway_guard: bool = DEFAULT_TRAJ3D_CUTAWAY_GUARD,
    goal_cage_guard: bool | None = None,
    traj3d_emitted_guard: bool | None = None,
    traj3d_goal_cage_guard: bool | None = None,
    rounded_rink_xy: bool | None = None,
) -> dict[str, Any]:
    """Run EntityPuckTransformer over an arbitrarily long segment using overlapping 16 s tiles.

    When ``retrack=True`` and 30 Hz ``cand_frames`` are provided alongside a
    model emitting ``free_grid_logits``, performs a seamless Pass-2 entity-guided
    30 Hz puck re-track refined by tiled ``PuckTrajNet3D`` (or ``AirborneHeightNet``
    fallback), re-runs closed-loop Pass-2 EntityPuck refinement + detached
    ``ControlTurnoverHead`` (reusing in-memory visual embeddings), and fuses the
    refined 30 Hz trajectory into closed-loop 10 Hz ``unified_xy``.
    """
    T = int(len(video_times))
    owners: list[str | None] = [None] * T
    owner_probs = np.zeros((T,), dtype=np.float32)
    ctrl_owners: list[str | None] = [None] * T
    ctrl_owner_probs = np.zeros((T,), dtype=np.float32)
    ctrl_to_probs = np.zeros((T,), dtype=np.float32)
    puck_xy = np.full((T, 2), np.nan, dtype=np.float32)
    puck_conf = np.zeros((T,), dtype=np.float32)
    non_broadcast = np.zeros((T,), dtype=bool)
    raw_puck_state = np.zeros((T,), dtype=np.int8)
    retracked_puck_state = np.zeros((T,), dtype=np.int8)

    if T < 2:
        return {
            "video_times": video_times,
            "owners": owners,
            "owner_probs": owner_probs,
            "ctrl_owners": ctrl_owners,
            "ctrl_owner_probs": ctrl_owner_probs,
            "ctrl_to_probs": ctrl_to_probs,
            "ctrl_head_applied": False,
            "puck_xy": puck_xy,
            "puck_conf": puck_conf,
            "non_broadcast": non_broadcast,
            "raw_puck_state": raw_puck_state,
            "retracked_puck_state": retracked_puck_state,
            "retracked_puck": None,
            "airborne_3d_applied": False,
            "traj3d_applied": False,
            "all_pass_head_applied": False,
            "passes": [],
        }

    if validity is None:
        validity = CameraValidity(tdoc)
    if puck_sampler is None or puck_obs_ts is None:
        puck_sampler, puck_obs_ts = build_puck_sampler(pdoc)

    use_visual_models = any(m.cfg.vis_dim > 0 for m in models)
    active_ctrl_heads: list[ControlTurnoverHead] = (
        list(ctrl_heads)
        if ctrl_heads is not None
        else (load_production_ctrl_heads(device=device) if use_visual_models else [])
    )
    ctrl_head_applied = False
    active_all_pass_heads: list[AllPassRefiner] = (
        list(all_pass_heads)
        if all_pass_heads is not None
        else (load_production_all_pass_heads(device=device) if (decode_passes and use_visual_models) else [])
    )
    all_pass_prop = all_pass_prop_cfg or DEFAULT_ALL_PASS_PROP_CFG
    all_pass_head_applied = False

    # Tile spans [start, end)
    tiles: list[tuple[int, int, int, int]] = []  # (win_lo, win_hi, keep_lo, keep_hi)
    if T <= TILE_FRAMES:
        tiles.append((0, T, 0, T))
    else:
        s = 0
        while s < T:
            e = min(T, s + TILE_FRAMES)
            if e - s < 20 and tiles:
                break
            k_lo = 0 if s == 0 else s + TILE_MARGIN
            k_hi = T if e == T else s + TILE_MARGIN + TILE_STRIDE
            tiles.append((s, e, k_lo, min(e, k_hi)))
            if e == T:
                break
            s += TILE_STRIDE
        # Ensure exact tail coverage
        if tiles[-1][3] < T:
            last_s = max(0, T - TILE_FRAMES)
            tiles.append((last_s, T, tiles[-1][3], T))

    # Pass A: run EntityPuckTransformer across tiles, collecting rink-space posteriors
    tile_records: list[dict[str, Any]] = []
    seg_fg: np.ndarray | None = None
    seg_sticks: list[list[tuple[int, float, float, float]]] = [[] for _ in range(T)]
    seg_all_sticks: list[list[tuple[float, float, float]]] = [[] for _ in range(T)]
    seg_players_10hz: list[list[tuple[int, float, float, float, float, float, float, float, float, float]]] = [
        [] for _ in range(T)
    ]
    seg_p_free = np.ones((T,), dtype=np.float32)
    rcfg = retrack_cfg or EntityRetrackConfig()
    pass_cfg = all_pass_cfg or DEFAULT_ALL_PASS_CFG
    need_grid_ev = any(m.cfg.spacetime_grid for m in models)
    will_run_pass2 = bool(
        retrack and cand_frames and closed_loop_pass2 and any(m.cfg.free_grid for m in models)
    )

    use_fast_ep = fast_entity_puck_enabled()
    occ_cache: dict[float, tuple[Any, np.ndarray] | None] | None = {} if use_fast_ep else None

    for w_lo, w_hi, k_lo, k_hi in tiles:
        vt = video_times[w_lo:w_hi]
        win = extract_window_features(
            tdoc=tdoc,
            pdoc=pdoc,
            cand_ts=cand_ts,
            cand_lists=cand_lists,
            maps=maps,
            video_times=vt,
            shoots_map=shoots_map,
            validity=validity,
            puck_sampler=puck_sampler,
            puck_obs_ts=puck_obs_ts,
            segment_id=segment_id,
            occ_cache=occ_cache,
            fast=use_fast_ep,
        )
        if win is None:
            continue
        ge_tile = (
            build_grid_evidence_u8(
                video_times=vt,
                maps=maps,
                cand_ts=cand_ts,
                cand_lists=cand_lists,
                non_broadcast=win["non_broadcast"],
            )
            if need_grid_ev
            else None
        )
        op, rp, cp, so, fx, outs = infer_window_ensemble(
            models, win, device, vis_store=vis_store, grid_evidence=ge_tile
        )
        w_owners, w_probs, w_xy = _decode_window_owners_and_xy(
            win, op, so, fx, owner_prob_thresh=owner_prob_thresh
        )
        ct_probs_tile: np.ndarray | None = None
        to_probs_tile: np.ndarray | None = None
        if active_ctrl_heads and not (use_fast_ep and will_run_pass2):
            ct_out = infer_ctrl_heads_window(active_ctrl_heads, outs, win, device)
            if ct_out is not None:
                ct_probs_tile, to_probs_tile = ct_out
                wc_owners, wc_probs = _decode_window_ctrl_owners(
                    win,
                    ct_out[0],
                    frame_thresh=ctrl_frame_thresh,
                    to_probs=(ct_out[1] if ctrl_to_guided else None),
                    to_thresh=ctrl_to_thresh,
                    to_frame_boost=ctrl_to_frame_boost,
                )
                for g_i in range(k_lo, k_hi):
                    loc = g_i - w_lo
                    ctrl_owners[g_i] = wc_owners[loc]
                    ctrl_owner_probs[g_i] = wc_probs[loc]
                    ctrl_to_probs[g_i] = float(ct_out[1][loc])
                ctrl_head_applied = True
        fg_probs = ensemble_free_grid_probs(outs)
        if fg_probs is not None:
            if seg_fg is None:
                H_fg, W_fg = fg_probs.shape[1], fg_probs.shape[2]
                seg_fg = np.full((T, H_fg, W_fg), 1.0 / float(H_fg * W_fg), dtype=np.float32)
            seg_fg[k_lo:k_hi] = fg_probs[k_lo - w_lo : k_hi - w_lo]

        tids = win["track_ids"]
        K_act = int(win["K_act"])
        pres = win["player_present"]
        pxy = win["player_xy"]
        w_len = int(len(vt))
        for g_i in range(k_lo, k_hi):
            loc = g_i - w_lo
            owners[g_i] = w_owners[loc]
            owner_probs[g_i] = w_probs[loc]
            non_broadcast[g_i] = bool(win["non_broadcast"][loc])
            raw_puck_state[g_i] = int(win["raw_puck_state"][loc])
            seg_p_free[g_i] = float(op[loc, 0])
            t0_v = max(0, loc - 1)
            t1_v = min(w_len - 1, loc + 1)
            dt_v = max(0.05, float(vt[t1_v] - vt[t0_v]))
            sticks_t: list[tuple[int, float, float, float]] = []
            all_sticks_t: list[tuple[float, float, float]] = []
            players_t: list[tuple[int, float, float, float, float, float, float, float, float, float]] = []
            for k in range(K_act):
                if not bool(pres[loc, k]):
                    continue
                pk = float(op[loc, 1 + k])
                px = float(pxy[loc, k, 0])
                py = float(pxy[loc, k, 1])
                sx = float(np.clip(px + so[loc, k, 0], 0.0, RINK_L))
                sy = float(np.clip(py + so[loc, k, 1], 0.0, RINK_W))
                if bool(pres[t0_v, k]) and bool(pres[t1_v, k]):
                    vx = float(pxy[t1_v, k, 0] - pxy[t0_v, k, 0]) / dt_v
                    vy = float(pxy[t1_v, k, 1] - pxy[t0_v, k, 1]) / dt_v
                else:
                    vx, vy = 0.0, 0.0
                all_sticks_t.append((pk, sx, sy))
                players_t.append((int(tids[k]), pk, px, py, sx, sy, vx, vy, float(rp[loc, k]), float(cp[loc, k])))
                if pk >= rcfg.continuous_stick_min_prob:
                    sticks_t.append((int(tids[k]), pk, sx, sy))
            seg_sticks[g_i] = sticks_t
            seg_all_sticks[g_i] = all_sticks_t
            seg_players_10hz[g_i] = players_t

        if decode_passes and not will_run_pass2:
            if active_all_pass_heads:
                tile_passes = decode_window_passes_refined(
                    models,
                    outs,
                    active_all_pass_heads,
                    win,
                    op,
                    rp,
                    cp,
                    so,
                    vt,
                    device,
                    free_grid_probs=fg_probs,
                    ctrl_probs=ct_probs_tile,
                    to_probs=to_probs_tile,
                    traj3d_30hz=None,
                    prop_cfg=all_pass_prop,
                    head_cfg=all_pass_head_cfg,
                    keep_lo_local=k_lo - w_lo,
                    keep_hi_local=k_hi - w_lo,
                    global_frame_offset=w_lo,
                )
                all_pass_head_applied = True
            else:
                tile_passes = decode_window_passes_pointer(
                    models,
                    outs,
                    win,
                    op,
                    cp,
                    vt,
                    device,
                    cfg=pass_cfg,
                    keep_lo_local=k_lo - w_lo,
                    keep_hi_local=k_hi - w_lo,
                    global_frame_offset=w_lo,
                )
        else:
            tile_passes = []

        tile_records.append({
            "w_lo": w_lo, "w_hi": w_hi, "k_lo": k_lo, "k_hi": k_hi,
            "vt": vt, "win": win, "ge_tile": ge_tile, "op": op, "rp": rp, "cp": cp,
            "so": so, "fx": fx, "fg_probs": fg_probs, "w_xy": w_xy,
            "passes": tile_passes,
            "_cage_ctrl_probs": ct_probs_tile,
            "_cage_to_probs": to_probs_tile,
        })

    # Pass B: seamless segment-wide Pass-2 entity-guided 30 Hz puck re-tracking (+ 3D Traj3D/airborne)
    retracked_result: PuckTrackResult | None = None
    p2_xy_10hz: np.ndarray | None = None
    p2_st_10hz: np.ndarray | None = None
    airborne_3d_applied = False
    traj3d_applied = False
    traj3d_30hz: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    traj3d_suppressed_30hz: np.ndarray | None = None
    if retrack and cand_frames and seg_fg is not None:
        cam_centers = (
            extract_camera_centers(cam_source, [int(fi) for fi, _, _ in cand_frames])
            if ((traj3d or airborne_3d) and cam_source is not None)
            else {}
        )
        retrack_in_cands = (
            prelift_candidates_3d(cand_frames, cam_centers) if cam_centers else cand_frames
        )
        retracked_result = retrack_clip_with_entity(
            retrack_in_cands,
            video_times,
            seg_fg,
            base_track_cfg=_track_config_from_pdoc(pdoc),
            retrack_cfg=rcfg,
            rink_sticks_per_frame=seg_sticks,
            non_broadcast=non_broadcast,
            blocked_frame_indices=blocked_frame_indices,
        )
        if traj3d and cam_centers:
            t3d_mods = (
                list(traj3d_models)
                if traj3d_models is not None
                else load_production_traj3d_models(device=device)
            )
            if t3d_mods:
                feat_pack = extract_traj3d_features_30hz(
                    res=retracked_result,
                    lifted_cpf=retrack_in_cands,
                    cam_by_fi=cam_centers,
                    vt_10hz=video_times,
                    fg_10hz=seg_fg,
                    sticks_per_frame_10hz=seg_all_sticks,
                    players_per_frame_10hz=seg_players_10hz,
                    p_free_10hz=seg_p_free,
                )
                use_rounded_t3d = rounded_rink_xy_enabled(
                    rounded_rink_xy
                    if rounded_rink_xy is not None
                    else (hmm_corridor_cfg.rounded_rink_xy if hmm_corridor_cfg is not None else None)
                )
                traj_out = infer_traj3d_tiled(
                    t3d_mods,
                    feat_pack,
                    device=device,
                    rounded_rink_project=use_rounded_t3d,
                )
                if traj3d_emitted_guard_enabled(traj3d_emitted_guard):
                    traj_out = guard_traj3d_emitted_outputs(feat_pack, traj_out)
                if traj3d_goal_cage_guard_enabled(traj3d_goal_cage_guard):
                    traj_out = guard_traj3d_goal_cage_outputs(feat_pack, traj_out)
                if use_rounded_t3d:
                    traj_out = dict(traj_out)
                    traj_out["full_xy"] = project_xy_to_rounded_rink_np(traj_out["full_xy"])
                if cutaway_guard:
                    g_masks = compute_traj3d_guard_masks(
                        retracked_result,
                        feat_pack,
                        traj_out,
                        sil_tau=traj3d_sil_tau,
                        blocked_frame_indices=blocked_frame_indices,
                        non_broadcast_10hz=non_broadcast,
                        video_times_10hz=video_times,
                        validity=validity,
                    )
                    retracked_result = apply_traj3d_to_retrack(
                        retracked_result,
                        feat_pack,
                        traj_out,
                        sil_tau=traj3d_sil_tau,
                        guard_cutaways=True,
                        guard_masks=g_masks,
                    )
                    blocked_em_30, blocked_sil_30, vetoed_sil_30 = g_masks
                    traj3d_suppressed_30hz = blocked_sil_30 | vetoed_sil_30
                    em30_clean = feat_pack["valid"] & (~blocked_em_30)
                    p24_clean = np.where(
                        traj3d_suppressed_30hz, 0.0, traj_out["p_le24"]
                    ).astype(np.float32, copy=False)
                    traj3d_30hz = (
                        feat_pack["t_sec"],
                        em30_clean,
                        traj_out["full_xy"],
                        p24_clean,
                        traj_out["dh"],
                    )
                else:
                    retracked_result = apply_traj3d_to_retrack(
                        retracked_result,
                        feat_pack,
                        traj_out,
                        sil_tau=traj3d_sil_tau,
                        guard_cutaways=False,
                    )
                    traj3d_30hz = (
                        feat_pack["t_sec"],
                        feat_pack["valid"],
                        traj_out["full_xy"],
                        traj_out["p_le24"],
                        traj_out["dh"],
                    )
                traj3d_applied = True
                airborne_3d_applied = True
        if (not traj3d_applied) and airborne_3d and cam_centers:
            ab_mods = (
                list(airborne_models)
                if airborne_models is not None
                else load_production_airborne_models(device=device)
            )
            if ab_mods:
                frame_times_30hz = [(int(fi), float(t_vid)) for fi, t_vid, _ in cand_frames]
                retracked_result, _ = apply_airborne_height_3d(
                    retracked_result,
                    frame_times_30hz,
                    cam_centers,
                    video_times,
                    seg_fg,
                    models=ab_mods,
                    sticks_per_frame_10hz=seg_all_sticks,
                    device=device,
                )
                airborne_3d_applied = True
        if cutaway_guard and (not traj3d_applied) and retracked_result is not None and retracked_result.frames:
            blk_set = {int(x) for x in blocked_frame_indices}
            kept_fb = [
                fr for fr in retracked_result.frames
                if (int(fr.frame_index) not in blk_set)
                and not (validity.blocked_at_frame(int(fr.frame_index)) or validity.blocked_at_time(float(fr.t_sec)))
            ]
            if len(kept_fb) != len(retracked_result.frames):
                retracked_result = dataclass_replace(retracked_result, frames=kept_fb)
        p2_xy_10hz, p2_st_10hz = sample_retracked_10hz(retracked_result.frames, video_times)
        if cutaway_guard:
            p2_xy_10hz[non_broadcast] = np.nan
            p2_st_10hz[non_broadcast] = 0
        retracked_puck_state[:] = p2_st_10hz

        # Pass B2: fast closed-loop Pass-2 EntityPuck refinement (+ detached ControlTurnoverHead)
        if closed_loop_pass2 and tile_records:
            pdoc_p2 = retrack_result_to_puck_doc(retracked_result, pdoc, model_version="", model_sha256="")
            psampler_p2, pobs_ts_p2 = build_puck_sampler(pdoc_p2)
            for rec in tile_records:
                w_lo, k_lo, k_hi = rec["w_lo"], rec["k_lo"], rec["k_hi"]
                vt = rec["vt"]
                if use_fast_ep and "_player_vel" in rec["win"]:
                    win2 = refresh_window_puck_features(
                        rec["win"],
                        puck_sampler=psampler_p2,
                        puck_obs_ts=pobs_ts_p2,
                    )
                else:
                    win2 = extract_window_features(
                        tdoc=tdoc,
                        pdoc=pdoc_p2,
                        cand_ts=cand_ts,
                        cand_lists=cand_lists,
                        maps=maps,
                        video_times=vt,
                        shoots_map=shoots_map,
                        validity=validity,
                        puck_sampler=psampler_p2,
                        puck_obs_ts=pobs_ts_p2,
                        segment_id=segment_id,
                    )
                    if win2 is None:
                        continue
                op2, rp2, cp2, so2, fx2, outs2 = infer_window_ensemble(
                    models, win2, device, vis_store=vis_store, grid_evidence=rec["ge_tile"]
                )
                w_owners2, w_probs2, w_xy2 = _decode_window_owners_and_xy(
                    win2, op2, so2, fx2, owner_prob_thresh=owner_prob_thresh
                )
                ct_probs_tile2: np.ndarray | None = None
                to_probs_tile2: np.ndarray | None = None
                if active_ctrl_heads:
                    ct_out2 = infer_ctrl_heads_window(active_ctrl_heads, outs2, win2, device)
                    if ct_out2 is not None:
                        ct_probs_tile2, to_probs_tile2 = ct_out2
                        wc_owners2, wc_probs2 = _decode_window_ctrl_owners(
                            win2,
                            ct_out2[0],
                            frame_thresh=ctrl_frame_thresh,
                            to_probs=(ct_out2[1] if ctrl_to_guided else None),
                            to_thresh=ctrl_to_thresh,
                            to_frame_boost=ctrl_to_frame_boost,
                        )
                        for g_i in range(k_lo, k_hi):
                            loc = g_i - w_lo
                            ctrl_owners[g_i] = wc_owners2[loc]
                            ctrl_owner_probs[g_i] = wc_probs2[loc]
                            ctrl_to_probs[g_i] = float(ct_out2[1][loc])
                        ctrl_head_applied = True
                if ct_probs_tile2 is not None:
                    rec["_cage_ctrl_probs"] = ct_probs_tile2
                    rec["_cage_to_probs"] = to_probs_tile2
                if return_turnover_tiles and ct_probs_tile2 is not None:
                    rec["ctrl_probs"] = ct_probs_tile2
                    rec["to_probs"] = to_probs_tile2
                fg2 = ensemble_free_grid_probs(outs2)
                for g_i in range(k_lo, k_hi):
                    loc = g_i - w_lo
                    owners[g_i] = w_owners2[loc]
                    owner_probs[g_i] = w_probs2[loc]
                rec["win"] = win2
                rec["op"] = op2
                rec["rp"] = rp2
                rec["cp"] = cp2
                rec["so"] = so2
                rec["fx"] = fx2
                rec["w_xy"] = w_xy2
                if decode_passes:
                    if active_all_pass_heads:
                        rec["passes"] = decode_window_passes_refined(
                            models,
                            outs2,
                            active_all_pass_heads,
                            win2,
                            op2,
                            rp2,
                            cp2,
                            so2,
                            vt,
                            device,
                            free_grid_probs=fg2,
                            ctrl_probs=ct_probs_tile2,
                            to_probs=to_probs_tile2,
                            traj3d_30hz=traj3d_30hz,
                            prop_cfg=all_pass_prop,
                            head_cfg=all_pass_head_cfg,
                            keep_lo_local=k_lo - w_lo,
                            keep_hi_local=k_hi - w_lo,
                            global_frame_offset=w_lo,
                        )
                        all_pass_head_applied = True
                    else:
                        rec["passes"] = decode_window_passes_pointer(
                            models,
                            outs2,
                            win2,
                            op2,
                            cp2,
                            vt,
                            device,
                            cfg=pass_cfg,
                            keep_lo_local=k_lo - w_lo,
                            keep_hi_local=k_hi - w_lo,
                            global_frame_offset=w_lo,
                        )
                if rec["fg_probs"] is not None and fg2 is not None:
                    rec["fg_probs"] = 0.5 * (rec["fg_probs"] + fg2)
                elif fg2 is not None:
                    rec["fg_probs"] = fg2
    else:
        retracked_puck_state[:] = raw_puck_state

    # Pass C: closed-loop 10 Hz unified_xy anchored on Pass-2 30 Hz tracks + Traj3D silent blend
    active_hmm_cfg = hmm_corridor_cfg or DEFAULT_HMM_CORRIDOR_CFG
    use_goal_cage = goal_cage_guard_enabled(
        goal_cage_guard if goal_cage_guard is not None else active_hmm_cfg.goal_cage_guard
    )
    use_rounded_xy = rounded_rink_xy_enabled(
        rounded_rink_xy if rounded_rink_xy is not None else active_hmm_cfg.rounded_rink_xy
    )
    if active_hmm_cfg.goal_cage_guard != use_goal_cage or active_hmm_cfg.rounded_rink_xy != use_rounded_xy:
        active_hmm_cfg = dataclass_replace(
            active_hmm_cfg,
            goal_cage_guard=use_goal_cage,
            rounded_rink_xy=use_rounded_xy,
        )
    use_vit_passc = bool(silent_corridor_guard and resolve_viterbi_path_gate(active_hmm_cfg.viterbi_path_gate))
    seg_fg_gated: np.ndarray | None = None
    seg_gates: np.ndarray | None = None
    if silent_corridor_guard and tile_records:
        fg_sample = next((rec["fg_probs"] for rec in tile_records if rec.get("fg_probs") is not None), None)
        if fg_sample is not None:
            H_fg, W_fg = int(fg_sample.shape[1]), int(fg_sample.shape[2])
            seg_fg_passc = np.full((T, H_fg, W_fg), 1.0 / float(H_fg * W_fg), dtype=np.float32)
            seg_pf_passc = np.ones((T,), dtype=np.float32)
            seg_rxy_passc = np.full((T, 2), np.nan, dtype=np.float32)
            seg_rst_passc = np.zeros((T,), dtype=np.int8)
            for rec in tile_records:
                w_lo, w_hi, k_lo, k_hi = rec["w_lo"], rec["w_hi"], rec["k_lo"], rec["k_hi"]
                loc0, loc1 = k_lo - w_lo, k_hi - w_lo
                if rec.get("fg_probs") is not None:
                    seg_fg_passc[k_lo:k_hi] = rec["fg_probs"][loc0:loc1]
                seg_pf_passc[k_lo:k_hi] = rec["op"][loc0:loc1, 0]
                if p2_xy_10hz is not None and p2_st_10hz is not None:
                    seg_rxy_passc[k_lo:k_hi] = p2_xy_10hz[k_lo:k_hi]
                    seg_rst_passc[k_lo:k_hi] = p2_st_10hz[k_lo:k_hi]
                else:
                    seg_rxy_passc[k_lo:k_hi] = rec["win"]["raw_puck_xy"][loc0:loc1]
                    seg_rst_passc[k_lo:k_hi] = rec["win"]["raw_puck_state"][loc0:loc1]
            cam_targets_10hz = _extract_camera_targets_10hz(cam_source, video_times)
            seg_fg_gated, seg_gates = compute_hmm_corridor_gates(
                seg_fg_passc,
                seg_rst_passc,
                seg_rxy_passc,
                non_broadcast,
                seg_pf_passc,
                cam_target_xy=cam_targets_10hz,
                cfg=active_hmm_cfg,
            )

    # infer_segment_tiled owns corridor gating segment-wide via silent_corridor_guard;
    # keep tile-level gating off so we never double-gate when enabled and preserve
    # exact ungated rollback when silent_corridor_guard=False.
    uni_cfg_tile = dataclass_replace(
        DEFAULT_UNIFIED_CFG,
        hmm_corridor_gate=False,
        hmm_corridor_cfg=active_hmm_cfg,
    )

    for rec in tile_records:
        w_lo, w_hi, k_lo, k_hi = rec["w_lo"], rec["w_hi"], rec["k_lo"], rec["k_hi"]
        vt = rec["vt"]
        win = rec["win"]
        w_xy = rec["w_xy"]
        w_conf = np.zeros((len(vt),), dtype=np.float32)
        if p2_xy_10hz is not None and p2_st_10hz is not None:
            rxy_tile = p2_xy_10hz[w_lo:w_hi]
            rst_tile = p2_st_10hz[w_lo:w_hi]
        else:
            rxy_tile = win["raw_puck_xy"]
            rst_tile = win["raw_puck_state"]

        fg_tile_in = seg_fg_gated[w_lo:w_hi] if seg_fg_gated is not None else rec["fg_probs"]
        if fg_tile_in is not None or maps is not None:
            uni = reconstruct_unified_xy(
                times=vt,
                video_times=vt,
                non_broadcast=win["non_broadcast"],
                player_xy=win["player_xy"],
                player_present=win["player_present"],
                own_probs=rec["op"],
                stick_off=rec["so"],
                free_xy=rec["fx"],
                raw_puck_state=rst_tile,
                raw_puck_xy=rxy_tile,
                cand_ts=cand_ts,
                cand_lists=cand_lists,
                maps=maps,
                free_grid_probs=fg_tile_in,
                release_probs=rec["rp"],
                receive_probs=rec["cp"],
                cfg=uni_cfg_tile,
            )
            w_xy = uni["xy"]
            w_conf = uni["confidence"]

        for g_i in range(k_lo, k_hi):
            loc = g_i - w_lo
            is_nb_loc = bool(win["non_broadcast"][loc])
            if cutaway_guard and is_nb_loc:
                xy_cur = np.array([np.nan, np.nan], dtype=np.float32)
                conf_cur = 0.0
            elif int(rst_tile[loc]) in (1, 2) and np.isfinite(rxy_tile[loc, 0]):
                xy_cur = rxy_tile[loc]
                conf_cur = max(float(w_conf[loc]), 1.0 if int(rst_tile[loc]) == 1 else 0.85)
            else:
                xy_cur = w_xy[loc]
                conf_cur = float(w_conf[loc])

            if traj3d_30hz is not None and not is_nb_loc:
                t30_arr, em30, f30, p24_30 = traj3d_30hz[:4]
                if len(t30_arr) > 0:
                    tv_g = float(vt[loc])
                    pos = int(np.searchsorted(t30_arr, tv_g))
                    if pos <= 0:
                        idx30 = 0
                    elif pos >= len(t30_arr):
                        idx30 = len(t30_arr) - 1
                    else:
                        idx30 = pos if abs(float(t30_arr[pos]) - tv_g) < abs(float(t30_arr[pos - 1]) - tv_g) else (pos - 1)
                    if abs(float(t30_arr[idx30]) - tv_g) <= 0.055 and not (
                        cutaway_guard
                        and traj3d_suppressed_30hz is not None
                        and bool(traj3d_suppressed_30hz[idx30])
                    ):
                        g_t3d = 1.0
                        if seg_gates is not None:
                            H_g, W_g = int(seg_gates.shape[1]), int(seg_gates.shape[2])
                            cx_g = RINK_L / float(W_g)
                            cy_g = RINK_W / float(H_g)
                            col_g = int(np.clip(round(float(f30[idx30, 0]) / cx_g - 0.5), 0, W_g - 1))
                            row_g = int(np.clip(round(float(f30[idx30, 1]) / cy_g - 0.5), 0, H_g - 1))
                            g_t3d = float(seg_gates[g_i, row_g, col_g])
                        allow_direct_sil = (
                            float(p24_30[idx30]) >= traj3d_sil_tau
                            and (not use_vit_passc or g_t3d >= float(active_hmm_cfg.traj3d_gate_min))
                        )
                        if bool(em30[idx30]) or allow_direct_sil:
                            xy_cur = f30[idx30]
                            conf_cur = max(conf_cur, float(p24_30[idx30]), 1.0 if bool(em30[idx30]) else 0.85)
                        elif np.isfinite(xy_cur[0]):
                            w_t3d = 0.5 * g_t3d if seg_gates is not None else 0.5
                            xy_cur = w_t3d * f30[idx30] + (1.0 - w_t3d) * xy_cur
                            conf_cur = max(conf_cur, float(p24_30[idx30]))
                        else:
                            xy_cur = f30[idx30]
                            conf_cur = max(conf_cur, float(p24_30[idx30]))

            puck_xy[g_i] = xy_cur
            puck_conf[g_i] = conf_cur

    if silent_corridor_guard and active_hmm_cfg.boundary_guard and T >= 2:
        puck_xy, puck_conf, _ = guard_10hz_boundary_teleports(
            puck_xy,
            puck_conf,
            non_broadcast,
            retracked_puck_state,
            cfg=active_hmm_cfg,
        )

    if use_rounded_xy:
        valid_xy = (~non_broadcast) & np.isfinite(puck_xy[:, 0]) & np.isfinite(puck_xy[:, 1])
        if bool(valid_xy.any()):
            puck_xy[valid_xy] = project_xy_array_to_rounded_rink(puck_xy[valid_xy])

    if use_goal_cage and tile_records:
        seg_dh_10hz: np.ndarray | None = None
        if traj3d_30hz is not None and len(traj3d_30hz) >= 5 and traj3d_30hz[4] is not None and len(traj3d_30hz[0]) > 0:
            t30_arr = traj3d_30hz[0]
            dh30_arr = traj3d_30hz[4]
            seg_dh_10hz = np.full((T,), np.nan, dtype=np.float32)
            pos30 = np.searchsorted(t30_arr, video_times)
            n30 = len(t30_arr)
            i_hi30 = np.clip(pos30, 0, n30 - 1)
            i_lo30 = np.clip(pos30 - 1, 0, n30 - 1)
            d_hi30 = np.abs(t30_arr[i_hi30] - video_times)
            d_lo30 = np.abs(t30_arr[i_lo30] - video_times)
            best30 = np.where(d_hi30 < d_lo30, i_hi30, i_lo30)
            best_dt30 = np.minimum(d_hi30, d_lo30)
            ok30 = best_dt30 <= 0.055
            seg_dh_10hz[ok30] = dh30_arr[best30[ok30]]
        for rec in tile_records:
            w_lo, w_hi, k_lo, k_hi = rec["w_lo"], rec["w_hi"], rec["k_lo"], rec["k_hi"]
            apply_cross_mesh_owner_veto(
                rec["win"],
                puck_xy[w_lo:w_hi],
                rec["op"],
                owners,
                owner_probs,
                owner_prob_thresh=owner_prob_thresh,
                ctrl_probs_win=(rec.get("_cage_ctrl_probs") if ctrl_head_applied else None),
                to_probs_win=(rec.get("_cage_to_probs") if ctrl_head_applied else None),
                ctrl_owners_out=(ctrl_owners if ctrl_head_applied else None),
                ctrl_owner_probs_out=(ctrl_owner_probs if ctrl_head_applied else None),
                ctrl_frame_thresh=ctrl_frame_thresh,
                ctrl_to_guided=ctrl_to_guided,
                ctrl_to_thresh=ctrl_to_thresh,
                ctrl_to_frame_boost=ctrl_to_frame_boost,
                puck_dh_win=(seg_dh_10hz[w_lo:w_hi] if seg_dh_10hz is not None else None),
                loc_lo=k_lo - w_lo,
                loc_hi=k_hi - w_lo,
                global_offset=w_lo,
            )

    seg_passes: list[dict[str, Any]] = []
    if decode_passes and tile_records:
        raw_seg_passes = [p for rec in tile_records for p in (rec.get("passes") or ())]
        if active_all_pass_heads:
            hcfg_nms = all_pass_head_cfg or active_all_pass_heads[0].cfg
            nms_tol = hcfg_nms.nms_tol_s
            nms_same = hcfg_nms.nms_same_recv_s
        else:
            nms_tol = pass_cfg.nms_tol_s
            nms_same = pass_cfg.nms_same_recv_s
        seg_passes = nms_passes(
            raw_seg_passes,
            nms_tol_s=nms_tol,
            nms_same_recv_s=nms_same,
        )

    return {
        "video_times": video_times,
        "owners": owners,
        "owner_probs": owner_probs,
        "ctrl_owners": ctrl_owners if ctrl_head_applied else owners,
        "ctrl_owner_probs": ctrl_owner_probs if ctrl_head_applied else owner_probs,
        "ctrl_to_probs": ctrl_to_probs,
        "ctrl_head_applied": ctrl_head_applied,
        "puck_xy": puck_xy,
        "puck_conf": puck_conf,
        "non_broadcast": non_broadcast,
        "raw_puck_state": raw_puck_state,
        "retracked_puck_state": retracked_puck_state,
        "retracked_puck": retracked_result,
        "airborne_3d_applied": airborne_3d_applied,
        "traj3d_applied": traj3d_applied,
        "traj3d_30hz": traj3d_30hz,
        "all_pass_head_applied": all_pass_head_applied,
        "passes": seg_passes,
        # Keep the baseline for the whole segment if any tile lacks Pass-2 control.
        "turnover_tiles": tile_records if (
            return_turnover_tiles and traj3d_30hz is not None
            and all("ctrl_probs" in rec for rec in tile_records)
        ) else [],
    }


def owners_to_possession_pred(
    frames: list[dict[str, Any]],
    pred_owners: list[str | None],
    team_of: dict[str, str],
    *,
    min_dwell_s: float = 0.4,
    owner_probs: Sequence[float] | None = None,
    min_mass: float | None = None,
    min_frames: int = CTRL_MIN_FRAMES,
    bridge_gap: int = 2,
    to_probs: Sequence[float] | None = None,
    to_thresh: float = CTRL_TO_THRESH,
    min_mass_to: float = CTRL_TO_MIN_MASS,
    to_window_pad: int = CTRL_TO_WINDOW_PAD,
) -> dict[str, Any]:
    """Convert predicted 10 Hz owner ids into the possession segment/turnover stream.

    When ``owner_probs`` and ``min_mass`` are supplied, admits a same-owner run iff
    at least ``min_frames`` active frames carry probability mass ``>= min_mass``
    (or ``>= min_mass_to`` when ``to_probs`` indicates a turnover within
    ``+-to_window_pad`` frames of the run); otherwise uses the legacy
    ``min_dwell_s`` duration gate.
    """
    raw_runs: list[list[int]] = []
    for i, pid in enumerate(pred_owners):
        if pid is None:
            continue
        if raw_runs and pred_owners[raw_runs[-1][-1]] == pid and (i - raw_runs[-1][-1]) <= bridge_gap:
            for j in range(raw_runs[-1][-1] + 1, i + 1):
                raw_runs[-1].append(j)
        else:
            raw_runs.append([i])

    ctl_at: dict[int, str] = {}
    use_mass = owner_probs is not None and min_mass is not None
    n_to = len(to_probs) if to_probs is not None else 0
    for idxs in raw_runs:
        pid = pred_owners[idxs[0]]
        if pid is None:
            continue
        if use_mass:
            n_act = sum(1 for j in idxs if pred_owners[j] == pid)
            mass = sum(float(owner_probs[j]) for j in idxs if pred_owners[j] == pid)
            req_mass = float(min_mass)
            if to_probs is not None and n_to > 0:
                lo = max(0, idxs[0] - int(to_window_pad))
                hi = min(n_to, idxs[-1] + int(to_window_pad) + 1)
                if hi > lo and max(float(to_probs[j]) for j in range(lo, hi)) >= float(to_thresh):
                    req_mass = float(min_mass_to)
            admit = n_act >= int(min_frames) and mass >= req_mass
        else:
            dur = float(frames[idxs[-1]]["time_sec"]) - float(frames[idxs[0]]["time_sec"]) + STEP_S
            admit = dur >= min_dwell_s - 1e-6
        if admit:
            for j in idxs:
                ctl_at[j] = pid

    states = []
    for i, fr in enumerate(frames):
        t = float(fr["time_sec"])
        if fr.get("camera_trust") == "non_broadcast":
            states.append((t, p_config.UNKNOWN, None, "puck_dropout"))
        elif i in ctl_at:
            states.append((t, p_config.CONTROLLED, ctl_at[i], None))
        else:
            states.append((t, p_config.LOOSE, None, None))

    merged_teams: dict[str, str] = {}
    for fr in frames:
        for e in fr.get("entities") or []:
            pid, team = e.get("player_id"), e.get("team_abbrev")
            if pid is not None and team:
                merged_teams.setdefault(str(pid), str(team))
    merged_teams.update(team_of)

    segs = _segments(states)
    for seg in segs:
        if seg["state"] == p_config.CONTROLLED and seg["player_id"]:
            seg["team"] = merged_teams.get(seg["player_id"])
    return {
        "frames": [{"t": round(t, 3), "state": s, "player_id": pid, "reason": r} for t, s, pid, r in states],
        "segments": segs,
        "events": _turnovers(segs, V0, merged_teams),
        "entity_puck": True,
        "gapfill_map": False,
        "fill_frames": 0,
    }
