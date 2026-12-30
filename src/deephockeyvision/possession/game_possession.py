"""Truth-free FULL-GAME possession product.

Runs the promoted entity-sequence puck/possession model by default (with
``--no-entity-puck`` rolling back to the v0 heuristic decoder + gap-filler)
over a processed full game's production player tracks, active-play puck,
candidates, and occupancy maps, one game segment at a time, and writes a
single game-level product::

    identity/games/<game>/metrics/game_possession.json   (game_possession_v005)

What it carries: per-team controlled time and share (of OBSERVED
controlled time — the no-call share is printed next to every share),
per-player controlled seconds / runs / turnovers / takeaways, the turnover
ledger (loss instant on the video timeline, game clock, zone relative to the
losing team, path), the controlled runs themselves, and a compact
per-segment state stream for timelines. Every row has ``video_time_sec`` so
a UI can seek to it.

No truth data is consulted: segments are decoded independently — control
never bridges a stoppage, and a turnover is never claimed across two
segments.

Run::

    python -m deephockeyvision.possession.game_possession --game-id 2025030315 --season-start 2025
    python -m deephockeyvision.possession.game_possession --game-id 2025030315 --season-start 2025 --no-entity-puck
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import write_json
from deephockeyvision.metrics.gamedata import (
    DEAD_CLOCK_TAIL_GRACE_SEC,
    build_game_clock,
    identity_game_dir,
    load_play_by_play,
    season_start_from_game_id,
)
from deephockeyvision.metrics.puck_entries import _pbp_semantics, _strength
from deephockeyvision.metrics.zones import GamePeriods, classify_side_x
from deephockeyvision.possession import config as p_config
from deephockeyvision.possession.heuristic import DECODER_REV, V0, GoalieCache, _segments, _turnovers
from deephockeyvision.possession.decoder import decode_segment, load_gapfill as _load_gapfill, provenance
from deephockeyvision.possession.event_evidence import EVENT_EVIDENCE_VERSION, partition_events
from deephockeyvision.possession.sampling import PUCK_STATES, _Sampler, validate_camera_pair
from deephockeyvision.tracking.camera_validity import CameraValidity

# v003 (2026-11-15): tracker-silent frames gain puck
# samples from the game's occupancy maps under occupancy_who, by default.
# v004 (2026-11-16): the map-aware
# gap-filler v002 fills segments that have maps, by default.
# v005 (2026-12-02): promoted entity-sequence puck/possession model by default
# (--no-entity-puck rolls back to v0 + gapfill_v002).
# v006 (2026-12-02): adds streaming DINOv2-Small-Reg4 player-crop visual
# v007: promoted EntityPuck 3.0.0 (entity_puck_p3_v001 + hockey_dinov2s_v2 +
# free_grid 34x80 spatial density + unified 2D PoE XY) by default (--no-visual uses p1).
# v008: promoted EntityPuck 4.0.0 (entity_puck_p4_v001 + 5-ch micro-temporal
# hockey_dinov2s_motion_v1 + free_grid 34x80 + Pass-2 entity-guided 30 Hz puck
# re-tracking written to puck_retracked/ + closed-loop unified 2D PoE XY).
# v009: promoted EntityPuck 5.0.0 (entity_puck_p5_v001 + multi-scale 2D+Time
# SpaceTimeGridHead + calibrated Pass-2 entity-guided 30 Hz puck re-tracking +
# closed-loop Pass-2 EntityPuck refinement + de-duplicated unified 2D PoE XY).
# v010: promoted EntityPuck 6.0.0 (entity_puck_p6_v001 + bi-directional
# GridToEntityFeedback + monocular 3D airborne pinhole-ray puck recovery
# [Pre-Lift + airborne_3d_v001] + closed-loop Pass-2 refinement + unified XY).
# v011: promoted EntityPuck 7.0.0 (frozen entity_puck_p6_v001 + tiled 30 Hz
# PuckTrajNet3D [traj3d_v001] + detached ControlTurnoverHead [ctrl_to_v001] +
# probability-mass possession decoding + 50/50 10 Hz silent blend).
# v012 (2026-12-09): fixed infer_ctrl_heads_window ensemble-averaged backbone
# inputs + TO-guided probability-mass possession decoding (uses ctrl_to_v001
# to_probs >= 0.45 -> frame_thresh-=0.05, min_mass=0.80 within +-2 frames).
# v013 (2026-12-09): enables neural all-play pass decoding (PassPointerHead via
# decode_passes=True) and persists segment passes into entity_puck/<seg>.json
# for game_passes_v002.
# v014 (2026-12-11): enables detached 30 Hz physics & control AllPassRefiner
# (all_pass_v002, --no-all-pass-head rolls back to PassPointerHead) for Stage 5
# all-play pass decoding and persists entity_puck_segment_v003 for game_passes_v003.
# v015: detached turnover refinement on visual full games.
GAME_POSSESSION_CONTRACT = "game_possession_v015"
GRID_STEP_S = p_config.STEP_SEC
PUCK_XY_TOL_S = 0.3

# Gate confirmed dead-clock heads (pre-faceoff frozen clock), dead-clock tails
# (post-goal / post-whistle frozen clock), and internal stoppage gaps in Stage-5
# possession, turnovers, and entity_puck segment frames/passes.
# Set HOCKEYVISION_DEAD_CLOCK_GATING=0 (or pass --no-dead-clock-gating) to roll
# back bit-identically.
DEFAULT_DEAD_CLOCK_GATING: bool = True
_DEAD_CLOCK_GATING_ENV = "HOCKEYVISION_DEAD_CLOCK_GATING"


def dead_clock_gating_enabled(explicit: bool | None = None) -> bool:
    """Resolve whether dead-clock boundary gating is enabled."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(_DEAD_CLOCK_GATING_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(DEFAULT_DEAD_CLOCK_GATING)


def _clock_live_run_id(clock, t: float, *, tail_grace_sec: float = 0.0) -> int | None:
    """Return coalesced live-run index at ``t``, or ``None`` during confirmed dead clock."""
    live_fn = getattr(clock, "live_clock_state", None)
    if live_fn is None:
        return 0
    state, run_idx = live_fn(float(t), tail_grace_sec=tail_grace_sec)
    return run_idx if state == "live" else None


def filter_dead_clock_passes(
    passes: list[dict],
    clock,
    *,
    tail_grace_sec: float = DEAD_CLOCK_TAIL_GRACE_SEC,
) -> list[dict]:
    """Keep segment passes whose release is strictly live and reception is in the same live run."""
    if not passes or getattr(clock, "live_clock_state", None) is None:
        return list(passes)
    out: list[dict] = []
    for p in passes:
        t_rel = p.get("t_release")
        t_rec = p.get("t_receive")
        if t_rel is None or t_rec is None:
            continue
        ri_rel = _clock_live_run_id(clock, float(t_rel), tail_grace_sec=0.0)
        if ri_rel is None:
            continue
        ri_rec = _clock_live_run_id(clock, float(t_rec), tail_grace_sec=tail_grace_sec)
        if ri_rec != ri_rel:
            continue
        out.append(p)
    return out


def filter_dead_clock_turnovers(
    events: list[dict],
    clock,
    *,
    tail_grace_sec: float = DEAD_CLOCK_TAIL_GRACE_SEC,
) -> list[dict]:
    """Drop turnovers whose loss or recovery lies in dead clock or bridges a stoppage gap."""
    if not events or getattr(clock, "live_clock_state", None) is None:
        return list(events)
    out: list[dict] = []
    for ev in events:
        t_loss = ev.get("t_loss")
        if t_loss is None:
            t_loss = ev.get("video_time_sec")
        if t_loss is None:
            continue
        tl = float(t_loss)
        ri_loss = _clock_live_run_id(clock, tl, tail_grace_sec=0.0)
        if ri_loss is None:
            continue
        gap_s = float(ev.get("gap_s") or 0.0)
        _supported, unresolved = partition_events([ev])
        if unresolved:
            t_end = float(unresolved[0]["time_interval_sec"][1])
            if _clock_live_run_id(clock, t_end, tail_grace_sec=tail_grace_sec) != ri_loss:
                continue
        else:
            t_recv = tl + gap_s
            if _clock_live_run_id(clock, t_recv, tail_grace_sec=0.0) != ri_loss:
                continue
        out.append(ev)
    return out


def _clear_ep_frame_dead_clock(frame: dict) -> None:
    frame["owner_id"] = None
    frame["owner_prob"] = 0.0
    frame["ctrl_owner_id"] = None
    frame["ctrl_owner_prob"] = 0.0
    frame["ctrl_to_prob"] = 0.0
    frame["dead_clock"] = True


def _merge_state_segments(segs: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for s in segs:
        if (
            merged
            and merged[-1]["state"] == s["state"]
            and merged[-1].get("player_id") == s.get("player_id")
            and merged[-1].get("reason") == s.get("reason")
        ):
            merged[-1]["t1"] = s["t1"]
        else:
            merged.append(dict(s))
    return merged


def decode_entity_puck_segment_gated(
    frames: list[dict],
    ep_seg_frames: list[dict],
    team_of: dict[str, str],
    clock,
    *,
    ctrl_head_applied: bool,
    owners: list[str | None],
    ctrl_owners: list[str | None] | None = None,
    ctrl_owner_probs=None,
    ctrl_to_probs=None,
    ep_passes: list[dict] | None = None,
    tail_grace_sec: float = DEAD_CLOCK_TAIL_GRACE_SEC,
) -> tuple[dict, list[dict], list[dict]]:
    """Decode one EntityPuck segment with dead-clock head/tail/gap gating.

    - Frames outside every coalesced live run (even with ``tail_grace_sec``) are
      cleared in ``ep_seg_frames`` (marking ``dead_clock=True``) and never enter
      control runs.
    - Distinct coalesced live runs inside the same segment are decoded
      independently so no run or turnover ever bridges an internal stoppage.
    - Any new control run starting strictly after ``v1`` on a confirmed
      frozen-after run (strict live run is ``None`` at run start) is suppressed
      as post-whistle / post-goal dead play and its frames cleared in
      ``ep_seg_frames``.
    - Segment passes are filtered so release is strictly live and reception lies
      in the same live run.
    """
    from deephockeyvision.puck_entity.runtime import (
        CTRL_MIN_FRAMES,
        CTRL_MIN_MASS,
        owners_to_possession_pred,
    )

    n = len(frames)
    gated_ep_frames = [dict(fr) for fr in ep_seg_frames]
    grace_ids = [_clock_live_run_id(clock, float(fr["time_sec"]), tail_grace_sec=tail_grace_sec) for fr in frames]

    for i in range(n):
        if grace_ids[i] is None:
            _clear_ep_frame_dead_clock(gated_ep_frames[i])

    merged_teams: dict[str, str] = {}
    for fr in frames:
        for e in fr.get("entities") or []:
            pid, team = e.get("player_id"), e.get("team_abbrev")
            if pid is not None and team:
                merged_teams.setdefault(str(pid), str(team))
    merged_teams.update(team_of)

    all_frame_rows: list[dict] = []
    all_segs: list[dict] = []
    all_events: list[dict] = []

    i = 0
    while i < n:
        ri = grace_ids[i]
        j = i + 1
        while j < n and grace_ids[j] == ri:
            j += 1
        if ri is None:
            block_states = []
            for k in range(i, j):
                t_val = float(frames[k]["time_sec"])
                if frames[k].get("camera_trust") == "non_broadcast":
                    block_states.append((t_val, p_config.UNKNOWN, None, "puck_dropout"))
                else:
                    block_states.append((t_val, p_config.LOOSE, None, None))
            for t_val, st, pid, rsn in block_states:
                all_frame_rows.append({"t": round(t_val, 3), "state": st, "player_id": pid, "reason": rsn})
            all_segs.extend(_segments(block_states))
        else:
            sub_frames = frames[i:j]
            if ctrl_head_applied:
                sub_pred = owners_to_possession_pred(
                    sub_frames,
                    list(ctrl_owners[i:j]),
                    team_of,
                    owner_probs=ctrl_owner_probs[i:j],
                    min_mass=CTRL_MIN_MASS,
                    min_frames=CTRL_MIN_FRAMES,
                    to_probs=ctrl_to_probs[i:j] if ctrl_to_probs is not None else None,
                )
            else:
                sub_pred = owners_to_possession_pred(sub_frames, list(owners[i:j]), team_of, min_dwell_s=0.4)

            suppressed_ranges: list[tuple[float, float]] = []
            sub_segs_clean: list[dict] = []
            for s in sub_pred["segments"]:
                if s["state"] == p_config.CONTROLLED and s.get("player_id"):
                    t0 = float(s["t0"])
                    if _clock_live_run_id(clock, t0, tail_grace_sec=0.0) != ri:
                        suppressed_ranges.append((t0, float(s["t1"])))
                        s = {"t0": s["t0"], "t1": s["t1"], "state": p_config.LOOSE, "player_id": None, "reason": None}
                sub_segs_clean.append(s)
            sub_segs_clean = _merge_state_segments(sub_segs_clean)

            if suppressed_ranges:
                for k in range(i, j):
                    tk = float(frames[k]["time_sec"])
                    if any(lo - 1e-6 <= tk <= hi + 1e-6 for lo, hi in suppressed_ranges):
                        _clear_ep_frame_dead_clock(gated_ep_frames[k])
                sub_frame_rows = []
                for fr_row in sub_pred["frames"]:
                    tk = float(fr_row["t"])
                    if any(lo - 1e-6 <= tk <= hi + 1e-6 for lo, hi in suppressed_ranges):
                        sub_frame_rows.append({"t": fr_row["t"], "state": p_config.LOOSE, "player_id": None, "reason": None})
                    else:
                        sub_frame_rows.append(fr_row)
                all_frame_rows.extend(sub_frame_rows)
                sub_events = _turnovers(sub_segs_clean, V0, merged_teams)
            else:
                all_frame_rows.extend(sub_pred["frames"])
                sub_events = sub_pred["events"]

            all_segs.extend(sub_segs_clean)
            all_events.extend(filter_dead_clock_turnovers(sub_events, clock, tail_grace_sec=tail_grace_sec))
        i = j

    pred = {
        "frames": all_frame_rows,
        "segments": _merge_state_segments(all_segs),
        "events": all_events,
        "entity_puck": True,
        "gapfill_map": False,
        "fill_frames": 0,
    }
    gated_passes = filter_dead_clock_passes(ep_passes or [], clock, tail_grace_sec=tail_grace_sec)
    return pred, gated_ep_frames, gated_passes


def _decode_legacy_segment_gated(
    frames: list[dict],
    goalies,
    clock,
    *,
    gapfill_model=None,
    gapfill_map_model=None,
    tail_grace_sec: float = DEAD_CLOCK_TAIL_GRACE_SEC,
) -> dict:
    """Apply the same dead-clock head/tail/gap gating to legacy heuristic ``decode_segment``."""
    n = len(frames)
    grace_ids = [_clock_live_run_id(clock, float(fr["time_sec"]), tail_grace_sec=tail_grace_sec) for fr in frames]
    all_frame_rows: list[dict] = []
    all_segs: list[dict] = []
    all_events: list[dict] = []
    fill_frames = 0
    gapfill_map = False

    merged_teams: dict[str, str] = {}
    for fr in frames:
        for e in fr.get("entities") or []:
            pid, team = e.get("player_id"), e.get("team_abbrev")
            if pid is not None and team:
                merged_teams.setdefault(str(pid), str(team))

    i = 0
    while i < n:
        ri = grace_ids[i]
        j = i + 1
        while j < n and grace_ids[j] == ri:
            j += 1
        if ri is None:
            block_states = []
            for k in range(i, j):
                t_val = float(frames[k]["time_sec"])
                if frames[k].get("camera_trust") == "non_broadcast":
                    block_states.append((t_val, p_config.UNKNOWN, None, "puck_dropout"))
                else:
                    block_states.append((t_val, p_config.LOOSE, None, None))
            for t_val, st, pid, rsn in block_states:
                all_frame_rows.append({"t": round(t_val, 3), "state": st, "player_id": pid, "reason": rsn})
            all_segs.extend(_segments(block_states))
        else:
            sub_pred = decode_segment(
                frames[i:j], goalies, gapfill_model=gapfill_model, gapfill_map_model=gapfill_map_model
            )
            fill_frames += int(sub_pred.get("fill_frames", 0))
            gapfill_map = gapfill_map or bool(sub_pred.get("gapfill_map"))
            suppressed = False
            sub_segs_clean: list[dict] = []
            for s in sub_pred["segments"]:
                if s["state"] == p_config.CONTROLLED and s.get("player_id"):
                    if _clock_live_run_id(clock, float(s["t0"]), tail_grace_sec=0.0) != ri:
                        suppressed = True
                        s = {"t0": s["t0"], "t1": s["t1"], "state": p_config.LOOSE, "player_id": None, "reason": None}
                sub_segs_clean.append(s)
            sub_segs_clean = _merge_state_segments(sub_segs_clean)
            all_frame_rows.extend(sub_pred["frames"])
            all_segs.extend(sub_segs_clean)
            raw_ev = _turnovers(sub_segs_clean, V0, merged_teams) if suppressed else sub_pred["events"]
            all_events.extend(filter_dead_clock_turnovers(raw_ev, clock, tail_grace_sec=tail_grace_sec))
        i = j

    return {
        "frames": all_frame_rows,
        "segments": _merge_state_segments(all_segs),
        "events": all_events,
        "gapfill_map": gapfill_map,
        "fill_frames": fill_frames,
    }


# ---------------------------------------------------------------------------
# per-segment entity assembly (production tracks + puck -> decoder frames)
# ---------------------------------------------------------------------------


def _fmt_clock(game_sec: float, period_start: float) -> str:
    elapsed = max(0.0, float(game_sec) - float(period_start))
    return f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}"


def segment_frames(tracks_doc: dict, puck_doc: dict, *, segment: int,
                   step_s: float = GRID_STEP_S) -> tuple[list[dict], dict[str, dict], _Sampler]:
    """Decoder frames on a ``step_s`` grid over the puck window.

    Returns ``(frames, players, puck_sampler)``; ``players`` maps the
    entity id used in the stream to ``{side, name, sweater, player_id,
    identified}``. Unidentified home/away tracks take part (they can hold
    the puck) under a segment-unique ``trk`` id, exactly as the measured
    production baseline does.
    """
    validate_camera_pair(tracks_doc, puck_doc)
    players: dict[str, dict] = {}
    samplers: list[tuple[str, str, _Sampler]] = []
    for tr in tracks_doc.get("tracks") or []:
        if tr.get("camera_persistence"):
            continue
        clf = (tr.get("clf") or {}).get("pred")
        if clf in ("ref", "not_on_ice"):
            continue
        ident = tr.get("identity") or {}
        side = ident.get("team_side") or (clf if clf in ("home", "away") else None)
        if side is None:
            continue
        if ident.get("player_id") is not None:
            pid = str(ident["player_id"])
        else:
            pid = f"trk{segment}_{tr.get('track_id')}"
        players.setdefault(pid, {
            "side": side, "name": ident.get("name"), "sweater": ident.get("sweater"),
            "player_id": ident.get("player_id"), "identified": bool(ident),
        })
        samplers.append((pid, side, _Sampler([
            (f["video_time_sec"], (f["x_in"], f["y_in"]))
            for f in tr.get("frames") or [] if f.get("video_time_sec") is not None])))

    puck = _Sampler([(f["t"], (f["x"], f["y"], f["state"], f.get("vx", 0.0), f.get("vy", 0.0)))
                     for f in puck_doc.get("frames") or [] if f.get("state") in PUCK_STATES])
    window = puck_doc.get("window_sec") or tracks_doc.get("solve_window_sec")
    if not window:
        return [], players, puck
    t0, t1 = float(window[0]), float(window[1])
    n = int(round((t1 - t0) / step_s))
    frames = []
    validity = CameraValidity(tracks_doc)
    for k in range(n + 1):
        t = round(t0 + k * step_s, 3)
        if validity.blocked_at_time(t):
            frames.append({"time_sec": t, "entities": [],
                           "camera_trust": "non_broadcast"})
            continue
        entities = []
        pk = puck.at(t)
        if pk is not None:
            entities.append({"type": "puck", "x": pk[0], "y": pk[1], "puck_state": pk[2],
                             "vx": pk[3], "vy": pk[4]})
        for pid, side, sampler in samplers:
            xy = sampler.at(t)
            if xy is None:
                continue
            entities.append({"type": "skater", "player_id": pid, "team_abbrev": side,
                             "x": xy[0], "y": xy[1]})
        frames.append({"time_sec": t, "entities": entities})
    return frames, players, puck


# ---------------------------------------------------------------------------
# game assembly
# ---------------------------------------------------------------------------


def _puck_xy(puck: _Sampler, t: float):
    pk = puck.at(t, tol=PUCK_XY_TOL_S)
    return (pk[0], pk[1]) if pk is not None else (None, None)


def _retain_puck_heights(doc: dict, candidates, trajectory) -> None:
    """Persist above-ice height only for emitted frames with a valid camera ray.

    Traj3D uses the candidate grid, including missing and suppressed samples.
    The serialized XY track is sparse, so never zip its rows to the grid.
    """
    if trajectory is None or trajectory[4] is None:
        return
    import numpy as np
    from deephockeyvision.puck_entity.airborne_3d import DEFAULT_PRELIFT_H_IN

    times, emitted, _, _, delta = trajectory
    by_frame = {}
    for (fi, t, _), grid_t, valid, dh in zip(candidates, times, emitted, delta, strict=True):
        if np.float32(t) != np.float32(grid_t):
            raise ValueError("Traj3D candidate and height time grids disagree")
        if valid and np.isfinite(dh) and dh >= 0:
            by_frame[int(fi)] = round(DEFAULT_PRELIFT_H_IN + float(dh), 3)
    for frame in doc["frames"]:
        if frame["fi"] in by_frame:
            frame["height_in"] = by_frame[frame["fi"]]


def build_game_possession(game_id: str, season_start: int,
                          base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
                          *, game_dir: Path | None = None, gapfill: bool = True,
                          game_db: Path | None = None,
                          occupancy_dir: Path | None = None,
                          map_gapfill: bool = True,
                          entity_puck: bool = True,
                          visual: bool = True,
                          video_path: str | Path | None = None,
                          device: str = "auto",
                          decode_passes: bool = True,
                          turnover_head: bool = True,
                          all_pass_head: bool = True,
                          pre_shot_head: bool = True,
                          dead_clock_gating: bool | None = None,
                          on_segment_ready=None) -> dict:
    """``entity_puck`` (production default): runs the promoted entity-sequence
    puck/possession model over broadcast video crops (when ``visual=True``),
    tracks, puck, raw candidates, and occupancy maps when ``<game_dir>/puck_candidates``
    and occupancy maps are present. ``visual=False`` runs the kinematics-only
    model; ``entity_puck=False`` rolls back to the v0 heuristic + gap-filler path.
    """
    gate_dead_clock = dead_clock_gating_enabled(dead_clock_gating)
    game_dir = Path(game_dir) if game_dir else identity_game_dir(game_id, season_start, base_directory)
    pbp = load_play_by_play(game_id, season_start, base_directory)
    game = GamePeriods.from_play_by_play(pbp)
    clock = build_game_clock(game_dir, game, game_db=game_db)
    _stops, situations, _faceoffs = _pbp_semantics(pbp, game)
    abbrev = {"home": game.home_abbrev, "away": game.away_abbrev}
    goalies = GoalieCache(season_start, base_directory).get(game_id)

    cand_dir = game_dir / "puck_candidates"
    use_entity_puck = bool(
        entity_puck
        and occupancy_dir is not None
        and cand_dir.is_dir()
        and any(cand_dir.glob(f"{game_id}_seg*.json"))
    )
    use_visual = bool(use_entity_puck and visual)
    ep_models = None
    ep_device = None
    ep_sha = None
    ep_version = None
    vis_backbone = None
    vis_extractor = None
    vis_cap = None
    vis_cap_pos = [0]
    resolved_video: Path | None = None
    shoots_map: dict[str, str | None] = {}
    ep_segments = 0
    ep_retracked_segments = 0
    retrack_dir = game_dir / "puck_retracked"
    entity_puck_dir = game_dir / "entity_puck"
    if use_entity_puck:
        import numpy as np
        from deephockeyvision.alignment.temporal.data_models import write_json
        from deephockeyvision.identity.game_roster import GameRoster, stamp_goalie_flags
        from deephockeyvision.possession.occupancy_who import ClipMaps
        from deephockeyvision.puck.camera_interp import BatchCameraSource
        from deephockeyvision.puck_entity.entity_retrack import (
            load_candidate_frames_for_retrack,
            retrack_result_to_puck_doc,
        )
        from deephockeyvision.puck_entity.features import build_puck_sampler, load_raw_candidates_by_time
        from deephockeyvision.puck_entity.runtime import (
            CTRL_MIN_FRAMES,
            CTRL_MIN_MASS,
            PRODUCTION_ALL_PASS_VERSION,
            PRODUCTION_TURNOVER_VERSION,
            load_production_turnover_heads,
            refine_segment_turnovers,
            infer_segment_tiled,
            load_production_airborne_models,
            load_production_all_pass_heads,
            load_production_ctrl_heads,
            load_production_models,
            load_production_pre_shot_heads,
            load_production_traj3d_models,
            owners_to_possession_pred,
            production_all_pass_sha256,
            production_model_sha256,
            production_version,
        )

        ep_models, ep_device = load_production_models(device, visual=use_visual)
        ep_traj3d_models = load_production_traj3d_models(ep_device)
        ep_airborne_models = [] if ep_traj3d_models else load_production_airborne_models(ep_device)
        ep_ctrl_heads = load_production_ctrl_heads(ep_device) if use_visual else []
        ep_to_heads, ep_to_sha = (
            load_production_turnover_heads(ep_device) if (use_visual and turnover_head) else ([], None)
        )
        ep_to_segments = 0
        ep_all_pass_heads = (
            load_production_all_pass_heads(ep_device)
            if (use_visual and decode_passes and all_pass_head)
            else []
        )
        ep_all_pass_sha = production_all_pass_sha256() if ep_all_pass_heads else None
        ep_pre_shot_heads = (
            load_production_pre_shot_heads(ep_device)
            if (use_visual and pre_shot_head and on_segment_ready is not None)
            else []
        )
        ep_airborne_segments = 0
        ep_traj3d_segments = 0
        ep_ctrl_segments = 0
        ep_neural_pass_segments = 0
        ep_all_pass_segments = 0
        ep_sha = production_model_sha256(visual=use_visual)
        ep_version = production_version(visual=use_visual)
        if use_visual:
            import cv2
            from deephockeyvision.puck_entity.visual import (
                VISUAL_BACKBONE_ID as VISUAL_BACKBONE_NAME,
                StreamingDinoV2Extractor,
                resolve_game_video,
            )

            resolved_video = resolve_game_video(game_id, game_dir, explicit_video=video_path)
            if resolved_video is None:
                raise FileNotFoundError(
                    f"Visual entity-puck mode requires the broadcast video for {game_id} "
                    "(pass --video or --no-visual for kinematics-only fallback)"
                )
            vis_backbone = VISUAL_BACKBONE_NAME
            vis_extractor = StreamingDinoV2Extractor(ep_device)
            vis_cap = cv2.VideoCapture(str(resolved_video))
        try:
            roster = GameRoster.load(game_id, season_start, base_directory)
            for pid, pl in roster.players.items():
                shoots_map[str(pid)] = pl.shoots_catches
        except Exception:
            pass
        fill_model = fill_meta = map_model = map_meta = None
    else:
        fill_model, fill_meta = _load_gapfill() if gapfill else (None, None)
        map_model = map_meta = None
        if gapfill and map_gapfill and occupancy_dir is not None:
            from deephockeyvision.possession.decoder import load_gapfill_map

            map_model, map_meta = load_gapfill_map()
    inferred_frames: Counter = Counter()
    map_filled_segments = 0

    puck_summary = {}
    try:
        puck_summary = json.loads((game_dir / "puck" / "game_puck_summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass

    team_ctl = {s: 0.0 for s in abbrev}
    team_ctl_period: dict[str, Counter] = {s: Counter() for s in abbrev}
    team_ctl_strength: dict[str, Counter] = {s: Counter() for s in abbrev}
    state_s: Counter = Counter()
    reason_s: Counter = Counter()
    players: dict[str, dict] = {}

    def player_row(pid, side):
        # A relaxed turnover can precede the player's first control run.
        return players.setdefault(pid, {
            "player_id": (meta.get(pid) or {}).get("player_id"),
            "entity_id": pid,
            "name": (meta.get(pid) or {}).get("name"),
            "sweater": (meta.get(pid) or {}).get("sweater"),
            "team": abbrev[side], "team_side": side,
            "identified": bool((meta.get(pid) or {}).get("identified")),
            "goalie": pid in goalies,
            "controlled_s": 0.0, "runs": 0, "longest_run_s": 0.0,
            "turnovers": 0, "takeaways": 0, "per_period": Counter(),
        })

    turnovers: list[dict] = []
    uncertain_transfers: list[dict] = []
    runs: list[dict] = []
    seg_streams: list[dict] = []
    grid_frames = 0
    puck_frames = 0
    fill_frames = 0
    n_decoded = 0

    seg_paths = sorted((game_dir / "tracks").glob(f"{game_id}_seg*.tracks.json"))
    for tpath in seg_paths:
        seg = int(tpath.name.split("_seg")[-1].split(".")[0])
        ppath = game_dir / "puck" / f"{game_id}_seg{seg:04d}.puck.json"
        if not ppath.exists():
            continue
        tdoc = json.loads(tpath.read_text(encoding="utf-8"))
        pdoc = json.loads(ppath.read_text(encoding="utf-8"))
        frames, meta, puck = segment_frames(tdoc, pdoc, segment=seg)
        if not frames:
            continue
        n_decoded += 1
        grid_frames += len(frames)
        puck_frames += sum(1 for fr in frames if any(e["type"] == "puck" for e in fr["entities"]))
        ep_xy_times = None
        ep_xy_vals = None
        if use_entity_puck:
            stamp_goalie_flags(tdoc.get("tracks") or [], goalies)
            cpath = cand_dir / f"{game_id}_seg{seg:04d}.json"
            cand_ts, cand_lists = load_raw_candidates_by_time(cpath) if cpath.exists() else ([], [])
            cand_frames, blocked_fis = (
                load_candidate_frames_for_retrack(cpath) if cpath.exists() else ([], [])
            )
            mpath = (Path(occupancy_dir) / f"{game_id}_seg{seg:04d}.maps.npz") if occupancy_dir is not None else None
            maps = ClipMaps.load(mpath) if (mpath is not None and mpath.exists()) else None
            vt = np.asarray([fr["time_sec"] for fr in frames], dtype=np.float32)
            validity = CameraValidity(tdoc)
            psampler, pobs_ts = build_puck_sampler(pdoc)
            cam_src = BatchCameraSource.load(
                game_dir / "camera_smoothed", f"{game_id}_seg{seg:04d}"
            )
            vis_store = None
            if use_visual and vis_extractor is not None and resolved_video is not None and cam_src is not None:
                vis_store = vis_extractor.extract_segment(
                    video_path=resolved_video,
                    tdoc=tdoc,
                    cam_source=cam_src,
                    video_times=vt,
                    validity=validity,
                    cap=vis_cap,
                    cap_pos=vis_cap_pos,
                )
            ep_res = infer_segment_tiled(
                models=ep_models,
                tdoc=tdoc,
                pdoc=pdoc,
                cand_ts=cand_ts,
                cand_lists=cand_lists,
                maps=maps,
                video_times=vt,
                shoots_map=shoots_map,
                device=ep_device,
                validity=validity,
                puck_sampler=psampler,
                puck_obs_ts=pobs_ts,
                segment_id=seg,
                vis_store=vis_store,
                cand_frames=cand_frames,
                blocked_frame_indices=blocked_fis,
                cam_source=cam_src,
                airborne_models=ep_airborne_models,
                traj3d_models=ep_traj3d_models,
                ctrl_heads=ep_ctrl_heads,
                decode_passes=decode_passes,
                all_pass_heads=ep_all_pass_heads,
                return_turnover_tiles=bool(ep_to_heads),
            )
            if ep_res.get("airborne_3d_applied"):
                ep_airborne_segments += 1
            if ep_res.get("traj3d_applied"):
                ep_traj3d_segments += 1
            if ep_res.get("ctrl_head_applied"):
                ep_ctrl_segments += 1
            if decode_passes:
                ep_neural_pass_segments += 1
            if ep_res.get("all_pass_head_applied"):
                ep_all_pass_segments += 1
            shot_pdoc = pdoc
            shot_psampler = psampler
            shot_pobs_ts = pobs_ts
            if ep_res.get("retracked_puck") is not None:
                retrack_dir.mkdir(parents=True, exist_ok=True)
                retrack_doc = retrack_result_to_puck_doc(
                    ep_res["retracked_puck"],
                    pdoc,
                    model_version=str(ep_version or ""),
                    model_sha256=str(ep_sha or ""),
                )
                _retain_puck_heights(retrack_doc, cand_frames, ep_res.get("traj3d_30hz"))
                write_json(retrack_dir / f"{game_id}_seg{seg:04d}.puck.json", retrack_doc)
                ep_retracked_segments += 1
                shot_pdoc = retrack_doc
                shot_psampler, shot_pobs_ts = build_puck_sampler(retrack_doc)
            entity_puck_dir.mkdir(parents=True, exist_ok=True)
            seg_fps = float(tdoc.get("source_fps") or 60.0)
            ep_seg_frames = []
            for idx_t in range(len(vt)):
                t_val = float(vt[idx_t])
                xy_val = ep_res["puck_xy"][idx_t]
                x_out = round(float(xy_val[0]), 1) if np.isfinite(xy_val[0]) else None
                y_out = round(float(xy_val[1]), 1) if np.isfinite(xy_val[1]) else None
                conf_val = float(ep_res["puck_conf"][idx_t])
                ep_seg_frames.append({
                    "fi": int(round(t_val * seg_fps)),
                    "t": round(t_val, 3),
                    "x": x_out,
                    "y": y_out,
                    "prob": round(min(max(conf_val, 0.0), 1.0), 4),
                    "source": "entity_puck",
                    "owner_id": ep_res["owners"][idx_t],
                    "owner_prob": round(float(ep_res["owner_probs"][idx_t]), 3),
                    "ctrl_owner_id": ep_res["ctrl_owners"][idx_t],
                    "ctrl_owner_prob": round(float(ep_res["ctrl_owner_probs"][idx_t]), 3),
                    "ctrl_to_prob": round(float(ep_res["ctrl_to_probs"][idx_t]), 3),
                    "raw_puck_state": int(ep_res["raw_puck_state"][idx_t]),
                    "retracked_puck_state": int(ep_res["retracked_puck_state"][idx_t]),
                    "non_broadcast": bool(ep_res["non_broadcast"][idx_t]),
                })
            team_of = {pid: m["side"] for pid, m in meta.items() if m.get("side") in abbrev}
            ep_seg_passes = ep_res.get("passes") or []
            if gate_dead_clock:
                pred, ep_seg_frames, ep_seg_passes = decode_entity_puck_segment_gated(
                    frames,
                    ep_seg_frames,
                    team_of,
                    clock,
                    ctrl_head_applied=bool(ep_res.get("ctrl_head_applied")),
                    owners=ep_res["owners"],
                    ctrl_owners=ep_res.get("ctrl_owners"),
                    ctrl_owner_probs=ep_res.get("ctrl_owner_probs"),
                    ctrl_to_probs=ep_res.get("ctrl_to_probs"),
                    ep_passes=ep_seg_passes,
                )
            else:
                if ep_res.get("ctrl_head_applied"):
                    pred = owners_to_possession_pred(
                        frames,
                        ep_res["ctrl_owners"],
                        team_of,
                        owner_probs=ep_res["ctrl_owner_probs"],
                        min_mass=CTRL_MIN_MASS,
                        min_frames=CTRL_MIN_FRAMES,
                        to_probs=ep_res.get("ctrl_to_probs"),
                    )
                else:
                    pred = owners_to_possession_pred(frames, ep_res["owners"], team_of, min_dwell_s=0.4)
            used_all_pass_head = bool(ep_res.get("all_pass_head_applied"))
            write_json(
                entity_puck_dir / f"{game_id}_seg{seg:04d}.json",
                {
                    "contract": "entity_puck_segment_v003",
                    "clip_id": f"{game_id}_seg{seg:04d}",
                    "segment": seg,
                    "fps": seg_fps,
                    "provenance": {
                        "model_version": str(ep_version or ""),
                        "model_sha256": str(ep_sha or ""),
                        "visual": bool(use_visual),
                        "airborne_3d": bool(ep_res.get("airborne_3d_applied")),
                        "traj3d": bool(ep_res.get("traj3d_applied")),
                        "control_turnover_head": bool(ep_res.get("ctrl_head_applied")),
                        "neural_passes": bool(decode_passes),
                        "all_pass_head": used_all_pass_head,
                        "all_pass_head_version": PRODUCTION_ALL_PASS_VERSION if used_all_pass_head else None,
                        "all_pass_head_sha256": ep_all_pass_sha if used_all_pass_head else None,
                        "pass_decoder": (
                            PRODUCTION_ALL_PASS_VERSION
                            if used_all_pass_head
                            else ("pointer" if decode_passes else "none")
                        ),
                    },
                    "frames": ep_seg_frames,
                    "passes": ep_seg_passes,
                },
            )
            if on_segment_ready is not None:
                on_segment_ready(
                    seg,
                    tdoc=tdoc,
                    pdoc=shot_pdoc,
                    cand_ts=cand_ts,
                    cand_lists=cand_lists,
                    maps=maps,
                    models=ep_models,
                    torch_device=ep_device,
                    validity=validity,
                    puck_sampler=shot_psampler,
                    puck_obs_ts=shot_pobs_ts,
                    vis_store=vis_store,
                    ctrl_heads=ep_ctrl_heads,
                    pre_shot_heads=ep_pre_shot_heads,
                    traj3d_30hz=ep_res.get("traj3d_30hz"),
                )
            vis_store = None
            tiles = ep_res.pop("turnover_tiles", [])
            if ep_to_heads and tiles:
                refined = refine_segment_turnovers(
                    ep_to_heads, tiles, pred["events"], team_of, ep_res["traj3d_30hz"], ep_device,
                )
                pred["events"] = (
                    filter_dead_clock_turnovers(refined, clock) if gate_dead_clock else refined
                )
                ep_to_segments += 1
            del tiles
            ep_xy_times = vt
            ep_xy_vals = ep_res["puck_xy"]
            ep_segments += 1
        else:
            if occupancy_dir is not None:
                from deephockeyvision.possession.occupancy_who import add_inferred_puck
                from deephockeyvision.possession.sampling import occupancy_maps

                frames, added = add_inferred_puck(
                    frames, [fr["time_sec"] for fr in frames],
                    occupancy_maps(f"{game_id}_seg{seg:04d}", Path(occupancy_dir), pdoc))
                inferred_frames.update(added)
            if gate_dead_clock:
                pred = _decode_legacy_segment_gated(
                    frames, goalies, clock, gapfill_model=fill_model, gapfill_map_model=map_model
                )
            else:
                pred = decode_segment(frames, goalies, gapfill_model=fill_model,
                                      gapfill_map_model=map_model)
        map_filled_segments += bool(pred.get("gapfill_map"))
        fill_frames += pred.get("fill_frames", 0)

        compact = []
        for s in pred["segments"]:
            dur = s["t1"] - s["t0"] + GRID_STEP_S
            state = s["state"]
            state_s[state] += dur
            if state == p_config.UNKNOWN:
                reason_s[s.get("reason") or "?"] += dur
            pid = s.get("player_id")
            compact.append([round(s["t0"], 2), round(s["t1"] + GRID_STEP_S, 2), state, pid])
            if state != p_config.CONTROLLED or not pid:
                continue
            side = (meta.get(pid) or {}).get("side")
            if side not in abbrev:
                continue
            look = clock.lookup((s["t0"] + s["t1"]) / 2.0)
            game_sec, period = look if look else (None, None)
            strength = _strength(situations, game_sec) if game_sec is not None else None
            team_ctl[side] += dur
            if period is not None:
                team_ctl_period[side][period] += dur
            if strength:
                team_ctl_strength[side][strength] += dur
            info = player_row(pid, side)
            info["controlled_s"] += dur
            info["runs"] += 1
            info["longest_run_s"] = max(info["longest_run_s"], dur)
            if period is not None:
                info["per_period"][period] += dur
            runs.append({
                "segment": seg, "video_time_sec": round(s["t0"], 3),
                "video_end_sec": round(s["t1"] + GRID_STEP_S, 3), "dur_s": round(dur, 2),
                "game_time_sec": round(game_sec, 1) if game_sec is not None else None,
                "period": period,
                "clock": _fmt_clock(game_sec, game.period_start_sec(period)) if game_sec is not None else None,
                "entity_id": pid, "player_id": info["player_id"], "name": info["name"],
                "sweater": info["sweater"], "team": abbrev[side], "strength": strength,
            })

        for k, ev in enumerate(pred["events"]):
            from_pid, to_pid = ev.get("from_player"), ev.get("to_player")
            from_side = (meta.get(from_pid) or {}).get("side")
            to_side = (meta.get(to_pid) or {}).get("side")
            if from_side not in abbrev or to_side not in abbrev:
                continue
            t_loss = float(ev["t_loss"])
            look = clock.lookup(t_loss)
            game_sec, period = look if look else (None, None)
            x, y = _puck_xy(puck, t_loss)
            if x is None and ep_xy_times is not None and ep_xy_vals is not None and len(ep_xy_times) > 0:
                j = int(np.argmin(np.abs(ep_xy_times - t_loss)))
                if abs(float(ep_xy_times[j]) - t_loss) <= PUCK_XY_TOL_S and np.isfinite(ep_xy_vals[j, 0]):
                    x, y = float(ep_xy_vals[j, 0]), float(ep_xy_vals[j, 1])
            zone = None
            if x is not None and period is not None:
                zone = game.zone_for_team(period, x, from_side)
            row = {
                "event_id": f"{game_id}_seg{seg:04d}:to{k}",
                "segment": seg, "video_time_sec": round(t_loss, 3),
                "game_time_sec": round(game_sec, 1) if game_sec is not None else None,
                "period": period,
                "clock": _fmt_clock(game_sec, game.period_start_sec(period)) if game_sec is not None else None,
                "strength": _strength(situations, game_sec) if game_sec is not None else None,
                "from_entity": from_pid, "from_player_id": (meta.get(from_pid) or {}).get("player_id"),
                "from_name": (meta.get(from_pid) or {}).get("name"),
                "from_sweater": (meta.get(from_pid) or {}).get("sweater"),
                "from_team": abbrev[from_side],
                "to_entity": to_pid, "to_player_id": (meta.get(to_pid) or {}).get("player_id"),
                "to_name": (meta.get(to_pid) or {}).get("name"),
                "to_sweater": (meta.get(to_pid) or {}).get("sweater"),
                "to_team": abbrev[to_side],
                "path": ev.get("path"), "gap_s": ev.get("gap_s"),
                "contested_s": ev.get("contested_s"),
                "x_in": round(x, 1) if x is not None else None,
                "y_in": round(y, 1) if y is not None else None,
                "side": classify_side_x(x) if x is not None else None,
                "zone": zone,  # relative to the team that LOST the puck
                "no_call_gap_s": ev["no_call_gap_s"],
                "attribution_status": "sequence_supported",
            }
            if "to_refiner_prob" in ev:
                row.update({key: ev[key] for key in (
                    "to_refiner_prob", "to_refiner_is_baseline", "to_refiner_src_bits", "t_loss_raw"
                )})
            _supported, unresolved = partition_events([ev])
            if unresolved:
                # The endpoint identities describe observations, not a unique
                # culprit or recipient of a turnover through the unseen time.
                uncertain = {
                    "event_id": row["event_id"], "segment": seg,
                    "video_time_sec": row["video_time_sec"],
                    "video_end_sec": unresolved[0]["time_interval_sec"][1],
                    "time_interval_sec": unresolved[0]["time_interval_sec"],
                    "game_time_sec": row["game_time_sec"], "period": period,
                    "clock": row["clock"], "strength": row["strength"],
                    "attribution_status": "unresolved_gap", "path": None,
                    "no_call_gap_s": ev["no_call_gap_s"], "gap_s": ev["gap_s"],
                    "from_team": row["from_team"], "to_team": row["to_team"],
                    "last_control": {"player_id": row["from_player_id"],
                                     "name": row["from_name"], "sweater": row["from_sweater"]},
                    "next_control": {"player_id": row["to_player_id"],
                                     "name": row["to_name"], "sweater": row["to_sweater"]},
                    "minimum_team_changes": 1,
                }
                # Preserve the detection count: gap filtering failed the paired
                # dev accuracy check. Only precise time/path/player credit is
                # withheld. Seek time means interval start for these rows.
                row.update(uncertain)
                row.update({"from_entity": None, "to_entity": None,
                            "from_player_id": None, "from_name": None, "from_sweater": None,
                            "to_player_id": None, "to_name": None, "to_sweater": None,
                            "last_observed_zone": zone, "zone": None,
                            "strength": None, "x_in": None, "y_in": None, "side": None})
                uncertain_transfers.append(row)
                turnovers.append(row)
                continue
            turnovers.append(row)
            player_row(from_pid, from_side)["turnovers"] += 1
            player_row(to_pid, to_side)["takeaways"] += 1

        seg_streams.append({"segment": seg, "t0": frames[0]["time_sec"],
                            "t1": frames[-1]["time_sec"], "states": compact,
                            "fill_frames": pred.get("fill_frames", 0)})

    if vis_cap is not None:
        vis_cap.release()

    total_ctl = sum(team_ctl.values())
    total_state = sum(state_s.values()) or 1.0
    team_stats = {}
    for side, ab in abbrev.items():
        my_to = [t for t in turnovers if t["from_team"] == ab]
        team_stats[ab] = {
            "side": side,
            "controlled_s": round(team_ctl[side], 1),
            "share_of_controlled": round(team_ctl[side] / total_ctl, 4) if total_ctl else None,
            "per_period_s": {str(p): round(v, 1) for p, v in sorted(team_ctl_period[side].items())},
            "per_strength_s": {k: round(v, 1) for k, v in sorted(team_ctl_strength[side].items())},
            "runs": sum(1 for r in runs if r["team"] == ab),
            "turnovers_committed": len(my_to),
            "turnovers_forced": sum(1 for t in turnovers if t["to_team"] == ab),
            "uncertain_transfers_out": sum(1 for t in uncertain_transfers if t["from_team"] == ab),
            "uncertain_transfers_in": sum(1 for t in uncertain_transfers if t["to_team"] == ab),
            "turnovers_by_zone": dict(Counter(t["zone"] or "unknown" for t in my_to)),
            "turnovers_by_path": dict(Counter(t["path"] or "unknown" for t in my_to)),
            "turnovers_5v5": sum(1 for t in my_to if t["strength"] == "5v5"),
            "goalie_controlled_s": round(sum(p["controlled_s"] for p in players.values()
                                             if p["team_side"] == side and p["goalie"]), 1),
        }

    player_rows = []
    for info in players.values():
        row = dict(info)
        row["controlled_s"] = round(row["controlled_s"], 1)
        row["longest_run_s"] = round(row["longest_run_s"], 1)
        row["per_period"] = {str(p): round(v, 1) for p, v in sorted(row["per_period"].items())}
        player_rows.append(row)
    player_rows.sort(key=lambda r: -r["controlled_s"])
    turnovers.sort(key=lambda t: t["video_time_sec"])
    runs.sort(key=lambda r: r["video_time_sec"])

    occupancy_block = None
    if occupancy_dir is not None:
        from deephockeyvision.possession.occupancy_who import WHO_V1

        occupancy_block = {
            "used": True, "dir": str(occupancy_dir), "who_rule": WHO_V1.manifest(),
            "inferred_frames": inferred_frames.get("player", 0),
            "refused_too_fast": inferred_frames.get("too_fast", 0),
            "refused_no_prior_sighting": inferred_frames.get("no_prior_sighting", 0),
            "map_gapfill": (None if map_meta is None else
                            {"version": map_meta["version"], "checkpoint_sha256": map_meta["checkpoint_sha256"],
                             "segments": map_filled_segments}),
        }
    entity_puck_block = (
        {
            "used": True,
            "version": ep_version,
            "model_sha256": ep_sha,
            "visual": use_visual,
            "visual_backbone": vis_backbone,
            "segments": ep_segments,
            "grid_feedback": bool(any(m.cfg.grid_feedback for m in ep_models)),
            "entity_retrack_30hz": bool(ep_retracked_segments > 0),
            "retracked_30hz_segments": ep_retracked_segments,
            "airborne_3d": bool(ep_airborne_segments > 0),
            "airborne_3d_segments": ep_airborne_segments,
            "traj3d": bool(ep_traj3d_segments > 0),
            "traj3d_segments": ep_traj3d_segments,
            "control_turnover_head": bool(ep_ctrl_segments > 0),
            "control_turnover_segments": ep_ctrl_segments,
            "turnover_refiner": bool(ep_to_segments),
            "turnover_refiner_version": PRODUCTION_TURNOVER_VERSION if ep_to_heads else None,
            "turnover_refiner_sha256": ep_to_sha,
            "turnover_refiner_segments": ep_to_segments,
            "to_guided_decoding": bool(ep_ctrl_segments > 0),
            "neural_passes": bool(ep_neural_pass_segments > 0),
            "neural_pass_segments": ep_neural_pass_segments,
            "all_pass_head": bool(ep_all_pass_segments > 0),
            "all_pass_head_version": PRODUCTION_ALL_PASS_VERSION if ep_all_pass_segments > 0 else None,
            "all_pass_head_sha256": ep_all_pass_sha if ep_all_pass_segments > 0 else None,
            "all_pass_head_segments": ep_all_pass_segments,
        }
        if use_entity_puck
        else {"used": False}
    )
    return {
        "contract": GAME_POSSESSION_CONTRACT,
        "game_id": game_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_sha": V0.sha(), "decoder_rev": DECODER_REV,
        "gapfill": bool(fill_model is not None), "gapfill_meta": fill_meta,
        "decoder_provenance": provenance(fill_meta),
        "entity_puck": entity_puck_block,
        "event_evidence_version": EVENT_EVIDENCE_VERSION,
        "truth_consulted": False,
        "occupancy": occupancy_block if occupancy_block is not None else {"used": False},
        "teams": {"home": game.home_abbrev, "away": game.away_abbrev},
        "inputs": {
            "game_dir": str(game_dir),
            "puck_contract": puck_summary.get("contract"),
            "puck_version": puck_summary.get("puck_version"),
            "segments_on_disk": len(seg_paths),
            "segments_decoded": n_decoded,
        },
        "coverage": {
            "grid_s": round(grid_frames * GRID_STEP_S, 1),
            "puck_observed_share": round(puck_frames / grid_frames, 4) if grid_frames else None,
            "fill_frames": fill_frames,
            "state_share": {k: round(v / total_state, 4) for k, v in sorted(state_s.items())},
            "state_s": {k: round(v, 1) for k, v in sorted(state_s.items())},
            "no_call_share": round(state_s.get(p_config.UNKNOWN, 0.0) / total_state, 4),
            "no_call_reasons_s": {k: round(v, 1) for k, v in sorted(reason_s.items())},
            "observed_controlled_s": round(total_ctl, 1),
        },
        "notes": [
            "shares are of OBSERVED controlled time: production possession cannot see "
            "roughly a third of control (no_call_share is the honest denominator gap)",
            "unidentified home/away tracks may hold the puck (entity ids 'trk<seg>_<track>'); "
            "they count for their team but carry no player name",
            "turnover zone is relative to the team that LOST the puck",
            "segments are decoded independently: no control or turnover bridges a stoppage",
            "turnovers retain all detected team changes; uncertain_transfers are a SUBSET "
            "across no-call gaps, with endpoint teams but no precise loss/path/player credit; "
            "video_time_sec is the interval start on those rows, not a located loss",
        ],
        "team_stats": team_stats,
        "players": player_rows,
        "turnovers": turnovers,
        "uncertain_transfers": sorted(uncertain_transfers, key=lambda t: t["video_time_sec"]),
        "runs": runs,
        "segments": seg_streams,
    }


def write_game_possession(payload: dict, game_dir: Path) -> Path:
    out = Path(game_dir) / "metrics" / "game_possession.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, payload)
    return out


def print_summary(payload: dict) -> None:
    cov = payload["coverage"]
    ep = payload.get("entity_puck") or {}
    mode = (f"entity_puck {ep.get('version')}" if ep.get("used")
            else ("gapfill" if payload["gapfill"] else "v0 only"))
    print(f"game {payload['game_id']}  possession ({mode}, "
          f"spec {payload['spec_sha']}): grid {cov['grid_s'] / 60:.1f} min, "
          f"puck observed {100 * (cov['puck_observed_share'] or 0):.0f}%, "
          f"no-call {100 * cov['no_call_share']:.0f}%")
    for ab, ts in payload["team_stats"].items():
        share = ts["share_of_controlled"]
        print(f"  {ab:>3}: controlled {ts['controlled_s'] / 60:.1f} min "
              f"({100 * share:.1f}% of observed)" if share is not None else f"  {ab:>3}: no control observed",
              f" turnovers {ts['turnovers_committed']} (forced {ts['turnovers_forced']})"
              f" zones {ts['turnovers_by_zone']}")
    top = [p for p in payload["players"] if p["identified"]][:5]
    for p in top:
        print(f"    {p['team']} #{p['sweater']} {p['name']}: {p['controlled_s']:.0f}s "
              f"over {p['runs']} runs, {p['turnovers']} TO / {p['takeaways']} TA")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--season-start", type=int, default=None, help="defaults to the game id's leading year")
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--game-dir", default=None)
    ap.add_argument("--game-db", default=None, help="OCR clock db; defaults to the one next to the video")
    ap.add_argument("--no-gapfill", action="store_true", help="v0 decoder only (no promoted filler)")
    ap.add_argument("--occupancy", action=argparse.BooleanOptionalAction, default=True,
                    help="Add puck samples on tracker-silent frames from the game's occupancy maps "
                         "(<game-dir>/occupancy_inferred unless --occupancy-dir). Production default; "
                         "a game processed before the maps existed has none and runs without them "
                         "(recorded as occupancy.used = false). --no-occupancy is the rollback.")
    ap.add_argument("--occupancy-dir", default=None)
    ap.add_argument("--map-gapfill", action=argparse.BooleanOptionalAction, default=True,
                    help="the map-aware filler gapfill_v002 on segments with maps (legacy path rollback)")
    ap.add_argument("--entity-puck", action=argparse.BooleanOptionalAction, default=True,
                    help="use the promoted entity-sequence puck/possession model (production default; "
                         "--no-entity-puck rolls back to the v0 heuristic + gapfill decoder)")
    ap.add_argument("--visual", action=argparse.BooleanOptionalAction, default=True,
                    help="include streaming DINOv2-S player-crop visual features (production default; "
                         "--no-visual runs kinematics-only fallback)")
    ap.add_argument("--turnover-head", action=argparse.BooleanOptionalAction, default=True,
                    help="refine visual turnover events with the locked 30 Hz ensemble")
    ap.add_argument("--all-pass-head", action=argparse.BooleanOptionalAction, default=True,
                    help="use the detached 30 Hz physics & control AllPassRefiner for segment pass decoding "
                         "(production default; --no-all-pass-head rolls back to PassPointerHead)")
    ap.add_argument("--dead-clock-gating", action=argparse.BooleanOptionalAction, default=None,
                    help="gate confirmed dead-clock heads, tails, and internal stoppage gaps "
                         "(defaults to HOCKEYVISION_DEAD_CLOCK_GATING / DEFAULT_DEAD_CLOCK_GATING; "
                         "--no-dead-clock-gating rolls back bit-identically)")
    ap.add_argument("--video", default=None, help="explicit broadcast recording path for visual extraction")
    ap.add_argument("--device", default="auto", help="compute device for entity-puck inference (auto/cuda/cpu)")
    ap.add_argument("--out", default=None,
                    help="write the payload here instead of <game-dir>/metrics (never touches the stored product)")
    args = ap.parse_args(argv)
    season = args.season_start or season_start_from_game_id(args.game_id)
    game_dir = Path(args.game_dir) if args.game_dir else identity_game_dir(args.game_id, season, args.base_directory)
    occupancy_dir = None
    if args.occupancy_dir:
        occupancy_dir = Path(args.occupancy_dir)
    elif args.occupancy:
        default_dir = game_dir / "occupancy_inferred"
        if any(default_dir.glob("*.maps.npz")):
            occupancy_dir = default_dir
        else:
            print(f"[game_possession] no occupancy maps in {default_dir}: running without them", flush=True)
    payload = build_game_possession(
        args.game_id, season, args.base_directory, game_dir=game_dir,
        gapfill=not args.no_gapfill, game_db=Path(args.game_db) if args.game_db else None,
        occupancy_dir=occupancy_dir, map_gapfill=args.map_gapfill,
        entity_puck=args.entity_puck, visual=args.visual,
        turnover_head=args.turnover_head,
        all_pass_head=args.all_pass_head,
        dead_clock_gating=args.dead_clock_gating,
        video_path=args.video, device=args.device,
    )
    print_summary(payload)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload), encoding="utf-8")
    else:
        out = write_game_possession(payload, game_dir)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
