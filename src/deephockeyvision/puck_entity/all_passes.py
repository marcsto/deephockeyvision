"""Neural all-play pass decoding via EntityPuck's spatiotemporal pass-pointer head.

Combines canonical player-ID-pooled ownership stint starts with high-confidence
reception event peaks, scores all candidate reception queries in a single batched
``score_pass_queries`` call per window/tile across the model ensemble, marginalizes
passer probability across duplicate tracklet slots, enforces physical plausibility,
and applies team-scoped non-maximum suppression (including across overlapping
full-game segment tiles).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch

from deephockeyvision.puck_entity.features import (
    BLUE_LINE_LEFT_IN,
    BLUE_LINE_RIGHT_IN,
    CENTER_Y_IN,
    MAX_PLAYERS,
)
from deephockeyvision.puck_entity.model import EntityPuckTransformer, PTR_LOOKBACK

CROSS_ICE_DY_IN = 180.0


@dataclass(frozen=True)
class AllPassDecodeConfig:
    """Locked hyperparameters for neural all-play pass decoding."""

    own_thresh: float = 0.45
    bridge_gap: int = 2
    use_rec_peaks: bool = True
    rec_peak_thresh: float = 0.60
    rec_peak_min_own: float = 0.20
    rec_peak_radius: int = 2
    prop_merge_sep: int = 2
    onset_lo: int = 1
    onset_hi: int = 2
    tau_pass: float = 0.45
    tau_pass_rec_only: float = 0.60
    skip_goalie_recv: bool = True
    min_flight_s: float = 0.05
    max_flight_s: float = 3.50
    min_dist_in: float = 60.0
    max_speed_in_s: float = 1800.0
    nms_tol_s: float = 0.60
    nms_same_recv_s: float = 0.50


DEFAULT_ALL_PASS_CFG = AllPassDecodeConfig()


def _canonical_key(pid: str | None, slot: int) -> str:
    return str(pid) if pid else f"slot:{slot}"


def propose_window_receptions(
    own_probs: np.ndarray,
    rec_probs: np.ndarray,
    player_present: np.ndarray,
    player_is_goalie: np.ndarray,
    non_broadcast: np.ndarray,
    player_ids: Sequence[str],
    k_act: int,
    *,
    cfg: AllPassDecodeConfig = DEFAULT_ALL_PASS_CFG,
) -> list[tuple[int, int, str]]:
    """Propose candidate ``(t_prop, rec_slot, source)`` receptions in one window.

    Sources:
      - ``"stint"``: start of a canonical player-ID-pooled ownership stint
        (``pooled_own >= own_thresh`` and ``> p_free``, bridging 1-frame gaps).
      - ``"rec"``: high-confidence local maximum of ``rec_probs[:, k]`` backed
        by nearby ownership probability (recovers quick one-touch receptions).
    """
    T = int(own_probs.shape[0])
    if T < 2 or k_act <= 0:
        return []

    owners_slot: list[int | None] = [None] * T
    owners_key: list[str | None] = [None] * T
    for t in range(T):
        if bool(non_broadcast[t]):
            continue
        p_free = float(own_probs[t, 0])
        by_key: dict[str, tuple[float, int, float]] = {}
        for k in range(k_act):
            if not bool(player_present[t, k]):
                continue
            key = _canonical_key(player_ids[k], k)
            pk = float(own_probs[t, 1 + k])
            prev = by_key.get(key)
            if prev is None:
                by_key[key] = (pk, k, pk)
            else:
                tot, best_k, best_pk = prev
                if pk > best_pk:
                    by_key[key] = (tot + pk, k, pk)
                else:
                    by_key[key] = (tot + pk, best_k, best_pk)
        if by_key:
            best_key, (tot_p, best_k, _best_pk) = max(by_key.items(), key=lambda kv: kv[1][0])
            if tot_p >= cfg.own_thresh and tot_p > p_free:
                owners_slot[t] = best_k
                owners_key[t] = best_key

    raw_props: list[tuple[int, int, float, str]] = []
    last_key: str | None = None
    last_t = -99
    for t in range(T):
        key = owners_key[t]
        if key is None:
            continue
        if key == last_key and (t - last_t) <= cfg.bridge_gap:
            last_t = t
        else:
            slot = owners_slot[t]
            if t >= 1 and slot is not None:
                if not (cfg.skip_goalie_recv and bool(player_is_goalie[slot])):
                    raw_props.append((t, int(slot), 2.0 + float(own_probs[t, 1 + int(slot)]), "stint"))
            last_key = key
            last_t = t

    if cfg.use_rec_peaks:
        rad = int(cfg.rec_peak_radius)
        for k in range(k_act):
            if cfg.skip_goalie_recv and bool(player_is_goalie[k]):
                continue
            rk = rec_probs[:, k]
            for t in range(1, T):
                if bool(non_broadcast[t]) or not bool(player_present[t, k]):
                    continue
                val = float(rk[t])
                if val < cfg.rec_peak_thresh:
                    continue
                lo = max(0, t - rad)
                hi = min(T, t + rad + 1)
                if val < float(np.max(rk[lo:hi])) - 1e-6:
                    continue
                if t > lo and float(rk[t - 1]) >= val - 1e-6:
                    continue
                own_max = float(np.max(own_probs[max(0, t - 1) : min(T, t + 4), 1 + k]))
                if own_max < cfg.rec_peak_min_own:
                    continue
                raw_props.append((t, k, val, "rec"))

    raw_props.sort(key=lambda x: (-x[2], x[0]))
    kept: list[tuple[int, int, str]] = []
    for t, k, _prio, src in raw_props:
        key = _canonical_key(player_ids[k], k)
        if any(
            (_canonical_key(player_ids[kk], kk) == key and abs(kt - t) <= cfg.prop_merge_sep)
            for kt, kk, _ in kept
        ):
            continue
        kept.append((t, k, src))
    kept.sort(key=lambda x: (x[0], x[1]))
    return kept


def nms_passes(
    passes: Sequence[dict[str, Any]],
    *,
    nms_tol_s: float = DEFAULT_ALL_PASS_CFG.nms_tol_s,
    nms_same_recv_s: float = DEFAULT_ALL_PASS_CFG.nms_same_recv_s,
) -> list[dict[str, Any]]:
    """Team-scoped non-maximum suppression ordered by ``pass_prob`` descending."""
    if len(passes) <= 1:
        return list(passes)
    ordered = sorted(
        passes,
        key=lambda c: (-float(c.get("pass_prob", 0.0)), float(c.get("t_release", 0.0))),
    )
    kept: list[dict[str, Any]] = []
    for c in ordered:
        dup = False
        c_team = c.get("team")
        c_rel = float(c["t_release"])
        c_rec = float(c["t_receive"])
        c_rid = str(c.get("receiver_id") or "")
        for k in kept:
            if k.get("team") != c_team:
                continue
            dt_rel = abs(float(k["t_release"]) - c_rel)
            dt_rec = abs(float(k["t_receive"]) - c_rec)
            if dt_rel <= nms_tol_s and dt_rec <= nms_tol_s:
                dup = True
                break
            if c_rid and str(k.get("receiver_id") or "") == c_rid and dt_rec <= nms_same_recv_s:
                dup = True
                break
        if not dup:
            kept.append(c)
    kept.sort(key=lambda c: (float(c["t_release"]), float(c["t_receive"])))
    return kept


@torch.no_grad()
def decode_window_passes_pointer(
    models: Sequence[EntityPuckTransformer],
    out_list: Sequence[dict[str, torch.Tensor]],
    win: dict[str, Any],
    own_probs: np.ndarray,
    rec_probs: np.ndarray,
    times: np.ndarray,
    device: torch.device,
    *,
    cfg: AllPassDecodeConfig = DEFAULT_ALL_PASS_CFG,
    keep_lo_local: int = 0,
    keep_hi_local: int | None = None,
    global_frame_offset: int = 0,
) -> list[dict[str, Any]]:
    """Decode all-play completed passes inside a single EntityPuck window/tile.

    Runs a single batched ``score_pass_queries`` forward pass per model in
    ``models`` across all candidate reception queries in the window, keeping
    only passes whose reception index lies within ``[keep_lo_local, keep_hi_local)``
    so overlapping full-game tiles produce seamless, non-duplicated events with
    full 3.6 s lookback context.
    """
    T = int(win["T"])
    k_act = int(win["K_act"])
    if T < 2 or k_act <= 0 or not models or not out_list:
        return []

    k_hi = T if keep_hi_local is None else min(T, int(keep_hi_local))
    k_lo = max(0, int(keep_lo_local))
    if k_lo >= k_hi:
        return []

    pids: list[str] = list(win["player_ids"])
    pxy: np.ndarray = win["player_xy"]
    pres: np.ndarray = win["player_present"]
    team: np.ndarray = win["player_team"]
    is_g: np.ndarray = win["player_is_goalie"]
    non_bc: np.ndarray = win["non_broadcast"]

    props = propose_window_receptions(
        own_probs,
        rec_probs,
        pres,
        is_g,
        non_bc,
        pids,
        k_act,
        cfg=cfg,
    )
    # Keep only proposals whose reception frame falls inside this tile's owned range
    props = [(t_p, r_s, src) for t_p, r_s, src in props if k_lo <= t_p < k_hi]
    if not props:
        return []

    # Build unique onset query set across all proposals for ONE batched GPU call
    q_set: set[tuple[int, int]] = set()
    for t_prop, r_slot, _src in props:
        lo_q = max(1, t_prop - cfg.onset_lo)
        hi_q = min(T - 1, t_prop + cfg.onset_hi)
        for tq in range(lo_q, hi_q + 1):
            if bool(pres[tq, r_slot]):
                q_set.add((tq, r_slot))
    if not q_set:
        return []

    q_list = sorted(q_set)
    xy_t = torch.from_numpy(pxy).unsqueeze(0).to(device)
    pm_t = torch.from_numpy(pres).unsqueeze(0).to(device)
    tm_t = torch.from_numpy(team).long().unsqueeze(0).to(device)
    queries = torch.tensor([[0, tq, rs] for tq, rs in q_list], dtype=torch.long, device=device)

    prob_sum: np.ndarray | None = None
    n_valid = 0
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
    if n_valid == 0 or prob_sum is None:
        return []

    probs_avg = (prob_sum / float(n_valid)).astype(np.float32)
    ptr_map: dict[tuple[int, int], np.ndarray] = {
        q_key: probs_avg[idx] for idx, q_key in enumerate(q_list)
    }

    by_key_slots: dict[str, list[int]] = {}
    for k in range(k_act):
        by_key_slots.setdefault(_canonical_key(pids[k], k), []).append(k)

    cands: list[dict[str, Any]] = []
    for t_prop, r_slot, src in props:
        r_team_i = int(team[r_slot])
        if r_team_i not in (0, 1):
            continue
        r_team = "home" if r_team_i == 0 else "away"
        r_pid = str(pids[r_slot]) if pids[r_slot] else ""

        lo_q = max(1, t_prop - cfg.onset_lo)
        hi_q = min(T - 1, t_prop + cfg.onset_hi)
        best_q: int | None = None
        best_pp = -1.0
        best_probs: np.ndarray | None = None
        for tq in range(lo_q, hi_q + 1):
            pv = ptr_map.get((tq, r_slot))
            if pv is None:
                continue
            pp = float(1.0 - pv[0])
            if pp > best_pp:
                best_pp = pp
                best_q = tq
                best_probs = pv
        if best_q is None or best_probs is None:
            continue

        eff_tau = cfg.tau_pass_rec_only if src == "rec" else cfg.tau_pass
        if best_pp < eff_tau:
            continue

        grid = best_probs[1:].reshape(PTR_LOOKBACK, MAX_PLAYERS)[:, :k_act].copy()
        for k in range(k_act):
            if k == r_slot or (r_pid and str(pids[k]) == r_pid):
                grid[:, k] = 0.0

        eff_pass_prob = float(grid.sum())
        if eff_pass_prob < eff_tau:
            continue

        best_key = max(by_key_slots.keys(), key=lambda key: float(grid[:, by_key_slots[key]].sum()))
        ks = by_key_slots[best_key]
        sub = grid[:, ks]
        passer_mass = float(sub.sum())
        if passer_mass <= 1e-6:
            continue
        flat_idx = int(np.argmax(sub))
        dt_idx = flat_idx // len(ks)
        p_slot = ks[flat_idx % len(ks)]
        peak_prob = float(sub[dt_idx, flat_idx % len(ks)])

        i_rel = int(best_q) - (dt_idx + 1)
        i_rec = int(t_prop)
        if i_rel < 0 or i_rel >= i_rec:
            continue
        if bool(non_bc[i_rel]) or bool(non_bc[i_rec]):
            continue
        if not bool(pres[i_rel, p_slot]) or not bool(pres[i_rec, r_slot]):
            continue

        t_rel = float(times[i_rel])
        t_rec = float(times[i_rec])
        flight_s = t_rec - t_rel
        if not (cfg.min_flight_s - 1e-6 <= flight_s <= cfg.max_flight_s + 1e-6):
            continue

        ox, oy = float(pxy[i_rel, p_slot, 0]), float(pxy[i_rel, p_slot, 1])
        dx_p, dy_p = float(pxy[i_rec, r_slot, 0]), float(pxy[i_rec, r_slot, 1])
        dist_in = math.hypot(dx_p - ox, dy_p - oy)
        if dist_in < cfg.min_dist_in:
            continue
        if dist_in / max(flight_s, 0.1) > cfg.max_speed_in_s:
            continue

        dy = abs(dy_p - oy)
        in_oz = (
            (ox <= BLUE_LINE_LEFT_IN and dx_p <= BLUE_LINE_LEFT_IN)
            or (ox >= BLUE_LINE_RIGHT_IN and dx_p >= BLUE_LINE_RIGHT_IN)
        )
        crosses_rr = in_oz and ((oy - CENTER_Y_IN) * (dy_p - CENTER_Y_IN) < 0)

        # Estimate receiver hold duration after reception
        r_slots = by_key_slots.get(_canonical_key(pids[r_slot], r_slot), [r_slot])
        hold_f = 1
        for tt in range(i_rec + 1, T):
            p_hold = sum(float(own_probs[tt, 1 + k]) for k in r_slots if bool(pres[tt, k]))
            if p_hold >= 0.35:
                hold_f += 1
            else:
                break

        cands.append({
            "passer_id": str(pids[p_slot]) if pids[p_slot] else f"trk_slot{p_slot}",
            "receiver_id": str(pids[r_slot]) if pids[r_slot] else f"trk_slot{r_slot}",
            "team": r_team,
            "i_release": int(global_frame_offset + i_rel),
            "i_receive": int(global_frame_offset + i_rec),
            "t_release": round(t_rel, 3),
            "t_receive": round(t_rec, 3),
            "origin_player_xy": [round(ox, 1), round(oy, 1)],
            "dest_player_xy": [round(dx_p, 1), round(dy_p, 1)],
            "flight_s": round(flight_s, 3),
            "dist_in": round(dist_in, 1),
            "lateral_dy_in": round(dy, 1),
            "crosses_royal_road": bool(crosses_rr),
            "is_cross_ice": bool(crosses_rr or dy >= CROSS_ICE_DY_IN),
            "receiver_hold_s": round(hold_f * 0.1, 3),
            "is_one_timer_recv": bool(hold_f <= 3),
            "pass_prob": round(eff_pass_prob, 4),
            "passer_mass": round(passer_mass, 4),
            "pointer_peak_prob": round(peak_prob, 4),
            "proposal_source": src,
        })

    return nms_passes(cands, nms_tol_s=cfg.nms_tol_s, nms_same_recv_s=cfg.nms_same_recv_s)
