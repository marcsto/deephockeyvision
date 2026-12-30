"""Full-game zone-EXIT occurrence + typing stream.

The exit twin of ``puck_entries``: production puck tracks + the trust
camera's look-at target claim physical OUTWARD blue-line crossings through
the exact promoted recipe measured by ``events.exit_product_eval``
(`production_exit_recipe`: puck gap-2.0, camera gated-500 with the 4 s
outward contradiction veto), typed by the promoted production rule into
the ADOPTED possession-outcome classes:
``carry`` / ``fwd_kept`` / ``fwd_lost`` / ``fwd_chip_deep`` / ``DK``.
Chip-deep is subdivided from fwd_lost at the emitter by a
self-certifying rule: the puck reaches past the far goal line, NO icing
stoppage follows within 8 s (at even strength an un-iced deep puck must
have been advanced past the red line with control first), and the claim
is 5v5 (icing is legal shorthanded).  The gap-aware contextual-v002
occurrence arm is reproducible with ``--sparse-context-arm`` but remains a
separate shadow artifact until a fresh promotion surface clears the
gates.

Team is the defending team of the exited end (v1 exits are
team-level, attributed to the defending side). That is an assumption the
exiting-team anchor exists to audit: every claim carries the
anchor and a ``semantic_status``; official team stats may count only
claims whose status is not ``unknown`` once the anchor is calibrated on
owner adjudication — which is why this command also writes the
adjudication sample. Until then the stream is an occurrence + typing
stream with provenance, not a certified team-exit ledger.

For development games with hand-charted exits the command writes the one-to-one
occurrence comparison: the hand-charted exit stamp is the RETRIEVAL, so a
claim at game-time c pairs with a same-team row stamped in [c-20, c+3] s,
plus the circular time-shift null that the
goal-clip harness could not give teeth to (short windows) - here the
shift lives inside each period's full span.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.events.period_clock import _absolute_second
from deephockeyvision.events import camera_claims
from deephockeyvision.events.entry_policy import dp_match
from deephockeyvision.events.exit_policy import contextual_sparse_exit_recipe, exit_claims, production_exit_recipe
from deephockeyvision.events.exit_typing import FEATURE_SCHEMA_VERSION, FWD_MIN_S, PRODUCTION_TYPING_VERSION, claim_features, load_track_frames, production_typer
from deephockeyvision.events.production_puck import ProdPuck
from deephockeyvision.metrics.gamedata import (
    build_game_clock, identity_game_dir, load_play_by_play, season_start_from_game_id,
)
from deephockeyvision.metrics.puck_entries import (
    _pbp_semantics, _strength, _team_abbrev, _validate_puck_payload,
)
from deephockeyvision.metrics.zones import GamePeriods
from deephockeyvision.tracking.game_puck import GAME_PUCK_CONTRACT
from deephockeyvision.tracking import stage_history
from deephockeyvision.tracking.puck_registry import PRODUCTION_PUCK_SHA256

# v002: raw Pass-1 puck_net_v012 + camera_lookat + kinematic exit_typing rules
# v003 (2026-12-07): promoted EntityPuck-powered zone exits by default (--no-entity-puck
#   rolls back to v002 raw puck + rules): hybrid 30 Hz puck_retracked + 10 Hz entity_puck
#   crossings, strict post-line ownership typing, player actor attribution, exiting-team anchor.
EXIT_OCCURRENCE_CONTRACT = "puck_zone_exits_v003"
TYPING_VERSION = PRODUCTION_TYPING_VERSION
# typer vocabulary -> the adopted output classes
OUT_CLASS = {"CEX": "carry", "PEX": "fwd_kept", "UNC": "fwd_lost", "DK": "DK"}
JITTER_DEBOUNCE_S = 3.0
ANCHOR_LOOKBACK_S = 3.0
ANCHOR_RADIUS_IN = 60.0
ANCHOR_MARGIN_IN = 24.0
NULL_N, NULL_SEED, NULL_D_MIN_S = 200, 30, 30.0
ADJUDICATION_N = 40


def exiting_team_anchor(prod: ProdPuck, frames: list, t_v: float,
                        defending_is_home: bool) -> str:
    """Exiting-team anchor: the last unambiguous controlled-possession holder
    at or before the crossing (backward-only, `entering_team_anchor` twin):
    unique tracked player within ANCHOR_RADIUS_IN of our tracked puck with
    an ANCHOR_MARGIN_IN margin over every opponent. Returns 'defending',
    'attacking' or 'unknown'. Informational until calibrated."""
    cands = [(tt, xy) for tt, xy, st in zip(prod.t, prod.xy, prod.state)
             if st == "tracked" and t_v - ANCHOR_LOOKBACK_S <= tt <= t_v]
    for tt, pk in reversed(cands):
        fr = min(frames, key=lambda x: abs(x["video_time_sec"] - tt), default=None)
        if fr is None or abs(fr["video_time_sec"] - tt) > 0.5:
            continue
        ds = []
        for pl in fr.get("players") or []:
            if pl.get("clf") not in ("home", "away") or not pl.get("on_rink"):
                continue
            x = pl.get("x_smooth_in", pl.get("x_in"))
            y = pl.get("y_smooth_in", pl.get("y_in"))
            if x is None or y is None:
                continue
            ds.append((((x - pk[0]) ** 2 + (y - pk[1]) ** 2) ** 0.5, pl["clf"]))
        ds.sort()
        if not ds or ds[0][0] > ANCHOR_RADIUS_IN:
            continue
        rival = next((d for d, c in ds if c != ds[0][1]), None)
        if rival is not None and rival - ds[0][0] < ANCHOR_MARGIN_IN:
            continue
        holder_home = ds[0][1] == "home"
        return "defending" if holder_home == defending_is_home else "attacking"
    return "unknown"


def output_class(exit_type: str, feats: dict, strength: str,
                 game_sec: float, icing_ts: list[float]) -> str:
    """Map the typer's prediction to the adopted classes and subdivide
    chip-deep from fwd_lost (depth past the goal line + no icing within
    the window + 5v5)."""
    from deephockeyvision.events.icing import GOAL_DEPTH_IN, ICING_WINDOW_S

    out = OUT_CLASS[exit_type]
    if (out == "fwd_lost" and strength == "5v5"
            and (feats.get("max_depth_6s") or 0.0) >= GOAL_DEPTH_IN
            and not any(game_sec < t <= game_sec + ICING_WINDOW_S
                        for t in icing_ts)):
        return "fwd_chip_deep"
    return out


def build_exits(game_dir: Path, game: GamePeriods, *, pbp: dict,
                game_db: Path | None = None, puck_dir: Path | None = None,
                camera_dir: Path | None = None,
                accept_contract: str | None = None,
                exit_recipe: dict | None = None,
                use_entity_puck: bool = True,
                pass_aware: bool | None = None,
                transition_v2: bool | None = None,
                transition_v3: bool | None = None) -> tuple[list[dict], dict]:
    game_dir = Path(game_dir)
    puck_dir = Path(puck_dir) if puck_dir else game_dir / "puck"
    camera_dir = Path(camera_dir) if camera_dir else game_dir / "camera_smoothed"
    tracks_dir = game_dir / "tracks"
    summary = read_json(puck_dir / "game_puck_summary.json")
    allowed = {GAME_PUCK_CONTRACT} | ({accept_contract} if accept_contract else set())
    if summary.get("contract") not in allowed or not summary.get("complete"):
        raise ValueError("full-game puck summary: wrong contract or incomplete")
    if not stage_history.comparison(game_dir, "puck", (summary.get("checkpoint_sha256"),),
                                    (PRODUCTION_PUCK_SHA256,)).usable:
        raise ValueError("full-game puck summary is not from the production checkpoint")
    expected = sorted(camera_dir.glob(f"{game.game_id}_seg*.json"))
    if len(expected) != int(summary.get("expected_segments") or -1):
        raise ValueError("segment count mismatch between puck summary and camera cohort")

    poss_idx = None
    if use_entity_puck:
        from deephockeyvision.metrics.entity_transitions import EntityPossessionIndex

        poss_idx = EntityPossessionIndex.load(game_dir)
        if poss_idx is None:
            raise FileNotFoundError(
                f"EntityPuck exit mode requires metrics/game_possession.json with entity_puck.used=True in {game_dir}"
            )

    clock = build_game_clock(game_dir, game, game_db=game_db)
    _stops, situations, faceoffs = _pbp_semantics(pbp, game)
    from deephockeyvision.events.icing import GOAL_DEPTH_IN, ICING_WINDOW_S, _game_type, icing_abs_times
    icing_ts = icing_abs_times(pbp.get("plays") or [], _game_type(game.game_id))
    recipe = exit_recipe or production_exit_recipe()
    events, problems = [], []
    counts: Counter = Counter()
    for camera_path in expected:
        clip_id = camera_path.stem
        seg_num = int(clip_id.rsplit("seg", 1)[1])
        puck_path = puck_dir / f"{clip_id}.puck.json"
        if not puck_path.exists():
            problems.append(f"{clip_id}: missing puck artifact")
            continue
        camera_payload = read_json(camera_path)
        puck_payload = read_json(puck_path)
        for problem in _validate_puck_payload(puck_payload, camera_payload, clip_id,
                                              accept_contract=accept_contract,
                                              expected_sha=summary["checkpoint_sha256"]):
            problems.append(f"{clip_id}: {problem}")
        frames = load_track_frames(tracks_dir / f"{clip_id}.tracks.json")
        if poss_idx is not None:
            from deephockeyvision.metrics.entity_transitions import (
                ENTITY_EXIT_FACEOFF_VETO_V3_S,
                classify_exit_ownership,
                entity_exit_claims,
                load_entity_puck_segment,
                load_retracked_puck,
                max_exit_depth_6s,
                use_transition_attribution_v2,
                use_transition_typing_v3,
            )
            from deephockeyvision.metrics.puck_entries import FACEOFF_VETO_S

            exit_fo_veto_s = (
                ENTITY_EXIT_FACEOFF_VETO_V3_S
                if (use_transition_attribution_v2(transition_v2) and use_transition_typing_v3(transition_v3))
                else FACEOFF_VETO_S
            )
            ret_doc = load_retracked_puck(game_dir, clip_id)
            ep_frames, ep_passes = load_entity_puck_segment(game_dir, clip_id)
            puck_use = ret_doc if ret_doc is not None else puck_payload
            prod = ProdPuck(puck_use)
            seg_end = max(
                [float(f["t"]) for f in ep_frames if not f.get("non_broadcast")]
                + (prod.t or []),
                default=None,
            )
            for cl in entity_exit_claims(puck_use, ep_frames, recipe=recipe,
                                         camera_payload=camera_payload, track_frames=frames,
                                         transition_v2=transition_v2,
                                         transition_v3=transition_v3):
                t_v = float(cl["video_time_sec"])
                side = cl["exited_side"]
                source = cl["source"]
                located = clock.lookup(t_v)
                if located is None:
                    counts["outside_clock_chain"] += 1
                    continue
                game_sec, period = located
                if not game.is_countable(period):
                    continue
                if source == "entity_puck_10hz" and any(abs(float(game_sec) - fo) <= exit_fo_veto_s for fo in faceoffs):
                    counts["suppressed_faceoff_adjacent"] += 1
                    continue
                defender = game.end_owner(period, side)
                if defender is None:
                    continue
                is_home = defender == "home"
                structural_dk = seg_end is None or seg_end - t_v < FWD_MIN_S
                strength = _strength(situations, float(game_sec))
                ow = classify_exit_ownership(
                    poss_idx,
                    seg_num,
                    ep_frames,
                    t_v,
                    defender,
                    ep_passes=ep_passes,
                    zone_side=side,
                    pass_aware=pass_aware,
                    transition_v2=transition_v2,
                    transition_v3=transition_v3,
                )
                max_d6 = max_exit_depth_6s(puck_use, ep_frames, t_v, side)
                if structural_dk:
                    exit_type = "DK"
                else:
                    exit_type = ow["type"]
                    if exit_type == "DK" and not ow.get("skip_kinematic_fallback"):
                        feats_fb = claim_features(prod, frames, t_v, side, is_home, source)
                        exit_type = output_class(
                            production_typer(feats_fb), feats_fb, strength, float(game_sec), icing_ts
                        )
                    elif (exit_type == "fwd_lost" and strength == "5v5"
                          and (max_d6 or 0.0) >= GOAL_DEPTH_IN
                          and not any(float(game_sec) < t <= float(game_sec) + ICING_WINDOW_S for t in icing_ts)):
                        exit_type = "fwd_chip_deep"
                anchor = ow["exiting_team_anchor"]
                sem = (
                    "entity_puck_defending" if anchor == "defending"
                    else ("entity_puck_attacking_pullback" if ow["unambiguous_pullback"] else "unknown")
                )
                events.append({
                    "event_id": f"{clip_id}:{len(events)}",
                    "game_id": game.game_id,
                    "segment": seg_num,
                    "video_time_sec": round(t_v, 4),
                    "game_time_sec": round(float(game_sec), 3),
                    "period": int(period),
                    "exited_side": side,
                    "team_side": defender,
                    "team": _team_abbrev(game, defender),
                    "team_assignment": (
                        "entity_puck_verified" if anchor != "unknown" else "zone_owner_assumption_unverified"
                    ),
                    "strength_scope": strength,
                    "type": exit_type,
                    "typing": "entity_puck_v001",
                    "typing_features": FEATURE_SCHEMA_VERSION,
                    "structural_dk": structural_dk,
                    "exiting_team_anchor": anchor,
                    "semantic_status": sem,
                    "actor": ow["actor"],
                    "source": source,
                    "features": {
                        "max_depth_6s": round(max_d6, 1) if max_d6 is not None else None,
                        "line_speed_in_s": ow["line_speed_in_s"],
                        "entity_puck_confidence": ow["confidence"],
                    },
                })
                counts[source] += 1
            continue
        prod = ProdPuck(puck_payload)
        trace = camera_claims.target_trace(camera_payload)
        seg_end = max(prod.t) if prod.t else None
        for side in ("left", "right"):
            # video clock throughout: delta=0, no reference-data window on a full game
            fused = exit_claims(prod, trace, side, 0.0, -1e9, 1e9,
                                recipe["policy"], recipe["camera_mode"],
                                player_frames=frames)
            last_t = None
            for t_v, source in fused:
                if last_t is not None and t_v - last_t < JITTER_DEBOUNCE_S:
                    counts["suppressed_jitter"] += 1
                    continue
                last_t = t_v
                located = clock.lookup(t_v)
                if located is None:
                    counts["outside_clock_chain"] += 1
                    continue
                game_sec, period = located
                if not game.is_countable(period):
                    continue
                defender = game.end_owner(period, side)
                if defender is None:
                    continue
                is_home = defender == "home"
                structural_dk = seg_end is None or seg_end - t_v < FWD_MIN_S
                feats = claim_features(prod, frames, t_v, side, is_home, source)
                strength = _strength(situations, float(game_sec))
                exit_type = ("DK" if structural_dk else output_class(
                    production_typer(feats), feats, strength,
                    float(game_sec), icing_ts))
                anchor = exiting_team_anchor(prod, frames, t_v, is_home)
                events.append({
                    "event_id": f"{clip_id}:{len(events)}",
                    "game_id": game.game_id,
                    "segment": int(clip_id.rsplit("seg", 1)[1]),
                    "video_time_sec": round(t_v, 4),
                    "game_time_sec": round(float(game_sec), 3),
                    "period": int(period),
                    "exited_side": side,
                    "team_side": defender,
                    "team": _team_abbrev(game, defender),
                    "team_assignment": "zone_owner_assumption_unverified",
                    "strength_scope": strength,
                    "type": exit_type,
                    "typing": TYPING_VERSION,
                    "typing_features": FEATURE_SCHEMA_VERSION,
                    "structural_dk": structural_dk,
                    "exiting_team_anchor": anchor,
                    "semantic_status": ("anchor_defending" if anchor == "defending"
                                        else "unknown"),
                    "source": source,
                    "features": feats,
                })
                counts[source] += 1
    if problems:
        preview = "; ".join(problems[:8])
        raise ValueError(f"full-game puck provenance validation failed: {preview}")
    events.sort(key=lambda r: r["game_time_sec"])
    meta = {"accepted_contract_override": accept_contract,
            "puck_segments": len(expected), "claims": len(events),
            "source_counts": dict(counts),
            "recipe": {"policy": recipe["policy"].describe(),
                       "camera_mode": recipe["camera_mode"]}}
    if poss_idx is not None:
        meta["entity_puck"] = poss_idx.provenance
    return events, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--season-start", type=int, default=None)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--game-dir", default=None)
    ap.add_argument("--game-db", default=None)
    ap.add_argument("--puck-dir", default=None)
    ap.add_argument("--camera-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--accept-contract", default=None)
    ap.add_argument("--sparse-context-arm", action="store_true",
                    help="write the default-off contextual-v002 shadow arm")
    ap.add_argument("--entity-puck", action=argparse.BooleanOptionalAction, default=True,
                    help="consume puck_retracked/, entity_puck/, and game_possession.json "
                         "for hybrid crossings, ownership typing, player actor attribution, "
                         "and exiting-team anchor (production default; --no-entity-puck rolls "
                         "back to raw Pass-1 puck + kinematic rules)")
    ap.add_argument("--pass-aware", action=argparse.BooleanOptionalAction, default=None,
                    help="enable/disable pass-aware breakout exit typing & passer actor "
                         "attribution (default: entity_transitions.DEFAULT_PASS_AWARE_TRANSITIONS "
                         "or HOCKEYVISION_PASS_AWARE_TRANSITIONS env)")
    ap.add_argument("--transition-v2", action=argparse.BooleanOptionalAction, default=None,
                    help="enable/disable transition attribution & crossing alignment v2 "
                         "(default: entity_transitions.DEFAULT_TRANSITION_ATTRIBUTION_V2 "
                         "or HOCKEYVISION_TRANSITION_ATTRIBUTION_V2 env)")
    ap.add_argument("--transition-v3", action=argparse.BooleanOptionalAction, default=None,
                    help="enable/disable transition typing, exit recall & passer attribution v3 "
                         "(default: entity_transitions.DEFAULT_TRANSITION_TYPING_V3 "
                         "or HOCKEYVISION_TRANSITION_TYPING_V3 env)")
    args = ap.parse_args(argv)

    season = args.season_start or season_start_from_game_id(args.game_id)
    game_dir = Path(args.game_dir) if args.game_dir else identity_game_dir(
        args.game_id, season, args.base_directory)
    pbp = load_play_by_play(args.game_id, season, args.base_directory)
    game = GamePeriods.from_play_by_play(pbp)
    exit_recipe = (contextual_sparse_exit_recipe()
                   if args.sparse_context_arm else production_exit_recipe())
    events, source = build_exits(
        game_dir, game, pbp=pbp,
        game_db=Path(args.game_db) if args.game_db else None,
        puck_dir=Path(args.puck_dir) if args.puck_dir else None,
        camera_dir=Path(args.camera_dir) if args.camera_dir else None,
        accept_contract=args.accept_contract, exit_recipe=exit_recipe,
        use_entity_puck=args.entity_puck,
        pass_aware=args.pass_aware,
        transition_v2=args.transition_v2,
        transition_v3=args.transition_v3)
    # exiting-team-anchor adjudication sample: owner-blind review to calibrate the
    # exiting-team anchor (a scouting sample, never the threshold source)
    rng = random.Random(NULL_SEED)
    pool_cam = [e for e in events if e["source"] == "camera" and e["strength_scope"] == "5v5"]
    pool_puck = [e for e in events
                 if e["source"].startswith("puck") and e["strength_scope"] == "5v5"]
    rng.shuffle(pool_cam)
    rng.shuffle(pool_puck)
    sample = pool_cam[:ADJUDICATION_N // 2]
    sample += pool_puck[:ADJUDICATION_N - len(sample)]
    sample.sort(key=lambda e: e["game_time_sec"])
    adjudication = [{k: e[k] for k in ("event_id", "segment", "video_time_sec",
                                       "game_time_sec", "period", "exited_side",
                                       "team", "source", "type",
                                       "exiting_team_anchor")}
                    for e in sample]

    live_min = game.played_clock_sec() / 60.0     # overtime counts as played, not as scheduled
    n5 = [e for e in events if e["strength_scope"] == "5v5"]
    payload = {
        "contract": EXIT_OCCURRENCE_CONTRACT,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "game_id": args.game_id,
        "source": source,
        "typing": TYPING_VERSION,
        "typing_features": FEATURE_SCHEMA_VERSION,
        "n_exits": len(events),
        "n_exits_5v5": len(n5),
        "countable_minutes": round(live_min, 2),
        "exits_per_60_all_teams_5v5_over_countable_min": (
            round(len(n5) / live_min * 60.0, 1) if live_min else None),
        "type_counts_5v5": dict(Counter(e["type"] for e in n5)),
        "anchor_counts_5v5": dict(Counter(e["exiting_team_anchor"] for e in n5)),
        "by_team_5v5": {
            team: dict(Counter(e["type"] for e in n5 if e["team"] == team))
            for team in sorted({e["team"] for e in n5})},
        "exits": events,
        "adjudication_sample": adjudication,
    }
    default_name = ("puck_zone_exits_context_v002.json"
                    if args.sparse_context_arm else "puck_zone_exits.json")
    out = Path(args.out) if args.out else game_dir / "metrics" / default_name
    write_json(out, payload)
    print(f"[puck_exits] {len(events)} exit claims ({len(n5)} at 5v5) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
