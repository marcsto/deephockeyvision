"""Full-game puck-aware zone-entry occurrence stream.

This is the deployable L1 occurrence layer: production puck tracks claim
physical inward blue-line crossings using the exact candidate policy measured
by ``events.entry_product_eval``. It deliberately emits ``type=DK`` and no
actor until the still-proposed typing/causal-team model is serialized. A
physical crossing is useful data; pretending it is a carry, dump, or attacking
entry without that evidence is not.

For development games with hand-charted entries the command also writes a one-to-one
occurrence comparison. Team attribution in that comparison is explicitly an
offensive-end assumption, not causal-team truth; self-entries/regroups remain
a known gap.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import read_json, write_json
from deephockeyvision.events.period_clock import _absolute_second
from deephockeyvision.events.entry_policy import apply_policy, dp_match, production_policy
from deephockeyvision.events.production_puck import ProdPuck, crossing_candidates
from deephockeyvision.metrics.gamedata import (
    build_game_clock,
    identity_game_dir,
    load_play_by_play,
    season_start_from_game_id,
)
from deephockeyvision.metrics.zones import GamePeriods
from deephockeyvision.rink.provenance import camera_output_fingerprint
from deephockeyvision.tracking.game_puck import GAME_PUCK_CONTRACT
from deephockeyvision.tracking import stage_history
from deephockeyvision.tracking.puck_registry import PRODUCTION_PUCK_SHA256


# v002: raw Pass-1 puck_net_v012 + camera_lookat + prior_inferred + entry_typing_v002 GBDT
# v003 (2026-12-07): promoted EntityPuck-powered zone entries by default (--no-entity-puck
#   rolls back to v002 raw puck + GBDT): hybrid 30 Hz puck_retracked + 10 Hz entity_puck
#   crossings, strict post-line ownership typing, player actor attribution, causal team.
ENTRY_OCCURRENCE_CONTRACT = "puck_zone_entries_v003"
# PBP windows for crossing semantics, measured on 2025030315: every icing
# whistle in the game lands +1.3..+4.3 s after ITS claim (blue line ->
# goal line flight + 1 s PBP clock granularity); offside whistles are
# effectively at the crossing. The -1 s guard absorbs clock-chain jitter.
# 6 s, not 12: at 12 an icing also attached to the matched CARRY 9.6 s
# before the whistle (the icing belonged to the dump claim in between) and
# relabeled it clear_down. A slow-rolling icing beyond 6 s reads as an
# entry — the err-toward-entry direction accepts that.
ICING_AFTER_WINDOW_S = 6.0
STOPPAGE_REASON_WINDOW_S = 8.0
# Inferred-source only (the II-2 phantom class, 2026-08-18): a claim
# seeded within this window of a PBP faceoff is dot-jitter near the line,
# not play — a genuine immediate entry off a faceoff win has real puck
# evidence and never reaches the inferred source.
FACEOFF_VETO_S = 3.0


def _pbp_semantics(pbp: dict, game: GamePeriods):
    """(stoppages, situations, faceoffs) on the game-time axis.

    stoppages: [(game_sec, reason)] from stoppage/goal/period-end plays;
    situations: [(game_sec, situationCode)] — NHL's own manpower ledger
    (digits: away goalie, away skaters, home skaters, home goalie);
    faceoffs: [game_sec] — restart instants (an inferred crossing seeded
    within seconds of one is dot-jitter, not play; the II-2 class)."""
    stops, situations, faceoffs = [], [], []
    for play in sorted(pbp.get("plays") or [], key=lambda p: p["sortOrder"]):
        per = (play.get("periodDescriptor") or {}).get("number")
        if per not in game.periods or not play.get("timeInPeriod"):
            continue
        mm, ss = play["timeInPeriod"].split(":")
        gt = game.periods[per].start_sec + 60 * int(mm) + int(ss)
        if play["typeDescKey"] in ("stoppage", "goal", "period-end"):
            reason = (play.get("details") or {}).get("reason") or play["typeDescKey"]
            stops.append((gt, reason))
        if play["typeDescKey"] == "faceoff":
            faceoffs.append(gt)
        if play.get("situationCode"):
            situations.append((gt, play["situationCode"]))
    return stops, situations, faceoffs


def _next_stoppage(stops, t_game: float, within: float):
    hits = [(ts, r) for ts, r in stops if t_game - 1.0 <= ts <= t_game + within]
    return min(hits)[1] if hits else None


def _strength(situations, t_game: float) -> str:
    """'5v5' or 'special' from the PBP situation ledger (shared with the
    exits emitter and the season rollup)."""
    code = "1551"
    for ts, c in situations:
        if ts > t_game:
            break
        code = c
    return "5v5" if code == "1551" else "special"


def _shorthanded(situations, t_game: float, side: str) -> bool:
    code = "1551"
    for ts, c in situations:
        if ts > t_game:
            break
        code = c
    away_sk, home_sk = int(code[1]), int(code[2])
    mine, opp = ((home_sk, away_sk) if side == "home" else (away_sk, home_sk))
    return mine < opp


def _other(team: str) -> str:
    return "away" if team == "home" else "home"


def _team_abbrev(game: GamePeriods, team: str) -> str:
    return game.home_abbrev if team == "home" else game.away_abbrev


def _claiming_team_for_end(game: GamePeriods, period: int, entered_side: str) -> str:
    """Expected attacking team for an end; not proof of causal possession."""
    defender = game.end_owner(period, entered_side)
    if defender is None:
        raise ValueError(f"entered side must be left/right, got {entered_side}")
    return _other(defender)


def _validate_puck_payload(payload: dict, camera_payload: dict, clip_id: str,
                           accept_contract: str | None = None, *, expected_sha: str | None = None) -> list[str]:
    problems = []
    fingerprint = payload.get("run_fingerprint") or {}
    allowed = {GAME_PUCK_CONTRACT} | ({accept_contract} if accept_contract else set())
    if fingerprint.get("contract") not in allowed:
        problems.append("wrong game-puck contract")
    if payload.get("window_mode") != "active_play_segment":
        problems.append("not active-play-only")
    if payload.get("checkpoint_sha256") != (expected_sha or PRODUCTION_PUCK_SHA256):
        problems.append("not production puck checkpoint")
    camera_fp = camera_output_fingerprint(camera_payload)
    if not camera_fp or payload.get("camera_fingerprint") != camera_fp:
        problems.append("camera generation mismatch")
    if str(payload.get("clip_id")) != clip_id:
        problems.append("clip id mismatch")
    return problems


def _claims_from_payload(payload: dict, policy=None,
                         camera_payload: dict | None = None,
                         inferred_sidecar: dict | None = None) -> list[dict]:
    """One segment's entry claims: production puck first, then camera
    look-at claims wherever the puck is silent (the same
    suppression + puck-contradiction gates the eval stack uses), then —
    opt-in experiment — prior_inferred sidecar crossings
    wherever BOTH are silent, tagged ``inferred_prior`` so the stream
    stays separable. Camera/inferred claims only exist when the policy
    enables the source AND the caller supplies the input."""
    from deephockeyvision.events import camera_claims as _cc
    from deephockeyvision.events import inferred_claims as _ic

    policy = policy or production_policy()
    prod = ProdPuck(payload)
    claims = []
    for entered_side in ("left", "right"):
        table = crossing_candidates(prod, entered_side)
        puck_times = []
        for candidate in apply_policy(table, policy):
            puck_times.append(float(candidate["t"]))
            claims.append(
                {
                    "video_time_sec": float(candidate["t"]),
                    "entered_side": entered_side,
                    "source": "production_puck",
                    "type": "DK",
                    "actor": None,
                    "evidence": {
                        key: candidate.get(key)
                        for key in (
                            "observation_gap_s",
                            "emit_dt_s",
                            "bridges_output_hole",
                            "cross_segment",
                            "implied_speed_in_s",
                            "bridge_seg_ok",
                        )
                    },
                }
            )
        prior_times = list(puck_times)
        tracked_tx = [
            (t, xy[0])
            for t, xy, state in zip(prod.t, prod.xy, prod.state)
            if state == "tracked"
        ]
        if policy.camera_source and camera_payload is not None:
            trace = _cc.target_trace(camera_payload)
            for t_video in _cc.suppress_near(
                _cc.camera_crossings(trace, entered_side), puck_times
            ):
                if _cc.contradicted_by_puck(t_video, tracked_tx, entered_side):
                    continue
                prior_times.append(float(t_video))
                claims.append(
                    {
                        "video_time_sec": float(t_video),
                        "entered_side": entered_side,
                        "source": "camera_lookat",
                        "type": "DK",
                        "actor": None,
                        "evidence": {"puck_silent": True},
                    }
                )
        if inferred_sidecar is not None:
            guarded = _ic.drop_non_broadcast(inferred_sidecar, camera_payload)
            for t_video in _ic.suppress_near(
                _ic.inferred_crossings(
                    _ic.union_series(prod, guarded,
                                     _ic.CLAIM_MIN_PROB,
                                     _ic.NON_CLAIM_SOURCES),
                    entered_side),
                prior_times,
            ):
                if _cc.contradicted_by_puck(t_video, tracked_tx, entered_side):
                    continue
                if not _ic.camera_agrees(camera_payload, t_video, entered_side):
                    continue
                claims.append(
                    {
                        "video_time_sec": float(t_video),
                        "entered_side": entered_side,
                        "source": "inferred_prior",
                        "type": "DK",
                        "actor": None,
                        "evidence": {"puck_silent": True,
                                     "prob_floor": _ic.CLAIM_MIN_PROB},
                    }
                )
    claims.sort(key=lambda row: row["video_time_sec"])
    return claims


def build_claims(
    game_dir: Path,
    game: GamePeriods,
    *,
    game_db: Path | None = None,
    puck_dir: Path | None = None,
    camera_dir: Path | None = None,
    typing_payload: dict | None = None,
    pbp: dict | None = None,
    goalie_ids: set | None = None,
    inferred_dir: Path | None = None,
    accept_contract: str | None = None,
    use_entity_puck: bool = True,
    pass_aware: bool | None = None,
    transition_v2: bool | None = None,
    transition_v3: bool | None = None,
) -> tuple[list[dict], dict]:
    game_dir = Path(game_dir)
    puck_dir = Path(puck_dir) if puck_dir else game_dir / "puck"
    camera_dir = Path(camera_dir) if camera_dir else game_dir / "camera_smoothed"
    tracks_dir = game_dir / "tracks"
    summary_path = puck_dir / "game_puck_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing full-game puck summary: {summary_path}")
    summary = read_json(summary_path)
    allowed_contracts = ({GAME_PUCK_CONTRACT}
                         | ({accept_contract} if accept_contract else set()))
    if summary.get("contract") not in allowed_contracts:
        raise ValueError("full-game puck summary has the wrong contract")
    if not summary.get("complete"):
        raise ValueError("full-game puck summary is incomplete")
    if not stage_history.comparison(game_dir, "puck", (summary.get("checkpoint_sha256"),),
                                    (PRODUCTION_PUCK_SHA256,)).usable:
        raise ValueError("full-game puck summary is not from the production puck checkpoint")

    poss_idx = None
    if use_entity_puck:
        from deephockeyvision.metrics.entity_transitions import EntityPossessionIndex

        poss_idx = EntityPossessionIndex.load(game_dir)
        if poss_idx is None:
            raise FileNotFoundError(
                f"EntityPuck entry mode requires metrics/game_possession.json with entity_puck.used=True in {game_dir}"
            )

    clock = build_game_clock(game_dir, game, game_db=game_db)
    pbp_stops, pbp_situations, pbp_faceoffs = (
        _pbp_semantics(pbp, game) if pbp else ([], [], []))
    goalie_ids = goalie_ids or set()
    expected = sorted(camera_dir.glob(f"{game.game_id}_seg*.json"))
    if len(expected) != int(summary.get("expected_segments") or -1):
        raise ValueError("puck summary segment count does not match current smoothed camera cohort")

    events = []
    suppressed = []
    problems = []
    source_counts = Counter()
    for camera_path in expected:
        clip_id = camera_path.stem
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
        ep_frames = []
        ep_passes = []
        ret_doc = None
        if poss_idx is not None:
            from deephockeyvision.metrics.entity_transitions import (
                classify_entry_ownership,
                entity_entry_claims,
                load_entity_puck_segment,
                load_retracked_puck,
            )

            ret_doc = load_retracked_puck(game_dir, clip_id)
            ep_frames, ep_passes = load_entity_puck_segment(game_dir, clip_id)
            seg_claims = entity_entry_claims(
                ret_doc if ret_doc is not None else puck_payload,
                ep_frames,
                camera_payload=camera_payload,
                transition_v2=transition_v2,
                transition_v3=transition_v3,
            )
            puck_for_ctx = ret_doc if ret_doc is not None else puck_payload
        else:
            puck_for_ctx = puck_payload
            inferred_sidecar = None
            if inferred_dir is not None:
                from deephockeyvision.events.inferred_claims import load_sidecar

                inferred_sidecar = load_sidecar(inferred_dir, clip_id)
            seg_claims = _claims_from_payload(puck_payload,
                                              camera_payload=camera_payload,
                                              inferred_sidecar=inferred_sidecar)

        typing_ctx = None
        if typing_payload is not None or poss_idx is not None:
            from deephockeyvision.events import camera_claims as _cc
            from deephockeyvision.metrics.entry_typing import TrackVision

            tracks_path = tracks_dir / f"{clip_id}.tracks.json"
            tracks = (read_json(tracks_path).get("tracks") or []
                      if tracks_path.exists() else [])
            # the typing features (goalie advance, deepest skater) read
            # identity.is_goalie; stored tracks may predate the flag
            from deephockeyvision.identity.game_roster import stamp_goalie_flags

            stamp_goalie_flags(tracks, goalie_ids)
            prod_obj = ProdPuck(puck_for_ctx)
            typing_ctx = {
                "prod": prod_obj,
                "vision": None if poss_idx is not None else TrackVision(tracks),
                "tracks": tracks,
                "det": puck_payload.get("detector_frames") or [],
                "cam_trace": _cc.target_trace(camera_payload),
                "segment_last_t": max(prod_obj.t) if prod_obj.t else None,
            }
        inferred_sidecar = None
        if poss_idx is None and inferred_dir is not None:
            from deephockeyvision.events.inferred_claims import load_sidecar

            inferred_sidecar = load_sidecar(inferred_dir, clip_id)
        for claim in seg_claims:
            located = clock.lookup(claim["video_time_sec"])
            if located is None:
                source_counts["outside_clock_chain"] += 1
                continue
            game_sec, period = located
            if not game.is_countable(period):
                continue
            team = _claiming_team_for_end(game, period, claim["entered_side"])
            if (claim["source"] in ("inferred_prior", "entity_puck_10hz")
                    and any(abs(float(game_sec) - fo) <= FACEOFF_VETO_S
                            for fo in pbp_faceoffs)):
                source_counts["suppressed_faceoff_adjacent"] += 1
                suppressed.append(
                    {
                        "event_id": f"{clip_id}:sup{len(suppressed)}",
                        "game_id": game.game_id,
                        "segment": int(clip_id.rsplit("seg", 1)[1]),
                        "video_time_sec": round(claim["video_time_sec"], 4),
                        "game_time_sec": round(float(game_sec), 3),
                        "period": int(period),
                        "entered_side": claim["entered_side"],
                        "team_side": team,
                        "team": _team_abbrev(game, team),
                        "source": claim["source"],
                        "crossing_class": "faceoff_adjacent",
                        "evidence": dict(claim["evidence"]),
                    }
                )
                continue
            entry_type, typing_stage, entering = claim["type"], None, None
            crossing_class, class_ev = None, {}
            team_assignment = "offensive_end_assumption_unverified"
            actor = claim["actor"]
            seg_num = int(clip_id.rsplit("seg", 1)[1])
            if typing_ctx is not None:
                from deephockeyvision.events.entry_typing_registry import type_from_features
                from deephockeyvision.metrics.entry_typing import (
                    classify_crossing, entering_team_anchor, featurize_claim)

                reason = _next_stoppage(pbp_stops, float(game_sec),
                                        STOPPAGE_REASON_WINDOW_S)
                crossing_class, class_ev = classify_crossing(
                    t_video=claim["video_time_sec"],
                    side=claim["entered_side"],
                    claiming_team_side=team,
                    prod=typing_ctx["prod"], tracks=typing_ctx["tracks"],
                    cam_trace=typing_ctx["cam_trace"],
                    segment_last_t=typing_ctx["segment_last_t"],
                    claim_source=claim["source"],
                    icing_after=_next_stoppage(
                        pbp_stops, float(game_sec), ICING_AFTER_WINDOW_S) == "icing",
                    claimant_shorthanded=_shorthanded(
                        pbp_situations, float(game_sec), team),
                    stoppage_reason=reason,
                    goalie_ids=goalie_ids)
                if crossing_class == "line_jitter":
                    # a detection artifact, not an event: the attacking team
                    # never left the zone (offside law) — suppressed, but kept
                    # in the artifact so suppression stays owner-auditable
                    source_counts["suppressed_line_jitter"] += 1
                    suppressed.append(
                        {
                            "event_id": f"{clip_id}:sup{len(suppressed)}",
                            "game_id": game.game_id,
                            "segment": seg_num,
                            "video_time_sec": round(claim["video_time_sec"], 4),
                            "game_time_sec": round(float(game_sec), 3),
                            "period": int(period),
                            "entered_side": claim["entered_side"],
                            "team_side": team,
                            "team": _team_abbrev(game, team),
                            "source": claim["source"],
                            "crossing_class": crossing_class,
                            "evidence": {**claim["evidence"], **class_ev},
                        }
                    )
                    continue
                if poss_idx is not None:
                    ow = classify_entry_ownership(
                        poss_idx,
                        seg_num,
                        ep_frames,
                        claim["video_time_sec"],
                        team,
                        ep_passes=ep_passes,
                        zone_side=claim["entered_side"],
                        pass_aware=pass_aware,
                        transition_v2=transition_v2,
                        transition_v3=transition_v3,
                    )
                    entry_type = ow["type"]
                    typing_stage = f"entity_puck_{ow['confidence']}"
                    entering = ow["entering_team"]
                    team_assignment = ow["team_assignment"]
                    actor = ow["actor"]
                    if ow["unambiguous_self_entry"]:
                        crossing_class = "self_entry"
                    if ow["line_speed_in_s"] is not None:
                        class_ev["line_speed_in_s"] = ow["line_speed_in_s"]
                    # Fall back to GBDT only when EntityPuck ownership is low-confidence/DK
                    if (ow["confidence"] == "low" or entry_type == "DK") and typing_payload is not None:
                        if typing_ctx["vision"] is None:
                            from deephockeyvision.metrics.entry_typing import TrackVision as _TV

                            typing_ctx["vision"] = _TV(typing_ctx["tracks"])
                        stage, feats, wide = featurize_claim(
                            t_video=claim["video_time_sec"],
                            side=claim["entered_side"],
                            att_is_home=(team == "home"),
                            prod=typing_ctx["prod"], vision=typing_ctx["vision"],
                            tracks=typing_ctx["tracks"],
                            cam_payload=camera_payload,
                            det_frames=typing_ctx["det"])
                        if feats is not None:
                            from deephockeyvision.events.inferred_claims import (
                                typing_features as _inf_feats)

                            feats.update(_inf_feats(None, claim["video_time_sec"], claim["entered_side"]))
                        if claim["source"] in ("camera_lookat", "inferred_prior", "entity_puck_10hz"):
                            stage = "camsource"
                        elif stage in ("crossing", "delayed", "noreacq") and wide:
                            stage = "widegap"
                        gbdt_type = type_from_features(typing_payload, stage, feats)
                        if gbdt_type in ("C", "D"):
                            entry_type = gbdt_type
                            typing_stage = f"gbdt_fallback_{stage}"
                else:
                    entering = entering_team_anchor(
                        typing_ctx["prod"], typing_ctx["tracks"],
                        claim["video_time_sec"], team)

                    stage, feats, wide = featurize_claim(
                        t_video=claim["video_time_sec"],
                        side=claim["entered_side"],
                        att_is_home=(team == "home"),
                        prod=typing_ctx["prod"], vision=typing_ctx["vision"],
                        tracks=typing_ctx["tracks"],
                        cam_payload=camera_payload,
                        det_frames=typing_ctx["det"])
                    if feats is not None:
                        # v004 typing stages declare the F_INFERRED columns —
                        # attach them on every claim exactly as the dev harness
                        # does (NaN when the sidecar is absent), or the
                        # camsource/widegap stages fall to DK on missing keys
                        from deephockeyvision.events.inferred_claims import (
                            typing_features as _inf_feats)

                        feats.update(_inf_feats(inferred_sidecar,
                                                claim["video_time_sec"],
                                                claim["entered_side"]))
                    if claim["source"] in ("camera_lookat", "inferred_prior"):
                        # inferred-found rows share the camsource population
                        # definition: found without a puck at the line
                        stage = "camsource"
                    elif stage in ("crossing", "delayed", "noreacq") and wide:
                        stage = "widegap"
                    typing_stage = stage
                    entry_type = type_from_features(typing_payload, stage, feats)
            events.append(
                {
                    "event_id": f"{clip_id}:{len(events)}",
                    "game_id": game.game_id,
                    "segment": seg_num,
                    "video_time_sec": round(claim["video_time_sec"], 4),
                    "game_time_sec": round(float(game_sec), 3),
                    "period": int(period),
                    "entered_side": claim["entered_side"],
                    "team_side": team,
                    "team": _team_abbrev(game, team),
                    "team_assignment": team_assignment,
                    "strength_scope": _strength(pbp_situations, float(game_sec)),
                    "type": entry_type,
                    "typing_stage": typing_stage,
                    "entering_team": entering,
                    "crossing_class": crossing_class,
                    "actor": actor,
                    "source": claim["source"],
                    "evidence": {**claim["evidence"], **class_ev},
                }
            )
            source_counts[claim["source"]] += 1
    if problems:
        preview = "; ".join(problems[:8])
        if len(problems) > 8:
            preview += f"; ... ({len(problems)} total)"
        raise ValueError(f"full-game puck provenance validation failed: {preview}")
    events.sort(key=lambda row: row["game_time_sec"])
    suppressed.sort(key=lambda row: row["game_time_sec"])
    source_meta: dict = {
        "accepted_contract_override": accept_contract,
        "puck_segments": len(expected),
        "claims": len(events),
        "source_counts": dict(source_counts),
        "suppressed_events": suppressed,
        "team_assignment": (
            "entity_puck_verified_with_end_fallback"
            if poss_idx is not None else "offensive_end_assumption_unverified"
        ),
    }
    if poss_idx is not None:
        source_meta["entity_puck"] = poss_idx.provenance
    return events, source_meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--season-start", type=int, default=None)
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--game-dir", default=None)
    parser.add_argument("--game-db", default=None)
    parser.add_argument("--pbp", default=None)
    parser.add_argument("--puck-dir", default=None)
    parser.add_argument("--camera-dir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--accept-contract", default=None,
                        help="explicitly accept ONE older game-puck contract "
                             "version (e.g. game_puck_active_play_v001) for "
                             "artifacts predating the current tracker "
                             "generation; recorded in the output payload")
    parser.add_argument("--inferred-dir", default=None,
                        help="opt-in experiment: prior_inferred "
                             "sidecar dir; adds an 'inferred_prior'-tagged "
                             "claim stream where puck AND camera are silent. "
                             "Requires an explicit --out (never overwrites "
                             "the default metrics artifact)")
    parser.add_argument("--typing", action="store_true",
                        help="type claims with the serialized production model "
                             "(events.entry_typing_registry); without it, or if "
                             "the artifact is absent, claims stay type=DK")
    parser.add_argument("--entity-puck", action=argparse.BooleanOptionalAction, default=True,
                        help="consume puck_retracked/, entity_puck/, and game_possession.json "
                             "for hybrid crossings, ownership typing, player actor attribution, "
                             "and causal team (production default; --no-entity-puck rolls back "
                             "to raw Pass-1 puck + GBDT)")
    parser.add_argument("--pass-aware", action=argparse.BooleanOptionalAction, default=None,
                        help="enable/disable pass-aware crossing ownership typing & actor "
                             "attribution (default: entity_transitions.DEFAULT_PASS_AWARE_TRANSITIONS "
                             "or HOCKEYVISION_PASS_AWARE_TRANSITIONS env)")
    parser.add_argument("--transition-v2", action=argparse.BooleanOptionalAction, default=None,
                        help="enable/disable transition attribution & crossing alignment v2 "
                             "(default: entity_transitions.DEFAULT_TRANSITION_ATTRIBUTION_V2 "
                             "or HOCKEYVISION_TRANSITION_ATTRIBUTION_V2 env)")
    parser.add_argument("--transition-v3", action=argparse.BooleanOptionalAction, default=None,
                        help="enable/disable transition typing, exit recall & passer attribution v3 "
                             "(default: entity_transitions.DEFAULT_TRANSITION_TYPING_V3 "
                             "or HOCKEYVISION_TRANSITION_TYPING_V3 env)")
    args = parser.parse_args(argv)

    season_start = args.season_start or season_start_from_game_id(args.game_id)
    game_dir = Path(args.game_dir) if args.game_dir else identity_game_dir(
        args.game_id, season_start, args.base_directory
    )
    pbp = load_play_by_play(
        args.game_id,
        season_start,
        args.base_directory,
        explicit_path=Path(args.pbp) if args.pbp else None,
    )
    game = GamePeriods.from_play_by_play(pbp)
    typing_payload = None
    typing_status = "DK: no serialized production carry/dump/causal-team model"
    if args.typing:
        from deephockeyvision.events.entry_typing_registry import (
            PRODUCTION_TYPING_PATH, load_production_typing)

        if PRODUCTION_TYPING_PATH.exists():
            typing_payload = load_production_typing()
            trained = typing_payload["train"]
            seasons = trained.get("seasons") or [trained.get("season")]
            typing_status = (
                f"{typing_payload['version']} "
                f"(trained {'+'.join(str(s) for s in seasons)} "
                f"{'+'.join(trained['confidence'])}; "
                f"stages {sorted(typing_payload['stages'])}; causal-team "
                f"still unmodelled — team is the offensive-end assumption)")
        else:
            typing_status = "DK: typing artifact missing on this machine"
    goalie_ids: set = set()
    try:
        from deephockeyvision.identity.game_roster import GameRoster

        roster = GameRoster.load(args.game_id, season_start, args.base_directory)
        goalie_ids = {pid for pid, p in roster.players.items() if p.is_goalie}
    except Exception as exc:  # roster is an enrichment, never a gate
        print(f"[puck_entries] no roster ({exc}); jitter count keeps goalies")
    if args.inferred_dir and not args.out:
        parser.error("--inferred-dir requires an explicit --out")
    inferred_dir = Path(args.inferred_dir) if args.inferred_dir else None
    if inferred_dir is None:
        # v004 default: the tagged inferred_prior
        # lane rides automatically when the game has sidecars at the
        # canonical location; absent sidecars degrade to the v003 stream
        auto = game_dir / "prior_inferred"
        if auto.exists():
            inferred_dir = auto
            print(f"[puck_entries] inferred sidecars discovered: {auto}")
    entries, source = build_claims(
        game_dir,
        game,
        game_db=Path(args.game_db) if args.game_db else None,
        puck_dir=Path(args.puck_dir) if args.puck_dir else None,
        camera_dir=Path(args.camera_dir) if args.camera_dir else None,
        typing_payload=typing_payload,
        pbp=pbp,
        goalie_ids=goalie_ids,
        inferred_dir=inferred_dir,
        accept_contract=args.accept_contract,
        use_entity_puck=args.entity_puck,
        pass_aware=args.pass_aware,
        transition_v2=args.transition_v2,
        transition_v3=args.transition_v3,
    )
    live_min = game.played_clock_sec() / 60.0     # overtime counts as played, not as scheduled
    n5 = [e for e in entries if e.get("strength_scope") == "5v5"]
    payload = {
        "contract": ENTRY_OCCURRENCE_CONTRACT,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "game_id": args.game_id,
        "source": source,
        "policy": production_policy().__dict__,
        "typing_status": typing_status,
        "n_entries": len(entries),
        "n_entries_5v5": len(n5),
        "countable_minutes": round(live_min, 2),
        "entries_per_60_all_teams_5v5_over_countable_min": (
            round(len(n5) / live_min * 60.0, 1) if live_min else None),
        "type_counts_5v5": dict(Counter(e["type"] for e in n5)),
        "by_team_5v5": {
            team: dict(Counter(e["type"] for e in n5 if e["team"] == team))
            for team in sorted({e["team"] for e in n5})},
        "entries": entries,
        "suppressed_entries": source.pop("suppressed_events", []),
    }
    out = Path(args.out) if args.out else game_dir / "metrics" / "puck_zone_entries.json"
    write_json(out, payload)
    print(f"[puck_entries] {len(entries)} physical entry claims -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
