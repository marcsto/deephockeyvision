"""Single-pass full-game EntityPuck runner emitting both possession and shots.

Streams the broadcast recording once per segment through the pipelined DINOv2-S
visual encoder and feeds the in-memory segment embeddings to both
``possession.game_possession`` (``metrics/game_possession.json``) and
``puck_entity.game_shots`` (``metrics/game_shots.json``) without duplicating
video decode or persisting large intermediate visual tensors.

Run::

    python -m deephockeyvision.puck_entity.game_products --game-id 2026020435 --season-start 2026
"""

from __future__ import annotations

import argparse
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.alignment.temporal.data_models import write_json
from deephockeyvision.metrics.gamedata import identity_game_dir, season_start_from_game_id
from deephockeyvision.possession.game_possession import (
    build_game_possession,
    print_summary as print_possession_summary,
    write_game_possession,
)
from deephockeyvision.puck_entity.game_shots import GameShotsSession


def run_game_products(
    game_id: str,
    season_start: int,
    base_directory: str | Path = t_config.DEFAULT_BASE_DIRECTORY,
    *,
    game_dir: Path | None = None,
    game_db: Path | None = None,
    video_path: str | Path | None = None,
    visual: bool = True,
    turnover_head: bool = True,
    all_pass_head: bool = True,
    pre_shot_head: bool = True,
    calibrated_shot_align: bool | None = None,
    goalie_crease_interp: bool | None = None,
    shot_release_guard: bool | None = None,
    shot_assist_single_credit: bool | None = None,
    device: str = "auto",
) -> tuple[dict, dict]:
    """Build ``game_possession`` and ``game_shots`` in one streaming video pass."""
    gdir = Path(game_dir) if game_dir else identity_game_dir(game_id, season_start, base_directory)
    occ_dir = gdir / "occupancy_inferred"
    occupancy_dir = occ_dir if any(occ_dir.glob("*.maps.npz")) else None

    shots_session = GameShotsSession(
        game_id,
        season_start,
        base_directory,
        game_dir=gdir,
        calibrated_shot_align=calibrated_shot_align,
        goalie_crease_interp=goalie_crease_interp,
        shot_release_guard=shot_release_guard,
        shot_assist_single_credit=shot_assist_single_credit,
    )

    def _on_segment(seg: int, **kwargs) -> None:
        shots_session.score_segment(seg, **kwargs)

    poss_payload = build_game_possession(
        game_id,
        season_start,
        base_directory,
        game_dir=gdir,
        game_db=game_db,
        occupancy_dir=occupancy_dir,
        entity_puck=True,
        visual=visual,
        video_path=video_path,
        device=device,
        turnover_head=turnover_head,
        all_pass_head=all_pass_head,
        pre_shot_head=pre_shot_head,
        on_segment_ready=_on_segment,
    )
    ep_info = poss_payload.get("entity_puck") or {}
    used_visual = bool(ep_info.get("visual"))
    shots_payload = shots_session.finalize(
        visual=used_visual,
        model_sha=ep_info.get("model_sha256"),
    )
    return poss_payload, shots_payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--turnover-head", action=argparse.BooleanOptionalAction, default=True,
                    help="refine visual turnover events with the locked 30 Hz ensemble")
    ap.add_argument("--game-id", required=True)
    ap.add_argument("--season-start", type=int, default=None)
    ap.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    ap.add_argument("--game-dir", default=None)
    ap.add_argument("--game-db", default=None)
    ap.add_argument("--video", default=None, help="Explicit broadcast recording path")
    ap.add_argument(
        "--visual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use the visual DINOv2-S + EntityPuck model (production default; "
             "--no-visual runs kinematics-only fallback)",
    )
    ap.add_argument(
        "--all-pass-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use the detached 30 Hz physics & control AllPassRefiner for segment pass decoding "
             "(production default; --no-all-pass-head rolls back to PassPointerHead)",
    )
    ap.add_argument(
        "--pre-shot-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use the detached causal PreShotPassRefiner head for game_shots "
             "(production default; --no-pre-shot-head rolls back to PassPointerHead)",
    )
    ap.add_argument(
        "--calibrated-shot-align",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable per-game/per-period PBP-to-video shot alignment calibration for game_shots "
             "(defaults to HOCKEYVISION_CALIBRATED_SHOT_ALIGN / DEFAULT_CALIBRATED_SHOT_ALIGN; "
             "--no-calibrated-shot-align rolls back bit-identically)",
    )
    ap.add_argument(
        "--goalie-crease-interp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable bounded crease-goalie interpolation/lookup and pass-release goalie slide metrics "
             "(defaults to HOCKEYVISION_GOALIE_CREASE_INTERP / DEFAULT_GOALIE_CREASE_INTERP; "
             "--no-goalie-crease-interp rolls back bit-identically)",
    )
    ap.add_argument(
        "--shot-release-guard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enable tightened far-distance spatial prior, pre-shot flight_s plausibility cap, "
             "pbp_err_ft emission, and explicit is_quick_release / is_one_timer_strict flags "
             "(defaults to HOCKEYVISION_SHOT_RELEASE_GUARD / DEFAULT_SHOT_RELEASE_GUARD; "
             "--no-shot-release-guard rolls back bit-identically)",
    )
    ap.add_argument(
        "--shot-assist-single-credit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="enforce single-consumption direct shot-assist credit, pre-selection self-assist veto, "
             "and rebound / intervening-control suppression with masked post-shot second-pass recovery "
             "(defaults to HOCKEYVISION_SHOT_ASSIST_SINGLE_CREDIT / DEFAULT_SHOT_ASSIST_SINGLE_CREDIT; "
             "--no-shot-assist-single-credit rolls back bit-identically)",
    )
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = ap.parse_args(argv)

    season = args.season_start or season_start_from_game_id(args.game_id)
    gdir = Path(args.game_dir) if args.game_dir else identity_game_dir(args.game_id, season, args.base_directory)
    poss_payload, shots_payload = run_game_products(
        args.game_id,
        season,
        args.base_directory,
        game_dir=gdir,
        game_db=Path(args.game_db) if args.game_db else None,
        video_path=args.video,
        visual=args.visual,
        turnover_head=args.turnover_head,
        all_pass_head=args.all_pass_head,
        pre_shot_head=args.pre_shot_head,
        calibrated_shot_align=args.calibrated_shot_align,
        goalie_crease_interp=args.goalie_crease_interp,
        shot_release_guard=args.shot_release_guard,
        shot_assist_single_credit=args.shot_assist_single_credit,
        device=args.device,
    )
    poss_out = write_game_possession(poss_payload, gdir)
    shots_out = gdir / "metrics" / "game_shots.json"
    shots_out.parent.mkdir(parents=True, exist_ok=True)
    write_json(shots_out, shots_payload)

    print_possession_summary(poss_payload)
    s = shots_payload["summary"]
    prov = shots_payload["provenance"]
    print(
        f"[game_products] {args.game_id} ({prov['model_version']}): "
        f"shots={s['n_shots_covered']}/{s['n_shots_total']} ({100*s['coverage_rate']:.1f}%) "
        f"pass={s['n_with_pass']} ({100*s['pass_rate']:.1f}%) OT={s['n_one_timer']} RR={s['n_royal_road']}",
        flush=True,
    )
    print(f"wrote {poss_out}")
    print(f"wrote {shots_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
