"""Zone-time metric: share of running clock spent in each rink zone.

Uses the solved broadcast camera's aim point (``camera.target_xy_inches``)
as a proxy for where play is. The NHL play-by-play camera follows the puck,
so the zone the camera looks at tracks the zone of play well (quantified in
``metrics.camera_zone_validation`` against reference puck positions on goal
clips). Later metrics can swap in tracked puck positions.

Inputs are a processed game directory (``identity/games/<game_id>/`` with
``segments/`` and ``tracks/`` — falls back to raw ``camera/`` solves) plus
the game's OCR clock database (``game_data.db``, ``clock_sync`` table) to map
video time onto the running game clock, and the NHL play-by-play for
per-period end assignment (``metrics.zones``).

Only running-clock video (the OCR clock advancing) is sampled, so stoppages,
intermissions, and replays do not contribute; off-camera shots (cutaways
flagged by shot detection) are excluded too. Aggregates are therefore
fractions of *observed* running-clock time, with coverage reported.

Run for one game (writes ``metrics/zone_time.json`` + ``.html`` into the
game directory)::

    python -m deephockeyvision.metrics.zone_time --game-id 2025030315
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.metrics.gamedata import (  # noqa: F401  (re-exported API)
    METRICS_DIRNAME,
    SegmentSpanClock,
    VideoGameClock,
    build_game_clock,
    camera_frame_ok,
    default_game_db_path,
    identity_game_dir,
    load_play_by_play,
    offcam_spans,
    season_start_from_game_id,
    segment_frame_files,
    segment_metas,
)
from deephockeyvision.metrics.zones import (
    DEFAULT_ZONE_THRESHOLDS,
    SIDE_NEUTRAL,
    GamePeriods,
    classify_side_x,
)

END_HOME = "home_end"  # play in the zone the home team defends
END_NEUTRAL = "neutral"
END_AWAY = "away_end"


@dataclass(frozen=True)
class ZoneTimeConfig:
    thresholds: tuple[float, float] = DEFAULT_ZONE_THRESHOLDS
    max_sample_dt_sec: float = 1.0  # max clock credit for one camera sample
    max_clock_row_gap_sec: float = 3.0  # same run rule as identity's load_segments
    clock_edge_slack_sec: float = 1.5  # solve windows are padded ~1s past sync rows
    bin_sec: float = 30.0
    include_interpolated: bool = True  # smoothed/interpolated camera frames count
    exclude_offcam: bool = True  # drop samples inside off-camera (cutaway) shots


@dataclass(frozen=True)
class CameraSample:
    video_time_sec: float
    game_sec: float  # absolute running-clock seconds from game start
    period: int
    target_x_in: float
    target_y_in: float


def load_game_samples(
    game_dir: Path,
    game: GamePeriods,
    *,
    game_db: Path | None = None,
    cfg: ZoneTimeConfig | None = None,
) -> list[CameraSample]:
    """Camera aim samples on the running clock for one processed game."""
    cfg = cfg or ZoneTimeConfig()
    game_dir = Path(game_dir)
    metas = segment_metas(game_dir)
    frame_files = segment_frame_files(game_dir)
    if not frame_files:
        raise FileNotFoundError(f"no tracks/ or camera/ frame files under {game_dir}")
    clock = build_game_clock(
        game_dir,
        game,
        game_db=game_db,
        max_clock_row_gap_sec=cfg.max_clock_row_gap_sec,
        clock_edge_slack_sec=cfg.clock_edge_slack_sec,
    )

    samples: list[CameraSample] = []
    for seg, path in frame_files:
        meta = metas.get(seg, {})
        offcam = offcam_spans(meta) if cfg.exclude_offcam else []
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        for frame in payload.get("frames", []):
            if not camera_frame_ok(frame, cfg.include_interpolated):
                continue
            video_t = frame.get("video_time_sec")
            if video_t is None:
                continue
            video_t = float(video_t)
            if any(lo <= video_t <= hi for lo, hi in offcam):
                continue
            located = clock.lookup(video_t)
            if located is None:
                continue
            game_sec, period = located
            if not game.is_countable(period):
                continue
            target = frame["camera"].get("target_xy_inches")
            if not target:
                continue
            samples.append(
                CameraSample(
                    video_time_sec=video_t,
                    game_sec=float(game_sec),
                    period=int(period),
                    target_x_in=float(target[0]),
                    target_y_in=float(target[1]),
                )
            )
    samples.sort(key=lambda s: s.game_sec)
    return samples


# ---------------------------------------------------------------------------
# metric computation
# ---------------------------------------------------------------------------


def _end_key(game: GamePeriods, period: int, side: str) -> str:
    if side == SIDE_NEUTRAL:
        return END_NEUTRAL
    owner = game.end_owner(period, side)
    return END_HOME if owner == "home" else END_AWAY


def _sample_weights(samples: list[CameraSample], cfg: ZoneTimeConfig) -> list[float]:
    """Running-clock seconds credited to each sample.

    A sample is credited the clock advance to the next sample, capped. Zero
    advance (clock frozen, or clamped at a sync-run edge) credits nothing —
    so observed time can never exceed the real running clock. A chain break
    (gap over the cap) and the final sample credit one nominal step.
    """
    gaps = [
        samples[i + 1].game_sec - samples[i].game_sec for i in range(len(samples) - 1)
    ]
    positive = [g for g in gaps if 0 < g <= cfg.max_sample_dt_sec]
    nominal = min(statistics.median(positive) if positive else cfg.max_sample_dt_sec,
                  cfg.max_sample_dt_sec)
    weights = []
    for i, _sample in enumerate(samples):
        if i >= len(gaps) or gaps[i] > cfg.max_sample_dt_sec:
            weights.append(nominal)  # chain end
        elif gaps[i] <= 0:
            weights.append(0.0)  # no clock advance
        else:
            weights.append(gaps[i])
    return weights


@dataclass
class ZoneTimeResult:
    game: GamePeriods
    cfg: ZoneTimeConfig
    observed_sec: float = 0.0
    end_sec: dict[str, float] = field(default_factory=dict)  # END_* -> seconds, whole game
    per_period: dict[int, dict[str, float]] = field(default_factory=dict)
    timeline: list[dict] = field(default_factory=list)  # bins over absolute game seconds
    series_1hz: list[dict] = field(default_factory=list)
    n_samples: int = 0

    def team_view(self, team: str) -> dict[str, float]:
        """defensive/neutral/offensive seconds and fractions for one team."""
        own_end = END_HOME if team == "home" else END_AWAY
        other_end = END_AWAY if team == "home" else END_HOME
        view = {
            "defensive_sec": self.end_sec.get(own_end, 0.0),
            "neutral_sec": self.end_sec.get(END_NEUTRAL, 0.0),
            "offensive_sec": self.end_sec.get(other_end, 0.0),
        }
        total = sum(view.values())
        for zone in ("defensive", "neutral", "offensive"):
            view[f"{zone}_frac"] = view[f"{zone}_sec"] / total if total else 0.0
        return view

    def to_dict(self) -> dict:
        game = self.game
        clock_total = game.played_clock_sec()     # overtime counts as played, not as scheduled
        return {
            "metric": "zone_time",
            "source": "camera_target",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "game_id": game.game_id,
            "home_abbrev": game.home_abbrev,
            "away_abbrev": game.away_abbrev,
            "config": {
                "thresholds_in": list(self.cfg.thresholds),
                "bin_sec": self.cfg.bin_sec,
                "max_sample_dt_sec": self.cfg.max_sample_dt_sec,
                "include_interpolated": self.cfg.include_interpolated,
                "exclude_offcam": self.cfg.exclude_offcam,
            },
            "periods": {
                str(p): {
                    "period_type": info.period_type,
                    "start_sec": info.start_sec,
                    "length_sec": info.length_sec,
                    "played_sec": info.played_length_sec,
                    "home_defending_side": game.home_defending_side(p),
                }
                for p, info in sorted(game.periods.items())
                if game.is_countable(p)
            },
            "n_samples": self.n_samples,
            "observed_sec": round(self.observed_sec, 1),
            "clock_total_sec": clock_total,
            "coverage_frac": round(self.observed_sec / clock_total, 4) if clock_total else 0.0,
            "end_sec": {k: round(v, 1) for k, v in sorted(self.end_sec.items())},
            "team_view": {
                "home": {k: round(v, 4) for k, v in self.team_view("home").items()},
                "away": {k: round(v, 4) for k, v in self.team_view("away").items()},
            },
            "per_period": [
                {
                    "period": p,
                    "observed_sec": round(sum(ends.values()), 1),
                    "end_sec": {k: round(v, 1) for k, v in sorted(ends.items())},
                }
                for p, ends in sorted(self.per_period.items())
            ],
            "timeline": self.timeline,
            "series_1hz": self.series_1hz,
        }


def compute_zone_time(
    samples: list[CameraSample],
    game: GamePeriods,
    cfg: ZoneTimeConfig | None = None,
) -> ZoneTimeResult:
    cfg = cfg or ZoneTimeConfig()
    result = ZoneTimeResult(game=game, cfg=cfg, n_samples=len(samples))
    if not samples:
        return result
    weights = _sample_weights(samples, cfg)

    bins: dict[int, dict[str, float]] = {}
    seconds: dict[int, dict] = {}
    for sample, dt in zip(samples, weights):
        side = classify_side_x(sample.target_x_in, cfg.thresholds)
        end = _end_key(game, sample.period, side)

        result.observed_sec += dt
        result.end_sec[end] = result.end_sec.get(end, 0.0) + dt
        period_ends = result.per_period.setdefault(sample.period, {})
        period_ends[end] = period_ends.get(end, 0.0) + dt

        bin_index = int(sample.game_sec // cfg.bin_sec)
        bin_ends = bins.setdefault(bin_index, {})
        bin_ends[end] = bin_ends.get(end, 0.0) + dt

        sec = int(sample.game_sec)
        acc = seconds.setdefault(sec, {"xs": [], "period": sample.period, "ends": {}})
        acc["xs"].append(sample.target_x_in)
        acc["ends"][end] = acc["ends"].get(end, 0.0) + dt

    result.timeline = [
        {
            "t0": index * cfg.bin_sec,
            "t1": (index + 1) * cfg.bin_sec,
            "observed_sec": round(sum(ends.values()), 2),
            **{k: round(ends.get(k, 0.0), 2) for k in (END_HOME, END_NEUTRAL, END_AWAY)},
        }
        for index, ends in sorted(bins.items())
    ]
    result.series_1hz = [
        {
            "t": sec,
            "period": acc["period"],
            "x_in": round(statistics.median(acc["xs"]), 1),
            "end": max(acc["ends"].items(), key=lambda kv: kv[1])[0],
        }
        for sec, acc in sorted(seconds.items())
    ]
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _format_pct(frac: float) -> str:
    return f"{100.0 * frac:5.1f}%"


def print_summary(result: ZoneTimeResult) -> None:
    game = result.game
    data = result.to_dict()
    print(
        f"game {game.game_id}  {game.away_abbrev} @ {game.home_abbrev}  "
        f"(samples {data['n_samples']}, observed {data['observed_sec'] / 60.0:.1f} min "
        f"of {data['clock_total_sec'] / 60.0:.0f} min clock, "
        f"coverage {100.0 * data['coverage_frac']:.0f}%)"
    )
    for team, abbrev in (("home", game.home_abbrev), ("away", game.away_abbrev)):
        view = result.team_view(team)
        print(
            f"  {abbrev:>3} perspective: defensive {_format_pct(view['defensive_frac'])}  "
            f"neutral {_format_pct(view['neutral_frac'])}  "
            f"offensive {_format_pct(view['offensive_frac'])}"
        )
    for row in data["per_period"]:
        ends = row["end_sec"]
        total = max(row["observed_sec"], 1e-9)
        print(
            f"  P{row['period']}: {game.home_abbrev}-end {_format_pct(ends.get(END_HOME, 0.0) / total)}  "
            f"neutral {_format_pct(ends.get(END_NEUTRAL, 0.0) / total)}  "
            f"{game.away_abbrev}-end {_format_pct(ends.get(END_AWAY, 0.0) / total)}  "
            f"({row['observed_sec'] / 60.0:.1f} min observed)"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--season-start", type=int, default=None,
                        help="Defaults to the game id's leading year.")
    parser.add_argument("--base-directory", default=str(t_config.DEFAULT_BASE_DIRECTORY))
    parser.add_argument("--game-dir", default=None,
                        help="Processed game dir; defaults to identity/games/<game-id>.")
    parser.add_argument("--game-db", default=None,
                        help="OCR clock db; defaults to game_data.db next to the source video. "
                             "Pass 'none' to force the segment-span fallback clock.")
    parser.add_argument("--pbp", default=None, help="Play-by-play JSON override.")
    parser.add_argument("--thresholds", default=None,
                        help="Zone split x thresholds in inches, e.g. '900,1500'.")
    parser.add_argument("--bin-sec", type=float, default=30.0)
    parser.add_argument("--out-dir", default=None,
                        help="Output directory; defaults to <game-dir>/metrics.")
    parser.add_argument("--no-html", action="store_true")
    args = parser.parse_args(argv)

    season_start = args.season_start or season_start_from_game_id(args.game_id)
    game_dir = Path(args.game_dir) if args.game_dir else identity_game_dir(
        args.game_id, season_start, args.base_directory
    )
    pbp = load_play_by_play(
        args.game_id, season_start, args.base_directory,
        explicit_path=Path(args.pbp) if args.pbp else None,
    )
    game = GamePeriods.from_play_by_play(pbp)

    cfg = ZoneTimeConfig(
        thresholds=tuple(float(v) for v in args.thresholds.split(",")) if args.thresholds
        else DEFAULT_ZONE_THRESHOLDS,
        bin_sec=args.bin_sec,
    )
    if args.game_db == "none":
        game_db: Path | None = Path("__no_game_db__")  # nonexistent -> segment-span fallback
    else:
        game_db = Path(args.game_db) if args.game_db else None
    samples = load_game_samples(game_dir, game, game_db=game_db, cfg=cfg)
    result = compute_zone_time(samples, game, cfg)
    print_summary(result)

    out_dir = Path(args.out_dir) if args.out_dir else game_dir / METRICS_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    json_path = out_dir / "zone_time.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    print(f"wrote {json_path}")
    if not args.no_html:
        from deephockeyvision.metrics.zone_time_report import write_report

        html_path = out_dir / "zone_time.html"
        write_report(html_path, payload)
        print(f"wrote {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
