"""Join NHL feeds locally. Never change a contributed game or the review workspace."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from deephockeyvision.bundle.contribution import check_game_id, inspect_bundle
from deephockeyvision.fetching.nhl_game_inputs import PLAY_BY_PLAY_URL, SHIFTS_URL
from deephockeyvision.identity.shift_charts import SHIFT_TYPE_CODE, ShiftChart, parse_mmss


def _fetch(url: str, path: Path | None) -> bytes:
    if path is not None:
        return path.read_bytes()
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.content


def _feeds(game, roster, shifts, pbp):
    if str(pbp.get("id")) != game or not pbp.get("plays"):
        raise ValueError("wrong game or missing NHL play-by-play")
    for side in ("home", "away"):
        if pbp[side + "Team"]["abbrev"] != roster["teams"][side]["abbrev"]:
            raise ValueError("NHL teams do not match this bundle")
    rows = shifts.get("data") or []
    if not rows:
        raise ValueError("NHL returned no shifts. Retry later or supply a saved NHL response with --shifts.")
    if shifts.get("total", len(rows)) != len(rows):
        raise ValueError("incomplete NHL shift chart")
    if any(str(r.get("gameId")) != game for r in rows if r.get("typeCode") == SHIFT_TYPE_CODE):
        raise ValueError("shift chart belongs to a different game")
    chart = ShiftChart.from_payload(shifts, game_id=game)
    if not chart.shifts or chart.counts.get("dropped_bad_times"):
        raise ValueError("missing or malformed NHL shift intervals")
    return chart


def _play_rows(plays, chart, starts, camera, shots):
    # The game clock can stop or repeat. Keep gaps and ambiguous times unaligned.
    by_period = defaultdict(list)
    for row in camera:
        if row["game_time_sec"] is not None:
            by_period[row["period"]].append((row["game_time_sec"], row["video_time_sec"],
                                            row["segment"], row["frame_index"]))
    for samples in by_period.values():
        samples.sort()
    shot_by_id = {r["event_id"]: r for r in shots if r["covered"]}
    for play in plays:
        number = int(play["periodDescriptor"]["number"])
        elapsed = parse_mmss(play["timeInPeriod"])
        game_sec = starts[number] + elapsed if number in starts else None
        event_id = int(play["eventId"])
        shot = shot_by_id.get(event_id)
        seg = video = frame = error = None
        method = "unmatched"
        if shot and shot["period"] == number and shot["type"] == play["typeDescKey"]:
            video, seg, method = shot["video_time_sec"], shot["segment"], "shot"
        elif game_sec is not None:
            samples = by_period[number]
            lo = bisect_left(samples, (game_sec - 0.5,))
            hi = bisect_right(samples, (game_sec + 0.5, float("inf")))
            near = samples[lo:hi]
            if near:
                method = "ambiguous"
                if (len({p[2] for p in near}) == 1
                        and max(p[1] for p in near) - min(p[1] for p in near) <= 1.1):
                    actual, video, seg, frame = min(near, key=lambda p: abs(p[0] - game_sec))
                    error, method = actual - game_sec, "clock"
        yield dict(event_id=event_id, event_type=play["typeDescKey"], period=number,
                   elapsed_sec=elapsed, game_time_sec=game_sec, segment=seg, frame_index=frame,
                   video_time_sec=video, alignment=method, clock_error_sec=error,
                   on_ice_player_ids=sorted(chart.player_ids_on_ice(number, elapsed)),
                   details_json=json.dumps(play.get("details") or {}, sort_keys=True))


def join(run: Path, out: Path, *, shifts: Path | None = None, play_by_play: Path | None = None) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    run, out = run.resolve(), out.resolve()
    if out.is_relative_to(run) or out.exists():
        raise ValueError("choose a new output directory outside the bundle")
    receipt = inspect_bundle(run)
    game = check_game_id(receipt["game_id"])
    roster = json.loads((run / "roster.json").read_bytes())
    starts = {r["period"]: r["start_game_time_sec"] for r in roster["periods"]}
    raw = {"shifts": _fetch(SHIFTS_URL.format(game_id=game), shifts),
           "play_by_play": _fetch(PLAY_BY_PLAY_URL.format(game_id=game), play_by_play)}
    pbp = json.loads(raw["play_by_play"])
    chart = _feeds(game, roster, json.loads(raw["shifts"]), pbp)
    camera = pq.ParquetFile(run / "camera.parquet").read(
        columns=["period", "game_time_sec", "video_time_sec", "segment", "frame_index"])
    shots = run / "shots.parquet"
    plays = list(_play_rows(pbp["plays"], chart, starts, camera.to_pylist(),
                            pq.ParquetFile(shots).read().to_pylist() if shots.exists() else []))
    play_schema = pa.schema(dict(event_id=pa.int64(), event_type=pa.string(), period=pa.int16(),
                                 elapsed_sec=pa.float64(), game_time_sec=pa.float64(), segment=pa.int16(),
                                 frame_index=pa.int32(), video_time_sec=pa.float64(), alignment=pa.string(),
                                 clock_error_sec=pa.float64(), on_ice_player_ids=pa.list_(pa.int64()),
                                 details_json=pa.string()))
    # Preserve all player rows, including officials and gaps. A shared endpoint
    # between two shifts for the same player does not identify a unique shift.
    players = pq.ParquetFile(run / "players.parquet").read()
    intervals = defaultdict(list)
    shift_rows = []
    for i, s in enumerate(chart.shifts):
        intervals[s.period, s.player_id].append((s.start_sec, s.end_sec, i))
        shift_rows.append(dict(shift_id=i, player_id=s.player_id, team_id=s.team_id, period=s.period,
                               shift_number=s.shift_number, start_sec=s.start_sec, end_sec=s.end_sec))
    def match(period, pid, t):
        if t is None or period not in starts or pid is None:
            return None
        elapsed = t - starts[period]
        hits = [idx for a, b, idx in intervals.get((period, pid), ()) if a <= elapsed <= b]
        return hits[0] if len(hits) == 1 else None

    ids = [match(*r) for r in zip(*(players[k].to_pylist() for k in ("period", "player_id", "game_time_sec")))]
    players = players.append_column("shift_id", pa.array(ids, type=pa.int64()))
    report = dict(game_id=game, bundle_sha256=receipt["sha256"], run_id=receipt["run_id"],
                  joined_utc=datetime.now(timezone.utc).isoformat(), shifts=len(shift_rows),
                  plays=len(plays), aligned_plays=sum(p["video_time_sec"] is not None for p in plays),
                  player_rows=len(ids), matched_player_rows=len(ids) - ids.count(None),
                  feeds={k: {"sha256": hashlib.sha256(b).hexdigest(), "source": "saved" if saved else "nhl"}
                         for (k, b), saved in zip(raw.items(), (shifts, play_by_play))})
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "joined"
        stage.mkdir()
        for key, data in raw.items():
            (stage / f"{key}.json").write_bytes(data)
        for name, table in (("players_with_shifts", players), ("shifts", pa.Table.from_pylist(shift_rows)),
                            ("plays", pa.Table.from_pylist(plays, schema=play_schema))):
            pq.write_table(table, stage / f"{name}.parquet", compression="zstd")
        (stage / "join.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(out)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, help="exported run containing manifest.json")
    parser.add_argument("--out", required=True, type=Path, help="new local directory outside the run")
    parser.add_argument("--shifts", type=Path, help="use saved NHL shift JSON instead of downloading")
    parser.add_argument("--play-by-play", type=Path, help="use saved NHL play-by-play JSON instead of downloading")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(join(args.bundle, args.out, shifts=args.shifts, play_by_play=args.play_by_play), indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, requests.RequestException) as exc:
        print(f"[nhl] {exc}", file=sys.stderr)
        return 1
