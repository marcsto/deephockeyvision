"""Rehearse game submission, review and retrieval in a local directory.

No network access. The store is a trusted local workspace, not a shared
service. Only the declared bundle files are copied. The private review index
is separate from the portable game data.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from deephockeyvision.bundle.contribution import (
    check_files, check_game_id, check_teams, inspect_bundle,
)


def _open(store: Path, *, create: bool = False) -> sqlite3.Connection:
    index = store / "reviews.sqlite"
    if not create and not index.is_file():
        raise ValueError(f"no local dataset at {store}")
    store.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(index, timeout=30)
    db.row_factory = sqlite3.Row
    if create:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS submissions (
                sha TEXT PRIMARY KEY, game TEXT NOT NULL, run TEXT NOT NULL COLLATE NOCASE,
                payload TEXT NOT NULL, receipt TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', preferred INTEGER NOT NULL DEFAULT 0,
                reason TEXT, contributor TEXT, UNIQUE(game, run)
            );
            CREATE UNIQUE INDEX IF NOT EXISTS preferred_game
                ON submissions(game) WHERE preferred = 1;
        """)
        if "contributor" not in {r["name"] for r in db.execute("PRAGMA table_info(submissions)")}:
            db.execute("ALTER TABLE submissions ADD COLUMN contributor TEXT")
    return db


def _copy(source: Path, dest: Path) -> None:
    files = check_files(source)
    dest.mkdir()
    for name in files:
        shutil.copyfile(source / name, dest / name)


def _snapshot(store: Path, sha: str) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("expected the full manifest SHA-256")
    return store / "objects" / sha


def _credit(row) -> dict:
    handle = row["contributor"] if "contributor" in row.keys() else None
    return {"contributor": handle, "attribution": "self_declared" if handle else None}


def submit(store: Path, bundle: Path, *, contributor: str | None = None) -> dict:
    """Stage a verified snapshot. Re-exporting identical data is a duplicate."""
    if contributor is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", contributor):
        raise ValueError("use a public handle of up to 64 letters, numbers, underscores or hyphens")
    check_files(bundle)
    store.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=store) as tmp:
        staged = Path(tmp) / "run"
        _copy(bundle, staged)
        receipt = inspect_bundle(staged)
        sha, game, run = (receipt[k] for k in ("sha256", "game_id", "run_id"))
        dest = _snapshot(store, sha)
        dest.parent.mkdir(exist_ok=True)
        with closing(_open(store, create=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for existing in db.execute("SELECT * FROM submissions WHERE game=?", (game,)):
                if existing["run"].lower() == run.lower():
                    raise ValueError(f"duplicate run ID: {game}/{run}")
                if existing["status"] == "rejected":
                    continue
                if existing["payload"] == receipt["payload_sha256"]:
                    raise ValueError(f"duplicate payload of {game}/{existing['run']}")
                other = json.loads(existing["receipt"])
                if (other["away"], other["home"]) != (receipt["away"], receipt["home"]):
                    raise ValueError("teams conflict with a previous submission for this game")
            db.execute("INSERT INTO submissions(sha,game,run,payload,receipt,contributor) VALUES(?,?,?,?,?,?)",
                       (sha, game, run, receipt["payload_sha256"], json.dumps(receipt), contributor))
            if dest.exists():
                # A process can stop after the rename but before SQLite commits.
                if inspect_bundle(dest) != receipt:
                    raise ValueError("existing snapshot differs from this submission")
            else:
                staged.rename(dest)
    return {**receipt, "status": "pending", **_credit({"contributor": contributor})}


def review(store: Path, sha: str, *, decision: str | None = None,
           reason: str = "", prefer: bool = False) -> dict:
    """Preview a specific snapshot or record a decision on its exact bytes."""
    source = _snapshot(store, sha)
    if decision not in (None, "accepted", "rejected") or (prefer and decision != "accepted"):
        raise ValueError("--prefer requires --accept")
    if decision and not reason.strip():
        raise ValueError("give a review --reason")
    with closing(_open(store)) as db, db:
        row = db.execute("SELECT * FROM submissions WHERE sha=?", (sha,)).fetchone()
        if not row:
            raise ValueError("unknown submission")
        receipt = json.loads(row["receipt"])
        if decision != "rejected" and inspect_bundle(source) != receipt:
            raise ValueError("snapshot has changed since submission")
        if not decision:
            return {**receipt, **_credit(row), "status": row["status"], "preferred": bool(row["preferred"]),
                    "reason": row["reason"]}
        db.execute("BEGIN IMMEDIATE")
        game = row["game"]
        if prefer:
            db.execute("UPDATE submissions SET preferred=0 WHERE game=?", (game,))
        preferred = decision == "accepted" and not db.execute(
            "SELECT 1 FROM submissions WHERE game=? AND preferred=1", (game,)).fetchone()
        updated = db.execute("""UPDATE submissions SET status=?, preferred=?, reason=?
                                WHERE sha=? AND status='pending'""", (decision, preferred, reason, sha))
        if not updated.rowcount:
            raise ValueError("submission has already been reviewed")
        return {**receipt, **_credit(row), "status": decision, "preferred": preferred, "reason": reason}


def catalog(store: Path, *, schedule: Path | None = None, team: str | None = None,
            season: str | None = None, status: str | None = None) -> list[dict]:
    """One row per game. Only a supplied schedule can establish missing games."""
    games = {}
    if schedule:
        with schedule.open(encoding="utf-8-sig", newline="") as fh:
            rows = csv.DictReader(fh)
            if not {"game_id", "away", "home"}.issubset(rows.fieldnames or ()):
                raise ValueError("schedule needs game_id,away,home columns")
            for row in rows:
                game = check_game_id(row["game_id"])
                check_teams(row["away"], row["home"])
                if game in games:
                    raise ValueError(f"duplicate schedule game {game}")
                games[game] = {"game_id": game, "away": row["away"], "home": row["home"],
                               "status": "missing", "runs": []}
    if not schedule or (store / "reviews.sqlite").exists():
        with closing(_open(store)) as db:
            for row in db.execute("SELECT * FROM submissions WHERE status!='rejected' ORDER BY game,run"):
                r = json.loads(row["receipt"])
                game = games.setdefault(row["game"], {
                    "game_id": row["game"], "away": r["away"], "home": r["home"],
                    "status": "pending", "runs": []})
                if (game["away"], game["home"]) != (r["away"], r["home"]):
                    raise ValueError(f"schedule teams conflict for {row['game']}")
                game["runs"].append({**_credit(row), "run_id": row["run"], "status": row["status"],
                                     "sha256": row["sha"], "preferred": bool(row["preferred"])})
                if row["preferred"]:
                    game.update(**_credit(row), status="available", preferred_run=row["run"], coverage=r["coverage"],
                                reason=row["reason"])
                elif game["status"] == "missing":
                    game["status"] = "pending"
    return [g for gid, g in sorted(games.items())
            if (not season or gid[:4] == season)
            and (not team or team.upper() in (g["away"], g["home"]))
            and (not status or g["status"] == status)]


def download(store: Path, game_id: str, out: Path, *, run_id: str | None = None) -> Path:
    """Materialize one accepted run, verifying the copy before it becomes visible."""
    check_game_id(game_id)
    with closing(_open(store)) as db:
        row = db.execute("""SELECT * FROM submissions WHERE game=? AND status='accepted'
                            AND ((? IS NULL AND preferred=1) OR run=?)""",
                         (game_id, run_id, run_id)).fetchone()
    if not row:
        raise ValueError("no accepted run for that selection")
    source = _snapshot(store, row["sha"])
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / "run"
        _copy(source, staged)
        receipt = inspect_bundle(staged)
        if receipt != json.loads(row["receipt"]) or receipt["sha256"] != row["sha"]:
            raise ValueError("download differs from the reviewed snapshot")
        dest = out / game_id / "runs" / receipt["run_id"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise ValueError(f"destination already exists: {dest}")
        if _credit(row)["contributor"]:
            credit = dest.parent.parent / "credits" / (receipt["run_id"] + ".json")
            credit.parent.mkdir(exist_ok=True)
            metadata = {**_credit(row), "game_id": game_id, "run_id": receipt["run_id"], "sha256": row["sha"]}
            temp = Path(tmp) / "credit.json"
            temp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            temp.replace(credit)
        staged.rename(dest)
        return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--store", type=Path, required=True, help="local review workspace")
    send = commands.add_parser("submit", parents=[common], help="stage a game locally for review")
    send.add_argument("--contributor", default=os.environ.get("DEEPHOCKEYVISION_CONTRIBUTOR") or None,
                      help="optional public handle, defaults to DEEPHOCKEYVISION_CONTRIBUTOR")
    source = send.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path, help="exported run containing manifest.json")
    source.add_argument("--game-id", type=check_game_id, help="export a processed game before staging")
    check = commands.add_parser("review", parents=[common], help="inspect or decide on one submission")
    check.add_argument("--sha256", required=True, help="manifest digest from submit or catalog")
    choice = check.add_mutually_exclusive_group()
    choice.add_argument("--accept", dest="decision", action="store_const", const="accepted")
    choice.add_argument("--reject", dest="decision", action="store_const", const="rejected")
    check.add_argument("--reason", default="", help="required for a decision")
    check.add_argument("--prefer", action="store_true", help="make this the default when accepting a new run")
    listing = commands.add_parser("catalog", parents=[common], help="find games and pending submissions")
    listing.add_argument("--schedule", type=Path, help="CSV with game_id,away,home to include missing games")
    listing.add_argument("--season", help="season start year")
    listing.add_argument("--team", help="team abbreviation")
    listing.add_argument("--status", choices=["missing", "pending", "available"])
    listing.add_argument("--json", action="store_true", help="include run IDs, coverage and review details")
    get = commands.add_parser("download", parents=[common], help="copy a reviewed run to a viewer folder")
    get.add_argument("--game-id", required=True, type=check_game_id)
    get.add_argument("--run-id", help="specific accepted run (default: preferred)")
    get.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "submit":
            if args.bundle:
                result = submit(args.store, args.bundle, contributor=args.contributor)
            else:
                from deephockeyvision.bundle.export import export_game

                with TemporaryDirectory() as tmp:
                    result = submit(args.store, export_game(args.game_id, Path(tmp)), contributor=args.contributor)
        elif args.action == "review":
            result = review(args.store, args.sha256, decision=args.decision,
                            reason=args.reason, prefer=args.prefer)
        elif args.action == "catalog":
            result = catalog(args.store, schedule=args.schedule, team=args.team,
                             season=args.season, status=args.status)
            if not args.json:
                print("GAME        MATCHUP    STATUS     PREFERRED RUN   CONTRIBUTOR")
                for game in result:
                    teams = f"{game['away']} @ {game['home']}"
                    print(f"{game['game_id']}  {teams:<10} {game['status']:<10} {game.get('preferred_run', '-'):<15}"
                          f" {game.get('contributor') or '-'}")
                    for run in game["runs"]:
                        if run["status"] == "pending":
                            print(f"  pending {run['run_id']}  {run['sha256']}")
                return 0
        else:
            print(download(args.store, args.game_id, args.out, run_id=args.run_id))
            return 0
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, sqlite3.Error, csv.Error) as exc:
        print(f"[dataset] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
