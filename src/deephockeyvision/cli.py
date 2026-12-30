"""One command for the public workflow.

Each subcommand runs an existing production entry point with its own options
unchanged, so there is still exactly one production path per input::

    python -m deephockeyvision clock    game.mp4 --db game_data.db --game-id 2026020352
    python -m deephockeyvision run      --game-id 2026020352 [--video game.mp4 --game-db game_data.db]
    python -m deephockeyvision status   --game-id 2026020352
    python -m deephockeyvision export   --game-id 2026020352 --out ./games
    python -m deephockeyvision validate ./games/2026020352/runs/<run_id>
    python -m deephockeyvision view     --game 2026020352 --season-start 2026

``run`` is ``tracking.production_game_run --run`` (every stage, in order,
fail-closed and resumable) and ``status`` its ``--status``; ``export`` writes
the portable bundle and ``validate`` checks one; ``view`` opens the production
viewer. ``<command> --help`` shows the full options of each.
"""

from __future__ import annotations

import sys

COMMANDS = {
    "run": ("deephockeyvision.tracking.production_game_run", ["--run"],
            "process a full game recording (every stage, resumable)"),
    "status": ("deephockeyvision.tracking.production_game_run", ["--status"],
               "show each stage's state for a game; runs nothing"),
    "clock": ("deephockeyvision.clock.runner", [], "read a recording's game clock into its game_data.db"),
    "export": ("deephockeyvision.bundle.export", [], "write a processed game as a portable bundle"),
    "validate": ("deephockeyvision.bundle.validate", [], "check a bundle as data only"),
    "dataset": ("deephockeyvision.bundle.dataset", [], "submit, review, find and download games locally"),
    "hub": ("deephockeyvision.bundle.hf_dataset", [], "submit, validate PRs, browse and download games on Hugging Face"),
    "nhl": ("deephockeyvision.bundle.nhl", [], "join NHL shifts and play-by-play to a local bundle"),
    "models": ("deephockeyvision.model_registry", [],
               "list, verify (--verify) or download (--download) the released models"),
    "view": ("deephockeyvision.visualization.game_track_viewer", [], "open the production viewer"),
    "check": ("deephockeyvision.selfcheck", [], "check this machine: device, tools, models, one pass of each model"),
}


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = ["usage: python -m deephockeyvision <command> [options]", "", "commands:"]
    lines += [f"  {name:<{width}}  {help_}" for name, (_m, _a, help_) in COMMANDS.items()]
    lines += ["", "python -m deephockeyvision <command> --help shows a command's options."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import importlib

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        print(f"unknown command {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module, extra, _help = COMMANDS[name]
    entry = importlib.import_module(module).main
    return int(entry(rest + extra) or 0)
