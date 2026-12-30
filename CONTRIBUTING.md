# Contributing

Thank you for helping improve DeepHockeyVision and grow the open NHL tracking
dataset.

## Contributing Code

This repository is published from the project's development repository: changes
made there are exported here as ordinary commits, and pull requests merged here
are imported back into it, keeping the contributor as the commit author.

- Open an issue or pull request as usual.
- Keep each pull request focused on a single change, with tests where the
  change is testable without game video (`pytest` runs the CPU-only test suite).
- Verify your local installation with `deephockeyvision check` before testing
  pipeline changes.
- Outputs must stay reproducible: any change that alters numerical outputs
  should state that explicitly in the pull request description and explain why.
- Never commit video files, model binaries, credentials, or raw NHL API dumps.

By contributing code, you agree that your contribution is licensed under the
Apache License 2.0 (see `LICENSE` and `NOTICE`).

## Contributing Processed Games

You do not need to write code to contribute to the project. If you have a local
NHL broadcast recording and a GPU (or Apple Silicon Mac), you can process a
game and submit the video-free Parquet bundle (`~18–25 MB`, CC BY 4.0) to the
community dataset on Hugging Face (`marcsto/deephockeyvision-games`).

Contributors are solely responsible for ensuring that submitted game bundles
are generated from lawfully obtained recordings and contain no raw video or
private files. By submitting a game bundle, you license the processed data
under CC BY 4.0. DeepHockeyVision is an independent open-source project and is
not affiliated with or endorsed by the NHL or NHLPA.

See [`docs/contributing-games.md`](docs/contributing-games.md) for the full
walkthrough, and check the [Dataset Explorer](https://www.deephockey.com/dataset/)
to see which teams and games need coverage.
