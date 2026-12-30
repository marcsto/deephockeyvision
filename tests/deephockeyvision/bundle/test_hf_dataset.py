"""Unit tests for the Hugging Face community game dataset adapter (offline mocked HF API)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from deephockeyvision.bundle import coords, hf_dataset, schema
from deephockeyvision.bundle.validate import _sha256


def _arrow_table(columns: dict, rows: list[dict]) -> pa.Table:
    fields = [pa.field(name, pa.string() if kind == "string" else getattr(pa, kind)())
              for name, kind in columns.items()]
    return pa.table({f.name: pa.array([r.get(f.name) for r in rows], f.type) for f in fields})


def _make_bundle(root: Path, *, game_id: str = "2026020573", run_id: str = "r1",
                 away: str = "MTL", home: str = "MIN", camera_valid: bool = True) -> Path:
    run = root / game_id / "runs" / run_id
    run.mkdir(parents=True)
    h_in = np.array([[0.5, 0.0, 10.0], [0.0, 0.5, 20.0], [0.0, 0.0, 1.0]])
    h_ft = coords.image_from_rink_feet(h_in)
    time = {"period": 1, "game_time_sec": 1.0, "period_clock_remaining_sec": 1199.0}

    cam = [{"segment": 0, "frame_index": fi, "video_time_sec": fi / 60.0, **time,
            "valid": camera_valid, "valid_before_smoothing": camera_valid,
            "interpolated": False, "smoothed": True, "fov_deg": 20.0, "roll_deg": 0.0,
            "camera_x_ft": 0.0, "camera_y_ft": -80.0, "camera_z_ft": 40.0,
            "target_x_ft": 0.0, "target_y_ft": 0.0,
            **{f"h{i}{j}": float(h_ft[i, j]) for i in range(3) for j in range(3)}} for fi in (100, 104)]
    players = [{"segment": 0, "frame_index": fi, "video_time_sec": fi / 60.0, **time, "track_uid": 1,
                "team_side": "home", "player_id": 8470000, "x_ft": 10.0, "y_ft": -5.0,
                "vx_ft_s": 1.0, "vy_ft_s": 0.0, "speed_ft_s": 1.0, "position_sd_ft": 0.5,
                "interpolated": False, "ambiguous": False, "at_frame_edge": False,
                "bbox_x0": 100.0, "bbox_y0": 50.0, "bbox_x1": 120.0, "bbox_y1": 110.0} for fi in (100, 104)]
    tracks = [{"track_uid": 1, "segment": 0, "track_id": 1, "start_frame": 100, "end_frame": 104,
               "role": "player", "team_side": "home", "player_id": 8470000, "name": "Example",
               "sweater": 14, "is_goalie": False, "identity_confidence": 0.9}]
    puck = [{"segment": 0, "frame_index": 100, "video_time_sec": 100 / 60.0, **time, "state": "tracked",
             "x_ft": 0.0, "y_ft": 0.0, "z_ft": 1.5, "position_sd_ft": 0.5, "detector_score": 0.7}]
    ownership = [{"segment": 0, "frame_index": 100, "video_time_sec": 100 / 60.0, **time,
                  "non_broadcast": False, "control_head": True,
                  "owner_entity_id": "8470000", "owner_player_id": 8470000, "owner_prob": 0.9,
                  "control_entity_id": "8470000", "control_player_id": 8470000, "control_prob": 0.85,
                  "turnover_prob": 0.05}]
    clock = [{"video_time_sec": 100 / 60.0, **time}]

    row_counts: dict[str, int] = {}
    table_data = {
        "camera": cam, "players": players, "tracks": tracks, "puck": puck,
        "ownership": ownership, "passes": [], "shots": [], "events": [],
    }
    for name, rows in table_data.items():
        tbl = _arrow_table(schema.COLUMNS[name], rows)
        pq.write_table(tbl, run / f"{name}.parquet")
        row_counts[f"{name}.parquet"] = tbl.num_rows
    clk_tbl = _arrow_table(schema.CLOCK_COLUMNS, clock)
    pq.write_table(clk_tbl, run / "clock.parquet")
    row_counts["clock.parquet"] = clk_tbl.num_rows

    roster = {
        "game_id": game_id,
        "teams": {"home": {"abbrev": home}, "away": {"abbrev": away}},
        "players": [{"player_id": 8470000, "name": "Example", "sweater": 14, "position": "C",
                     "team_side": "home", "team_abbrev": home, "is_goalie": False}],
        "periods": [{"period": 1, "type": "REG", "start_game_time_sec": 0.0, "length_sec": 1200.0,
                     "home_attacks": "+x", "away_attacks": "-x"}],
    }
    segments = [{"segment": 0, "period": 1, "video_span_sec": [1.6, 1.8],
                 "game_clock_elapsed_span_sec": [1.0, 1.2], "processed_frames": 2, "frame_stride": 4}]
    metrics = {"products": []}
    for name, doc, count in (("roster.json", roster, 1), ("segments.json", segments, 1), ("metrics.json", metrics, 0)):
        (run / name).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        row_counts[name] = count

    files_entry = {
        name: {"bytes": (run / name).stat().st_size, "sha256": _sha256(run / name), "rows": row_counts[name]}
        for name in sorted(schema.bundle_files(schema.SCHEMA_VERSION) - {"manifest.json"})
    }
    sha = "a" * 64
    model_ref = {"name": "M", "version": "1.0.0", "file": "m.pt", "sha256": sha}
    stage_rec = {"state": "local", "stage_version": "1.0.0", "release": None,
                 "software": {"source_sha256": sha, "git_head": None}}
    manifest = {
        "schema_version": schema.SCHEMA_VERSION,
        "game_id": game_id,
        "run_id": run_id,
        "status": "complete",
        "license": "CC-BY-4.0",
        "exporter": {"source_sha256": sha, "git_head": None},
        "stages": {s: stage_rec for s in ("identity", "camera", "tracks", "puck", "entity_puck", "products")},
        "input": {"fps": 60.0, "processing_frame_size": [1280, 720], "frame_stride": 4},
        "components": {
            "camera": {"model": model_ref},
            "players": {"identity_model": model_ref, "number_model": model_ref,
                        "role_model": model_ref, "position_model": model_ref},
            "puck": {"model": model_ref},
        },
        "coverage": {
            "segments": 1, "camera_frames": 2, "camera_valid_frames": 2 if camera_valid else 0,
            "camera_valid_share": 1.0 if camera_valid else 0.0,
            "player_rows": 2, "tracks": 1, "puck_tracked_frames": 1, "puck_coasted_frames": 0,
            "puck_inferred_frames": 0, "puck_height_frames": 1, "ownership_rows": 1,
            "passes": 0, "shots": 0, "shots_covered": 0, "pre_shot_passes": 0,
        },
        "warnings": [],
        "files": files_entry,
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return run


class _FakeHfApi:
    """In-memory Hugging Face Dataset mock supporting PRs, merges, commits, and downloads."""

    def __init__(self, root: Path, author: str = "contributor1") -> None:
        self.root = root
        self.author = author
        self.main_files: dict[str, bytes] = {}
        self.prs: dict[int, dict] = {}
        self.comments: dict[int, list[str]] = {}
        self.next_pr = 1

    def whoami(self) -> dict:
        return {"name": self.author}

    def create_repo(self, repo_id: str, repo_type: str, private: bool = True, exist_ok: bool = True) -> str:
        return f"https://huggingface.co/datasets/{repo_id}"

    def list_repo_files(self, repo_id: str, repo_type: str = "dataset", revision: str = "main") -> list[str]:
        if revision == "main":
            return sorted(self.main_files)
        m = revision.removeprefix("refs/pr/")
        pr = self.prs[int(m)]
        merged = {**self.main_files, **pr["files"]}
        for d in pr.get("deleted", ()):
            merged.pop(d, None)
        return sorted(merged)

    def read_json(self, repo_id: str, filename: str, revision: str = "main") -> dict | None:
        raw = self.main_files.get(filename)
        return None if raw is None else json.loads(raw.decode("utf-8"))

    def create_commit(self, repo_id: str, repo_type: str, operations: list, commit_message: str) -> None:
        for op in operations:
            data = op.path_or_fileobj
            if isinstance(data, (str, Path)):
                data = Path(data).read_bytes()
            self.main_files[op.path_in_repo] = data

    def upload_folder(self, *, folder_path: str, path_in_repo: str, repo_id: str, repo_type: str,
                      allow_patterns: list[str], commit_message: str, commit_description: str, create_pr: bool):
        files = {}
        base = Path(folder_path)
        for name in allow_patterns:
            p = base / name
            if p.is_file():
                files[f"{path_in_repo}/{name}"] = p.read_bytes()
        num = self.next_pr
        self.next_pr += 1
        self.prs[num] = {"author": self.author, "status": "open", "files": files, "diff": ""}
        return SimpleNamespace(
            pr_url=f"https://huggingface.co/datasets/{repo_id}/discussions/{num}",
            commit_url=f"https://huggingface.co/datasets/{repo_id}/commit/abc{num}",
        )

    def get_discussion_details(self, repo_id: str, discussion_num: int, repo_type: str = "dataset"):
        pr = self.prs[discussion_num]
        return SimpleNamespace(author=pr["author"], status=pr["status"], diff=pr.get("diff", ""))

    def get_repo_discussions(self, repo_id: str, repo_type: str = "dataset",
                             discussion_type: str = "pull_request", discussion_status: str = "open"):
        return [SimpleNamespace(num=n) for n, p in self.prs.items() if p["status"] == discussion_status]

    def merge_pull_request(self, repo_id: str, discussion_num: int, repo_type: str = "dataset", comment: str = ""):
        pr = self.prs[discussion_num]
        self.main_files.update(pr["files"])
        pr["status"] = "merged"

    def comment_discussion(self, repo_id: str, discussion_num: int, comment: str, repo_type: str = "dataset"):
        self.comments.setdefault(discussion_num, []).append(comment)

    def download_pr_files(self, repo_id: str, pr_num: int, run_prefix: str, dest: Path) -> None:
        pr = self.prs[pr_num]
        for rel, data in pr["files"].items():
            if rel.startswith(run_prefix + "/"):
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)

    def download_run_files(self, repo_id: str, run_prefix: str, dest: Path) -> None:
        for rel, data in self.main_files.items():
            if rel.startswith(run_prefix + "/"):
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)


def test_hf_submit_automerge_verify_and_download_roundtrip(tmp_path: Path) -> None:
    api = _FakeHfApi(tmp_path, author="alice")
    repo = "example/nhl-games"
    hf_dataset.init_repo(repo, private=True, api=api)

    run_dir = _make_bundle(tmp_path / "src")
    sub = hf_dataset.submit(repo, run_dir, api=api)
    assert sub["pr_num"] == 1
    assert sub["contributor"] == "alice"

    # Stage-1 auto-merge makes the game immediately available as unverified
    val = hf_dataset.validate_pr(repo, 1, auto_merge=True, api=api)
    assert val["valid"] is True and val["merged"] is True and val["author"] == "alice"

    games = hf_dataset.fetch_catalog(repo, api=api)
    assert len(games) == 1
    assert games[0]["verification_status"] == "unverified"
    assert games[0]["preferred_contributor"] == "alice"

    # Default download refuses unverified unless --allow-unverified is passed
    with pytest.raises(ValueError, match="allow-unverified"):
        hf_dataset.download(repo, "2026020573", tmp_path / "dl_blocked", api=api)
    dl_unver = hf_dataset.download(repo, "2026020573", tmp_path / "dl_ok", allow_unverified=True, api=api)
    assert (dl_unver / "manifest.json").is_file()

    # Stage-2 verification publishes neutral aggregate metrics and upgrades game to verified
    sha = sub["receipt"]["sha256"]
    hf_dataset.publish_verification(
        repo,
        {
            sha: {
                "status": "verified",
                "goals_checked": 5,
                "goals_total": 6,
                "metrics": {
                    "overall_accuracy_pct": 89.2,
                    "player_pos_median_err_ft": 0.54,
                    "player_pos_within_2ft_pct": 93.1,
                    "player_id_accuracy_pct": 87.0,
                    "puck_within_4ft_pct": 86.5,
                },
            }
        },
        api=api,
    )
    cat = api.read_json(repo, hf_dataset.CATALOG_FILE)
    assert cat["games"]["2026020573"]["verification_status"] == "verified"
    assert cat["contributors"] == [
        {"handle": "alice", "verified_games": 1, "games": 1, "runs": 1, "avg_accuracy_pct": 89.2}
    ]
    # Now default download succeeds without --allow-unverified
    dl_ver = hf_dataset.download(repo, "2026020573", tmp_path / "dl_ver", api=api)
    assert (dl_ver / "players.parquet").is_file()


def test_stage1_pr_validator_rejects_disallowed_paths_and_low_camera_coverage(tmp_path: Path) -> None:
    api = _FakeHfApi(tmp_path, author="mallory")
    repo = "example/nhl-games"
    hf_dataset.init_repo(repo, private=True, api=api)

    # Low camera valid share fails locally at submit
    bad_cam = _make_bundle(tmp_path / "bad_cam", camera_valid=False)
    with pytest.raises(ValueError, match="camera_valid_share"):
        hf_dataset.submit(repo, bad_cam, api=api)

    # Malicious PR attempting to overwrite catalog.json or inject a script is rejected
    api.prs[99] = {
        "author": "mallory",
        "status": "open",
        "files": {"catalog.json": b"{}", "games/2026020573/runs/r1/evil.py": b"print(1)"},
        "diff": "--- a/catalog.json\n+++ b/catalog.json\n",
    }
    res = hf_dataset.validate_pr(repo, 99, auto_merge=True, api=api)
    assert res["valid"] is False and res["merged"] is False
    assert any("modifies or deletes" in p or "disallowed path" in p for p in res["problems"])


def test_schema_doc_covers_all_tables_columns_and_json_files() -> None:
    doc = hf_dataset.schema_doc_text()
    readme = hf_dataset.dataset_readme_text()

    assert schema.SCHEMA_VERSION in doc
    assert schema.SCHEMA_VERSION in readme
    assert hf_dataset.SCHEMA_DOC_FILE in readme
    assert hf_dataset.DATASET_ATTRIBUTION in readme
    assert hf_dataset.DATASET_ATTRIBUTION in doc
    assert hf_dataset.METRICS_URL in readme
    assert hf_dataset.REPLAY_STUDIO_URL in readme
    assert hf_dataset.MODELS_REPO_URL in readme
    assert "@dataset{" in readme

    for name in (*schema.JSON_FILES, *schema.PARQUET_FILES, hf_dataset.CATALOG_FILE, hf_dataset.VERIFICATION_FILE):
        assert f"`{name}`" in doc, f"{name} missing from SCHEMA.md"
        assert f"`{name}`" in readme, f"{name} missing from dataset README.md"

    all_tables = {**schema.COLUMNS, "clock": schema.CLOCK_COLUMNS}
    for table_name, cols in all_tables.items():
        heading = f"`{table_name}.parquet`"
        start = doc.index(f"### ")  # sanity
        assert start >= 0
        # Locate the section heading for this table
        marker = f". `{table_name}.parquet`"
        idx = doc.index(marker)
        next_idx = doc.find("\n### ", idx + len(marker))
        section = doc[idx:] if next_idx == -1 else doc[idx:next_idx]
        for col in cols:
            assert f"`{col}`" in section, f"column {table_name}.{col} missing from SCHEMA.md section"


def test_init_repo_seeds_docs_and_catalog_attribution(tmp_path: Path) -> None:
    api = _FakeHfApi(tmp_path, author="alice")
    repo = "example/nhl-games"
    res = hf_dataset.init_repo(repo, private=True, api=api)
    assert res["seeded_files"] == 4
    assert {"README.md", "SCHEMA.md", "catalog.json", "verification.json"} <= set(api.main_files)
    readme = api.main_files["README.md"].decode("utf-8")
    assert repo in readme
    assert "<org>/<dataset>" not in readme
    assert "not affiliated with, endorsed by, or sponsored by" in readme
    assert "lawfully obtained recording" in readme
    cat = api.read_json(repo, hf_dataset.CATALOG_FILE)
    assert cat["license"] == hf_dataset.DATASET_LICENSE
    assert cat["homepage"] == hf_dataset.DATASET_HOMEPAGE
    assert cat["attribution"] == hf_dataset.DATASET_ATTRIBUTION


def test_append_merged_run_propagates_game_date_and_default_repo(tmp_path: Path) -> None:
    api = _FakeHfApi(tmp_path, author="alice")
    repo = "example/nhl-games"
    hf_dataset.init_repo(repo, private=True, api=api)
    run_dir = _make_bundle(tmp_path / "src")
    receipt = hf_dataset.inspect_bundle(run_dir)
    hf_dataset._append_merged_run_to_catalog(
        repo, receipt, contributor="alice", pr_num=1, game_date="2026-12-19", api=api
    )
    cat = api.read_json(repo, hf_dataset.CATALOG_FILE)
    assert cat["games"]["2026020573"]["game_date"] == "2026-12-19"
    assert cat["games"]["2026020573"]["runs"][0]["game_date"] == "2026-12-19"
    assert hf_dataset._resolve_repo(None) == hf_dataset.DEFAULT_DATASET_REPO


def test_sync_docs_updates_card_schema_and_optional_catalog_metadata(tmp_path: Path) -> None:
    api = _FakeHfApi(tmp_path, author="alice")
    repo = "example/nhl-games"
    api.main_files["README.md"] = b"# Old stub\n"
    api.main_files["catalog.json"] = json.dumps({
        "catalog_version": "1.0.0",
        "repo_id": repo,
        "updated_utc": "2026-12-26T00:00:00+00:00",
        "games": {"2026020573": {"game_id": "2026020573", "season": "2026-27", "away": "MTL", "home": "MIN", "runs": []}},
        "contributors": [],
    }).encode("utf-8")
    api.main_files["verification.json"] = json.dumps({
        "verification_version": "1.0.0",
        "repo_id": repo,
        "updated_utc": "2026-12-26T00:00:00+00:00",
        "runs": {},
    }).encode("utf-8")

    r1 = hf_dataset.sync_docs(repo, api=api)
    assert r1["updated_files"] == ["README.md", "SCHEMA.md"]
    assert hf_dataset.DATASET_ATTRIBUTION.encode("utf-8") in api.main_files["README.md"]
    assert api.main_files["SCHEMA.md"].decode("utf-8") == hf_dataset.schema_doc_text()
    assert "attribution" not in api.read_json(repo, hf_dataset.CATALOG_FILE)

    r2 = hf_dataset.sync_docs(repo, refresh_catalog=True, api=api)
    assert r2["updated_files"] == ["README.md", "SCHEMA.md", "catalog.json"]
    cat = api.read_json(repo, hf_dataset.CATALOG_FILE)
    assert cat["license"] == hf_dataset.DATASET_LICENSE
    assert cat["homepage"] == hf_dataset.DATASET_HOMEPAGE
    assert cat["attribution"] == hf_dataset.DATASET_ATTRIBUTION
    assert "2026020573" in cat["games"]
