"""The released-model registry."""

import os
import subprocess
import sys

import pytest

from deephockeyvision import model_registry as reg


def test_the_release_verifies_in_this_checkout():
    root = reg.models_dir()
    if not root.is_dir() or not any(root.iterdir()):
        pytest.skip("model weights not installed (run `deephockeyvision models --download`)")
    assert reg.verify() == []


def test_every_release_name_is_unique_and_branded():
    names = [m.name for m in reg.RELEASED]
    assert len(set(names)) == len(names)
    assert all(n.startswith("DeepHockeyVision-") for n in names)
    files = [f for m in reg.RELEASED for f in m.files]
    assert len(set(files)) == len(files)


def test_paths_from_any_machine_map_to_registry_names():
    assert reg.relative_name("/srv/deephockeyvision/data/production_models/puck/puck_net_v012.pt") == "puck/puck_net_v012.pt"
    assert reg.by_file("puck/puck_net_v012.pt").name == "DeepHockeyVision-Puck"
    assert reg.by_file("puck/puck_net_v011d.pt") is None  # a rollback is not released


def test_text_files_hash_the_same_with_either_line_ending(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_bytes(b'{"x": 1}\n')
    b.write_bytes(b'{"x": 1}\r\n')
    assert reg.file_sha256(a) == reg.file_sha256(b)


def test_every_loader_follows_the_models_folder(tmp_path):
    code = (
        "from deephockeyvision.tracking import puck_registry as p;"
        "from deephockeyvision.identity import config as i;"
        "from deephockeyvision.possession import decoder as d;"
        "from deephockeyvision.events import entry_typing_registry as e;"
        "from deephockeyvision.puck import prior_inferred_pass as q, occupancy_inferred_pass as o;"
        "print(p.PRODUCTION_PUCK_CHECKPOINT, i.packaged_identity_dir(), d.GAPFILL_CKPT_DIR,"
        " e.PRODUCTION_TYPING_PATH, q.DEFAULT_SELECTOR, q.DEFAULT_V2B, o.DEFAULT_V2B, sep=chr(10))"
    )
    env = dict(os.environ, DEEPHOCKEYVISION_MODELS=str(tmp_path))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 7 and all(line.startswith(str(tmp_path)) for line in lines), lines


def test_a_release_copy_stands_for_its_original():
    from deephockeyvision.tracking.puck_registry import PRODUCTION_PUCK_SHA256

    copy = reg.RELEASE_COPIES["puck/puck_net_v012.pt"]
    assert copy != PRODUCTION_PUCK_SHA256
    assert reg.original_sha256(copy) == PRODUCTION_PUCK_SHA256
    assert reg.original_sha256(PRODUCTION_PUCK_SHA256) == PRODUCTION_PUCK_SHA256
    assert reg.original_sha256("0" * 64) == "0" * 64
    assert reg.original_sha256(None) is None
    arena = reg.RELEASE_COPIES["rink/arena_centers/arena_centers_2025-2026.json"]
    assert reg.original_sha256(arena) == arena  # release-only: nothing to stand for


def test_the_puck_model_stamps_the_original_digest(tmp_path, monkeypatch):
    from deephockeyvision.puck.infer import PuckInferencer

    weights = tmp_path / "copy.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setitem(reg._ORIGINAL_OF, reg.file_sha256(weights), "original")
    inferencer = object.__new__(PuckInferencer)
    inferencer.checkpoint, inferencer._ckpt_sha = str(weights), None
    assert inferencer.checkpoint_sha256() == "original"


def test_models_dir_falls_back_to_data_root_outside_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(reg, "_REPO_MODELS", tmp_path / "absent_repo_models")
    env = {"HOCKEYVISION_DATA_ROOT": str(tmp_path / "dhv_data")}
    assert reg.models_dir(env) == tmp_path / "dhv_data" / "models"
    env_override = {**env, reg.MODELS_DIR_ENV: str(tmp_path / "explicit")}
    assert reg.models_dir(env_override) == tmp_path / "explicit"


def test_release_asset_names_are_unique_and_flat():
    rels = sorted({f for m in reg.RELEASED for f in m.files} | set(reg.RELEASE_COPIES))
    assets = [reg.release_asset_name(rel) for rel in rels]
    assert len(set(assets)) == len(assets)
    assert all("/" not in a and "\\" not in a for a in assets)


def test_download_verifies_digests_and_rejects_corruption(tmp_path, monkeypatch):
    import functools
    import hashlib
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import threading
    import pytest

    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    good_bytes = b"verified-model-payload"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    json_bytes = b'{"version": 1}\r\n'
    json_sha = hashlib.sha256(b'{"version": 1}\n').hexdigest()

    fake_models = (
        reg.ReleasedModel(
            "DeepHockeyVision-Test", "1.0.0", "test_v1", "synthetic test asset",
            {"sub/model.pt": good_sha, "sub/meta.json": json_sha},
        ),
    )
    (serve_dir / reg.release_asset_name("sub/model.pt")).write_bytes(good_bytes)
    (serve_dir / reg.release_asset_name("sub/meta.json")).write_bytes(json_bytes)

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

    handler = functools.partial(QuietHandler, directory=str(serve_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        dest = tmp_path / "cache"

        # Without a URL configured, download fails cleanly with guidance
        monkeypatch.delenv(reg.MODELS_BASE_URL_ENV, raising=False)
        monkeypatch.setattr(reg, "DEFAULT_RELEASE_BASE_URL", None)
        with pytest.raises(RuntimeError, match="release base URL"):
            reg.download(dest, models=fake_models, include_release_only=False)

        # First download fetches both files and verifies cleanly
        fetched = reg.download(dest, base_url=base_url, models=fake_models, include_release_only=False)
        assert len(fetched) == 2
        assert reg.verify(fake_models, root=dest) == []

        # Second download is a no-op when files already verify
        assert reg.download(dest, base_url=base_url, models=fake_models, include_release_only=False) == []

        # Corrupting the served asset is rejected atomically without damaging the cached copy
        (serve_dir / reg.release_asset_name("sub/model.pt")).write_bytes(b"tampered")
        with pytest.raises(ValueError, match="digest mismatch"):
            reg.download(dest, base_url=base_url, models=fake_models, include_release_only=False, force=True)
        assert (dest / "sub/model.pt").read_bytes() == good_bytes
        assert sorted(p.name for p in (dest / "sub").iterdir()) == ["meta.json", "model.pt"]

        # ensure_models auto-downloads into an empty cache when configured
        (serve_dir / reg.release_asset_name("sub/model.pt")).write_bytes(good_bytes)
        empty = tmp_path / "empty_cache"
        assert reg.ensure_models(fake_models, root=empty, auto_download=True, base_url=base_url) == []
        assert reg.verify(fake_models, root=empty) == []
    finally:
        server.shutdown()
        server.server_close()
