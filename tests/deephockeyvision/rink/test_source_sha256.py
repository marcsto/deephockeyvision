"""Source hashes identify code, not line endings or the package's old name."""

import hashlib

from deephockeyvision.rink.provenance import source_sha256


def test_line_endings_and_package_rename_do_not_change_the_hash(tmp_path):
    before = b"from hockeyvision.rink import x\nVALUE = 1\n"
    a, b, c = tmp_path / "a.py", tmp_path / "b.py", tmp_path / "c.py"
    a.write_bytes(before)
    b.write_bytes(b"from deephockeyvision.rink import x\r\nVALUE = 1\r\n")
    c.write_bytes(b"from deephockeyvision.rink import x\nVALUE = 2\n")
    assert source_sha256(a) == source_sha256(b) == hashlib.sha256(before).hexdigest()
    assert source_sha256(c) != source_sha256(a)


# Fingerprints that pin code by hashing a source file: the person detector's
# stamp (adapter, GPU preprocessing), the camera-trust config and the
# possession provenance. Editing one of these files, even a comment, changes
# every stored product's fingerprint. When this test fails, decide: a
# behaviour change keeps the new hash (update the value here); an edit proven
# behaviour-free maps the new hash to the old one in
# rink.provenance.SOURCE_SHA256_EQUIVALENTS, so stored products stay current.
PINNED = {
    "detection/alternative_detectors.py": "09f78aeaf3e595580e373f0265b3e09b58eb867e1aa18c2917098eb34399b235",
    "detection/gpu_preprocess.py": "486fbe70db43b852f44d846b2a888c0ae6ee5d0b8653e5967099711846f3fd81",
    "tracking/camera_trust.py": "2bbdda896b039a487853af6e77579a031bf9cf974fdc8cbe8b370b8ffe769371",
    "possession/decoder.py": "278ef5a9a3c227ee7d692bb059953dc85cee0bea1c274a8bcca66bdfe65fd4a6",
    "possession/heuristic.py": "c3d63d6e113bb2c7fac40bb99cfae971f1de82485e29bc198f0ebb44c354b138",
    "possession/gapfill.py": "798f3238fc7f033a266222e14086f9cebacae1d3a03e6d9891025d475af62519",
    "possession/config.py": "955ed9e8c6cce466f7edbfc5b6c829f6bebaae0b85f40179e4a63f75da18db56",
    "possession/occupancy_who.py": "6599e15fe512312b7657ce06035e4401e3b90d274ad28023d77e33b8f87b3daa",
    "possession/motion_control.py": "419ea3091fdb73c1c7b03ad4a01823a986337bf7b386cea8d672881e9033c1a3",
}


def test_pinned_source_files_keep_their_fingerprint():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "src" / "deephockeyvision"
    present = [rel for rel in PINNED if (root / rel).exists()]  # training files are absent from a release
    changed = {rel: source_sha256(root / rel) for rel in present if source_sha256(root / rel) != PINNED[rel]}
    assert not changed, ("these files are hashed into production fingerprints and changed "
                         f"(see the comment above PINNED): {changed}")
