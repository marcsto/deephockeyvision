"""Path-free software identities for processing and export, recorded separately."""

from __future__ import annotations

import hashlib
from importlib import metadata
import platform
from pathlib import Path
import re
import subprocess

DEPENDENCIES = ("torch", "torchvision", "transformers", "numpy", "opencv-python", "pyarrow")


def public_record(record):
    """Keep only software identifiers, even when a private journal has extra fields."""
    if not record:
        return None
    result = {key: record.get(key) for key in ("package_version", "git_head", "source_sha256", "python")}
    deps = record.get("dependencies") or {}
    result["dependencies"] = {key: deps.get(key) for key in DEPENDENCIES}
    return result


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def snapshot() -> dict:
    """Hash source as installed, including edits that a Git revision alone misses."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py"), key=lambda p: p.relative_to(package).as_posix()):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    root = package.parents[1]
    commit = None
    if package.parent.name == "src" and (root / ".git").exists():
        try:
            value = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                            stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
            if re.fullmatch("[0-9a-f]{40}", value):
                commit = value
        except (OSError, subprocess.SubprocessError):
            pass
    return {"package_version": _version("deephockeyvision"), "git_head": commit,
            "source_sha256": digest.hexdigest(), "python": platform.python_version(),
            "dependencies": {k: _version(k) for k in DEPENDENCIES}}
