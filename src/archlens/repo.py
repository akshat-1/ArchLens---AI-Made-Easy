"""Repository discovery, content hashing and small git helpers."""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

HASHED_SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".json"}
SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    ".env",
    "__pycache__",
    "node_modules",
    ".archlens",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    "build",
    "dist",
    "site-packages",
    ".eggs",
    "wandb",
    "outputs",
    "lightning_logs",
}
# Files we never treat as part of the analyzed repo (ArchLens' own state).
SKIP_FILES = {".archlens.layout.json"}
MAX_FILE_BYTES = 2_000_000


@dataclass(frozen=True)
class RepoFile:
    rel: str  # POSIX-style relative path
    path: Path


def _is_skipped_dir(name: str) -> bool:
    return name in SKIP_DIRS or name.endswith(".egg-info") or (name.startswith(".") and name != ".")


def iter_repo_files(root: Path, suffixes: set[str] | None = None) -> list[RepoFile]:
    """Deterministically list repo files (sorted), skipping venvs/caches/VCS dirs."""
    root = root.resolve()
    out: list[RepoFile] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _is_skipped_dir(d))
        for fn in sorted(filenames):
            if fn in SKIP_FILES:
                continue
            p = Path(dirpath) / fn
            if suffixes is not None and p.suffix not in suffixes:
                continue
            try:
                if p.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            out.append(RepoFile(rel=p.relative_to(root).as_posix(), path=p))
    out.sort(key=lambda f: f.rel)
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_hash(root: Path) -> str:
    """sha256 over sorted (relpath, sha256(content)) of tracked source/config files."""
    h = hashlib.sha256()
    for rf in iter_repo_files(root, HASHED_SUFFIXES):
        h.update(rf.rel.encode())
        h.update(b"\0")
        h.update(sha256_file(rf.path).encode())
        h.update(b"\n")
    return "sha256:" + h.hexdigest()


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None


def git_dirty_files(root: Path) -> list[str]:
    """Return paths with uncommitted changes (empty if not a git repo)."""
    res = _git(root, "status", "--porcelain")
    if res is None or res.returncode != 0:
        return []
    return [line[3:].strip() for line in res.stdout.splitlines() if line.strip()]


def is_git_repo(root: Path) -> bool:
    res = _git(root, "rev-parse", "--is-inside-work-tree")
    return res is not None and res.returncode == 0 and res.stdout.strip() == "true"
