"""Shadow overlay: a throwaway mirror of the repo with the patched files substituted.

Every untouched file is linked rather than copied: hard links on the same filesystem, symbolic
links otherwise. The patched files are written as fresh files, so nothing in the overlay ever
writes through to the user's repo. Tier 1 re-analysis and the Tier 2 worker both run against
the overlay; the real repo is only written by :mod:`archlens.editor.history` after every
verification stage has passed.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from archlens.repo import _is_skipped_dir

MAX_LINKED_FILES = 50_000


def _link(src: Path, dst: Path, hard: list[bool]) -> None:
    if hard[0]:
        try:
            os.link(src, dst)
            return
        except OSError:
            hard[0] = False
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_overlay(repo: Path, patched: dict[str, bytes], dest: Path) -> Path:
    repo = repo.resolve()
    hard = [True]
    count = 0
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = sorted(d for d in dirnames if not _is_skipped_dir(d))
        rel_dir = Path(dirpath).relative_to(repo)
        out_dir = dest / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            rel = (rel_dir / fn).as_posix()
            if rel in patched:
                continue
            count += 1
            if count > MAX_LINKED_FILES and not fn.endswith(".py"):
                continue
            _link(Path(dirpath) / fn, out_dir / fn, hard)
    for rel, data in patched.items():
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() or p.is_symlink():
            p.unlink()
        p.write_bytes(data)
    return dest


@contextmanager
def overlay(repo: Path, patched: dict[str, bytes], parent: Path | None = None) -> Iterator[Path]:
    """Context manager yielding a populated overlay directory, removed afterwards.

    ``parent`` should be on the repo's filesystem (``<repo>/.archlens/shadow``) so files can be
    hard-linked; the system temp dir is used otherwise (symlinks).
    """
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="shadow-", dir=str(parent) if parent else None))
    try:
        # A directory named like the repo keeps tracebacks and module names readable.
        dest = root / Path(repo).resolve().name
        dest.mkdir()
        yield build_overlay(Path(repo), patched, dest)
    finally:
        shutil.rmtree(root, ignore_errors=True)
