"""Atomic writes with a pre-edit snapshot, and one-click revert.

``.archlens/history/<stamp>-<id>/``
    ``manifest.json``  {id, created, summary, files: [{file, before_sha256, after_sha256, existed}]}
    ``before/<file>``  exact pre-edit bytes

Writes go through ``<file>.archlens-tmp`` + ``os.replace``. Each file is therefore either fully
old or fully new, even if the process dies halfway. If anything fails while writing, every file
already written is restored from the snapshot.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archlens.editor import EditError
from archlens.jobs.cache import ensure_state_dir
from archlens.repo import sha256_bytes


class StaleFileError(EditError):
    pass


def history_dir(repo: Path) -> Path:
    return ensure_state_dir(repo) / "history"


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.archlens-tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        shutil.copymode(path, tmp)
    os.replace(tmp, path)


@dataclass
class Entry:
    id: str
    path: Path
    manifest: dict[str, Any]


def commit(repo: Path, changes: dict[str, bytes], summary: str, expected_before: dict[str, str] | None = None) -> Entry:
    """Snapshot + atomically write ``changes``. ``expected_before`` guards against races."""
    repo = Path(repo).resolve()
    before: dict[str, bytes | None] = {}
    for rel in changes:
        p = repo / rel
        before[rel] = p.read_bytes() if p.is_file() else None
        if expected_before is not None and rel in expected_before:
            cur = sha256_bytes(before[rel]) if before[rel] is not None else None
            if cur != expected_before[rel]:
                raise StaleFileError(f"{rel} changed on disk since it was verified; re-run verification")
    eid = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    d = history_dir(repo) / eid
    (d / "before").mkdir(parents=True)
    files = []
    for rel, data in changes.items():
        old = before[rel]
        if old is not None:
            snap = d / "before" / rel
            snap.parent.mkdir(parents=True, exist_ok=True)
            snap.write_bytes(old)
        files.append({"file": rel, "before_sha256": sha256_bytes(old) if old is not None else None,
                      "after_sha256": sha256_bytes(data), "existed": old is not None})
    manifest = {"id": eid, "created": time.time(), "summary": summary, "files": files, "reverted": False}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    written: list[str] = []
    try:
        for rel, data in changes.items():
            atomic_write(repo / rel, data)
            written.append(rel)
    except BaseException:
        for rel in written:  # roll back what already landed
            old = before[rel]
            if old is None:
                (repo / rel).unlink(missing_ok=True)
            else:
                atomic_write(repo / rel, old)
        shutil.rmtree(d, ignore_errors=True)
        raise
    return Entry(eid, d, manifest)


def entries(repo: Path) -> list[Entry]:
    d = Path(repo) / ".archlens" / "history"
    out = []
    if d.is_dir():
        for sub in sorted(d.iterdir(), reverse=True):
            mf = sub / "manifest.json"
            if mf.is_file():
                try:
                    out.append(Entry(sub.name, sub, json.loads(mf.read_text(encoding="utf-8"))))
                except ValueError:
                    continue
    return out


def revert_last(repo: Path, force: bool = False) -> Entry:
    """Restore the most recent non-reverted edit. Refuses if those files changed since."""
    repo = Path(repo).resolve()
    live = [e for e in entries(repo) if not e.manifest.get("reverted")]
    if not live:
        raise EditError("nothing to revert")
    e = live[0]
    files = e.manifest["files"]
    if not force:
        for f in files:
            p = repo / f["file"]
            cur = sha256_bytes(p.read_bytes()) if p.is_file() else None
            if cur != f["after_sha256"]:
                raise StaleFileError(f"{f['file']} was modified after the edit; refusing to overwrite it")
    for f in files:
        p = repo / f["file"]
        if f["existed"]:
            atomic_write(p, (e.path / "before" / f["file"]).read_bytes())
        else:
            p.unlink(missing_ok=True)
    e.manifest["reverted"] = True
    e.manifest["reverted_at"] = time.time()
    (e.path / "manifest.json").write_text(json.dumps(e.manifest, indent=2), encoding="utf-8")
    return e
