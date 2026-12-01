"""Content-addressed result cache for worker runs.

key = sha256(worker, runtime digest, repo_hash, canonical request, env fingerprint)

Entries are small JSON files sharded by key prefix. The cache lives in the repo's
``.archlens/cache`` (``[defaults] cache_dir``) unless ``ARCHLENS_CACHE_DIR`` overrides it; a
``.archlens/.gitignore`` is created so ArchLens state never shows up in ``git status``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def resolve_cache_dir(repo: Path, cache_dir: str) -> Path:
    env = os.environ.get("ARCHLENS_CACHE_DIR")
    if env:
        return Path(env)
    p = Path(cache_dir)
    return p if p.is_absolute() else Path(repo) / p


def ensure_state_dir(repo: Path) -> Path:
    """Create ``<repo>/.archlens`` with a catch-all .gitignore."""
    d = Path(repo) / ".archlens"
    d.mkdir(exist_ok=True)
    gi = d / ".gitignore"
    if not gi.exists():
        gi.write_text("# ArchLens local state (cache, edit history)\n*\n", encoding="utf-8")
    return d


def env_fingerprint(python: str) -> dict[str, Any]:
    fp: dict[str, Any] = {"python": python}
    try:
        real = Path(python).resolve()
        fp["python_real"] = str(real)
        venv = Path(python).parent.parent
        for v in sorted(venv.glob("lib/python3*/site-packages/torch/version.py"))[:1] + sorted(
            venv.glob("Lib/site-packages/torch/version.py")
        )[:1]:
            st = v.stat()
            fp["torch_stamp"] = [str(v), st.st_size, int(st.st_mtime)]
    except OSError:
        pass
    return fp


def cache_key(worker: str, runtime: str, repo_hash: str, request: dict[str, Any], env: dict[str, Any]) -> str:
    blob = json.dumps(
        {"w": worker, "rt": runtime, "repo": repo_hash, "req": request, "env": env},
        sort_keys=True, separators=(",", ":"), default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


class ResultCache:
    def __init__(self, root: Path | None):
        self.root = root

    def _path(self, key: str) -> Path:
        assert self.root is not None
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if self.root is None:
            return None
        p = self._path(key)
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        if self.root is None:
            return
        p = self._path(key)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(value), encoding="utf-8")
            os.replace(tmp, p)
        except OSError:  # read-only checkout: caching is best effort
            pass
