"""Portable ``.archlens`` report bundles: analyze on a GPU box, view anywhere.

A bundle is a zip with:

* ``manifest.json``  format/version, model, tiers, device + torch version, a sha256 per entry
* ``ir.json``        the final IR (all tiers merged)
* ``results/weights.json`` / ``results/profile.json`` / ``results/tier2.json``  raw job results
  (the Lab tab and the Remap Workbench read these)
* ``source/<rel>``   a snapshot of every source file the graph references (click-to-source works
  without the repo); capped in size
* ``source/.archlens.layout.json``  Paper Studio label overrides, when present

Bundles are deterministic: entries are written in sorted order with a fixed timestamp and fixed
permissions, so the same analysis always produces byte-identical files (good for caching and for
diffing in CI). ``archlens view`` needs neither the repo nor torch.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from archlens.ir.schema import ArchIR
from archlens.version import __version__

FORMAT = "archlens-bundle"
BUNDLE_VERSION = 1
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_FILE_BYTES = 1024 * 1024


class BundleError(ValueError):
    pass


@dataclass
class Bundle:
    manifest: dict[str, Any]
    ir: ArchIR
    results: dict[str, Any] = field(default_factory=dict)  # "weights" | "profile" | "tier2" -> dict
    sources: dict[str, bytes] = field(default_factory=dict)  # rel path -> bytes (incl. layout json)


def _json(obj: Any) -> bytes:
    from archlens.jobs.cache import finite

    return json.dumps(finite(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _referenced_files(ir: ArchIR) -> list[str]:
    """Every repo file the IR points at: node sources, recipe items, provenance refs, diagnostics."""
    files: set[str] = set()

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("file", "file_path") and isinstance(v, str):
                    files.add(v)
                elif k == "ref" and isinstance(v, str) and ":" in v:
                    files.add(v.split(":", 1)[0])
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(ir.model_dump(mode="json", exclude={"edges"}))
    return sorted(f for f in files if f and not PurePosixPath(f).is_absolute() and ".." not in PurePosixPath(f).parts)


def snapshot_sources(repo: Path, ir: ArchIR) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    total = 0
    repo = repo.resolve()
    for rel in _referenced_files(ir):
        p = (repo / rel).resolve()
        try:
            p.relative_to(repo)
            data = p.read_bytes()
        except (ValueError, OSError):
            continue
        if len(data) > MAX_FILE_BYTES or total + len(data) > MAX_SOURCE_BYTES:
            continue
        out[rel] = data
        total += len(data)
    layout = repo / ".archlens.layout.json"
    if layout.is_file():
        out[".archlens.layout.json"] = layout.read_bytes()
    return out


def build_manifest(ir: ArchIR, results: dict[str, Any], repo_name: str, entries: dict[str, bytes],
                   extra: dict[str, Any] | None = None) -> dict[str, Any]:
    prof = (results.get("profile") or {}).get("payload") or {}
    weights = results.get("weights") or {}
    mm = ir.model_meta
    return {
        "format": FORMAT, "bundle_version": BUNDLE_VERSION, "archlens_version": __version__,
        "ir_version": ir.ir_version, "repo": repo_name, "repo_hash": ir.repo_hash,
        "model": {"class": mm.class_name, "file": mm.file_path, "total_params": mm.total_params,
                  "total_flops": mm.total_flops} if mm else None,
        "tiers": list(ir.active_tiers),
        "device": prof.get("device"), "torch_version": prof.get("torch_version")
        or (results.get("tier2") or {}).get("torch_version") or None,
        "framework_version": (results.get("tier2") or {}).get("framework_version") or None,
        "weights_file": Path(weights["path"]).name if weights.get("path") else None,
        "entries": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(entries.items())},
        **(extra or {}),
    }


def scrub_paths(obj: Any, repo: Path | None) -> Any:
    """Bundles get shared: no absolute paths from the machine that made them.

    Paths inside the repo become repo-relative, other absolute paths keep only their file name
    (``~/...`` for the home folder when embedded in messages)."""
    import os
    import re

    # bundles always store "/" separators, whichever OS made them
    roots = sorted({str(repo), str(repo.resolve())}, key=len, reverse=True) if repo else []
    home = str(Path.home())
    pat = re.compile(r"(?:[A-Za-z]:)?[/\\][^\s'\"`:,;()<>|]+")
    absolute = re.compile(r"^(?:[A-Za-z]:)?[/\\]")  # also "/opt/x" on Windows (not isabs there on 3.13+)

    def fix_path(p: str) -> str:
        for root in roots:
            if p == root or p.startswith(root + os.sep) or p.startswith(root + "/"):
                return p[len(root):].lstrip("/\\").replace("\\", "/") or "."
        if p.startswith(home):
            return "~" + p[len(home):].replace("\\", "/")
        return p

    def fix(s: str) -> str:
        if absolute.match(s) and "\n" not in s and " " not in s:
            rel = fix_path(s)
            return rel if rel != s else s.replace("\\", "/").rsplit("/", 1)[-1]
        return pat.sub(lambda m: fix_path(m.group(0)), s)

    if isinstance(obj, str):
        return fix(obj)
    if isinstance(obj, dict):
        return {k: scrub_paths(v, repo) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_paths(v, repo) for v in obj]
    return obj


def write_bundle(out: Path, ir: ArchIR, results: dict[str, Any], sources: dict[str, bytes],
                 repo_name: str, extra: dict[str, Any] | None = None, repo: Path | None = None) -> Path:
    """Write a deterministic bundle (sorted entries, fixed timestamps, no local absolute paths)."""
    entries: dict[str, bytes] = {"ir.json": _json(scrub_paths(ir.model_dump(mode="json"), repo))}
    for k, v in sorted(results.items()):
        if v is not None:
            entries[f"results/{k}.json"] = _json(scrub_paths(v, repo))
    for rel, data in sorted(sources.items()):
        entries[f"source/{rel}"] = data
    manifest = build_manifest(ir, results, repo_name, entries, extra)
    entries["manifest.json"] = _json(manifest)
    out = Path(out)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in ["manifest.json", *sorted(k for k in entries if k != "manifest.json")]:
            info = zipfile.ZipInfo(name, date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.create_system = 3  # unix, so the bytes do not depend on the host OS
            z.writestr(info, entries[name])
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(out)
    return out


def read_bundle(path: Path) -> Bundle:
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        raise BundleError(f"{path} is not an ArchLens bundle ({e})") from None
    with z:
        names = set(z.namelist())
        if "manifest.json" not in names or "ir.json" not in names:
            raise BundleError(f"{path} is not an ArchLens bundle (manifest.json / ir.json missing)")
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("format") != FORMAT:
            raise BundleError(f"{path}: unknown format {manifest.get('format')!r}")
        if int(manifest.get("bundle_version", 0)) > BUNDLE_VERSION:
            raise BundleError(f"{path} was written by a newer ArchLens (bundle v{manifest['bundle_version']}); "
                              "upgrade to view it")
        for name, digest in (manifest.get("entries") or {}).items():
            if name in names and hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise BundleError(f"{path}: {name} is corrupted (checksum mismatch)")
        ir = ArchIR.model_validate(json.loads(z.read("ir.json")))
        results = {PurePosixPath(n).stem: json.loads(z.read(n)) for n in sorted(names)
                   if n.startswith("results/") and n.endswith(".json")}
        sources = {n[len("source/"):]: z.read(n) for n in sorted(names) if n.startswith("source/") and not n.endswith("/")}
    return Bundle(manifest, ir, results, sources)


def extract_sources(b: Bundle, dest: Path) -> Path:
    """Materialise the source snapshot (read-only use) so click-to-source works."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    for rel, data in b.sources.items():
        p = (root / rel).resolve()
        if root not in p.parents and p != root:
            continue  # never write outside the extraction dir
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root
