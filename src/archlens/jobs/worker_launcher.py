"""Run a worker in the user's interpreter with a staged, minimal ``archlens`` runtime.

The user's Python may be a different version and has none of our core deps (pydantic, typer,
...). So we copy only the stdlib/torch-only worker packages into
``<cache>/archlens/worker_rt/<version>-<digest>/archlens/`` and put that directory on
``PYTHONPATH``. ``python -m archlens.analyzers.tier2_meta.worker`` then resolves to the staged copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from archlens.ir.worker_schema import WorkerError, WorkerResponse
from archlens.jobs.cache import finite
from archlens.version import __version__

PKG = Path(str(files("archlens")))
# Packages (relative to archlens/) that make up the worker runtime. Stdlib + the framework only.
RUNTIME_PACKAGES = ("_wire", "analyzers/tier2_meta", "analyzers/tier2_frameworks", "analyzers/tier3_weights",
                    "analyzers/tier4_profile")
RUNTIME_FILES = ("__init__.py", "version.py", "analyzers/__init__.py")
OFFLINE_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
WORKERS = {
    "tier2": "archlens.analyzers.tier2_meta.worker",
    "tier2_keras": "archlens.analyzers.tier2_frameworks.keras_worker",
    "tier2_flax": "archlens.analyzers.tier2_frameworks.flax_worker",
    "tier3": "archlens.analyzers.tier3_weights.worker",
    "tier4": "archlens.analyzers.tier4_profile.worker",
}


class WorkerLaunchError(RuntimeError):
    pass


def cache_home() -> Path:
    env = os.environ.get("ARCHLENS_CACHE_HOME") or os.environ.get("XDG_CACHE_HOME")
    if env:
        return Path(env)
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"])
    return Path.home() / ".cache"


def _runtime_sources() -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for rel in RUNTIME_FILES:
        out.append((rel, PKG / rel))
    for pkg in RUNTIME_PACKAGES:
        for p in sorted((PKG / pkg).glob("*.py")):
            out.append((f"{pkg}/{p.name}", p))
    return out


def runtime_digest() -> str:
    h = hashlib.sha256()
    for rel, p in _runtime_sources():
        h.update(rel.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def stage_runtime() -> Path:
    """Return a directory to put on PYTHONPATH (idempotent, atomic)."""
    digest = runtime_digest()
    dest = cache_home() / "archlens" / "worker_rt" / f"{__version__}-{digest}"
    if (dest / "archlens" / "_wire" / "protocol.py").is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".stage-", dir=dest.parent))
    for rel, src in _runtime_sources():
        tgt = tmp / "archlens" / rel
        tgt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, tgt)
    try:
        os.replace(tmp, dest)
    except OSError:  # another process won the race
        shutil.rmtree(tmp, ignore_errors=True)
    return dest


@dataclass
class WorkerRun:
    response: WorkerResponse
    returncode: int | None
    stderr_tail: str
    timed_out: bool
    wall_ms: float


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover - Windows
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
    except (ProcessLookupError, PermissionError):
        pass


def run_worker(
    python: str,
    worker: str,
    request: dict[str, Any],
    cwd: Path,
    timeout: float = 180.0,
    on_progress: Callable[[float, str], None] | None = None,
    cancel: threading.Event | None = None,
    on_start: Callable[[int], None] | None = None,
) -> WorkerRun:
    """Run a worker to completion. ``cancel`` (set from another thread) kills its whole process
    group (SIGTERM, then SIGKILL after 3 s), which also releases any GPU memory it held."""
    if not python or not Path(python).exists():
        raise WorkerLaunchError(f"worker interpreter not found: {python!r}")
    module = WORKERS.get(worker, worker)
    rt = stage_runtime()
    with tempfile.TemporaryDirectory(prefix="archlens-w-") as td:
        req_p, res_p, err_p = Path(td) / "req.json", Path(td) / "res.json", Path(td) / "stderr.txt"
        req_p.write_text(json.dumps(request), encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(rt), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])])
        env["PYTHONDONTWRITEBYTECODE"] = "1"  # never litter __pycache__ in the user's repo
        env["PYTHONUNBUFFERED"] = "1"
        env.pop("PYTHONHOME", None)
        # Local-first: analysis never downloads models. Already-cached Hub files still load.
        for k in OFFLINE_VARS:
            env.setdefault(k, "1")
        t0 = time.perf_counter()
        with open(err_p, "wb") as err_f:
            try:
                proc = subprocess.Popen(
                    [python, "-m", module, "--request", str(req_p), "--response", str(res_p)],
                    cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=err_f,
                    start_new_session=(os.name == "posix"),
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
                )
            except OSError as e:
                raise WorkerLaunchError(f"could not start {python}: {e}") from e

            def pump() -> None:
                assert proc.stdout is not None
                for raw in proc.stdout:
                    try:
                        ev = json.loads(raw)
                    except ValueError:
                        continue
                    if on_progress and isinstance(ev, dict) and ev.get("event") == "progress":
                        on_progress(float(ev.get("pct", 0)), str(ev.get("msg", "")))

            reader = threading.Thread(target=pump, daemon=True)
            reader.start()
            if on_start:
                on_start(proc.pid)
            timed_out = cancelled = False
            deadline = time.monotonic() + timeout
            while True:
                try:
                    proc.wait(timeout=0.05)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if cancel is not None and cancel.is_set():
                    cancelled = True
                elif time.monotonic() > deadline:
                    timed_out = True
                else:
                    continue
                _kill_tree(proc)
                proc.wait()
                break
            reader.join(timeout=2)
        wall = (time.perf_counter() - t0) * 1000
        tail = err_p.read_text(encoding="utf-8", errors="replace")[-6000:]
        if cancelled:
            return WorkerRun(WorkerResponse(status="error", error=WorkerError(type="Cancelled", message="cancelled by user")),
                             proc.returncode, tail, False, wall)
        if res_p.is_file():
            try:
                resp = WorkerResponse.model_validate(finite(json.loads(res_p.read_text(encoding="utf-8"))))
            except ValueError as e:
                resp = WorkerResponse(status="error", error=WorkerError(type="ProtocolError", message=str(e)))
        else:
            msg = (
                f"worker timed out after {timeout:.0f}s" if timed_out
                else f"worker exited with code {proc.returncode} without a response"
            )
            last = [ln for ln in tail.strip().splitlines() if ln.strip()][-1:] or [""]
            missing = None
            if "No module named" in tail:
                import re

                m = re.findall(r"No module named '([\w.]+)'", tail)
                missing = m[-1].split(".")[0] if m else None
            resp = WorkerResponse(
                status="error",
                error=WorkerError(type="Timeout" if timed_out else "WorkerCrash", message=f"{msg}. {last[0]}".strip(),
                                  missing_module=missing, traceback=tail),
            )
        return WorkerRun(resp, proc.returncode, tail, timed_out, wall)


def host_python() -> str:
    return sys.executable
