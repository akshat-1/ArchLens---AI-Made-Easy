"""Tier 3 / Tier 4 job definitions shared by the dashboard (JobManager) and the CLI.

Each job has a cheap ``quick`` path (content-addressed cache lookup: a hit returns in a few
milliseconds) and a ``run`` path that launches the worker subprocess with progress + cancel.
Results are plain dicts: ``{"kind", "payload", ..., "summary"}``; :func:`apply_overlays` merges the
latest ones into an IR.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archlens.analyzers.tier1_ast.analyze import Tier1Result
from archlens.config import Settings
from archlens.ir.schema import ArchIR
from archlens.ir.worker_schema import Tier2Payload
from archlens.jobs.cache import (
    ResultCache,
    cache_key,
    env_fingerprint,
    file_digest,
    resolve_cache_dir,
)
from archlens.jobs.runner import Job, JobCancelled
from archlens.jobs.worker_launcher import WorkerLaunchError, run_worker, runtime_digest

WEIGHT_EXTS = (".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".onnx")


class JobError(RuntimeError):
    pass


@dataclass
class JobContext:
    root: Path
    settings: Settings
    python: str | None
    tier1: Tier1Result | None
    ir: ArchIR
    tier2: Tier2Payload | None = None
    cache: bool = True

    def cache_dir(self) -> Path | None:
        if not self.cache:
            return None
        return resolve_cache_dir(self.root, self.settings.defaults.cache_dir)


def _resolve_weights(ctx: JobContext, p: str | None) -> Path | None:
    if not p:
        return None
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = ctx.root / path
    path = path.resolve()
    if not path.is_file():
        raise JobError(f"weights file not found: {p}")
    if path.suffix.lower() not in WEIGHT_EXTS:
        raise JobError(f"unsupported weights format {path.suffix!r} (use {', '.join(WEIGHT_EXTS)})")
    return path


def _progress(job: Job | None):
    return (lambda pct, msg: job.progress(pct, msg)) if job is not None else None


def _run(ctx: JobContext, worker: str, req: dict[str, Any], job: Job | None, timeout: float) -> dict[str, Any]:
    if ctx.python is None:
        raise JobError("no Python environment with torch is configured (run `archlens config --venv ...`)")
    try:
        run = run_worker(ctx.python, worker, req, ctx.root, timeout=timeout, on_progress=_progress(job),
                         cancel=job.cancel_event if job else None,
                         on_start=(lambda pid: setattr(job, "pid", pid)) if job else None)
    except WorkerLaunchError as e:
        raise JobError(str(e)) from None
    resp = run.response
    if resp.error and resp.error.type == "Cancelled":
        raise JobCancelled()
    if resp.status == "error" or not resp.payload:
        err = resp.error
        msg = f"{err.type}: {err.message}" if err else "worker failed"
        if err and err.missing_module:
            msg = f"the worker environment lacks `{err.missing_module}` ({msg})"
        raise JobError(msg)
    for w in resp.warnings:
        if job is not None:
            job.log(w)
    return dict(resp.payload) | {"warnings": resp.warnings}


# ----------------------------------------------------------------------------- Tier 3
def _weights_request(ctx: JobContext, params: dict[str, Any]) -> tuple[dict[str, Any], Path, Path | None]:
    path = _resolve_weights(ctx, params.get("weights"))
    if path is None:
        raise JobError("choose a weights file")
    before = _resolve_weights(ctx, params.get("weights_before"))
    req = {
        "weights": str(path), "weights_before": str(before) if before else None,
        "allow_unsafe_pickle": bool(params.get("allow_unsafe_pickle") or ctx.settings.security.allow_unsafe_pickle),
        "device": params.get("device") or ctx.settings.defaults.device,
        "spectral": params.get("spectral") or "auto",
    }
    return req, path, before


def _weights_key(ctx: JobContext, req: dict[str, Any], path: Path, before: Path | None) -> str | None:
    cd = ctx.cache_dir()
    if cd is None or ctx.python is None:
        return None
    digests = [file_digest(path, cd), file_digest(before, cd) if before else None]
    keyed = {k: v for k, v in req.items() if k not in ("weights", "weights_before")}
    return cache_key("tier3", runtime_digest(), "|".join(d or "" for d in digests), keyed, env_fingerprint(ctx.python))


def remap_for(ctx: JobContext, payload: dict[str, Any], path: Path) -> Any:
    from archlens.analyzers.tier3_host import ckpt_shapes, expected_state, remap

    expected, src = expected_state(ctx.ir, ctx.tier2.state_shapes if ctx.tier2 else None)
    return remap(ckpt_shapes(payload), expected, src, path.name)


def _weights_result(ctx: JobContext, payload: dict[str, Any], path: Path) -> dict[str, Any]:
    rm = remap_for(ctx, payload, path)
    ts = payload.get("tensors", {})
    summary = {
        "file": path.name, "format": payload.get("format"), "tensors": len(ts),
        "nonfinite_tensors": sum(1 for t in ts.values() if t.get("nan") or t.get("inf")),
        "dead_unit_tensors": sum(1 for t in ts.values() if t.get("dead_units")),
        "spectral": payload.get("spectral_count", 0), "lite": bool(payload.get("lite")),
        **{f"keys_{k}": v for k, v in rm.counts.items()},
    }
    return {"kind": "weights", "payload": payload, "remap": rm.as_json(), "summary": summary,
            "path": str(path), "transform": rm.transform}


def weights_quick(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any] | None:
    req, path, before = _weights_request(ctx, params)
    key = _weights_key(ctx, req, path, before)
    if key is None:
        return None
    hit = ResultCache(ctx.cache_dir() / "tier3").get(key)  # type: ignore[operator]
    return _weights_result(ctx, hit, path) if hit else None


def weights_run(ctx: JobContext, params: dict[str, Any], job: Job | None = None) -> dict[str, Any]:
    from archlens.analyzers.tier3_host import header_shapes

    req, path, before = _weights_request(ctx, params)
    if ctx.python is None:
        shapes = header_shapes(path)
        if shapes is None:
            raise JobError(f"reading {path.suffix} files needs a Python environment with torch; without one "
                           "ArchLens can only read .safetensors headers (key/shape remap)")
        payload = {"format": "safetensors", "lite": True, "path": str(path), "file_bytes": path.stat().st_size,
                   "tensors": {k: {"shape": v} for k, v in shapes.items()}, "warnings": [
                       "no torch environment: key/shape remap only (no NaN, dead-unit or spectral checks)"]}
        return _weights_result(ctx, payload, path)
    if job is not None:
        job.progress(1, f"hashing {path.name}")
    key = _weights_key(ctx, req, path, before)
    payload = _run(ctx, "tier3", req, job, float(params.get("timeout_s", 1800)))
    if key is not None:
        ResultCache(ctx.cache_dir() / "tier3").put(key, payload)  # type: ignore[operator]
    return _weights_result(ctx, payload, path)


# ----------------------------------------------------------------------------- Tier 4
def _profile_request(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    from archlens.analyzers.tier4_host import Tier4Unavailable, build_request

    if ctx.tier1 is None:
        raise JobError("the project has not been analyzed yet")
    tasks = [t for t in (params.get("tasks") or ["profile"]) if isinstance(t, str)]
    p = dict(params)
    if p.get("weights"):
        p["weights"] = str(_resolve_weights(ctx, p["weights"]))
    try:
        return build_request(ctx.tier1, ctx.ir, ctx.settings, ctx.root, ctx.tier2, tasks, p)
    except Tier4Unavailable as e:
        raise JobError(str(e)) from None


def _profile_key(ctx: JobContext, req: dict[str, Any]) -> str | None:
    cd = ctx.cache_dir()
    if cd is None or ctx.python is None:
        return None
    keyed = {k: v for k, v in req.items() if k != "repo_root"}
    if req.get("weights"):
        keyed["weights"] = file_digest(Path(req["weights"]), cd)
    return cache_key("tier4", runtime_digest(), ctx.ir.repo_hash, keyed, env_fingerprint(ctx.python))


def _profile_result(payload: dict[str, Any]) -> dict[str, Any]:
    t = payload.get("tasks") or {}
    prof, batch = t.get("profile") or {}, t.get("batch") or {}
    summary = {
        "device": (payload.get("device") or {}).get("label"), "tasks": sorted(t),
        "failed": sorted(k for k, v in t.items() if isinstance(v, dict) and v.get("error")),
        "fwd_ms": prof.get("fwd_ms"), "step_ms": prof.get("step_ms"), "peak_bytes": prof.get("peak_bytes"),
        "max_batch": batch.get("max_batch") or batch.get("no_oom_up_to"),
    }
    return {"kind": "profile", "payload": payload, "summary": summary}


def profile_quick(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any] | None:
    if params.get("no_cache"):
        return None
    req = _profile_request(ctx, params)
    key = _profile_key(ctx, req)
    if key is None:
        return None
    hit = ResultCache(ctx.cache_dir() / "tier4").get(key)  # type: ignore[operator]
    return _profile_result(hit) if hit else None


def profile_run(ctx: JobContext, params: dict[str, Any], job: Job | None = None) -> dict[str, Any]:
    req = _profile_request(ctx, params)
    key = _profile_key(ctx, req)
    payload = _run(ctx, "tier4", req, job, float(params.get("timeout_s", 1800)))
    if key is not None:
        ResultCache(ctx.cache_dir() / "tier4").put(key, payload)  # type: ignore[operator]
    return _profile_result(payload)


# ----------------------------------------------------------------------------- overlays
def apply_overlays(ir: ArchIR, ctx: JobContext, overlays: dict[str, Any]) -> ArchIR:
    """Merge the latest weights / profile results into a freshly analyzed IR."""
    from archlens.analyzers.tier3_host import merge_tier3
    from archlens.analyzers.tier4_host import merge_tier4

    w = overlays.get("weights")
    if w:  # re-match keys against the *current* graph (the code may have changed since the job)
        rm = remap_for(ctx, w["payload"], Path(w["path"]))
        w["remap"], w["transform"] = rm.as_json(), rm.transform
        ir = merge_tier3(ir, w["payload"], rm)
    p = overlays.get("profile")
    if p:
        ir = merge_tier4(ir, p["payload"], str(ctx.root.resolve()))
    return ir


def combine_profile(prev: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """Later jobs add/replace tasks; earlier task results stay visible."""
    if not prev or prev["payload"].get("device", {}).get("name") != new["payload"].get("device", {}).get("name"):
        return new
    tasks = {**prev["payload"].get("tasks", {}), **new["payload"].get("tasks", {})}
    payload = {**new["payload"], "tasks": tasks}
    return _profile_result(payload)
