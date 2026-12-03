"""Tier selection and result merging. Never crashes the session: falls back to Tier 1."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from archlens.analyzers.tier1_ast.analyze import Tier1Result, analyze_tier1
from archlens.config import Settings
from archlens.ir.schema import ArchIR, Diagnostic

TierRequest = str  # "auto" | "1" | "2" | "3" | "4"


@dataclass
class InspectResult:
    ir: ArchIR
    requested_tier: TierRequest
    effective_tier: int
    banners: list[str] = field(default_factory=list)
    tier1: Tier1Result | None = None
    tier2_cached: bool = False
    worker_python: str | None = None
    tier2: Any = None  # Tier2Payload when Tier 2 ran (inputs + exact state_dict shapes for Tiers 3/4)


def _repo_venv_python(repo: Path) -> str | None:
    for rel in (".venv/bin/python", "venv/bin/python", ".venv/Scripts/python.exe", "venv/Scripts/python.exe"):
        p = repo / rel
        if p.exists():
            return str(p)
    return None


_PROBED: dict[tuple[str, str], bool] = {}
FRAMEWORK_LABEL = {"pytorch": "torch", "tensorflow": "TensorFlow / Keras", "jax": "JAX + Flax"}
FRAMEWORK_FLAG = {"tensorflow": "tf", "jax": "jax"}


def _has(python: str, framework: str = "pytorch") -> bool:
    if (python, framework) not in _PROBED:
        from archlens.env_probe import probe_interpreter

        r = probe_interpreter(python, timeout=10.0)
        _PROBED[(python, framework)] = bool(r.ok and r.has(framework))
    return _PROBED[(python, framework)]


def _has_torch(python: str) -> bool:
    return _has(python, "pytorch")


def worker_python(settings: Settings, repo: Path | None = None, framework: str = "pytorch") -> str | None:
    """Interpreter for the model's framework: the repo's own venv, the per-framework path, then python_path."""
    env = settings.environment
    if env.mode == "static_only":
        return None
    if repo is not None and env.auto_detect_repo_venv:
        cand = _repo_venv_python(repo)
        if cand and _has(cand, framework):
            return cand
    specific = {"tensorflow": env.python_path_tf, "jax": env.python_path_jax}.get(framework)
    if specific and Path(specific).exists():
        return specific
    if env.python_path and Path(env.python_path).exists():
        if framework == "pytorch" or _has(env.python_path, framework):
            return env.python_path
    return None


def resolve_tier(requested: TierRequest, settings: Settings, python: str | None = None,
                 framework: str = "pytorch") -> tuple[int, list[str]]:
    banners: list[str] = []
    if requested == "auto":
        return (2 if python else 1), banners
    want = int(requested)
    if want <= 1:
        return 1, banners
    if python is None:
        if framework != "pytorch":
            flag = FRAMEWORK_FLAG[framework]
            banners.append(
                f"Tier {want} requested but no Python environment with {FRAMEWORK_LABEL[framework]} is "
                f"configured. Showing Tier 1. Run `archlens config --venv /path/to/python --framework {flag}`."
            )
            return 1, banners
        banners.append(
            f"Tier {want} requested but no Python environment with torch is configured "
            "(static-only mode). Showing Tier 1. Run `archlens config --venv /path/to/python`."
        )
        return 1, banners
    return 2, banners  # Tiers 3/4 run as jobs on top of the Tier 2 result (see archlens.jobs.tasks)


def _with_banners(ir: ArchIR, banners: list[tuple[str, str, str]]) -> ArchIR:
    if not banners:
        return ir
    start = 1 + sum(1 for d in ir.diagnostics if d.id.startswith("env_"))
    extra = [
        Diagnostic(id=f"env_{i:03d}", severity=sev, category="env", code=code, message=msg)  # type: ignore[arg-type]
        for i, (code, sev, msg) in enumerate(banners, start)
    ]
    return ir.model_copy(update={"diagnostics": [*extra, *ir.diagnostics]})


def inspect_repo(
    repo: Path,
    settings: Settings,
    tier: TierRequest = "auto",
    entry: str | None = None,
    cache: bool = True,
    on_progress: Callable[[float, str], None] | None = None,
) -> InspectResult:
    repo = Path(repo).resolve()
    t1 = analyze_tier1(repo, entry or settings.model.entry, settings.model.input_shapes, settings.model.init_kwargs)
    ir = t1.ir
    framework = ir.model_meta.framework if ir.model_meta is not None else "pytorch"
    python = worker_python(settings, repo, framework)
    effective, notes = resolve_tier(tier, settings, python, framework)
    fail_sev = "error" if settings.environment.mode == "strict" else "warning"
    banners: list[tuple[str, str, str]] = [("TIER_UNAVAILABLE", "info", n) for n in notes]
    cached = False
    tier2_payload = None
    if effective >= 2 and python:
        from archlens.analyzers.roofline import annotate_bounds
        from archlens.analyzers.tier2_host import run_tier2
        from archlens.ir.merge import merge_tier2
        from archlens.jobs.cache import ensure_state_dir, resolve_cache_dir

        cache_dir = None
        if cache:
            cache_dir = resolve_cache_dir(repo, settings.defaults.cache_dir)
            if not os.environ.get("ARCHLENS_CACHE_DIR") and cache_dir.is_relative_to(repo / ".archlens"):
                try:
                    ensure_state_dir(repo)
                except OSError:
                    cache_dir = None
        out = run_tier2(t1, settings, repo, python, cache_dir, settings.model.tier2_timeout_s, on_progress)
        cached = out.cached
        for n in (out.request or {}).get("host_notes", []):
            banners.append(("TIER2_NOTE", "info", f"Tier 2: {n}"))
        if out.payload is not None:
            tier2_payload = out.payload
            ir = merge_tier2(ir, out.payload)
            ir = annotate_bounds(ir, settings.defaults.hardware)
            for w in (out.response.warnings if out.response else []):
                if not w.startswith(("Forward pass could not be traced", "forward() stopped at")):
                    banners.append(("TIER2_NOTE", "info", f"Tier 2: {w}"))
        else:
            effective = 1
            if out.banner:
                banners.append(("TIER2_UNAVAILABLE", fail_sev, out.banner))
    ir = _with_banners(ir, banners)
    return InspectResult(ir=ir, requested_tier=tier, effective_tier=effective, banners=[b[2] for b in banners],
                         tier1=t1, tier2_cached=cached, worker_python=python, tier2=tier2_payload)
