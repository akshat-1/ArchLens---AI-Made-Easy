"""`archlens init` onboarding wizard (spec §4)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import typer

from archlens.config import default_venv_dir, global_config_path, write_global_config
from archlens.env_probe import (
    ProbeResult,
    detect_local_gpu,
    probe_interpreter,
    scan_environments,
    torch_index_url,
)


def _describe(p: ProbeResult) -> str:
    if not p.ok:
        return f"unusable ({p.error})"
    if not p.torch:
        return f"Python {p.version}, no torch (Tier 1 only)"
    dev = p.best_device
    extra = ", safetensors" if p.safetensors else ""
    return f"Python {p.version}, torch {p.torch} [{dev}]{extra}"


def configure_static_only() -> Path:
    return write_global_config({"environment": {"mode": "static_only", "python_path": ""}})


def configure_framework_link(python: str, framework: str) -> tuple[Path, ProbeResult]:
    """Worker interpreter for TensorFlow (``tf``) or JAX (``jax``) models."""
    fw = {"tf": "tensorflow", "tensorflow": "tensorflow", "keras": "tensorflow", "jax": "jax", "flax": "jax"}.get(framework)
    if fw is None:
        raise typer.BadParameter(f"unknown framework {framework!r}: use tf or jax")
    probe = probe_interpreter(python)
    if not probe.ok:
        raise typer.BadParameter(f"Interpreter {python!r} failed the probe: {probe.error}")
    if not probe.has(fw):
        need = "keras (or tensorflow)" if fw == "tensorflow" else "jax and flax"
        raise typer.BadParameter(f"{python} has no {need} installed.")
    key = "python_path_tf" if fw == "tensorflow" else "python_path_jax"
    return write_global_config({"environment": {key: probe.python}}), probe


def configure_link(python: str, *, require_torch: bool = True) -> tuple[Path, ProbeResult]:
    probe = probe_interpreter(python)
    if not probe.ok:
        raise typer.BadParameter(f"Interpreter {python!r} failed the probe: {probe.error}")
    if require_torch and not probe.torch:
        raise typer.BadParameter(
            f"{python} has no torch installed; Tiers 2-4 need it. "
            "Install torch there, or use the static-only mode."
        )
    path = write_global_config(
        {
            "environment": {"mode": "auto", "python_path": probe.python},
            "defaults": {"device": "auto"},
        }
    )
    return path, probe


def create_dedicated_env(want_gpu: bool | None = None, echo=typer.echo) -> tuple[Path, ProbeResult]:
    venv = default_venv_dir()
    gpu = detect_local_gpu()
    if want_gpu is None:
        want_gpu = gpu.kind != "none"
    echo(f"Creating dedicated environment at {venv} (GPU: {gpu.kind} {gpu.detail})")
    uv = shutil.which("uv")
    py = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if uv:
        subprocess.run([uv, "venv", str(venv), "--python", "3.11"], check=True)
        install = [uv, "pip", "install", "--python", str(py)]
    else:
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
        install = [str(py), "-m", "pip", "install"]
    index = torch_index_url(gpu, want_gpu)
    cmd = [*install, "torch"]
    if index:
        cmd += ["--index-url", index]
    subprocess.run(cmd, check=True)
    subprocess.run([*install, "safetensors", "onnx"], check=True)
    return configure_link(str(py))


def run_wizard(repo: Path | None = None, echo=typer.echo) -> Path:
    echo("Welcome to ArchLens! Choose how heavy analysis (Tiers 2-4) should run:\n")
    echo("  1) Link an existing Python environment (with torch)")
    echo("  2) Create a dedicated ArchLens environment")
    echo("  3) Skip — Tier 1 static analysis only (no torch needed)\n")
    choice = typer.prompt("Choice", default="1" if scan_environments(repo) else "3")
    if choice.strip() == "3":
        path = configure_static_only()
        echo(f"Static-only mode saved to {path}. Upgrade later with `archlens config --venv PATH`.")
        return path
    if choice.strip() == "2":
        want_gpu = detect_local_gpu().kind != "none"
        want_gpu = typer.confirm("Install GPU-enabled PyTorch?", default=want_gpu)
        path, probe = create_dedicated_env(want_gpu, echo=echo)
        echo(f"Linked {probe.python}: {_describe(probe)}")
        return path
    candidates = scan_environments(repo)
    probes = []
    for i, c in enumerate(candidates, 1):
        p = probe_interpreter(c.python)
        probes.append(p)
        echo(f"  [{i}] {c.python}  ({c.source}) — {_describe(p)}")
    echo(f"  [{len(candidates) + 1}] Enter a path manually")
    sel = typer.prompt("Select", default="1" if candidates else str(len(candidates) + 1))
    try:
        idx = int(sel)
    except ValueError:
        idx = len(candidates) + 1
    python = candidates[idx - 1].python if 1 <= idx <= len(candidates) else typer.prompt(
        "Path to python interpreter"
    )
    path, probe = configure_link(python)
    echo(f"Linked {probe.python}: {_describe(probe)}  → {path}")
    return path


def needs_onboarding() -> bool:
    return not global_config_path().is_file()
