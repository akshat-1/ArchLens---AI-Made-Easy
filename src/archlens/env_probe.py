"""Python environment scanner + fast capability probe (never imports torch in-process)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROBE_SCRIPT = r"""
import json, sys, importlib.util as u
out = {"python": sys.version.split()[0], "executable": sys.executable,
       "torch": None, "cuda": False, "cuda_version": None, "rocm": False, "hip_version": None,
       "mps": False, "device_count": 0, "safetensors": False, "onnx": False, "onnxruntime": False}
for m in ("safetensors", "onnx", "onnxruntime"):
    out[m] = u.find_spec(m) is not None
for m in ("tensorflow", "keras", "jax", "flax"):  # versions only: importing TF/JAX takes seconds
    out[m] = None
    if u.find_spec(m) is not None:
        try:
            import importlib.metadata as md
            out[m] = md.version(m)
        except Exception:
            out[m] = "?"
if u.find_spec("torch") is not None:
    try:
        import torch
        out["torch"] = torch.__version__
        hip = getattr(torch.version, "hip", None)
        out["hip_version"] = hip
        out["rocm"] = bool(hip) and torch.cuda.is_available()
        out["cuda"] = (not hip) and torch.cuda.is_available()
        out["cuda_version"] = torch.version.cuda
        out["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        mps = getattr(torch.backends, "mps", None)
        out["mps"] = bool(mps and mps.is_available())
    except Exception as e:  # broken torch install
        out["torch_error"] = repr(e)
print(json.dumps(out))
"""


@dataclass
class EnvCandidate:
    python: str
    source: str  # "VIRTUAL_ENV" | "repo .venv" | "conda" | "manual" | ...


@dataclass
class ProbeResult:
    python: str
    ok: bool
    version: str | None = None
    torch: str | None = None
    cuda: bool = False
    cuda_version: str | None = None
    rocm: bool = False
    mps: bool = False
    device_count: int = 0
    safetensors: bool = False
    onnx: bool = False
    onnxruntime: bool = False
    tensorflow: str | None = None
    keras: str | None = None
    jax: str | None = None
    flax: str | None = None
    error: str | None = None
    extra: dict = field(default_factory=dict)

    def has(self, framework: str) -> bool:
        """Can this interpreter run the Tier 2 worker for ``framework`` (pytorch | tensorflow | jax)?"""
        if framework == "tensorflow":
            return bool(self.keras or self.tensorflow)
        if framework == "jax":
            return bool(self.jax and self.flax)
        return bool(self.torch)

    @property
    def best_device(self) -> str:
        if self.cuda:
            return "cuda"
        if self.rocm:
            return "rocm"
        if self.mps:
            return "mps"
        return "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


def _venv_python(prefix: Path) -> Path:
    if os.name == "nt":
        return prefix / "Scripts" / "python.exe"
    return prefix / "bin" / "python"


def scan_environments(repo: Path | None = None) -> list[EnvCandidate]:
    """Find plausible interpreters: active venv, repo venvs, conda/mamba, uv/poetry envs."""
    found: list[EnvCandidate] = []
    seen: set[str] = set()

    def add(prefix_or_python: Path, source: str, is_python: bool = False) -> None:
        py = prefix_or_python if is_python else _venv_python(prefix_or_python)
        try:
            key = str(py.resolve()) if py.exists() else ""
        except OSError:
            key = ""
        if key and key not in seen and py.is_file():
            seen.add(key)
            found.append(EnvCandidate(python=str(py), source=source))

    if venv := os.environ.get("VIRTUAL_ENV"):
        add(Path(venv), "VIRTUAL_ENV")
    if repo is not None:
        for name in (".venv", "venv", "env"):
            add(Path(repo) / name, f"repo {name}")
    for name in (".venv", "venv"):
        add(Path.cwd() / name, f"cwd {name}")
    if conda := os.environ.get("CONDA_PREFIX"):
        add(Path(conda), "conda (active)")
    for base in (os.environ.get("MAMBA_ROOT_PREFIX"), os.environ.get("CONDA_ROOT")):
        if base:
            envs = Path(base) / "envs"
            if envs.is_dir():
                for d in sorted(envs.iterdir()):
                    add(d, "conda env")
    for base in (Path.home() / "miniconda3", Path.home() / "anaconda3", Path.home() / "mambaforge",
                 Path.home() / "miniforge3"):
        envs = base / "envs"
        if envs.is_dir():
            for d in sorted(envs.iterdir()):
                add(d, "conda env")
    poetry_cache = Path.home() / ".cache" / "pypoetry" / "virtualenvs"
    if poetry_cache.is_dir():
        for d in sorted(poetry_cache.iterdir()):
            add(d, "poetry")
    from archlens.config import default_venv_dir

    add(default_venv_dir(), "archlens managed")
    return found


def probe_interpreter(python: str, timeout: float = 20.0) -> ProbeResult:
    """Run a tiny probe in a subprocess. Importing torch can take a few seconds cold."""
    if not python or not Path(python).exists():
        return ProbeResult(python=python, ok=False, error="interpreter not found")
    try:
        res = subprocess.run(
            [python, "-I", "-c", PROBE_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ProbeResult(python=python, ok=False, error=f"probe timed out after {timeout}s")
    except OSError as e:
        return ProbeResult(python=python, ok=False, error=str(e))
    if res.returncode != 0:
        return ProbeResult(python=python, ok=False, error=res.stderr.strip()[-500:])
    try:
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return ProbeResult(python=python, ok=False, error="unparseable probe output")
    return ProbeResult(
        python=python,
        ok=True,
        version=data.get("python"),
        torch=data.get("torch"),
        cuda=bool(data.get("cuda")),
        cuda_version=data.get("cuda_version"),
        rocm=bool(data.get("rocm")),
        mps=bool(data.get("mps")),
        device_count=int(data.get("device_count") or 0),
        safetensors=bool(data.get("safetensors")),
        onnx=bool(data.get("onnx")),
        onnxruntime=bool(data.get("onnxruntime")),
        tensorflow=data.get("tensorflow"),
        keras=data.get("keras"),
        jax=data.get("jax"),
        flax=data.get("flax"),
        error=data.get("torch_error"),
    )


@dataclass
class LocalGpu:
    kind: str  # "nvidia" | "rocm" | "apple" | "none"
    detail: str = ""


def detect_local_gpu() -> LocalGpu:
    """Detect GPU without torch (used when creating a dedicated env)."""
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return LocalGpu("nvidia", res.stdout.strip().splitlines()[0])
        except (OSError, subprocess.SubprocessError):
            pass
    if shutil.which("rocminfo") or Path("/opt/rocm").is_dir():
        return LocalGpu("rocm", "ROCm runtime detected")
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return LocalGpu("apple", "Apple Silicon (MPS)")
    return LocalGpu("none")


def torch_index_url(gpu: LocalGpu, want_gpu: bool) -> str | None:
    """PyTorch wheel index for the chosen flavor (None = default PyPI index)."""
    if not want_gpu or gpu.kind == "none":
        return None if sys.platform == "darwin" else "https://download.pytorch.org/whl/cpu"
    if gpu.kind == "rocm":
        return "https://download.pytorch.org/whl/rocm6.2"
    return None  # PyPI default wheels ship CUDA on Linux/Windows; MPS on macOS
