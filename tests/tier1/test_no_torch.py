"""Exit gate: Tier 1 must work with no torch installed and must never import it."""

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

import archlens

pytestmark = pytest.mark.notorch
PKG = Path(archlens.__file__).parent
WORKER_DIRS = {"tier2_meta", "tier3_weights", "tier4_profile", "_wire"}


def test_torch_is_not_installed_here():
    assert importlib.util.find_spec("torch") is None, "tests/tier1 must run in a torch-free env"


def test_analysis_never_imports_torch(examples):
    code = (
        "import sys\n"
        "from archlens.analyzers.tier1_ast.analyze import analyze_tier1\n"
        f"analyze_tier1({str(examples / 'mini_dit')!r})\n"
        "import archlens.cli\n"
        "bad = [m for m in sys.modules if m == 'torch' or m.startswith(('torch.', 'numpy'))]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_core_source_has_no_ml_imports():
    offenders = []
    for py in PKG.rglob("*.py"):
        if WORKER_DIRS & set(py.relative_to(PKG).parts):
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                names = [n.module]
            for name in names:
                if name.split(".")[0] in {"torch", "numpy", "safetensors", "onnx", "onnxruntime"}:
                    offenders.append(f"{py.relative_to(PKG)}: {name}")
    assert not offenders, offenders
