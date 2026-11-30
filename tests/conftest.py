from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path_factory, monkeypatch):
    """Never touch the developer's real ~/.config/archlens."""
    base = tmp_path_factory.mktemp("xdg")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(base / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(base / "data"))
    yield


@pytest.fixture
def examples() -> Path:
    return EXAMPLES


@pytest.fixture
def make_repo(tmp_path):
    def _make(files: dict[str, str]) -> Path:
        for rel, content in files.items():
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
        return tmp_path

    return _make


def worker_python() -> str | None:
    env = os.environ.get("ARCHLENS_TEST_WORKER_PYTHON")
    return env if env and Path(env).exists() else None


@pytest.fixture
def torch_python() -> str:
    py = worker_python()
    if py is None:
        pytest.skip("no torch worker interpreter (set ARCHLENS_TEST_WORKER_PYTHON)")
    return py
