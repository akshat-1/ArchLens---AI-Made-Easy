import sys

import pytest

from archlens.env_probe import (
    LocalGpu,
    _venv_python,
    probe_interpreter,
    scan_environments,
    torch_index_url,
)

pytestmark = pytest.mark.notorch


def test_probe_current_interpreter():
    r = probe_interpreter(sys.executable)
    assert r.ok and r.version and r.torch is None and r.best_device == "cpu"


def test_probe_missing_interpreter():
    r = probe_interpreter("/definitely/not/python")
    assert not r.ok and "not found" in r.error


def test_scan_finds_active_and_repo_venvs(tmp_path, monkeypatch):
    py = _venv_python(tmp_path / "proj" / ".venv")  # bin/python, or Scripts\\python.exe on Windows
    py.parent.mkdir(parents=True)
    if sys.platform == "win32":
        py.write_bytes(b"")  # symlinks need admin rights on Windows; scanning only checks the file exists
    else:
        py.symlink_to(sys.executable)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    found = scan_environments(tmp_path / "proj")
    assert any(c.source == "repo .venv" for c in found)


def test_torch_index_selection():
    assert torch_index_url(LocalGpu("none"), False) in (None, "https://download.pytorch.org/whl/cpu")
    assert torch_index_url(LocalGpu("nvidia"), True) is None
    assert "rocm" in torch_index_url(LocalGpu("rocm"), True)
