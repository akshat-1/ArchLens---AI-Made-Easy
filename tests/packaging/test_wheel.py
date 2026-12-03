"""Exit gate (M2): the wheel ships the built dashboard and `archlens demo` serves it with no Node."""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.packaging, pytest.mark.notorch]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv not available")
@pytest.mark.skipif(not (ROOT / "src/archlens/web_dist/index.html").is_file(), reason="frontend not built")
def test_wheel_installs_and_demo_serves_dashboard(tmp_path):
    dist = tmp_path / "dist"
    subprocess.run(["uv", "build", "--wheel", "-q", "-o", str(dist)], cwd=ROOT, check=True)
    wheel = next(dist.glob("archlens_ml-*.whl"))
    import zipfile

    names = zipfile.ZipFile(wheel).namelist()
    assert "archlens/web_dist/index.html" in names
    assert any(n.startswith("archlens/web_dist/assets/") and n.endswith(".js") for n in names)
    assert "archlens/examples/mini_dit/model.py" in names
    assert "archlens/data/hardware.toml" in names  # roofline table
    assert "archlens/examples/mini_dit.archlens" in names  # 4-tier demo report
    assert "archlens/analyzers/tier2_meta/worker.py" in names and "archlens/_wire/protocol.py" in names
    assert {"archlens/analyzers/tier3_weights/worker.py", "archlens/analyzers/tier4_profile/worker.py",
            "archlens/_wire/device_backend.py", "archlens/jobs/runner.py", "archlens/jobs/tasks.py"} <= set(names)

    venv = tmp_path / "venv"
    subprocess.run(["uv", "venv", "-q", "--python", f"{sys.version_info.major}.{sys.version_info.minor}", str(venv)], check=True)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(py), str(wheel)], check=True)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV",)}
    env["PATH"] = str(py.parent)  # only the fresh venv: no Node.js, no system tools
    assert shutil.which("node", path=env["PATH"]) is None, "test must run without Node.js on PATH"
    port = _free_port()
    proc = subprocess.Popen([str(py), "-m", "archlens", "demo", "--no-browser", "--port", str(port)],
                            cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/api/meta", timeout=1)
                break
            except OSError:
                if proc.poll() is not None:
                    raise AssertionError(proc.stdout.read().decode()) from None
                time.sleep(0.1)
        html = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert '<div id="root">' in html and "/assets/" in html
        meta = json.loads(urllib.request.urlopen(base + "/api/meta", timeout=5).read())
        assert meta["frontend_built"] and meta["read_only"]
        ir = json.loads(urllib.request.urlopen(base + "/api/projects/mini-dit/ir", timeout=10).read())
        assert ir["model_meta"]["class_name"] == "MiniDiT"
        # The editor works from the installed wheel (read-only demo: verify yes, apply no).
        patch = {"base_repo_hash": ir["repo_hash"], "operations": [
            {"op": "UPDATE_PARAM", "node_id": "blocks.0.norm1", "param": "eps", "value": 1e-5}]}
        req = urllib.request.Request(base + "/api/projects/mini-dit/edit/verify?quick=true",
                                     data=json.dumps(patch).encode(), headers={"Content-Type": "application/json"})
        rep = json.loads(urllib.request.urlopen(req, timeout=30).read())["report"]
        assert rep["ok"] and "eps=1e-5" in rep["diffs"][0]["unified_diff"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)
