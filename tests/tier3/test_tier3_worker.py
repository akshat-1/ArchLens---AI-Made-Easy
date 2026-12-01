"""Tier 3 worker in the real torch interpreter (ARCHLENS_TEST_WORKER_PYTHON), on CPU."""

from __future__ import annotations

import subprocess
import textwrap

import pytest

from archlens.jobs.worker_launcher import run_worker

pytestmark = pytest.mark.torch


@pytest.fixture(autouse=True)
def _rt(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHLENS_CACHE_HOME", str(tmp_path / "rt"))


def _t3(py, tmp_path, **req):
    run = run_worker(py, "tier3", {"device": "cpu", "spectral": "on", **req}, tmp_path, timeout=300)
    return run.response


def _torch(py, tmp_path, code):
    subprocess.run([py, "-c", textwrap.dedent(code)], cwd=tmp_path, check=True, capture_output=True)


def test_micro_checkpoint_nan_and_dead_channel(torch_python, tmp_path, examples):
    """Exit gate: the NaN and the dead channel in examples/micro_weights.safetensors are found."""
    r = _t3(torch_python, tmp_path, weights=str(examples / "micro_weights.safetensors"))
    assert r.status == "ok", r.error
    t = r.payload["tensors"]
    assert t["stem.conv.weight"]["nan"] == 1
    assert t["stage2.0.conv2.weight"]["dead_idx"] == [3] and t["stage2.0.conv2.weight"]["dead_units"] == 1
    assert sum(v.get("nan", 0) for v in t.values()) == 1
    assert sum(v.get("dead_units", 0) for v in t.values()) == 1
    hf = t["head.fc.weight"]
    assert hf["spectral_norm"] > 0 and 0 < hf["effective_rank_ratio"] <= 1 and hf["condition_number"] >= 1


def test_unsafe_pickle_rejected_unless_allowed(torch_python, tmp_path):
    """Exit gate: a .pt pickling a custom class is refused under weights_only unless explicitly allowed."""
    (tmp_path / "evil_mod.py").write_text("class Payload:\n    def __init__(self):\n        self.x = 1\n")
    _torch(torch_python, tmp_path, """
        import torch, evil_mod
        torch.save({"model": {"w": torch.ones(2, 2)}, "extra": evil_mod.Payload()}, "evil.pt")
        torch.save({"model": {"w": torch.ones(2, 2)}, "optimizer": {"state": {}}, "epoch": 3}, "plain.pt")
    """)
    r = _t3(torch_python, tmp_path, weights=str(tmp_path / "evil.pt"))
    assert r.status == "error" and r.error.type == "UnsafePickleRejected"
    assert "--allow-unsafe-pickle" in r.error.message
    ok = _t3(torch_python, tmp_path, weights=str(tmp_path / "evil.pt"), allow_unsafe_pickle=True)
    assert ok.status == "ok" and list(ok.payload["tensors"]) == ["w"]
    plain = _t3(torch_python, tmp_path, weights=str(tmp_path / "plain.pt"))
    assert plain.status == "ok" and plain.payload["metadata"] == {"container_key": "model"}


def test_checkpoint_drift(torch_python, tmp_path):
    _torch(torch_python, tmp_path, """
        import torch
        torch.manual_seed(0)
        a = {"enc.weight": torch.randn(8, 8), "frozen.weight": torch.randn(4, 4)}
        b = {"enc.weight": a["enc.weight"] * 1.1, "frozen.weight": a["frozen.weight"].clone()}
        torch.save(a, "a.pt"); torch.save(b, "b.pt")
    """)
    r = _t3(torch_python, tmp_path, weights=str(tmp_path / "b.pt"), weights_before=str(tmp_path / "a.pt"))
    t = r.payload["tensors"]
    assert t["enc.weight"]["drift_rel"] == pytest.approx(0.1, rel=1e-3) and t["enc.weight"]["cosine"] == pytest.approx(1.0)
    assert t["frozen.weight"]["drift_rel"] == 0.0
