"""Tier 4 tasks on CPU micro-models through the real worker (ARCHLENS_TEST_WORKER_PYTHON)."""

from __future__ import annotations

import pytest

from archlens.analyzers.orchestrator import inspect_repo
from archlens.config import Settings
from archlens.jobs.tasks import JobContext, profile_run

pytestmark = pytest.mark.torch

MICRO = {
    "model.py": """
        import torch
        import torch.nn as nn


        class Block(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.conv = nn.Conv2d(c, c, 3, padding=1)
                self.bn = nn.BatchNorm2d(c)
                self.act = nn.ReLU()

            def forward(self, x):
                return x + self.act(self.bn(self.conv(x)))


        class MicroCNN(nn.Module):
            def __init__(self, c=8, depth=3, classes=5):
                super().__init__()
                self.stem = nn.Conv2d(3, c, 3, padding=1)
                self.dead = nn.ReLU()
                self.blocks = nn.Sequential(*[Block(c) for _ in range(depth)])
                self.attn = nn.Linear(c, c)
                self.head = nn.Linear(c, classes)

            def forward(self, x):
                x = self.blocks(self.stem(x)) - 100.0   # pushes everything negative
                z = self.dead(x)                          # -> a dead ReLU
                h = z.mean(dim=(2, 3)) + x.mean(dim=(2, 3))
                w = torch.softmax(self.attn(torch.tanh(h * 0.01)), dim=-1)   # attention-style softmax
                if h.sum().item() > 0:                     # graph break for torch.compile
                    h = h * 2
                return self.head(h * w)
    """,
    ".archlens.toml": """
        [model]
        input_shapes = { x = [2, 3, 16, 16] }
    """,
}


def _settings(py):
    return Settings.model_validate({"environment": {"python_path": py, "auto_detect_repo_venv": False},
                                    "defaults": {"device": "cpu"}, "model": {"input_shapes": {"x": [2, 3, 16, 16]}}})


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    import os
    import textwrap
    from pathlib import Path

    py = os.environ.get("ARCHLENS_TEST_WORKER_PYTHON")
    if not py or not Path(py).exists():
        pytest.skip("no torch worker interpreter (set ARCHLENS_TEST_WORKER_PYTHON)")
    base = tmp_path_factory.mktemp("t4")
    mp = pytest.MonkeyPatch()
    mp.setenv("ARCHLENS_CACHE_DIR", str(base / "cache"))
    mp.setenv("ARCHLENS_CACHE_HOME", str(base / "rt"))
    repo = base / "repo"
    for rel, content in MICRO.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    s = _settings(py)
    res = inspect_repo(repo, s, "2")
    assert res.effective_tier == 2, res.banners
    yield JobContext(repo, s, py, res.tier1, res.ir, res.tier2)
    mp.undo()


@pytest.fixture(scope="module")
def all_tasks(ctx):
    """One worker run with every task, shared by the tests below (keeps the suite fast)."""
    return profile_run(ctx, {"tasks": ["profile", "batch", "stress", "quant", "compile", "erf"], "time_budget_s": 30,
                             "max_batch": 64})


def test_all_tasks_on_cpu(all_tasks):
    t = all_tasks["payload"]["tasks"]
    assert not [k for k, v in t.items() if v.get("error")], {k: v.get("error") for k, v in t.items()}
    p = t["profile"]
    assert p["fwd_ms"] > 0 and p["step_ms"] > 0 and p["peak_bytes"] > p["resident_bytes"] > 0
    assert p["modules"]["blocks.0.conv"]["fwd_ms"] > 0 and p["modules"]["blocks.0.conv"]["mem_bytes"] == 2 * 8 * 16 * 16 * 4
    b = t["batch"]
    assert b["max_batch"] >= 2 and b["method"] == "extrapolated"
    assert b["checkpointing"] and b["checkpointing"][0]["container"] == "blocks"
    s = t["stress"]
    assert len(s["losses"]) == 3 and not s["nonfinite_grads"]
    assert s["modules"]["dead"]["dead_activation_pct"] == 100.0
    assert s["modules"]["attn"]["attention_entropy"] is None  # softmax runs in the parent's forward
    assert s["modules"][""]["attention_entropy"] is not None and 0 < s["modules"][""]["attention_entropy"] <= 1
    assert s["modules"]["head"]["grad_l2"] > 0 and s["modules"]["head"]["amp_cosine"] > 0.9
    q = t["quant"]
    assert set(q["layers"]) >= {"stem", "head", "blocks.0.conv"} and q["layers"]["head"]["int8_mse"] < 1e-2
    assert set(q["keep_list"]) == {"int4", "int8", "keep_high_precision"}
    c = t["compile"]
    assert c["graph_break_count"] >= 1 and any("item" in b["reason"].lower() or "scalar" in b["reason"].lower()
                                              for b in c["breaks"])
    e = t["erf"]
    assert e["input"] == "x" and len(e["heatmap"]) == 16 and 0 < e["area_frac"] <= 1


def test_merge_onto_graph_and_diagnostics(ctx, all_tasks):
    from archlens.analyzers.tier4_host import merge_tier4

    ir = merge_tier4(ctx.ir, all_tasks["payload"], str(ctx.root.resolve()))
    nodes = {n.id: n for n in ir.nodes}
    assert nodes["blocks.0.conv"].tier4_profile.fwd_ms > 0
    assert nodes["blocks.0.conv"].tier4_profile.device == "cpu"
    codes = {d.code for d in ir.diagnostics}
    assert "DEAD_ACTIVATIONS" in codes and "GRAPH_BREAK" in codes
    gb = next(d for d in ir.diagnostics if d.code == "GRAPH_BREAK")
    assert "model.py:" in gb.message
    assert 4 in ir.active_tiers


def test_empirical_benchmark_stage_in_verify(ctx):
    """Edit Page stage 4: real training step on the current vs the edited code."""
    from archlens.editor.verifier import verify
    from archlens.ir.patch_schema import EditPatch
    from archlens.repo import repo_hash

    patch = EditPatch.model_validate({
        "base_repo_hash": repo_hash(ctx.root), "run_empirical_benchmark": True,
        "operations": [{"op": "UPDATE_PARAM", "node_id": "head", "param": "out_features", "value": 7}],
    })
    res = verify(ctx.root, patch, ctx.settings, base_ir=ctx.ir, python=ctx.python,
                 base_tier1=ctx.tier1, base_tier2=ctx.tier2)
    st = {s.name: s for s in res.report.stages}
    assert res.report.ok, [(s.name, s.messages) for s in res.report.stages]
    assert st["empirical_benchmark"].status in ("passed", "warning")
    msgs = " | ".join(st["empirical_benchmark"].messages)
    assert "step time" in msgs and "peak memory" in msgs and "finite" in msgs
