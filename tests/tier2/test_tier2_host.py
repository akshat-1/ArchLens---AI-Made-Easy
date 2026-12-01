"""Torch-free Tier 2 host logic: runtime staging, fallback, merge and roofline."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from archlens.analyzers.orchestrator import inspect_repo
from archlens.analyzers.roofline import hardware_table, roofline
from archlens.config import Settings
from archlens.ir.merge import map_path, merge_tier2
from archlens.ir.schema import ArchIR, Edge, ModelMeta, Node
from archlens.ir.worker_schema import Tier2Payload
from archlens.jobs import worker_launcher

pytestmark = pytest.mark.notorch
ALLOWED = set(sys.stdlib_module_names) | {"torch", "archlens", "safetensors", "onnx", "onnxruntime"}


def test_worker_runtime_is_stdlib_plus_torch_only():
    bad = []
    for rel, path in worker_launcher._runtime_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                mods = [n.module]
            for m in mods:
                if m.split(".")[0] not in ALLOWED:
                    bad.append(f"{rel}: {m}")
                if m.startswith("archlens.") and not m.startswith(("archlens._wire", "archlens.analyzers.tier2_meta", "archlens.version")):
                    bad.append(f"{rel}: {m} (not staged)")
    assert not bad, bad


def test_stage_runtime_is_minimal_and_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHLENS_CACHE_HOME", str(tmp_path))
    a = worker_launcher.stage_runtime()
    b = worker_launcher.stage_runtime()
    assert a == b
    files = sorted(p.relative_to(a).as_posix() for p in a.rglob("*.py"))
    assert "archlens/_wire/protocol.py" in files
    assert "archlens/analyzers/tier2_meta/worker.py" in files
    assert not any("server" in f or "editor" in f or "tier1_ast" in f for f in files)


def test_interpreter_without_torch_falls_back(examples, monkeypatch, tmp_path):
    monkeypatch.setenv("ARCHLENS_CACHE_HOME", str(tmp_path))
    s = Settings.model_validate({"environment": {"python_path": sys.executable, "auto_detect_repo_venv": False}})
    res = inspect_repo(examples / "mini_dit", s, "2", cache=False)
    assert res.effective_tier == 1
    assert len(res.ir.nodes) > 40  # the full Tier 1 graph is still served
    d = next(d for d in res.ir.diagnostics if d.code == "TIER2_UNAVAILABLE")
    assert "torch" in d.message and "archlens config --venv" in d.message


def test_static_only_mode_never_launches(examples, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("worker must not run in static_only mode")

    monkeypatch.setattr(worker_launcher, "run_worker", boom)
    s = Settings.model_validate({"environment": {"mode": "static_only", "python_path": sys.executable}})
    assert inspect_repo(examples / "mini_dit", s, "auto").effective_tier == 1


def test_map_path_collapsed_repeats():
    ids = {"blocks", "blocks.0", "blocks.0.attn", "head", "stages.0", "stages.0.blocks.0"}
    assert map_path("blocks.3", ids) == ("blocks.0", 3, False)
    assert map_path("blocks.3.attn", ids) == ("blocks.0.attn", 0, True)
    assert map_path("stages.1.blocks.2", ids) == ("stages.0.blocks.0", 2, True)
    assert map_path("head", ids) == ("head", 0, False)
    assert map_path("nope.1", ids)[0] is None


def _payload(**kw) -> Tier2Payload:
    rec = lambda p, out: {"type": "Linear", "class_ref": "torch.nn.modules.linear.Linear", "params": p,  # noqa: E731
                          "trainable": p, "leaf": True,
                          "calls": [{"in": [[2, 8]], "out": out, "flops": 2 * 2 * p, "act_bytes_fp16": 32}]}
    mods = {"": {"type": "Net", "class_ref": "m.Net", "params": 300, "trainable": 300, "calls": []},
            "blocks": {"type": "ModuleList", "class_ref": "torch.nn.modules.container.ModuleList", "params": 216},
            **{f"blocks.{i}": rec(72, [[2, 8]]) for i in range(3)},
            "head": rec(84, [[2, 4]])}
    base = {"worker_version": "2", "torch_version": "x", "construction": {"all_params_meta": True},
            "modules": mods, "total_params": 300, "trainable_params": 300, "total_flops": 1200,
            "inputs": [{"name": "x", "shape": [2, 8], "dtype": "float32"}], "forward_ok": True}
    base.update(kw)
    return Tier2Payload.model_validate(base)


def _ir() -> ArchIR:
    nodes = [
        Node(id="input:x", label="x", op_type="Input", kind="input"),
        Node(id="blocks", label="blocks", op_type="Container", kind="container", class_ref="torch.nn.ModuleList"),
        Node(id="blocks.0", label="Linear", op_type="Linear", parent_group_id="blocks", repeat_count=1),
        Node(id="head", label="Linear", op_type="Linear"),
        Node(id="output", label="out", op_type="Output", kind="output"),
    ]
    edges = [Edge(id="e1", source="input:x", target="blocks.0"), Edge(id="e2", source="blocks.0", target="head"),
             Edge(id="e3", source="head", target="output")]
    return ArchIR(repo_hash="sha256:x", nodes=nodes, edges=edges,
                  model_meta=ModelMeta(class_name="Net", file_path="m.py", line_span=(1, 2)))


def test_merge_unrolls_and_attaches_shapes():
    ir = merge_tier2(_ir(), _payload())
    n = {x.id: x for x in ir.nodes}
    assert n["blocks.0"].repeat_count == 3
    assert n["blocks.0"].tier2_metrics.param_count == 72
    assert any(d.code == "TIER2_UNROLLED" for d in ir.diagnostics)
    shapes = {e.id: e.tensor_shape for e in ir.edges}
    assert shapes == {"e1": [2, 8], "e2": [2, 8], "e3": [2, 4]}
    assert ir.model_meta.total_params == 300 and ir.active_tiers == [1, 2]


def test_roofline_and_checkpointing():
    ir = merge_tier2(_ir(), _payload())
    assert {"rtx3060", "rtx4090", "v100", "a100", "h100", "jetson_orin", "apple_m3_max"} <= set(hardware_table())
    r = roofline(ir, "rtx3060", batch=64)
    assert r["batch"] == 64 and r["traced_batch"] == 2
    b = {x["id"]: x for x in r["blocks"]}
    assert b["blocks.0"]["instances"] == 3 and b["head"]["bound"] in ("compute", "memory")
    assert r["est_forward_ms"] > 0


def test_cache_dir_override(tmp_path, monkeypatch):
    from archlens.jobs.cache import ResultCache, resolve_cache_dir

    monkeypatch.setenv("ARCHLENS_CACHE_DIR", str(tmp_path / "c"))
    d = resolve_cache_dir(Path("/repo"), ".archlens/cache")
    assert d == tmp_path / "c"
    c = ResultCache(d)
    c.put("ab" * 32, {"x": 1})
    assert c.get("ab" * 32) == {"x": 1} and c.get("cd" * 32) is None
