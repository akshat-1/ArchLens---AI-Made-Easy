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
FRAMEWORK_ALLOWED = set(sys.stdlib_module_names) | {"archlens", "keras", "tensorflow", "jax", "flax"}


def test_worker_runtime_is_stdlib_plus_torch_only():
    """...or stdlib + Keras / JAX for the TF / Flax workers (which never import torch)."""
    bad = []
    for rel, path in worker_launcher._runtime_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                mods = [n.module]
            allowed = FRAMEWORK_ALLOWED if rel.startswith("analyzers/tier2_frameworks/") else ALLOWED
            for m in mods:
                if m.split(".")[0] not in allowed:
                    bad.append(f"{rel}: {m}")
                staged = ("archlens._wire", "archlens.analyzers.tier2_meta", "archlens.analyzers.tier2_frameworks",
                          "archlens.analyzers.tier3_weights",
                          "archlens.analyzers.tier4_profile", "archlens.version")
                if m.startswith("archlens.") and not m.startswith(staged):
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
    assert "archlens/analyzers/tier2_frameworks/keras_worker.py" in files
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


# ----------------------------------------------------------------------------- HF-style config objects
CFG_REPO = {
    "pkg/__init__.py": "",
    "pkg/configuration.py": '''\
class NetConfig:
    def __init__(self, hidden: int = 64, depth: int = 2, heads: int = 4, with_encoder: bool = True, **kw):
        self.hidden, self.depth, self.heads, self.with_encoder = hidden, depth, heads, with_encoder
''',
    "pkg/model.py": '''\
import torch.nn as nn
from .configuration import NetConfig


class Net(nn.Module):
    def __init__(self, config: NetConfig):
        super().__init__()
        self.proj = nn.Linear(config.hidden, config.hidden)

    def forward(self, x):
        return self.proj(x)
''',
    "conf/model.yaml": "# training source of truth\nhidden: 128\ndepth: 6\nheads: 8\nlr: 0.001\n",
}


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def test_config_object_built_from_matching_yaml(tmp_path):
    from archlens.analyzers.tier1_ast.analyze import analyze_tier1
    from archlens.analyzers.tier2_host import build_request

    _write(tmp_path, CFG_REPO)
    t1 = analyze_tier1(tmp_path, "pkg/model.py:Net")
    req = build_request(t1, Settings(), tmp_path)
    cfg = req["init_kwargs"]["config"]
    assert cfg["__class__"] == "pkg.configuration.NetConfig"
    assert cfg["kwargs"] == {"hidden": 128, "depth": 6, "heads": 8}
    assert "with_encoder" in cfg["bool_params"]
    assert req["host_notes"] and "conf/model.yaml" in req["host_notes"][0]
    # user overrides merge into the auto-built object instead of replacing it
    s = Settings.model_validate({"model": {"init_kwargs": {"config": {"with_encoder": False}}}})
    cfg2 = build_request(t1, s, tmp_path)["init_kwargs"]["config"]
    assert cfg2["kwargs"]["with_encoder"] is False and cfg2["kwargs"]["hidden"] == 128


def test_hub_download_banner_suggests_switch():
    from archlens.analyzers.tier2_host import failure_banner
    from archlens.ir.worker_schema import WorkerResponse

    resp = WorkerResponse.model_validate({"status": "error", "error": {
        "type": "OSError", "message": "We couldn't connect to 'https://huggingface.co' to load the files"}})
    req = {"init_kwargs": {"config": {"__class__": "p.C", "kwargs": {}, "bool_params": ["with_encoder", "flag"]}}}
    msg = failure_banner(resp, "/py", req)
    assert "never downloads" in msg and "config = { with_encoder = false }" in msg and "flag" not in msg


def test_worker_runs_offline_unless_user_says_otherwise(tmp_path, monkeypatch):
    """A stand-in worker echoes its environment: Hub access is off by default, user values win."""
    monkeypatch.setenv("ARCHLENS_CACHE_HOME", str(tmp_path / "c"))
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    pkg = tmp_path / "fake"
    pkg.mkdir()
    (pkg / "envdump.py").write_text(
        "import json, os, sys\n"
        "res = sys.argv[sys.argv.index('--response') + 1]\n"
        "json.dump({'status': 'ok', 'payload': {k: os.environ.get(k) for k in "
        "('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}}, open(res, 'w'))\n")
    monkeypatch.setenv("PYTHONPATH", str(pkg))
    run = worker_launcher.run_worker(sys.executable, "envdump", {}, tmp_path, timeout=30)
    assert run.response.payload == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "0"}


def test_third_party_internals_not_added_and_noops_skip_roofline():
    ir = _ir()
    nodes = [*ir.nodes, Node(id="mlp", label="Mlp", op_type="External", class_ref="timm.layers.Mlp"),
             Node(id="skip", label="Identity", op_type="Identity", class_ref="torch.nn.Identity")]
    ir = ir.model_copy(update={"nodes": nodes})
    rec = {"type": "Linear", "class_ref": "torch.nn.modules.linear.Linear", "params": 4, "trainable": 4, "leaf": True,
           "calls": [{"in": [[2, 8]], "out": [[2, 8]], "flops": 64, "act_bytes_fp16": 32}]}
    ident = {**rec, "type": "Identity", "class_ref": "torch.nn.modules.linear.Identity", "params": 0, "trainable": 0,
             "calls": [{"in": [[2, 8]], "out": [[2, 8]], "flops": 0, "act_bytes_fp16": 32}]}
    p = _payload()
    mods = {**p.model_dump(by_alias=True)["modules"], "mlp": {**rec, "type": "Mlp", "class_ref": "timm.layers.Mlp", "leaf": False},
            "mlp.fc1": rec, "skip": ident}
    merged = merge_tier2(ir, _payload(modules=mods))
    ids = {n.id for n in merged.nodes}
    assert "mlp.fc1" not in ids  # internals of a third-party layer stay sealed
    assert "skip" not in {b["id"] for b in roofline(merged, "a100")["blocks"]}
