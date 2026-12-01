"""Torch-free Tier 3: expected keys, remap workbench, generated code, merge into the IR."""

from __future__ import annotations

import ast

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1
from archlens.analyzers.tier3_host import expected_state, header_shapes, merge_tier3, remap

pytestmark = pytest.mark.notorch


@pytest.fixture
def cnn(examples):
    return analyze_tier1(examples / "buggy_cnn").ir


def test_static_expected_keys_match_the_micro_checkpoint_exactly(cnn, examples):
    exp, src = expected_state(cnn)
    ck = header_shapes(examples / "micro_weights.safetensors")
    assert src == "static" and len(exp) == len(ck) == 62
    r = remap(ck, exp, src)
    assert r.counts["exact"] == 62 and not r.transform
    assert not any(k.startswith("aux_heads") for k in exp)  # plain-list modules are not in state_dict()


def test_remap_prefix_drift_inflation_head_swap_orphan_missing(cnn, examples):
    exp, _ = expected_state(cnn)
    ck = {f"module.{k}": v for k, v in header_shapes(examples / "micro_weights.safetensors").items()}
    ck["module.stem.conv.weight"] = [8, 1, 3, 3]          # grayscale checkpoint
    ck["module.head.fc.weight"] = [1000, 16]               # ImageNet head
    ck["module.head.fc.bias"] = [1000]
    ck["module.projector.weight"] = [4, 4]                 # not in the model
    del ck["module.down.bn.running_var"]                   # missing in the checkpoint
    r = remap(ck, exp, "static", "x.pt")
    assert r.transform == {"strip": "module."}
    fixes = {e.model_key: e.fix for e in r.entries if e.status == "shape_mismatch"}
    assert fixes == {"stem.conv.weight": "inflate_in_channels", "head.fc.weight": "head_swap", "head.fc.bias": "head_swap"}
    assert [e.ckpt_key for e in r.entries if e.status == "orphan"] == ["module.projector.weight"]
    assert [e.model_key for e in r.entries if e.status == "missing"] == ["down.bn.running_var"]
    ast.parse(r.code)
    assert "k = k[7:]" in r.code and "w.repeat(1, reps, 1, 1)" in r.code and "strict=False" in r.code


def test_unique_suffix_rename(cnn):
    exp, _ = expected_state(cnn)
    ck = {k: v for k, v in exp.items() if v is not None}
    ck["classifier.fc.weight"] = ck.pop("head.fc.weight")
    r = remap(ck, exp)
    ren = [e for e in r.entries if e.fix == "rename"]
    assert [(e.ckpt_key, e.model_key) for e in ren] == [("classifier.fc.weight", "head.fc.weight")]
    assert "'classifier.fc.weight': 'head.fc.weight'" in r.code


def test_merge_puts_health_on_nodes_and_raises_diagnostics(cnn, examples):
    exp, _ = expected_state(cnn)
    ck = header_shapes(examples / "micro_weights.safetensors")
    r = remap(ck, exp)
    tensors = {k: {"shape": v, "numel": 1} for k, v in ck.items()}
    tensors["stem.conv.weight"].update(nan=1, inf=0, zero=0, numel=216, l2=1.6)
    tensors["stage2.0.conv2.weight"].update(nan=0, inf=0, zero=144, numel=2304, dead_units=1, dead_unit_pct=6.25,
                                           dead_idx=[3], l2=2.2)
    ir = merge_tier3(cnn, {"tensors": tensors}, r)
    nodes = {n.id: n for n in ir.nodes}
    assert nodes["stem.conv"].tier3_weights.nan_count == 1
    assert nodes["stage2.0.conv2"].tier3_weights.dead_unit_pct == 6.25
    assert nodes["stage2.0.conv2"].tier3_weights.match_status == "exact"
    codes = {(d.code, d.node_id) for d in ir.diagnostics}
    assert ("WEIGHT_NONFINITE", "stem.conv") in codes and ("DEAD_UNITS", "stage2.0.conv2") in codes
    assert 3 in ir.active_tiers


def test_lite_weights_job_without_torch(examples, tmp_path):
    from archlens.config import Settings
    from archlens.jobs import tasks as T

    t1 = analyze_tier1(examples / "buggy_cnn")
    ctx = T.JobContext(examples / "buggy_cnn", Settings(), None, t1, t1.ir, cache=False)
    res = T.weights_run(ctx, {"weights": str(examples / "micro_weights.safetensors")})
    assert res["summary"]["lite"] and res["summary"]["keys_exact"] == 62
    pt = tmp_path / "ckpt.pt"
    pt.write_bytes(b"not really a checkpoint")
    with pytest.raises(T.JobError, match="needs a Python environment with torch"):
        T.weights_run(ctx, {"weights": str(pt)})
    with pytest.raises(T.JobError, match="not found"):
        T.weights_run(ctx, {"weights": str(tmp_path / "nope.safetensors")})
