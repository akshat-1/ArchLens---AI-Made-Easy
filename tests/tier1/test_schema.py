import json

import pytest
from pydantic import ValidationError

from archlens.ir.patch_schema import EditPatch, UpdateParamOp
from archlens.ir.schema import ArchIR

pytestmark = pytest.mark.notorch

SPEC_IR = {
    "ir_version": "1.0.0",
    "repo_hash": "sha256:abc",
    "active_tiers": [1, 2, 3, 4],
    "model_meta": {"class_name": "MiniDiT", "file_path": "model.py", "line_span": [12, 148],
                   "total_params": 81400000, "trainable_params": 81400000, "total_flops": 12400000000},
    "nodes": [{
        "id": "blocks.0.attn", "label": "MultiheadAttention", "op_type": "Attention",
        "parent_group_id": "blocks", "repeat_count": 12, "editability": "editable",
        "source_init": {"file": "model.py", "line": 44, "col": 8},
        "source_forward": {"file": "model.py", "line": 91, "col": 12},
        "params_spec": {
            "embed_dim": {"value": 768, "provenance": "config", "ref": "config.yaml:8"},
            "num_heads": {"value": 12, "provenance": "literal", "ref": "model.py:44:34"},
        },
        "tier2_metrics": {"param_count": 2362368, "trainable": True, "flops": 412000000,
                          "activation_bytes_fp16": 12582912, "receptive_field": None},
        "tier3_weights": {"match_status": "exact", "nan_count": 0, "inf_count": 0, "dead_unit_pct": 0.0,
                          "sparsity_pct": 0.01, "l2_norm": 18.42, "outlier_ratio": 4.7, "spectral_norm": 2.91,
                          "effective_rank_ratio": 0.64, "checkpoint_drift_rel": 0.14},
        "tier4_profile": {"device": "cuda:0", "fwd_ms": 1.42, "bwd_ms": 2.89, "peak_vram_bytes": 48234496,
                          "grad_l2_norm": 0.031, "fp16_cosine_vs_fp32": 0.9998, "quant_int8_mse": 0.0004,
                          "compile_graph_breaks": []},
    }],
    "edges": [{"id": "e_01", "source": "patch_embed", "target": "blocks.0.attn", "kind": "data",
               "tensor_shape": ["B", 256, 768], "dtype": "bfloat16"}],
    "training_recipe": {"optimizers": [], "schedulers": [], "losses": [], "amp_config": {},
                        "grad_clip": None, "frozen_modules": []},
    "diagnostics": [{"id": "diag_001", "severity": "warning", "category": "ml_lint",
                     "code": "NORM_WEIGHT_DECAY", "node_id": "blocks.0.norm1", "file": "train.py", "line": 73,
                     "message": "LayerNorm weight included in AdamW weight_decay=0.05 parameter group.",
                     "suggestion": "Filter 1D parameters into a weight_decay=0.0 param group."}],
}

SPEC_PATCH = {
    "base_repo_hash": "sha256:abc",
    "operations": [
        {"op": "UPDATE_PARAM", "node_id": "blocks.0.attn", "param": "num_heads", "value": 16,
         "scope": "config_global"},
        {"op": "INSERT_BLOCK_ON_EDGE", "edge_id": "e_01", "block_type": "torch.nn.LayerNorm",
         "attr_name": "norm_in", "params": {"normalized_shape": 768}, "wrap_residual": False},
        {"op": "DELETE_BLOCK", "node_id": "blocks.0.dropout", "rewire_bypass": True},
        {"op": "REORDER_CONTAINER", "container_node_id": "head_mlp",
         "child_order": ["head_mlp.0", "head_mlp.2", "head_mlp.1"]},
    ],
    "run_empirical_benchmark": False,
}


def test_spec_ir_example_round_trips():
    ir = ArchIR.model_validate(SPEC_IR)
    again = ArchIR.model_validate_json(ir.model_dump_json())
    assert again == ir
    assert ir.nodes[0].params_spec["embed_dim"].provenance == "config"


def test_ir_is_frozen_and_strict():
    ir = ArchIR.model_validate(SPEC_IR)
    with pytest.raises(ValidationError):
        ir.repo_hash = "x"  # type: ignore[misc]
    bad = json.loads(json.dumps(SPEC_IR))
    bad["nodes"][0]["unexpected"] = 1
    with pytest.raises(ValidationError):
        ArchIR.model_validate(bad)
    bad = json.loads(json.dumps(SPEC_IR))
    bad["nodes"][0]["editability"] = "sometimes"
    with pytest.raises(ValidationError):
        ArchIR.model_validate(bad)


def test_spec_patch_example_discriminates_ops():
    patch = EditPatch.model_validate(SPEC_PATCH)
    assert [o.op for o in patch.operations] == [
        "UPDATE_PARAM", "INSERT_BLOCK_ON_EDGE", "DELETE_BLOCK", "REORDER_CONTAINER"]
    assert isinstance(patch.operations[0], UpdateParamOp)
    assert EditPatch.model_validate_json(patch.model_dump_json()) == patch


def test_patch_rejects_unknown_op_and_empty_transaction():
    with pytest.raises(ValidationError):
        EditPatch.model_validate({"base_repo_hash": "x", "operations": [{"op": "EXPLODE"}]})
    with pytest.raises(ValidationError):
        EditPatch.model_validate({"base_repo_hash": "x", "operations": []})
