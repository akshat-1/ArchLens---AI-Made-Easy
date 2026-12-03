"""Host side of Tier 2 for Keras / Flax: interpreter choice, requests, path alignment (no TF/JAX needed)."""

from pathlib import Path

import pytest

from archlens.analyzers import orchestrator
from archlens.analyzers.tier1_ast.analyze import analyze_tier1
from archlens.analyzers.tier2_host import align_flax_paths, build_request, fill_framework_gaps
from archlens.config import EnvironmentCfg, Settings
from archlens.env_probe import ProbeResult
from archlens.ir.schema import ArchIR, Node
from archlens.ir.worker_schema import Tier2Payload

pytestmark = pytest.mark.notorch
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _py(tmp_path: Path, name: str) -> str:
    p = tmp_path / name
    p.write_text("")
    return str(p)


def test_probe_reports_frameworks():
    p = ProbeResult(python="x", ok=True, keras="3.1", jax="0.4", flax=None)
    assert p.has("tensorflow") and not p.has("jax") and not p.has("pytorch")
    assert ProbeResult(python="x", ok=True, jax="0.4", flax="0.10").has("jax")


def test_worker_python_picks_the_framework_interpreter(tmp_path, monkeypatch):
    torch_py, tf_py, jax_py = _py(tmp_path, "torch"), _py(tmp_path, "tf"), _py(tmp_path, "jax")
    monkeypatch.setattr(orchestrator, "_has", lambda py, fw="pytorch": py == torch_py and fw == "pytorch")
    s = Settings(environment=EnvironmentCfg(python_path=torch_py, python_path_tf=tf_py, python_path_jax=jax_py,
                                            auto_detect_repo_venv=False))
    assert orchestrator.worker_python(s, None, "pytorch") == torch_py
    assert orchestrator.worker_python(s, None, "tensorflow") == tf_py
    assert orchestrator.worker_python(s, None, "jax") == jax_py
    # no per-framework path: python_path only if it has the framework
    s2 = Settings(environment=EnvironmentCfg(python_path=torch_py, auto_detect_repo_venv=False))
    assert orchestrator.worker_python(s2, None, "jax") is None
    monkeypatch.setattr(orchestrator, "_has", lambda py, fw="pytorch": True)
    assert orchestrator.worker_python(s2, None, "jax") == torch_py


def test_tier2_request_without_an_interpreter_explains_the_framework_flag():
    tier, banners = orchestrator.resolve_tier("2", Settings(), None, "jax")
    assert tier == 1 and "--framework jax" in banners[0]


def test_request_for_keras_class_and_flax_module():
    t1 = analyze_tier1(EXAMPLES / "keras_cnn", input_shapes={"x": [1, 32, 32, 3]})
    req = build_request(t1, Settings(), EXAMPLES / "keras_cnn")
    assert req["framework"] == "keras" and req["entry"]["kind"] == "class"
    assert req["input_hints"]["first"]["x"]["op_type"] == "Conv"
    t1 = analyze_tier1(EXAMPLES / "flax_mlp")
    req = build_request(t1, Settings(), EXAMPLES / "flax_mlp")
    assert req["framework"] == "flax" and req["entry"]["class"] == "Mixer"
    assert req["init_kwargs"] == {"num_classes": 10, "dim": 128, "depth": 4}  # from train.py


def test_request_for_keras_builder_function(make_repo):
    root = make_repo({"model.py": """
        import keras
        def build_model(n=3):
            inp = keras.Input(shape=(8,))
            return keras.Model(inp, keras.layers.Dense(n)(inp))
    """})
    req = build_request(analyze_tier1(root), Settings(), root)
    assert req["entry"] == {"module": "model", "class": "build_model", "file": "model.py", "kind": "function"}


def test_builder_graph_designs_get_both_inputs(tmp_path):
    from archlens.scratch.model import ModelSpec
    from archlens.scratch.service import save

    spec = ModelSpec.model_validate({"name": "Net", "framework": "jax", "input": {"kind": "nodes", "dims": [10, 8]},
                                     "layers": [{"id": "l1", "type": "GraphConv", "params": {"units": 4}}]})
    save(spec, str(tmp_path))
    req = build_request(analyze_tier1(tmp_path), Settings(), tmp_path)
    assert req["input_shapes"] == {"x": [2, 10, 8], "adj": [2, 10, 10]}


def test_flax_list_paths_align_with_tier1_ids():
    ids = {"layers", "layers.0", "layers.0.fc", "Dense_0"}
    got = align_flax_paths({"layers_0": 1, "layers_1": 2, "layers_1.fc": 3, "Dense_0": 4}, ids)
    assert got == {"layers.0": 1, "layers.1": 2, "layers.1.fc": 3, "Dense_0": 4}


def test_containers_and_never_called_layers_get_records():
    ir = ArchIR(repo_hash="x", active_tiers=[1], nodes=[
        Node(id="stage", label="stage", op_type="Container", kind="container"),
        Node(id="stage.0", label="Block", op_type="Block", kind="module"),
        Node(id="gate", label="Dense", op_type="Linear", kind="module", static_param_count=0),
    ])
    rec = {"type": "Block", "class_ref": "m.Block", "params": 5, "trainable": 5, "calls": []}
    out = fill_framework_gaps({"": rec, "stage.0": rec, "stage.1": rec}, ir)
    assert out["stage"]["params"] == 10 and out["gate"]["params"] == 0


def test_payload_accepts_framework_fields():
    p = Tier2Payload.model_validate({"worker_version": "1", "framework": "jax", "framework_version": "jax 0.4",
                                     "construction": {}, "modules": {}, "total_params": 0, "trainable_params": 0})
    assert p.torch_version == "" and p.framework == "jax"
