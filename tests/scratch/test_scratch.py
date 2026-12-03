"""Builder: shape engine, code generation and save/load (notorch); generated code runs in each framework."""

from __future__ import annotations

import ast
import os
import shutil
from pathlib import Path

import pytest

from archlens.scratch.model import ModelSpec, check
from archlens.scratch.service import SaveError, generate, load, save

from .designs import all_designs

FRAMEWORKS = ("pytorch", "tensorflow", "jax")


@pytest.mark.notorch
@pytest.mark.parametrize("fw,name", [(fw, n) for fw in FRAMEWORKS for n in sorted(all_designs(fw))])
def test_designs_check_and_generate(fw, name):
    spec = ModelSpec.model_validate({"name": "Net", "framework": fw, **all_designs(fw)[name]})
    res, _ = check(spec)
    assert res.ok, res.errors
    ast.parse(generate(spec))


@pytest.mark.notorch
def test_shape_errors_are_reported():
    spec = ModelSpec.model_validate({"input": {"kind": "seq", "dims": [10, 8]},
                                     "layers": [{"id": "a", "type": "Conv2D"}, {"id": "b", "type": "Dense"}]})
    res, _ = check(spec)
    assert not res.ok and "Conv2D needs" in res.layers[0].error and "not checked" in res.layers[1].error
    bad_heads = ModelSpec.model_validate({"input": {"kind": "seq", "dims": [10, 6]},
                                          "layers": [{"id": "a", "type": "SelfAttention", "params": {"heads": 4}}]})
    assert "divisible" in check(bad_heads)[0].errors[0]
    bad_res = ModelSpec.model_validate({"input": {"kind": "vec", "dims": [8]},
                                        "layers": [{"id": "a", "type": "Dense", "params": {"units": 4}, "residual": True}]})
    assert "residual" in check(bad_res)[0].errors[0]
    tf_lib = ModelSpec.model_validate({"framework": "tensorflow", "input": {"kind": "image", "dims": [3, 8, 8]},
                                       "layers": [{"id": "a", "type": "ResNetBasicBlock"}]})
    assert "not available for TensorFlow" in check(tf_lib)[0].errors[0]


@pytest.mark.notorch
def test_save_load_roundtrip_and_no_clobber(tmp_path):
    spec = ModelSpec.model_validate({"name": "my net", **all_designs()["starter_cnn"]})
    out = save(spec, str(tmp_path / "m"))
    assert spec.name == "My_net" and out["entry"] == "model.py:My_net" and (tmp_path / "m" / "model.py").is_file()
    assert load(str(tmp_path / "m")) == spec
    save(spec, str(tmp_path / "m"))  # re-saving the same design folder is allowed
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "model.py").write_text("x = 1\n")
    with pytest.raises(SaveError):
        save(spec, str(tmp_path / "other"))
    assert (tmp_path / "other" / "model.py").read_text(encoding="utf-8") == "x = 1\n"


def _python(var: str) -> str | None:
    p = os.environ.get(var)
    return p if p and shutil.which(p) or (p and Path(p).is_file()) else None


@pytest.mark.parametrize("fw,var", [("pytorch", "ARCHLENS_TEST_WORKER_PYTHON"), ("tensorflow", "ARCHLENS_TEST_TF_PYTHON"),
                                    ("jax", "ARCHLENS_TEST_JAX_PYTHON")])
def test_generated_code_runs(fw, var, tmp_path):
    py = _python(var)
    if not py:
        pytest.skip(f"{var} not set")
    from .runner import run_all

    assert run_all(fw, py, tmp_path) == []


@pytest.mark.notorch
@pytest.mark.parametrize(("fw", "name"), [(fw, n) for fw in ("pytorch", "tensorflow", "jax") for n in sorted(all_designs(fw))])
def test_saved_code_reads_as_a_connected_graph(fw, name, tmp_path, monkeypatch):
    """Every builder layer must appear in the static (Tier 1) graph, wired into the data flow."""
    import json
    import re
    import subprocess
    import sys

    from archlens.scratch.model import attr_names

    monkeypatch.setenv("ARCHLENS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    spec = ModelSpec.model_validate({"name": "Net", "framework": fw, **all_designs(fw)[name]})
    save(spec, str(tmp_path / "m"))
    r = subprocess.run([sys.executable, "-m", "archlens", "inspect", str(tmp_path / "m"), "--tier", "1", "--json", "-"],
                       capture_output=True, text=True, timeout=120)
    ir = json.loads(r.stdout)
    top = {re.split(r"[.@#]", x)[0] for e in ir["edges"] for x in (e["source"], e["target"])}
    src = (tmp_path / "m" / "model.py").read_text(encoding="utf-8")
    # flax: stateless layers (nn.relu, nn.max_pool) are plain calls with no name; repeats are <attr>_<i>
    named = [a for a in attr_names(spec).values() if fw != "jax" or re.search(rf'"{a}(_\{{i\}})?"', src)]
    assert [a for a in named if a not in top and not any(t.startswith(a + "_") for t in top)] == []
    assert [n["id"] for n in ir["nodes"] if n.get("op_type") == "Function"] == []
    assert ir["model_meta"]["framework"] == fw
    assert [d["code"] for d in ir["diagnostics"] if d["severity"] in ("error", "warning")] == []
