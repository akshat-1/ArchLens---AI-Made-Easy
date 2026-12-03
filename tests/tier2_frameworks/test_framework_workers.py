"""Tier 2 through the real Keras / Flax workers.

Opt-in: set ARCHLENS_TEST_TF_PYTHON (keras/tensorflow) and/or ARCHLENS_TEST_JAX_PYTHON (jax + flax).
Expected numbers are what the frameworks themselves report (``count_params()``, the params tree).
"""

import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from archlens.analyzers.orchestrator import inspect_repo
from archlens.config import EnvironmentCfg, ModelCfg, Settings

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scratch"))


def _python(var: str) -> str:
    p = os.environ.get(var)
    if not p or not Path(p).exists():
        pytest.skip(f"{var} not set")
    return p


@pytest.fixture
def tf_py() -> str:
    return _python("ARCHLENS_TEST_TF_PYTHON")


@pytest.fixture
def jax_py() -> str:
    return _python("ARCHLENS_TEST_JAX_PYTHON")


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHLENS_CACHE_DIR", str(tmp_path / "cache"))


def _settings(tf: str | None = None, jax: str | None = None, **model) -> Settings:
    return Settings(environment=EnvironmentCfg(python_path_tf=tf or "", python_path_jax=jax or "",
                                               auto_detect_repo_venv=False), model=ModelCfg(**model))


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(EXAMPLES / name, dst)
    return dst


def _repo(tmp_path: Path, src: str) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "model.py").write_text(textwrap.dedent(src))
    return root


def _codes(ir) -> set[str]:
    return {d.code for d in ir.diagnostics}


# ----------------------------------------------------------------------------- keras
@pytest.mark.tf
def test_keras_subclassed_example(tf_py, tmp_path):
    r = inspect_repo(_copy("keras_cnn", tmp_path), _settings(tf=tf_py, input_shapes={"x": [1, 32, 32, 3]}), "2")
    ir = r.ir
    assert r.effective_tier == 2 and ir.model_meta.total_params == 113258
    assert r.tier2.framework == "tensorflow" and r.tier2.framework_version.startswith("keras")
    n = {x.id: x for x in ir.nodes}
    conv = n["stem.conv"].tier2_metrics
    assert conv.output_shapes == [[1, 32, 32, 32]] and conv.flops == 2 * 32 * 32 * 32 * 27
    assert n["stage1"].tier2_metrics.param_count == 2 * 9344  # a list of layers: the sum
    assert n["proj"].tier2_metrics.param_count == 0  # never called, never built
    assert not {"TIER2_NOT_FOUND", "TIER2_UNAVAILABLE"} & _codes(ir)


@pytest.mark.tf
def test_keras_functional_and_sequential(tf_py, tmp_path):
    root = _repo(tmp_path, """
        import keras
        from keras import layers

        def build_model(num_classes=5):
            inputs = keras.Input(shape=(16, 32), name="tokens")
            x = layers.LayerNormalization()(inputs)
            attn = layers.MultiHeadAttention(num_heads=4, key_dim=8)(x, x)
            x = layers.Add()([inputs, attn])
            x = layers.GlobalAveragePooling1D()(x)
            return keras.Model(inputs, layers.Dense(num_classes)(x))
    """)
    r = inspect_repo(root, _settings(tf=tf_py), "2")
    n = {x.id: x for x in r.ir.nodes}
    assert r.effective_tier == 2 and r.ir.model_meta.total_params == 64 + 4224 + 165
    mha = n["multi_head_attention"].tier2_metrics
    assert mha.output_shapes == [[2, 16, 32]]
    assert mha.flops == 4 * 2 * 32 * 32 * 32 + 2 * 2 * 4 * 16 * 16 * 16  # projections + scores/values


@pytest.mark.tf
def test_keras_construction_error_falls_back_to_tier1(tf_py, tmp_path):
    root = _repo(tmp_path, """
        import keras

        class Net(keras.Model):
            def __init__(self):
                self.fc = keras.layers.Dense(4)

            def call(self, x):
                return self.fc(x)
    """)
    r = inspect_repo(root, _settings(tf=tf_py, input_shapes={"x": [2, 3]}), "2")
    assert r.effective_tier == 1 and "TIER2_UNAVAILABLE" in _codes(r.ir)
    assert "MISSING_SUPER_INIT" in _codes(r.ir)


# ----------------------------------------------------------------------------- flax
@pytest.mark.jax
def test_flax_linen_example_is_exact_and_allocates_nothing(jax_py, tmp_path):
    r = inspect_repo(_copy("flax_mlp", tmp_path), _settings(jax=jax_py, input_shapes={"images": [1, 32, 32, 3]}), "2")
    ir = r.ir
    assert r.effective_tier == 2 and ir.model_meta.total_params == 569994
    assert r.tier2.construction.all_params_meta  # jax.live_arrays() stayed empty
    n = {x.id: x for x in ir.nodes}
    assert n["stem"].tier2_metrics.output_shapes == [[1, 8, 8, 128]]
    assert n["block_0.token_mlp.Dense_1"].tier2_metrics.input_shapes == [[1, 128, 64]]  # token mixing
    assert n["block_0.gate"].tier2_metrics.param_count == 0
    assert ir.model_meta.total_flops and not {"TIER2_NOT_FOUND", "TIER2_UNAVAILABLE"} & _codes(ir)


@pytest.mark.jax
def test_flax_nnx_and_setup_lists(jax_py, tmp_path):
    root = _repo(tmp_path, """
        from flax import nnx
        import flax.linen as nn
        import jax

        class MLP(nnx.Module):
            def __init__(self, din, dout, *, rngs: nnx.Rngs):
                self.fc1 = nnx.Linear(din, 32, rngs=rngs)
                self.fc2 = nnx.Linear(32, dout, rngs=rngs)

            def __call__(self, x):
                return self.fc2(jax.nn.gelu(self.fc1(x)))

        model = MLP(8, 4, rngs=nnx.Rngs(0))
    """)
    r = inspect_repo(root, _settings(jax=jax_py), "2")
    assert r.effective_tier == 2 and r.ir.model_meta.total_params == 8 * 32 + 32 + 32 * 4 + 4
    assert {x.id: x for x in r.ir.nodes}["fc1"].tier2_metrics.input_shapes == [[2, 8]]  # width from Tier 1

    (root / "model.py").write_text(textwrap.dedent("""
        import flax.linen as nn

        class Stack(nn.Module):
            def setup(self):
                self.layers = [nn.Dense(16) for _ in range(3)]

            def __call__(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x
    """))
    r = inspect_repo(root, _settings(jax=jax_py, input_shapes={"x": [2, 16]}), "2")
    n = {x.id: x for x in r.ir.nodes}
    assert r.ir.model_meta.total_params == 3 * (16 * 16 + 16)
    assert n["layers.0"].tier2_metrics.param_count == 272  # Flax's layers_0 mapped onto layers.0
    assert "TIER2_NOT_FOUND" not in _codes(r.ir)


# ----------------------------------------------------------------------------- builder designs
def _real_params(python: str, folder: Path) -> int:
    out = subprocess.run([python, "model.py"], cwd=folder, capture_output=True, text=True, timeout=600).stdout
    m = re.search(r"parameters: (\d+)", out)
    assert m, out
    return int(m.group(1))


@pytest.mark.parametrize("fw", [pytest.param("tensorflow", marks=pytest.mark.tf), pytest.param("jax", marks=pytest.mark.jax)])
def test_every_builder_design_reaches_tier2_with_the_framework_count(fw, tmp_path):
    from designs import all_designs

    from archlens.scratch.model import ModelSpec
    from archlens.scratch.service import save

    py = _python("ARCHLENS_TEST_TF_PYTHON" if fw == "tensorflow" else "ARCHLENS_TEST_JAX_PYTHON")
    bad = []
    for name, d in all_designs(fw).items():
        folder = tmp_path / name
        save(ModelSpec.model_validate({"name": "Net", "framework": fw, **d}), str(folder))
        r = inspect_repo(folder, _settings(tf=py, jax=py), "2")
        real = _real_params(py, folder)
        missing = [n.id for n in r.ir.nodes if n.kind == "module" and n.tier2_metrics is None]
        if r.effective_tier != 2 or r.ir.model_meta.total_params != real or missing:
            bad.append((name, r.effective_tier, r.ir.model_meta.total_params, real, missing[:3], r.banners[:1]))
    assert bad == []
