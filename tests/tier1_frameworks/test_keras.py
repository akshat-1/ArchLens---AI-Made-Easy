"""Tier 1 on TensorFlow / Keras code: subclassed, Sequential and Functional models (no TF needed).

Expected parameter counts were checked against ``model.count_params()`` with Keras 3.
"""

import re
import textwrap
from pathlib import Path

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1

pytestmark = pytest.mark.notorch
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "keras_cnn"
BUG_RE = re.compile(r"#\s*BUG:\s*([A-Z0-9_,\s]+)$")


def _repo(tmp_path: Path, src: str) -> Path:
    (tmp_path / "model.py").write_text(textwrap.dedent(src))
    return tmp_path


def _markers(root: Path) -> set[tuple[str, int, str]]:
    out = set()
    for py in sorted(root.glob("*.py")):
        for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if m := BUG_RE.search(line):
                out |= {(py.name, i, c.strip()) for c in m.group(1).split(",")}
    return out


@pytest.fixture(scope="module")
def example():
    return analyze_tier1(EXAMPLE, input_shapes={"x": [1, 32, 32, 3]}).ir


def test_example_bugs_are_reported_and_nothing_else(example):
    expected = _markers(EXAMPLE)
    assert {c for _, _, c in expected} == {"UNUSED_LAYER", "KERAS_TRAINING_HARDCODED", "NORM_WEIGHT_DECAY"}
    found = {(d.file, d.line, d.code) for d in example.diagnostics if d.severity != "info"}
    assert found == expected


def test_example_graph_and_exact_params(example):
    mm = example.model_meta
    assert (mm.class_name, mm.framework) == ("SmallCNN", "tensorflow")
    assert mm.total_params == 113258  # keras: count_params(); the never-called `proj` has no weights
    nodes = {n.id: n for n in example.nodes}
    assert nodes["stem.conv"].op_type == "Conv" and nodes["stem.bn"].op_type == "BatchNorm"
    assert nodes["stage1"].kind == "container" and nodes["stage1.0"].repeat_count == 2
    assert nodes["stem.conv"].static_param_count == 3 * 3 * 3 * 32  # no bias
    assert nodes["stem.bn"].static_param_count == 4 * 32  # gamma, beta + moving mean / variance
    assert nodes["head"].static_param_count == 64 * 10 + 10
    assert any(e.kind == "skip" for e in example.edges)  # x + y residual inside ConvBlock
    assert nodes["proj"].static_param_count == 0


def test_example_recipe(example):
    r = example.training_recipe
    (opt,) = r.optimizers
    assert opt.name == "AdamW" and opt.args["weight_decay"].value == 0.05
    (sch,) = r.schedulers
    assert sch.name == "CosineDecay" and sch.curve_note is None
    lrs = [lr for _, lr in sch.curve]
    assert lrs[0] == pytest.approx(1e-4) and max(lrs) == pytest.approx(2e-3, rel=1e-3)  # warmup to the target, then decay
    assert r.losses[0].name == "SparseCategoricalCrossentropy"
    assert r.grad_clip.kind == "norm" and r.grad_clip.value.value == 1.0


def test_sequential_at_module_level(tmp_path):
    ir = analyze_tier1(_repo(tmp_path, """
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential([
            keras.Input(shape=(20,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.1),
            layers.Dense(10),
        ])
    """)).ir
    assert ir.model_meta.framework == "tensorflow" and ir.model_meta.total_params == 1994
    chain = [(e.source, e.target) for e in ir.edges]
    assert chain == [("input:x", "dense"), ("dense", "dropout"), ("dropout", "dense_1"), ("dense_1", "output")]


def test_functional_builder_function(tmp_path):
    ir = analyze_tier1(_repo(tmp_path, """
        import keras
        from keras import layers

        def build_model(num_classes=5):
            inputs = keras.Input(shape=(16, 32), name="tokens")
            x = layers.LayerNormalization()(inputs)
            attn = layers.MultiHeadAttention(num_heads=4, key_dim=8)(x, x)
            x = layers.Add()([inputs, attn])
            h = layers.Dense(64, activation="gelu")(x)
            x = x + layers.Dense(32)(h)
            x = layers.GlobalAveragePooling1D()(x)
            outputs = layers.Dense(num_classes)(x)
            return keras.Model(inputs=inputs, outputs=outputs)
    """)).ir
    assert ir.model_meta.class_name == "build_model" and ir.model_meta.total_params == 8645
    nodes = {n.id: n for n in ir.nodes}
    assert nodes["multi_head_attention"].static_param_count == 4224
    assert {"input:tokens", "add", "dense_2", "output"} <= set(nodes)
    assert ("input:tokens", "add") in {(e.source, e.target) for e in ir.edges}


def test_entry_can_name_a_builder_function(tmp_path):
    root = _repo(tmp_path, """
        import keras
        from keras import layers

        class Block(layers.Layer):
            def __init__(self, **kw):
                super().__init__(**kw)
                self.fc = layers.Dense(8)

            def call(self, x):
                return self.fc(x)

        def make(width=8):
            inp = keras.Input(shape=(4,))
            return keras.Model(inp, Block()(layers.Dense(width)(inp)))
    """)
    ir = analyze_tier1(root, "model.py:make").ir
    assert ir.model_meta.class_name == "make"
    assert {"block", "block.fc", "dense"} <= {n.id for n in ir.nodes}
    # the layer subclass alone is a block, so the builder is picked by default too
    assert analyze_tier1(root).ir.model_meta.class_name == "make"


def test_keras_specific_lints(tmp_path):
    ir = analyze_tier1(_repo(tmp_path, """
        import keras

        class Net(keras.Model):
            def __init__(self):
                self.fc = keras.layers.Dense(4)
                self.blocks = [keras.layers.Dense(4) for _ in range(2)]

            def call(self, x):
                for b in self.blocks:
                    x = b(x)
                scale = x.numpy().max()
                return self.fc(x) * scale
    """)).ir
    codes = {d.code: d for d in ir.diagnostics}
    assert "MISSING_SUPER_INIT" in codes and "RuntimeError" in codes["MISSING_SUPER_INIT"].message
    assert "tf.function" in codes["FORWARD_HOST_SYNC"].message
    assert "PLAIN_CONTAINER_MODULES" not in codes  # keras tracks lists of layers itself
    assert not {"MISSING_EVAL_MODE", "MISSING_NO_GRAD"} & set(codes)


def test_builder_spec_gives_input_width(tmp_path):
    import json

    from archlens.scratch.model import ModelSpec
    from archlens.scratch.service import save

    spec = ModelSpec.model_validate({"name": "Net", "framework": "tensorflow", "input": {"kind": "vec", "dims": [9]},
                                     "layers": [{"id": "l1", "type": "Dense", "params": {"units": 4}}]})
    save(spec, str(tmp_path))
    assert json.loads((tmp_path / "archlens_model.json").read_text(encoding="utf-8"))["framework"] == "tensorflow"
    assert analyze_tier1(tmp_path).ir.model_meta.total_params == 9 * 4 + 4
