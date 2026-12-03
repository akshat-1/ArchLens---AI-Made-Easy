"""Tier 1 on JAX / Flax code: linen (setup and @nn.compact) and nnx (no JAX needed).

Expected parameter counts were checked against the Flax parameter trees.
"""

import re
import textwrap
from pathlib import Path

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1

pytestmark = pytest.mark.notorch
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "flax_mlp"
BUG_RE = re.compile(r"#\s*BUG:\s*([A-Z0-9_,\s]+)$")


def _repo(tmp_path: Path, src: str) -> Path:
    (tmp_path / "model.py").write_text(textwrap.dedent(src))
    return tmp_path


@pytest.fixture(scope="module")
def example():
    return analyze_tier1(EXAMPLE, input_shapes={"images": [1, 32, 32, 3]}).ir


def test_example_bugs_are_reported_and_nothing_else(example):
    expected = set()
    for py in sorted(EXAMPLE.glob("*.py")):
        for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if m := BUG_RE.search(line):
                expected |= {(py.name, i, c.strip()) for c in m.group(1).split(",")}
    assert {c for _, _, c in expected} == {"UNUSED_LAYER", "NORM_WEIGHT_DECAY"}
    assert {(d.file, d.line, d.code) for d in example.diagnostics if d.severity != "info"} == expected


def test_example_graph(example):
    mm = example.model_meta
    assert (mm.class_name, mm.framework) == ("Mixer", "jax")
    nodes = {n.id: n for n in example.nodes}
    # compact children use their explicit names / Flax auto-names; setup children their attributes
    assert {"stem", "block_0", "block_3", "pre_head_norm", "head"} <= set(nodes)
    assert nodes["block_0.token_mlp"].op_type == "MlpBlock"
    assert nodes["block_0.channel_mlp.Dense_0"].op_type == "Linear"
    assert nodes["stem"].static_param_count == 4 * 4 * 3 * 128 + 128
    # Python builds the outer `nn.Dense(d)` before its argument, so Flax names it Dense_0 (512 -> 128)
    assert nodes["block_0.channel_mlp.Dense_0"].static_param_count == 512 * 128 + 128
    assert nodes["block_0.channel_mlp.Dense_1"].static_param_count == 128 * 512 + 512
    assert nodes["block_0.gate"].static_param_count == 0  # never called: never initialised
    assert nodes["head"].static_param_count == 128 * 10 + 10
    skips = [e for e in example.edges if e.kind == "skip"]
    assert len(skips) >= 8  # two residuals per mixer block


def test_example_recipe(example):
    r = example.training_recipe
    (opt,) = r.optimizers
    assert opt.name == "AdamW" and opt.class_ref == "optax.adamw"
    (sch,) = r.schedulers
    assert sch.name == "warmup_cosine_decay_schedule" and sch.curve_note is None
    lrs = dict(sch.curve)
    assert lrs[0] == 0.0 and max(lrs.values()) == pytest.approx(1e-3, rel=1e-3) and sch.curve[-1][1] == pytest.approx(1e-5)
    assert r.grad_clip.value.value == 1.0
    assert r.losses[0].name == "optax.softmax_cross_entropy_with_integer_labels"


def test_compact_loop_names_and_widths(tmp_path):
    ir = analyze_tier1(_repo(tmp_path, """
        import flax.linen as nn

        class Block(nn.Module):
            features: int

            @nn.compact
            def __call__(self, x):
                d = x.shape[-1]
                return x + nn.Dense(d)(nn.relu(nn.Dense(self.features)(nn.LayerNorm()(x))))

        class Net(nn.Module):
            depth: int = 3

            @nn.compact
            def __call__(self, tokens):
                x = nn.Embed(100, 16)(tokens)
                for i in range(self.depth):
                    x = Block(32, name=f"layer_{i}")(x)
                return nn.Dense(100, use_bias=False)(x)
    """)).ir
    nodes = {n.id for n in ir.nodes}
    assert {"Embed_0", "layer_0", "layer_2", "layer_2.Dense_1", "Dense_0"} <= nodes
    block = 2 * 16 + (16 * 32 + 32) + (32 * 16 + 16)
    assert ir.model_meta.total_params == 100 * 16 + 3 * block + 16 * 100


def test_nnx_module(tmp_path):
    ir = analyze_tier1(_repo(tmp_path, """
        from flax import nnx
        import jax

        class MLP(nnx.Module):
            def __init__(self, din, dhidden, dout, *, rngs: nnx.Rngs):
                self.fc1 = nnx.Linear(din, dhidden, rngs=rngs)
                self.norm = nnx.LayerNorm(dhidden, rngs=rngs)
                self.fc2 = nnx.Linear(dhidden, dout, rngs=rngs)

            def __call__(self, x):
                return self.fc2(jax.nn.gelu(self.norm(self.fc1(x))))

        model = MLP(8, 32, 4, rngs=nnx.Rngs(0))
    """)).ir
    assert ir.model_meta.framework == "jax" and ir.model_meta.total_params == 8 * 32 + 32 + 64 + 32 * 4 + 4
    assert [n.op_type for n in ir.nodes if n.kind == "op"] == ["Activation"]


def test_flax_specific_lints(tmp_path):
    ir = analyze_tier1(_repo(tmp_path, """
        import flax.linen as nn

        class Net(nn.Module):
            @nn.compact
            def __call__(self, x):
                x = nn.Dense(32)(x)
                x = nn.Dropout(0.2)(x)
                print(x)
                return nn.BatchNorm(use_running_average=True)(nn.Dense(2)(x))
    """)).ir
    codes = {(d.code, d.line) for d in ir.diagnostics}
    assert ("FLAX_MODE_FLAG_MISSING", 8) in codes  # Dropout without `deterministic`
    assert ("FORWARD_PRINT", 9) in codes
    assert not any(c == "FLAX_MODE_FLAG_MISSING" and ln == 10 for c, ln in codes)  # BatchNorm sets its flag
    assert "jax.debug.print" in next(d.suggestion for d in ir.diagnostics if d.code == "FORWARD_PRINT")
