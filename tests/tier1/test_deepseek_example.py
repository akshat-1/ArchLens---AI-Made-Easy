"""The bundled DeepSeek-V3 example, and the Tier 1 features it relies on."""

from pathlib import Path

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1
from archlens.config import load_settings

pytestmark = pytest.mark.notorch
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "deepseek_v3"


@pytest.fixture(scope="module")
def v3():
    m = load_settings(EXAMPLE).model  # .archlens.toml, as the dashboard and CLI read it
    return analyze_tier1(EXAMPLE, m.entry, m.input_shapes, m.init_kwargs).ir


def test_v3_parameter_count_is_exact(v3):
    # same as the meta-device build (Tier 2): FP8 scales on every Linear except the bf16 output head
    assert v3.model_meta.class_name == "Transformer"
    assert v3.model_meta.total_params == 671_067_257_432


def test_v3_structure(v3):
    n = {x.id: x for x in v3.nodes}
    assert n["layers.0"].repeat_count == 3 and n["layers.0.ffn"].op_type == "MLP"  # dense layers
    assert n["layers.3"].repeat_count == 58 and n["layers.3.ffn"].op_type == "MoE"
    assert n["layers.3.ffn.experts.0"].repeat_count == 58 * 256
    assert n["layers.3.attn"].op_type == "MLA"
    assert n["layers.3.ffn.gate"].static_param_count == 256 * 7168 + 256  # the V3-only routing bias
    assert n["layers.3.ffn.experts.0"].params_spec  # values traced to .archlens.toml
    dim = n["embed"].params_spec["dim"]
    assert dim.value == 7168 and dim.provenance == "config" and dim.ref == ".archlens.toml"


def test_v3_lints(v3):
    codes = [(d.code, d.file, d.line) for d in v3.diagnostics if d.severity != "info"]
    assert codes == [("FORWARD_HOST_SYNC", "model.py", 683)]  # no eval() warning: no Dropout / BatchNorm


def test_without_the_config_the_defaults_are_used():
    assert analyze_tier1(EXAMPLE).ir.model_meta.total_params < 20e9  # ModelArgs defaults (the 16B model)


def test_init_kwargs_set_plain_arguments(make_repo):
    root = make_repo({"model.py": """
        import torch.nn as nn
        class Net(nn.Module):
            def __init__(self, width=4):
                super().__init__()
                self.fc = nn.Linear(width, width)
            def forward(self, x):
                return self.fc(x)
    """})
    assert analyze_tier1(root, None, None, {"width": 10}).ir.model_meta.total_params == 110


def test_eval_mode_lint_needs_mode_dependent_layers(make_repo):
    src = """
        import torch.nn as nn
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 4)
                {extra}
            def forward(self, x):
                return self.fc(x)
    """
    script = """
        import torch
        from model import Net
        model = Net()
        with torch.no_grad():
            y = model(torch.zeros(1, 4))
    """
    plain = make_repo({"model.py": src.format(extra=""), "eval.py": script})
    assert "MISSING_EVAL_MODE" not in {d.code for d in analyze_tier1(plain).ir.diagnostics}
    (plain / "model.py").write_text((plain / "model.py").read_text(encoding="utf-8").replace(
        "self.fc = nn.Linear(4, 4)", "self.fc = nn.Linear(4, 4)\n        self.drop = nn.Dropout(0.1)"))
    assert "MISSING_EVAL_MODE" in {d.code for d in analyze_tier1(plain).ir.diagnostics}
