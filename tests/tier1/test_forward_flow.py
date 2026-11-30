"""Targeted Tier 1 graph/lint behaviors on synthetic micro-repos."""

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1

pytestmark = pytest.mark.notorch


def _ir(make_repo, files, entry=None):
    return analyze_tier1(make_repo(files), entry).ir


def _codes(ir):
    return sorted((d.code, d.line) for d in ir.diagnostics)


def test_resnet_basic_block_inplace_is_not_flagged(make_repo):
    ir = _ir(make_repo, {"m.py": """
        import torch.nn as nn

        class Basic(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.conv1 = nn.Conv2d(c, c, 3, padding=1)
                self.bn1 = nn.BatchNorm2d(c)
                self.relu = nn.ReLU(inplace=True)
                self.conv2 = nn.Conv2d(c, c, 3, padding=1)
                self.bn2 = nn.BatchNorm2d(c)

            def forward(self, x):
                identity = x
                out = self.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                out += identity
                return self.relu(out)
    """})
    assert "INPLACE_ON_RESIDUAL" not in {d.code for d in ir.diagnostics}
    ids = {n.id for n in ir.nodes}
    assert "relu#2" in ids  # shared module re-use -> distinct call-site node keeps a DAG
    assert {(e.source, e.target) for e in ir.edges} >= {("relu", "conv2"), ("bn2", "@add_1"), ("@add_1", "relu#2")}


def test_inplace_on_aliased_input_is_flagged(make_repo):
    ir = _ir(make_repo, {"m.py": """
        import torch.nn as nn
        import torch.nn.functional as F

        class Bad(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 4)

            def forward(self, x):
                skip = x
                x = F.relu(x, inplace=True)
                return self.fc(x) + skip
    """})
    assert ("INPLACE_ON_RESIDUAL", 11) in _codes(ir)


def test_heterogeneous_modulelist_is_unrolled_and_homogeneous_collapsed(make_repo):
    ir = _ir(make_repo, {"m.py": """
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self, dims=(8, 16, 32), depth=3):
                super().__init__()
                self.stages = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
                self.blocks = nn.ModuleList([nn.Linear(32, 32) for _ in range(depth)])

            def forward(self, x):
                for s in self.stages:
                    x = s(x)
                for b in self.blocks:
                    x = b(x)
                return x
    """})
    nodes = {n.id: n for n in ir.nodes}
    assert nodes["stages.0"].params_spec["out_features"].value == 16
    assert nodes["stages.1"].params_spec["in_features"].value == 16
    assert "blocks.1" not in nodes and nodes["blocks.0"].repeat_count == 3
    assert ("stages.0", "stages.1") in {(e.source, e.target) for e in ir.edges}
    assert ir.model_meta.total_params == (8 * 16 + 16) + (16 * 32 + 32) + 3 * (32 * 32 + 32)


def test_append_loop_and_sequential_star(make_repo):
    ir = _ir(make_repo, {"m.py": """
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self, n=4):
                super().__init__()
                layers = []
                for _ in range(n):
                    layers.append(nn.Linear(8, 8))
                    layers.append(nn.ReLU())
                self.body = nn.Sequential(*layers)
                self.out = nn.Linear(8, 2)

            def forward(self, x):
                return self.out(self.body(x))
    """})
    nodes = {n.id: n for n in ir.nodes}
    assert nodes["body.0"].label == "Linear" and nodes["body.0"].repeat_count == 4
    assert nodes["body.4"].label == "ReLU"  # torch naming: index advances by repeat count
    assert ir.model_meta.total_params == 4 * 72 + 18


def test_dataclass_config_provenance(make_repo):
    ir = _ir(make_repo, {"m.py": """
        from dataclasses import dataclass
        import torch.nn as nn

        @dataclass
        class Cfg:
            dim: int = 64
            heads: int = 8

        class Net(nn.Module):
            def __init__(self, cfg: Cfg):
                super().__init__()
                self.attn = nn.MultiheadAttention(cfg.dim, cfg.heads)

            def forward(self, x):
                return self.attn(x, x, x)[0]
    """})
    p = next(n for n in ir.nodes if n.id == "attn").params_spec
    assert p["embed_dim"].value == 64 and p["embed_dim"].provenance == "dataclass"
    assert p["embed_dim"].ref.startswith("m.py:6:")


def test_shape_branches_and_none_checks_are_not_data_dependent(make_repo):
    ir = _ir(make_repo, {"m.py": """
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 4)

            def forward(self, x, mask=None):
                if x.dim() == 3 and x.shape[1] > 1:
                    x = x.mean(1)
                if mask is not None:
                    x = x * mask
                if self.training:
                    x = x * 2
                return self.fc(x)
    """})
    assert "DATA_DEPENDENT_BRANCH" not in {d.code for d in ir.diagnostics}


def test_helper_methods_and_functions_are_inlined(make_repo):
    ir = _ir(make_repo, {
        "ops.py": """
            def residual(f, x):
                return x + f(x)
        """,
        "m.py": """
            import torch.nn as nn
            from ops import residual

            class Net(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.a = nn.Linear(4, 4)
                    self.b = nn.Linear(4, 4)

                def _branch(self, x):
                    return self.b(x)

                def forward(self, x):
                    x = residual(self.a, x)
                    return self._branch(x)
        """,
    })
    edges = {(e.source, e.target, e.kind) for e in ir.edges}
    assert ("input:x", "@add_1", "skip") in edges
    assert ("a", "@add_1", "data") in edges and ("@add_1", "b", "data") in edges
    assert "UNUSED_LAYER" not in {d.code for d in ir.diagnostics}


def test_plain_list_append_and_entry_selection(make_repo):
    ir = _ir(make_repo, {"m.py": """
        import torch.nn as nn

        class Leaf(nn.Module):
            def __init__(self):
                super().__init__()
                self.heads = []
                for _ in range(2):
                    self.heads.append(nn.Linear(2, 2))

            def forward(self, x):
                return sum(h(x) for h in self.heads)

        class Root(nn.Module):
            def __init__(self):
                super().__init__()
                self.leaf = Leaf()

            def forward(self, x):
                return self.leaf(x)
    """})
    assert ir.model_meta.class_name == "Root"
    assert ("PLAIN_CONTAINER_MODULES", 8) in _codes(ir)


def test_explicit_entry_and_bad_entry(make_repo):
    repo = make_repo({"m.py": """
        import torch.nn as nn

        class A(nn.Module):
            def __init__(self):
                super().__init__()
                self.l = nn.Linear(1, 1)

            def forward(self, x):
                return self.l(x)
    """})
    assert analyze_tier1(repo, "m.py:A").ir.model_meta.class_name == "A"
    from archlens.analyzers.tier1_ast.analyze import EntryNotFound

    with pytest.raises(EntryNotFound):
        analyze_tier1(repo, "m.py:Nope")


def test_syntax_error_files_do_not_crash(make_repo):
    ir = _ir(make_repo, {"broken.py": "def f(:\n", "m.py": """
        import torch.nn as nn

        class A(nn.Module):
            def __init__(self):
                super().__init__()
                self.l = nn.Linear(1, 1)

            def forward(self, x):
                return self.l(x)
    """})
    assert "SYNTAX_ERROR" in {d.code for d in ir.diagnostics}
    assert ir.model_meta.class_name == "A"


def test_frozen_modules_and_toml_config(make_repo):
    ir = _ir(make_repo, {
        "cfg.toml": """
            [model]
            width = 12
        """,
        "m.py": """
            import torch.nn as nn

            class Net(nn.Module):
                def __init__(self, width=4):
                    super().__init__()
                    self.enc = nn.Linear(width, width)
                    self.dec = nn.Linear(width, 1)

                def forward(self, x):
                    return self.dec(self.enc(x))
        """,
        "train.py": """
            import tomllib
            import torch
            from m import Net

            with open("cfg.toml", "rb") as f:
                cfg = tomllib.load(f)
            model = Net(width=cfg["model"]["width"])
            for p in model.enc.parameters():
                p.requires_grad = False
            model.dec.requires_grad_(False)
            opt = torch.optim.SGD(model.parameters(), 0.1, momentum=0.9)
        """,
    })
    enc = next(n for n in ir.nodes if n.id == "enc")
    assert enc.params_spec["in_features"].value == 12
    assert enc.params_spec["in_features"].ref == "cfg.toml:2"
    assert [f.target for f in ir.training_recipe.frozen_modules] == ["dec"]
    opt = ir.training_recipe.optimizers[0]
    assert opt.name == "SGD" and opt.args["lr"].value == 0.1 and opt.args["momentum"].value == 0.9


def test_staticmethod_helpers_bind_args_correctly_and_bom_files_parse(make_repo, tmp_path):
    repo = make_repo({"m.py": """
        import torch
        import torch.nn as nn

        class Emb(nn.Module):
            def __init__(self, dim=7):
                super().__init__()
                self.dim = dim
                self.fc = nn.Linear(dim, dim)

            @staticmethod
            def sincos(t, dim):
                e = torch.cat([torch.cos(t), torch.sin(t)], dim=-1)
                if dim % 2:
                    e = torch.cat([e, torch.zeros_like(e[:, :1])], dim=-1)
                return e

            def forward(self, t):
                return self.fc(self.sincos(t, self.dim))
    """})
    (repo / "bom.py").write_bytes(b"\xef\xbb\xbfX = 1\n")
    ir = analyze_tier1(repo).ir
    codes = {d.code for d in ir.diagnostics}
    assert "DATA_DEPENDENT_BRANCH" not in codes and "SYNTAX_ERROR" not in codes


def test_library_modules_are_not_eval_scripts(make_repo):
    ir = _ir(make_repo, {
        "m.py": """
            import torch.nn as nn

            class A(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.l = nn.Linear(1, 1)

                def forward(self, x):
                    return self.l(x)
        """,
        "solver.py": """
            def run(model, x):
                return model(x)
        """,
    })
    assert not {"MISSING_EVAL_MODE", "MISSING_NO_GRAD"} & {d.code for d in ir.diagnostics}


def test_hf_style_config_class_and_transformer_encoder(make_repo):
    ir = _ir(make_repo, {
        "conf.py": """
            DEFAULTS = {"hidden": 16, "layers": 3}

            class Cfg:
                model_type = "toy"

                def __init__(self, hidden=DEFAULTS["hidden"], layers=DEFAULTS["layers"], **kwargs):
                    if hidden <= 0:
                        raise ValueError("bad")
                    self.hidden = hidden
                    self.layers = layers
        """,
        "m.py": """
            import torch
            import torch.nn as nn
            from conf import Cfg

            class Net(nn.Module):
                def __init__(self, config: Cfg):
                    super().__init__()
                    layer = nn.TransformerEncoderLayer(d_model=config.hidden, nhead=2, dim_feedforward=config.hidden * 2, batch_first=True)
                    self.enc = nn.TransformerEncoder(layer, num_layers=config.layers)
                    self.pe = nn.Parameter(make_pe(config.hidden).unsqueeze(0))

                def forward(self, x):
                    return self.enc(x + self.pe)

            def make_pe(d):
                return torch.arange(d).float()
        """,
        "train.py": """
            from conf import Cfg
            from m import Net

            if __name__ == "__main__":
                model = Net(Cfg(hidden=8))
        """,
    })
    nodes = {n.id: n for n in ir.nodes}
    layer = nodes["enc.layers.0"]
    assert layer.repeat_count == 3 and layer.params_spec["d_model"].value == 8
    assert layer.params_spec["d_model"].ref.startswith("train.py:5")
    d, ff = 8, 16
    per_layer = (4 * d * d + 4 * d) + (d * ff + ff + ff * d + d) + 4 * d
    assert nodes["enc"].static_param_count == 3 * per_layer
    assert ir.model_meta.total_params is None  # `pe` shape needs Tier 2
    partial = next(x for x in ir.diagnostics if x.code == "STATIC_PARAMS_PARTIAL")
    assert f"{3 * per_layer:,}" in partial.message and "pe" in partial.message
    assert ("input:x", "@add_1") in {(e.source, e.target) for e in ir.edges}
    assert ("@add_1", "enc.layers.0") in {(e.source, e.target) for e in ir.edges}


def test_or_and_return_operands_like_python(make_repo):
    ir = _ir(make_repo, {"m.py": """
        import torch.nn as nn

        class Mlp(nn.Module):
            def __init__(self, in_features, hidden_features=None, out_features=None):
                super().__init__()
                self.fc1 = nn.Linear(in_features, hidden_features or in_features)
                self.fc2 = nn.Linear(hidden_features or in_features, out_features or in_features)
                self.flag = in_features and 0

            def forward(self, x):
                return self.fc2(self.fc1(x))

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = Mlp(4, 16)
                self.b = Mlp(4)

            def forward(self, x):
                return self.b(self.a(x)[..., :4])
    """})
    n = {x.id: x for x in ir.nodes}
    assert n["a.fc1"].params_spec["out_features"].value == 16
    assert n["a.fc2"].params_spec["out_features"].value == 4
    assert n["b.fc1"].params_spec["out_features"].value == 4
    assert ir.model_meta.total_params == (4 * 16 + 16 + 16 * 4 + 4) + 2 * (4 * 4 + 4)
