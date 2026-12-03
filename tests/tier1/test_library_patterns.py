"""Library-style model code (torchvision's ResNet / ViT idioms), counted statically.

Expected counts are what PyTorch reports for the same code.
"""

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1

pytestmark = pytest.mark.notorch

LIBRARY_STYLE = """
    from collections import OrderedDict
    from functools import partial

    import torch
    import torch.nn as nn


    class Block(nn.Module):
        expansion = 2

        def __init__(self, inplanes, planes, downsample=None, norm_layer=None):
            super().__init__()
            if norm_layer is None:
                norm_layer = nn.BatchNorm2d
            self.conv = nn.Conv2d(inplanes, planes * self.expansion, 3, padding=1, bias=False)
            self.bn = norm_layer(planes * self.expansion)
            self.downsample = downsample

        def forward(self, x):
            idt = x if self.downsample is None else self.downsample(x)
            return self.bn(self.conv(x)) + idt


    class MLP(nn.Sequential):
        def __init__(self, in_dim, hidden):
            layers = []
            for h in hidden[:-1]:
                layers.append(nn.Linear(in_dim, h))
                layers.append(nn.GELU())
                in_dim = h
            layers.append(nn.Linear(in_dim, hidden[-1]))
            super().__init__(*layers)


    class Net(nn.Module):
        def __init__(self, block=Block, norm_layer=partial(nn.LayerNorm, eps=1e-6)):
            super().__init__()
            self.inplanes = 8
            self._bn = nn.BatchNorm2d
            self.stem = nn.Conv2d(3, 8, 3, bias=False)
            self.layer1 = self._make_layer(block, 8, 2)
            self.layer2 = self._make_layer(block, 16, 2)
            stages = OrderedDict()
            for i in range(2):
                stages[f"s{i}"] = nn.Linear(self.inplanes, self.inplanes)
            self.stages = nn.Sequential(stages)
            self.norm = norm_layer(self.inplanes)
            self.head = MLP(self.inplanes, [64, 32, 10])
            self.pos = nn.Parameter(torch.empty(1, 5, 4).normal_(std=0.02))

        def _make_layer(self, block, planes, blocks):
            downsample = None
            if self.inplanes != planes * block.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes * block.expansion, 1, bias=False),
                    self._bn(planes * block.expansion),
                )
            layers = []
            layers.append(block(self.inplanes, planes, downsample, self._bn))
            self.inplanes = planes * block.expansion
            for _ in range(1, blocks):
                layers.append(block(self.inplanes, planes, norm_layer=self._bn))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.layer2(self.layer1(self.stem(x)))
            x = x.mean((2, 3))
            return self.head(self.norm(self.stages(x)))
"""


def test_library_idioms_count_exactly(make_repo):
    # classes held in variables (block=Block, norm_layer=partial(nn.LayerNorm, ...)), a helper method that
    # builds stages and updates self.inplanes, a downsample module passed into the block, a class attribute
    # read through self, an OrderedDict filled in a loop, an nn.Sequential subclass, .normal_() init chains
    ir = analyze_tier1(make_repo({"model.py": LIBRARY_STYLE})).ir
    n = {x.id: x.static_param_count for x in ir.nodes}
    assert ir.model_meta.total_params == 25142
    assert (n["stem"], n["layer1"], n["layer2"], n["stages"], n["norm"], n["head"]) == (216, 3680, 14528, 2112, 64, 4522)
    assert n["layer1.0.downsample"] == 8 * 16 + 2 * 16 and "layer1.1.downsample" not in n
    assert [d.code for d in ir.diagnostics] == []


def test_a_class_attribute_reassigned_at_run_time_stays_unknown(make_repo):
    root = make_repo({"model.py": """
        import torch
        import torch.nn as nn

        class Proj(nn.Module):
            width = 4

            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(self.width, 2)

        class Net(nn.Module):
            def __init__(self, wide=False):
                super().__init__()
                if wide:
                    Proj.width = 8
                self.p = Proj()
    """})
    ir = analyze_tier1(root, "model.py:Net").ir
    assert ir.model_meta.total_params is None  # 4 or 8 inputs: decided at run time


def test_lints_skip_files_the_model_does_not_use(make_repo):
    root = make_repo({
        "model.py": """
            import torch.nn as nn

            class Net(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.fc = nn.Linear(4, 4)

                def forward(self, x):
                    return self.fc(x)
        """,
        "other/detector.py": """
            import torch.nn as nn

            class Detector(nn.Module):
                def forward(self, x):
                    return x.sum().item()
        """,
    })
    assert analyze_tier1(root, "model.py:Net").ir.diagnostics == []


def test_factory_functions_imported_configs_and_helper_methods(make_repo):
    root = make_repo({
        "cfgs.py": """
            CFG = {"tiny": [8, "M", 16]}
        """,
        "model.py": """
            from typing import cast

            import torch
            import torch.nn as nn

            from cfgs import CFG


            def make_layers(cfg, batch_norm=False):
                layers: list[nn.Module] = []
                in_channels = 3
                for v in cfg:
                    if v == "M":
                        layers += [nn.MaxPool2d(2)]
                    else:
                        v = cast(int, v)
                        conv = nn.Conv2d(in_channels, v, 3, padding=1)
                        layers += [conv, nn.BatchNorm2d(v)] if batch_norm else [conv]
                        in_channels = v
                return nn.Sequential(*layers)


            class Net(nn.Module):
                def __init__(self, features=None):
                    super().__init__()
                    self.features = features if features is not None else make_layers(CFG["tiny"], batch_norm=True)
                    self.define_table(3)

                def define_table(self, heads):
                    self.table = nn.Parameter(torch.zeros(13 * 13, heads))
        """,
    })
    ir = analyze_tier1(root, "model.py:Net").ir
    n = {x.id: x.static_param_count for x in ir.nodes}
    assert n["features"] == (3 * 8 * 9 + 8) + 16 + (8 * 16 * 9 + 16) + 32
    assert ir.model_meta.total_params == n["features"] + 169 * 3


def test_a_sequence_that_cannot_be_followed_is_unknown_not_zero(make_repo):
    root = make_repo({"model.py": """
        import torch.nn as nn
        from somewhere import build_blocks

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.Sequential(*build_blocks())
                self.head = nn.Linear(4, 2)
    """})
    ir = analyze_tier1(root).ir
    assert ir.model_meta.total_params is None  # not 10: the blocks are real, just not visible statically
    partial = next(d for d in ir.diagnostics if d.code == "STATIC_PARAMS_PARTIAL")
    assert "at least 10" in partial.message and "blocks" in partial.message
