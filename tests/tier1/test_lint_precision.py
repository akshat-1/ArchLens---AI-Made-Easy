"""False positives found by running the lints on popular open-source repos (DiT, x-transformers,
DINO, guided-diffusion, DETR, pytorch/examples). Each test keeps one of them fixed while the real
bug next to it is still reported."""

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1

pytestmark = pytest.mark.notorch


def _diags(make_repo, files, code):
    return sorted((d.file, d.line) for d in analyze_tier1(make_repo(files)).ir.diagnostics if d.code == code)


def test_branches_on_none_checks_and_metadata_are_not_data_dependent(make_repo):
    src = '''
import torch
from torch import nn


def exists(v):
    return v is not None


class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)

    def forward(self, x, hiddens):
        if not exists(hiddens):
            return x
        if torch.is_tensor(hiddens) and x.is_xpu:
            x = x * 1
        if x.sum() > 0:
            x = -x
        if bool(x.max() > 1):
            x = x / 2
        return self.fc(x)
'''
    lines = [n for n, t in enumerate(src.lstrip("\n").splitlines(), 1) if t.strip().startswith(("if x.sum", "if bool"))]
    assert _diags(make_repo, {"model.py": src}, "DATA_DEPENDENT_BRANCH") == [("model.py", n) for n in lines]


TRAIN = '''
import torch
from torch import nn
from model import Net

model = Net()
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
'''


def test_weight_decay_lint_needs_norm_layers(make_repo):
    net = '''
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4){norm}

    def forward(self, x):
        return {call}
'''
    plain = net.format(norm="", call="self.fc(x)")
    normed = net.format(norm="\n        self.ln = nn.LayerNorm(4)", call="self.ln(self.fc(x))")
    assert _diags(make_repo, {"model.py": plain, "train.py": TRAIN}, "NORM_WEIGHT_DECAY") == []
    assert _diags(make_repo, {"model.py": normed, "train.py": TRAIN}, "NORM_WEIGHT_DECAY") == [("train.py", 6)]


MODEL = '''
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def forward(self, x):
        return self.fc(x)
'''


def test_no_grad_lint_skips_unit_tests_and_enable_grad(make_repo):
    unit_test = '''
import unittest
import torch
from model import Net


class T(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(Net()(torch.zeros(1, 4)).shape, (1, 4))
'''
    guided = '''
import torch
from model import Net

model = Net()
model.eval()
x = torch.zeros(1, 4)
with torch.enable_grad():
    x_in = x.requires_grad_(True)
    out = model(x_in)
'''
    files = {"model.py": MODEL, "test_all.py": unit_test, "sample.py": guided}
    assert _diags(make_repo, files, "MISSING_NO_GRAD") == []
    files["validate.py"] = "import torch\nfrom model import Net\n\nmodel = Net()\nmodel.eval()\nout = model(torch.zeros(1, 4))\n"
    assert _diags(make_repo, files, "MISSING_NO_GRAD") == [("validate.py", 6)]


def test_multi_crop_training_sizes_are_not_preprocessing_drift(make_repo):
    train = '''
import torch
from torchvision import transforms
from model import Net

global_crop = transforms.Compose([transforms.RandomResizedCrop(224), transforms.ToTensor()])
local_crop = transforms.Compose([transforms.RandomResizedCrop(96), transforms.ToTensor()])
model = Net()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
loss = model(torch.zeros(1, 4)).sum()
loss.backward()
opt.step()
'''
    ev = '''
import torch
from torchvision import transforms
from model import Net

t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop({size}), transforms.ToTensor()])
model = Net()
model.eval()
with torch.no_grad():
    model(torch.zeros(1, 4))
'''
    files = {"model.py": MODEL, "train.py": train, "eval.py": ev.format(size=224)}
    assert _diags(make_repo, files, "PREPROC_DRIFT") == []
    files["eval.py"] = ev.format(size=160)
    assert _diags(make_repo, files, "PREPROC_DRIFT") == [("eval.py", 5)]
