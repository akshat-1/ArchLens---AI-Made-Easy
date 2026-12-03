"""Tier 2 worker against the real torch interpreter (ARCHLENS_TEST_WORKER_PYTHON).

Exit gates covered here:
* a ModuleList built by a runtime loop is unrolled exactly, with zero real allocation;
* a repo that imports a missing third-party package still serves the full Tier 1 graph plus an
  actionable banner.
"""

from __future__ import annotations

import pytest

from archlens.analyzers.orchestrator import inspect_repo
from archlens.config import Settings

pytestmark = pytest.mark.torch


def _settings(py: str, **model) -> Settings:
    return Settings.model_validate({"environment": {"python_path": py, "auto_detect_repo_venv": False},
                                    "model": model})


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHLENS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ARCHLENS_CACHE_HOME", str(tmp_path / "rt"))


DYNAMIC = {
    "model.py": """
        import math
        import torch
        import torch.nn as nn


        class Block(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.fc = nn.Linear(dim, dim)

            def forward(self, x):
                return x + torch.relu(self.fc(x))


        def stages_for(size):
            return int(math.log2(size)) - 2   # opaque to static analysis


        class Net(nn.Module):
            def __init__(self, dim=32, size=64):
                super().__init__()
                self.stem = nn.Linear(16, dim)
                self.blocks = nn.ModuleList()
                for _ in range(stages_for(size)):
                    self.blocks.append(Block(dim))
                self.head = nn.Linear(dim, 10)

            def forward(self, x):
                x = self.stem(x)
                for blk in self.blocks:
                    x = blk(x)
                return self.head(x)
    """,
    "train.py": """
        from model import Net
        model = Net(dim=32, size=64)
    """,
}


def test_dynamic_modulelist_unrolled_with_zero_allocation(make_repo, torch_python):
    repo = make_repo(DYNAMIC)
    res = inspect_repo(repo, _settings(torch_python), "2")
    assert res.effective_tier == 2, res.banners
    ir = res.ir
    nodes = {n.id: n for n in ir.nodes}
    # 64 -> log2 = 6 -> 4 blocks; each Block = 32*32+32 params.
    assert nodes["blocks.0"].repeat_count == 4
    assert nodes["blocks.0.fc"].repeat_count == 4
    assert ir.model_meta.total_params == 16 * 32 + 32 + 4 * (32 * 32 + 32) + 32 * 10 + 10
    assert nodes["blocks.0.fc"].tier2_metrics.output_shapes == [[2, 32]]
    assert ir.model_meta.total_flops and ir.model_meta.total_flops > 0
    assert 2 in ir.active_tiers
    assert any(e.tensor_shape for e in ir.edges)

    # Zero-compute guarantee: the worker reports meta construction and no real storage.
    from archlens.analyzers.tier2_host import run_tier2

    out = run_tier2(res.tier1, _settings(torch_python), repo, torch_python)
    c = out.payload.construction
    assert c.device == "meta" and c.all_params_meta
    assert c.real_storage_bytes == 0
    assert c.cuda_memory_allocated == 0


def test_missing_third_party_import_falls_back_to_tier1(make_repo, torch_python):
    files = dict(DYNAMIC)
    files["model.py"] = files["model.py"].replace("import math", "import math\n        import definitely_not_installed_pkg")
    repo = make_repo(files)
    res = inspect_repo(repo, _settings(torch_python), "auto")
    assert res.effective_tier == 1
    ids = {n.id for n in res.ir.nodes}
    assert {"stem", "blocks", "head"} <= ids  # complete Tier 1 graph
    banner = next(d for d in res.ir.diagnostics if d.code == "TIER2_UNAVAILABLE")
    assert banner.severity == "warning"
    assert "definitely_not_installed_pkg" in banner.message and "pip install" in banner.message


def test_mini_dit_exact_numbers_and_cache(examples, torch_python):
    s = _settings(torch_python)
    r1 = inspect_repo(examples / "mini_dit", s, "2")
    r2 = inspect_repo(examples / "mini_dit", s, "2")
    assert not r1.tier2_cached and r2.tier2_cached
    meta = r1.ir.model_meta
    assert meta.total_params == 84912
    nodes = {n.id: n for n in r1.ir.nodes}
    attn = nodes["blocks.0.attn"].tier2_metrics
    assert attn.flops and attn.flops > 0  # fused MHA fast path must not hide FLOPs
    assert nodes["blocks.0"].repeat_count == 4
    assert nodes["x_embedder.proj"].tier2_metrics.receptive_field == 4
    assert not any(n.id.endswith("out_proj") for n in r1.ir.nodes)
    assert not any(d.code in ("TIER2_UNROLLED", "TIER2_NOT_FOUND") for d in r1.ir.diagnostics)


DICT_INPUT = {
    "model.py": """
        import torch.nn as nn


        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.Conv2d(3, 8, 3, padding=1)
                self.head = nn.Linear(8, 4)

            def forward(self, batch):
                x = self.enc(batch["images"]).mean(dim=(2, 3))
                return self.head(x)
    """,
}


def test_dict_inputs_partial_then_configured(make_repo, torch_python):
    repo = make_repo(DICT_INPUT)
    res = inspect_repo(repo, _settings(torch_python), "2")
    assert res.effective_tier == 2
    assert res.ir.model_meta.total_params == 3 * 8 * 9 + 8 + 8 * 4 + 4  # exact even without forward
    assert any(d.code == "TIER2_FORWARD_FAILED" for d in res.ir.diagnostics)

    res2 = inspect_repo(repo, _settings(torch_python, input_shapes={"batch.images": [2, 3, 32, 32]}), "2")
    nodes = {n.id: n for n in res2.ir.nodes}
    assert nodes["enc"].tier2_metrics.output_shapes == [[2, 8, 32, 32]]
    assert not any(d.code == "TIER2_FORWARD_FAILED" for d in res2.ir.diagnostics)


UNET = {
    "model.py": """
        import torch
        import torch.nn as nn


        class TinyUNet(nn.Module):
            def __init__(self, c=8):
                super().__init__()
                self.down1 = nn.Conv2d(3, c, 3, padding=1)
                self.pool = nn.MaxPool2d(2)
                self.down2 = nn.Conv2d(c, c, 3, padding=1)
                self.up = nn.ConvTranspose2d(c, c, 2, stride=2)
                self.out = nn.Conv2d(2 * c, 1, 1)

            def forward(self, x):
                s1 = self.down1(x)
                y = self.down2(self.pool(s1))
                y = self.up(y)
                return self.out(torch.cat([y, s1], dim=1))
    """,
}


def test_skip_alignment_sweep(make_repo, torch_python):
    repo = make_repo(UNET)
    res = inspect_repo(repo, _settings(torch_python, sweep_sizes=[33, 48]), "2")
    diags = [d for d in res.ir.diagnostics if d.code == "INPUT_SIZE_MISALIGN"]
    assert len(diags) == 1 and "33" in diags[0].message
    assert diags[0].severity == "warning"
    nodes = {n.id: n for n in res.ir.nodes}
    # conv3 (rf 3) -> pool2 (rf 4, jump 2) -> conv3 (rf 8)
    assert nodes["down2"].tier2_metrics.receptive_field == 8


# ----------------------------------------------------------------------------- real-repo patterns
SCRIPT_STYLE = {
    "inference/kernel.py": """
        import torch


        def act(x):
            return torch.relu(x)
    """,
    "inference/model.py": """
        import torch
        import torch.nn as nn
        from kernel import act          # sibling import, as when running `python model.py`


        class Expert(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.w = nn.Linear(dim, dim)

            def forward(self, x):
                return self.w(x)


        class MoE(nn.Module):
            def __init__(self, dim, n=4):
                super().__init__()
                self.gate = nn.Linear(dim, n)
                self.experts = nn.ModuleList([Expert(dim) for _ in range(n)])

            def forward(self, x):
                idx = self.gate(x).argmax(-1).flatten()
                counts = torch.bincount(idx, minlength=len(self.experts)).tolist()
                y = torch.zeros_like(x)
                for i, c in enumerate(counts):
                    if c:
                        y = y + self.experts[i](x)
                return y


        class Transformer(nn.Module):
            def __init__(self, vocab=50, dim=16):
                super().__init__()
                self.embed = nn.Embedding(vocab, dim)
                self.proj = nn.Linear(dim, dim)
                self.moe = MoE(dim)

            def forward(self, tokens):
                h = act(self.proj(self.embed(tokens)))
                return self.moe(h)
    """,
    "inference/generate.py": """
        import torch
        from model import Transformer
        torch.set_default_dtype(torch.bfloat16)
        model = Transformer()
    """,
}


def test_script_style_moe_repo(make_repo, torch_python):
    """Sibling imports, token inputs, the repo's default dtype and a partial trace at MoE routing."""
    repo = make_repo(SCRIPT_STYLE) / "inference"
    res = inspect_repo(repo, _settings(torch_python), "2")
    assert res.effective_tier == 2, res.banners
    ir = res.ir
    nodes = {n.id: n for n in ir.nodes}
    assert ir.model_meta.total_params == 50 * 16 + (16 * 16 + 16) + (16 * 4 + 4) + 4 * (16 * 16 + 16)
    codes = {d.code for d in ir.diagnostics}
    assert "TIER2_PARTIAL_FORWARD" in codes and "TIER2_FORWARD_FAILED" not in codes
    assert any("bfloat16" in d.message for d in ir.diagnostics if d.code == "TIER2_NOTE")
    assert nodes["proj"].tier2_metrics.output_shapes == [[2, 16, 16]]  # tokens -> int64 [B, T]
    assert nodes["embed"].tier2_metrics.input_shapes == [[2, 16]]


def test_forward_that_reads_tensor_values_is_traced_with_a_note(make_repo, torch_python):
    # Hugging Face style: `if mask.all():` picks a code path from the *values* of an input
    repo = make_repo({"model.py": """
        import torch
        import torch.nn as nn


        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(100, 16)
                self.fc = nn.Linear(16, 4)

            def forward(self, input_ids):
                mask = input_ids != 0
                x = self.emb(input_ids)
                if not mask.all():
                    x = x * mask.unsqueeze(-1)
                return self.fc(x)
    """})
    res = inspect_repo(repo, _settings(torch_python, input_shapes={"input_ids": [2, 8]}), "2")
    assert res.effective_tier == 2, res.banners
    fc = {n.id: n for n in res.ir.nodes}["fc"].tier2_metrics
    assert fc.output_shapes == [[2, 8, 4]] and res.ir.model_meta.total_flops
    assert any("assuming each is 1 / True" in d.message for d in res.ir.diagnostics)
