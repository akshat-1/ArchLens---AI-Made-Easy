"""Static patterns from real repos (nanoGPT, tiny-llm, DeepSeek-V3) that Tier 1 must understand."""

from __future__ import annotations

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1

pytestmark = pytest.mark.notorch

GPT = {
    "model.py": """
        from dataclasses import dataclass
        import torch
        import torch.nn as nn


        @dataclass
        class GPTConfig:
            block_size: int = 64
            vocab_size: int = 100
            n_layer: int = 3
            n_head: int = 4
            n_embd: int = 32


        class Block(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.ln = nn.LayerNorm(config.n_embd)
                self.fc = nn.Linear(config.n_embd, config.n_embd)

            def forward(self, x):
                return x + self.fc(self.ln(x))


        class GPT(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
                layers = dict(
                    wte=nn.Embedding(config.vocab_size, config.n_embd),
                    h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                    ln_f=nn.LayerNorm(config.n_embd),
                )
                if config.block_size > 0:
                    layers["wpe"] = nn.Embedding(config.block_size, config.n_embd)
                self.transformer = nn.ModuleDict(layers)
                self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

            def forward(self, idx):
                pos = torch.arange(idx.size(1))
                x = self.transformer.wte(idx) + self.transformer.wpe(pos)
                for block in self.transformer.h:
                    x = block(x)
                x = self.transformer.ln_f(x)
                return self.lm_head(x)
    """,
    "train.py": """
        from model import GPT, GPTConfig
        meta_vocab_size = None
        model_args = dict(n_layer=3, n_head=4, n_embd=32, vocab_size=None)
        model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 100
        model = GPT(GPTConfig(**model_args))
    """,
}


def test_gpt_moduledict_dict_and_item_assignment(make_repo):
    ir = analyze_tier1(make_repo(GPT), "model.py:GPT").ir
    nodes = {n.id: n for n in ir.nodes}
    assert {"transformer.wte", "transformer.wpe", "transformer.ln_f", "transformer.h.0", "lm_head"} <= set(nodes)
    assert nodes["transformer.h.0"].repeat_count == 3
    edges = {(e.source, e.target) for e in ir.edges}
    assert ("input:idx", "transformer.wte") in edges  # calls through the ModuleDict are wired
    assert any(s.startswith("transformer.h.0") and t.startswith("transformer.ln_f") for s, t in edges)
    assert ("transformer.ln_f", "lm_head") in edges or any(t == "lm_head" for _, t in edges)


def test_script_dict_item_override_is_not_stale(make_repo):
    from archlens.analyzers.tier2_host import build_request
    from archlens.config import Settings

    repo = make_repo(GPT)
    req = build_request(analyze_tier1(repo, "model.py:GPT"), Settings(), repo)
    kw = req["init_kwargs"]["config"]["kwargs"]
    assert kw.get("vocab_size") != None  # noqa: E711 - the later `model_args['vocab_size'] = ...` wins
    assert kw["n_layer"] == 3


MOE = {
    "model.py": """
        from dataclasses import dataclass
        import torch.nn as nn


        @dataclass
        class Args:
            dim: int = 16
            n_layers: int = 5
            n_dense_layers: int = 1
            n_experts: int = 4


        class MLP(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.w = nn.Linear(dim, 4 * dim)


        class MoE(nn.Module):
            def __init__(self, args):
                super().__init__()
                self.experts = nn.ModuleList([MLP(args.dim) if i < args.n_experts else None
                                              for i in range(args.n_experts)])


        class Block(nn.Module):
            def __init__(self, layer_id, args):
                super().__init__()
                self.attn = nn.Linear(args.dim, args.dim)
                self.ffn = MLP(args.dim) if layer_id < args.n_dense_layers else MoE(args)


        class Transformer(nn.Module):
            def __init__(self, args: Args):
                super().__init__()
                self.layers = nn.ModuleList()
                for layer_id in range(args.n_layers):
                    self.layers.append(Block(layer_id, args))
                self.seq = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
    """,
}


def test_conditional_children_and_identical_runs_fold(make_repo):
    ir = analyze_tier1(make_repo(MOE), "model.py:Transformer").ir
    nodes = {n.id: n for n in ir.nodes}
    assert nodes["layers.0.ffn"].class_ref.endswith("MLP")  # dense first layer
    assert nodes["layers.1.ffn"].class_ref.endswith("MoE")
    assert nodes["layers.1"].repeat_count == 4  # layers 1..4 identical -> one node x4
    assert "layers.2" not in nodes and "layers.0" in nodes and nodes["layers.0"].repeat_count == 1
    assert nodes["layers.1.ffn.experts.0"].repeat_count == 16  # 4 experts x 4 layers
    # hand-written Sequential items are never folded, even when identical
    assert {"seq.0", "seq.1"} <= set(nodes)
    assert any(d.code == "CONFIG_INFERRED" for d in ir.diagnostics)  # nobody builds Args(): defaults used


def test_unannotated_config_inferred_from_usage(make_repo):
    files = {"pkg/config.py": """
        from dataclasses import dataclass


        @dataclass
        class ModelConfig:
            n_embd: int = 24
            n_layer: int = 2
            vocab_size: int = 50
        """, "pkg/__init__.py": "", "pkg/model.py": """
        import torch.nn as nn


        class Tiny(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.emb = nn.Embedding(config.vocab_size, config.n_embd)
                self.blocks = nn.ModuleList([nn.Linear(config.n_embd, config.n_embd) for _ in range(config.n_layer)])
        """}
    ir = analyze_tier1(make_repo(files), "pkg/model.py:Tiny").ir
    nodes = {n.id: n for n in ir.nodes}
    assert nodes["emb"].params_spec["embedding_dim"].value == 24
    assert nodes["blocks.0"].repeat_count == 2
    d = next(d for d in ir.diagnostics if d.code == "CONFIG_INFERRED")
    assert "ModelConfig" in d.message
