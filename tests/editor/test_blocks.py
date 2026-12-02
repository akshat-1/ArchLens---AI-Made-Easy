"""Every Edit-palette block: renders to valid code, and (with torch) builds, runs, keeps the
shape, back-propagates and builds on the meta device (so Tier 2 can trace it)."""

from __future__ import annotations

import json
import subprocess
import textwrap

import pytest

from archlens.editor.managed_synth import TEMPLATE_PREFIX, TEMPLATES, render_class
from archlens.editor.palette import palette

RUNNER = textwrap.dedent('''
    import json, sys
    import torch
    from torch import nn
    spec = json.load(open(sys.argv[1]))
    bad = []
    for name, t in spec.items():
        ns = {"nn": nn}
        exec(t["src"], ns)  # templates need nothing but the nn alias
        cls = ns[name]
        kw = {k: (16 if v is None else v) for k, v in t["params"].items()}
        if "num_heads" in kw:
            kw["num_heads"] = min(kw["num_heads"], 4)
        try:
            m = cls(**kw)
            x = (torch.randn(2, 16, 9, 9) if t["layout"] == "channels" else torch.randn(2, 12, 16)).requires_grad_()
            y = m(x)
            exp = [2, 16] if name == "AttentionPool" else list(x.shape)
            assert list(y.shape) == exp, f"shape {list(y.shape)} != {exp}"
            y.float().pow(2).mean().backward()
            assert x.grad is not None and all(p.grad is not None for p in m.parameters()), "no gradient"
            with torch.device("meta"):
                cls(**kw)
        except Exception as e:
            bad.append(f"{name}: {type(e).__name__}: {e}")
    sel = next(iter(n for n in spec if n == "SelfAttention"))
    ns = {"nn": nn}
    exec(spec[sel]["src"], ns)
    att = ns[sel](16, num_heads=4, causal=True).eval()
    a = torch.randn(1, 6, 16)
    b = a.clone()
    b[:, 4:] += 5.0
    if not torch.allclose(att(a)[:, :4], att(b)[:, :4], atol=1e-5):
        bad.append("SelfAttention: causal mask lets future tokens leak")
    print(json.dumps(bad))
''')


@pytest.mark.notorch
def test_templates_render_to_valid_code_without_extra_imports():
    import ast

    for name, t in TEMPLATES.items():
        tree = ast.parse(render_class(t, name, "nn"))
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.Import | ast.ImportFrom)], name
        free = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} & {"torch", "F", "math", "np"}
        assert not free, f"{name} needs {free}: templates may only use the nn alias"


@pytest.mark.notorch
def test_palette_covers_the_basic_families():
    p = palette(None)
    groups = {it["group"] for it in p["primitives"] + p["templates"]}
    assert {"Attention", "Transformer", "Convolution", "Recurrent", "Graph", "Normalization", "Activation",
            "Pooling & reshape", "MLP", "Embedding & position"} <= groups
    labels = {it["label"] for it in p["templates"]}
    assert {"Single-head attention", "Multi-head attention", "Masked (causal) attention", "LSTM", "GRU",
            "GCN layer", "GAT layer", "ResNet basic block", "Causal transformer block (GPT)"} <= labels
    for it in p["templates"]:
        assert it["type"].startswith(TEMPLATE_PREFIX) and it["type"][len(TEMPLATE_PREFIX):] in TEMPLATES
        assert set(it["params"]) <= set(TEMPLATES[it["type"][len(TEMPLATE_PREFIX):]].params)
    for it in p["primitives"]:  # every built-in layer is known to the static analyzer
        from archlens.analyzers.tier1_ast.catalog import torch_layer

        assert torch_layer(it["type"]) is not None, it["type"]


@pytest.mark.torch
def test_every_block_runs_and_keeps_shape(torch_python, tmp_path):
    spec = {n: {"src": render_class(t, n, "nn"), "params": t.params, "layout": t.layout} for n, t in TEMPLATES.items()}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    (tmp_path / "run.py").write_text(RUNNER)
    out = subprocess.run([torch_python, str(tmp_path / "run.py"), str(tmp_path / "spec.json")],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
