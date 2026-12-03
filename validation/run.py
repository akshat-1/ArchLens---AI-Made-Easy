"""Validate ArchLens parameter and FLOP counts against PyTorch, torchinfo and fvcore.

    uv run python validation/run.py --python /path/to/python   # a Python with torch, torchvision,
                                                              # torchinfo, fvcore and transformers
Writes docs/VALIDATION.md. Nothing is downloaded: every model is built from its config with random weights.

For each model:
- reference numbers come from the reference Python: the real parameter count, PyTorch's own FLOP counter
  (torch.utils.flop_counter), torchinfo and fvcore;
- ArchLens Tier 1 reads the model's *source* (torchvision's own files, copied into a scratch repo) without
  running anything;
- ArchLens Tier 2 builds the model on the meta device in the reference Python and traces one forward pass.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name, torchvision builder / HF config, Tier 1 wrapper (super().__init__ the way the builder does), input
MODELS: list[dict] = [
    {"name": "ResNet-18", "tv": "resnet18", "cls": "resnet.ResNet",
     "t1": "super().__init__(resnet.BasicBlock, [2, 2, 2, 2])"},
    {"name": "ResNet-50", "tv": "resnet50", "cls": "resnet.ResNet",
     "t1": "super().__init__(resnet.Bottleneck, [3, 4, 6, 3])"},
    {"name": "VGG-16", "tv": "vgg16", "cls": "vgg.VGG", "t1": "super().__init__(vgg.make_layers(vgg.cfgs['D']))"},
    {"name": "DenseNet-121", "tv": "densenet121", "cls": "densenet.DenseNet",
     "t1": "super().__init__(32, (6, 12, 24, 16), 64)"},
    {"name": "MobileNetV2", "tv": "mobilenet_v2", "cls": "mobilenetv2.MobileNetV2", "t1": "super().__init__()"},
    {"name": "MobileNetV3-L", "tv": "mobilenet_v3_large", "cls": "mobilenetv3.MobileNetV3",
     "t1": "s, last = mobilenetv3._mobilenet_v3_conf('mobilenet_v3_large')\n        super().__init__(s, last)"},
    {"name": "EfficientNet-B0", "tv": "efficientnet_b0", "cls": "efficientnet.EfficientNet",
     "t1": "s, last = efficientnet._efficientnet_conf('efficientnet_b0', width_mult=1.0, depth_mult=1.0)\n"
           "        super().__init__(s, 0.2, last_channel=last)"},
    {"name": "ConvNeXt-T", "tv": "convnext_tiny", "cls": "convnext.ConvNeXt",
     "t1": "C = convnext.CNBlockConfig\n        super().__init__([C(96, 192, 3), C(192, 384, 3), C(384, 768, 9), "
           "C(768, None, 3)], stochastic_depth_prob=0.1)"},
    {"name": "ViT-B/16", "tv": "vit_b_16", "cls": "vision_transformer.VisionTransformer",
     "t1": "super().__init__(image_size=224, patch_size=16, num_layers=12, num_heads=12, hidden_dim=768, "
           "mlp_dim=3072)"},
    {"name": "Swin-T", "tv": "swin_t", "cls": "swin_transformer.SwinTransformer",
     "t1": "super().__init__(patch_size=[4, 4], embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], "
           "window_size=[7, 7], stochastic_depth_prob=0.2)"},
    {"name": "GPT-2 (124M)", "hf": "GPT2"},
    {"name": "BERT-base", "hf": "Bert"},
]
IMAGE = [1, 3, 224, 224]
TOKENS = [1, 128]

REFERENCE = r'''
import json, sys, warnings
warnings.filterwarnings("ignore")
import logging; logging.disable(logging.WARNING)
import torch, torchvision, torchinfo, transformers
from fvcore.nn import FlopCountAnalysis
from torch.utils.flop_counter import FlopCounterMode

spec = json.loads(sys.argv[1])
torch.manual_seed(0)
if "tv" in spec:
    m = getattr(torchvision.models, spec["tv"])()
    x = torch.randn(*spec["shape"])
else:
    cfg = getattr(transformers, spec["hf"] + "Config")(use_cache=False)
    inner = getattr(transformers, spec["hf"] + "Model")(cfg)

    class Wrap(torch.nn.Module):  # a plain tensor out, so fvcore's jit trace accepts it
        def __init__(self):
            super().__init__()
            self.m = inner

        def forward(self, ids):
            return self.m(ids, return_dict=False)[0]

    m = Wrap()
    x = torch.randint(0, 1000, spec["shape"])
m.eval()
out = {"params": sum(p.numel() for p in m.parameters()),
       "versions": f"torch {torch.__version__}, torchvision {torchvision.__version__}, "
                   f"torchinfo {torchinfo.__version__}, transformers {transformers.__version__}"}
# Autograd on: under no_grad, eval-mode nn.MultiheadAttention runs one fused kernel the counter can't see into
with FlopCounterMode(display=False) as fc:
    m(x)
out["torch_flops"] = fc.get_total_flops()
out["documented_macs"] = None
if "tv" in spec:  # torchvision's published figure (weights metadata; nothing is downloaded)
    ops = torchvision.models.get_model_weights(spec["tv"]).DEFAULT.meta.get("_ops")
    out["documented_macs"] = ops * 1e9 if ops else None
with torch.no_grad():
    s = torchinfo.summary(m, input_data=x, verbose=0)
    out["torchinfo_params"], out["torchinfo_macs"] = s.total_params, s.total_mult_adds
    try:
        f = FlopCountAnalysis(m, (x,))
        f.unsupported_ops_warnings(False); f.uncalled_modules_warnings(False)
        out["fvcore_macs"] = f.total()
    except Exception as e:  # fvcore's jit trace can't follow some newer models
        out["fvcore_macs"], out["fvcore_error"] = None, str(e)[:200]
print(json.dumps(out))
'''


def reference(python: str, spec: dict) -> dict:
    r = subprocess.run([python, "-c", REFERENCE, json.dumps(spec)], capture_output=True, text=True, timeout=900)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def archlens(repo: Path, tier: str, env: dict, entry: str | None = None) -> dict:
    cmd = [sys.executable, "-m", "archlens", "inspect", str(repo), "--tier", tier, "--json", "-"]
    if entry:
        cmd += ["--entry", entry]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env, encoding="utf-8")
    ir = json.loads(r.stdout)
    partial = next((d["message"] for d in ir["diagnostics"] if d["code"] == "STATIC_PARAMS_PARTIAL"), None)
    return {"params": ir["model_meta"]["total_params"], "flops": ir["model_meta"]["total_flops"],
            "tiers": ir["active_tiers"], "partial": partial}


def tier1_repo(python: str, work: Path) -> Path:
    """torchvision's model source, copied (no compiled parts needed: it is only read)."""
    src = Path(subprocess.check_output([python, "-c", "import torchvision, os; print(os.path.dirname("
                                                      "torchvision.__file__))"], text=True).strip())
    repo = work / "tier1"
    shutil.copytree(src, repo / "tvsrc", ignore=lambda d, names: [n for n in names if not (
        n.endswith(".py") or (Path(d, n).is_dir() and n not in ("datasets", "io", "prototype", "__pycache__")))])
    lines = ["import torch.nn as nn", "from tvsrc.models import (convnext, densenet, efficientnet, mobilenetv2, "
             "mobilenetv3, resnet, swin_transformer, vgg, vision_transformer)", ""]
    for i, m in enumerate(MODELS):
        if "tv" in m:
            lines += ["", f"class M{i}({m['cls']}):", "    def __init__(self):", f"        {m['t1']}", ""]
    (repo / "model.py").write_text("\n".join(lines), encoding="utf-8")
    return repo


def tier2_repo(spec: dict, work: Path) -> Path:
    repo = work / f"t2_{spec['tv'] if 'tv' in spec else spec['hf']}"
    repo.mkdir()
    if "tv" in spec:
        build, arg = f"torchvision.models.{spec['tv']}()", "x"
        imp = "import torchvision"
    else:
        build, arg = f"transformers.{spec['hf']}Model(transformers.{spec['hf']}Config())", "input_ids"
        imp = "import transformers"
    (repo / "model.py").write_text(textwrap.dedent(f"""
        import torch.nn as nn
        {imp}


        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.m = {build}

            def forward(self, {arg}):
                return self.m({arg})
    """), encoding="utf-8")
    (repo / ".archlens.toml").write_text(f'[model]\nentry = "model.py:Net"\ninput_shapes = {{ {arg} = '
                                         f'{json.dumps(spec["shape"])} }}\n', encoding="utf-8")
    return repo


def fmt(n: int | float | None) -> str:
    return "—" if n is None else f"{int(n):,}"


def giga(n: int | float | None) -> str:
    return "—" if n is None else f"{n / 1e9:.3f}"


def rel(a: float | None, b: float | None) -> str:
    if a is None or b is None or not b:
        return ""
    d = (a - b) / b * 100
    return "" if abs(d) < 0.05 else f" ({d:+.1f}%)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", required=True, help="Python with torch, torchvision, torchinfo, fvcore, transformers")
    ap.add_argument("--out", default=str(ROOT / "docs" / "VALIDATION.md"))
    a = ap.parse_args()

    import os

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cfg = work / "cfg" / "archlens"
        cfg.mkdir(parents=True)
        (cfg / "config.toml").write_text(f'[environment]\nmode = "auto"\npython_path = "{a.python}"\n'
                                         "auto_detect_repo_venv = false\n", encoding="utf-8")
        env = {**os.environ, "XDG_CONFIG_HOME": str(work / "cfg"), "ARCHLENS_CACHE_DIR": str(work / "cache"),
               "APPDATA": str(work / "cfg")}
        t1 = tier1_repo(a.python, work)
        for i, m in enumerate(MODELS):
            spec = {**m, "shape": IMAGE if "tv" in m else TOKENS}
            print(f"[{i + 1}/{len(MODELS)}] {m['name']}", file=sys.stderr)
            ref = reference(a.python, spec)
            s1 = archlens(t1, "1", env, f"model.py:M{i}") if "tv" in m else None
            s2 = archlens(tier2_repo(spec, work), "2", env)
            rows.append((m, ref, s1, s2))

    versions = rows[0][1]["versions"]
    out = [
        "# Validation",
        "",
        "ArchLens's parameter and FLOP counts compared with PyTorch itself, "
        "[torchinfo](https://github.com/TylerYep/torchinfo) and "
        "[fvcore](https://github.com/facebookresearch/fvcore), on well-known models built with random "
        f"weights. Generated by `validation/run.py` ({versions}). Inputs: one 224×224 image, or 128 tokens.",
        "",
        "## Parameters",
        "",
        "| Model | PyTorch (truth) | ArchLens Tier 1 (static, nothing run) | ArchLens Tier 2 (meta trace) | torchinfo |",
        "|---|--:|--:|--:|--:|",
    ]
    exact1 = 0
    for m, ref, s1, s2 in rows:
        if s1 is None:
            c1 = "n/a ¹"
        elif s1["params"] is None:
            lb = s1["partial"].split("at least ")[1].split(";")[0] if s1["partial"] else "?"
            c1 = f"≥ {lb} ²"
        else:
            c1 = fmt(s1["params"]) + ("" if s1["params"] == ref["params"] else " ✗")
            exact1 += s1["params"] == ref["params"]
        c2 = fmt(s2["params"]) + ("" if s2["params"] == ref["params"] else " ✗")
        out.append(f"| {m['name']} | {fmt(ref['params'])} | {c1} | {c2} | {fmt(ref['torchinfo_params'])} |")
    n_tv = sum(1 for m in MODELS if "tv" in m)
    out += [
        "",
        f"Tier 1 is exact for {exact1} of the {n_tv} torchvision models, read straight from torchvision's source. "
        "For the rest it reports a lower bound and names the parts it could not size, rather than a wrong "
        "total. ✗ would mark a number that differs from PyTorch.",
        "",
        "¹ Hugging Face models are built from library classes (`PreTrainedModel`) outside the analyzed repo, "
        "so Tier 1 shows them as external; Tier 2 traces them.  ",
        "² Lower bound. These models build their blocks from config objects and helper classes "
        "(`Conv2dNormActivation`, `InvertedResidualConfig`) that Tier 1 does not follow yet.",
        "",
        "## FLOPs (one forward pass, GFLOPs)",
        "",
        "torchinfo and fvcore report multiply-accumulates (one per multiply-add); they are doubled here so all "
        "columns use the same unit (2 FLOPs per multiply-add). Percentages are relative to PyTorch's counter.",
        "",
        "| Model | PyTorch `FlopCounterMode` | ArchLens Tier 2 | torchvision docs × 2 | fvcore × 2 | torchinfo × 2 |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for m, ref, _, s2 in rows:
        t, ti = ref["torch_flops"], 2 * ref["torchinfo_macs"]
        fv = 2 * ref["fvcore_macs"] if ref["fvcore_macs"] is not None else None
        fvc = f"{giga(fv)}{rel(fv, t)}" if fv is not None else "fails ³"
        doc = 2 * ref["documented_macs"] if ref.get("documented_macs") else None
        docc = f"{giga(doc)}{rel(doc, t)}" if doc else "—"
        out.append(f"| {m['name']} | {giga(t)} | {giga(s2['flops'])}{rel(s2['flops'], t)} | {docc} | {fvc} "
                   f"| {giga(ti)}{rel(ti, t)} |")
    out += [
        "",
        "How to read it:",
        "",
        "- **ArchLens Tier 2** runs PyTorch's own `FlopCounterMode` while tracing on the meta device (no real "
        "memory, no real compute), so matching the PyTorch column shows the zero-memory trace sees the same "
        "operations a real forward pass runs. Both run with autograd on: under `torch.no_grad()`, an eval-mode "
        "`nn.MultiheadAttention` becomes one fused kernel that the counter cannot see into. For ViT-B/16 the "
        "counter then reports 22.5 instead of 33.7 GFLOPs; fvcore misses the same work.",
        "- **torchvision docs** is the figure torchvision publishes for each model. It is computed with a "
        "different counter, which also counts some element-wise work.",
        "- **fvcore** also counts batch-norm, pooling and element-wise work, which explains its few percent "
        "extra on CNNs.",
        "- **torchinfo** matches on CNNs but is far below the truth for models that apply linear layers to "
        "token or pixel sequences (ViT, Swin, ConvNeXt, BERT) and far above it for GPT-2. Its parameter counts "
        "are exact. It is shown because it is widely used, not as a reference.",
        "",
        "³ fvcore's TorchScript trace fails on this model with this transformers version "
        f"(`{next((r[1]['fvcore_error'] for r in rows if r[1].get('fvcore_error')), '')}`).",
        "",
    ]
    Path(a.out).write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
