# ArchLens

Local-first visual analyzer, profiler, paper-figure generator and bidirectional editor for
PyTorch architectures.

![A 4-tier report: measured latency heatmap with static, traced, weight and profiling data for the selected block](docs/img/latency-heatmap.png)

ArchLens reads your PyTorch repo and shows the model as an interactive graph. It works in four
tiers, each optional and each adding detail:

| Tier | Needs | Gives you |
|---|---|---|
| 1 · static | nothing (no torch, no code is run) | graph, hyperparameter provenance, training recipe, ML lints |
| 2 · meta trace | a Python with torch, **zero memory** | exact shapes, params, FLOPs, roofline |
| 3 · weights | a checkpoint | NaN/dead units, spectral health, drift, key remap |
| 4 · hardware | a CPU or GPU | latency, memory, max batch, gradients, quantization, compile/ONNX |

It also exports paper-ready figures, edits the architecture back into your code
(comment-preserving), writes portable report bundles, and comments architecture diffs on PRs.

## 60-second tour

```bash
pip install archlens          # or: uvx archlens demo
archlens demo                 # example repos + a 4-tier report, no torch or GPU needed
archlens inspect path/to/repo # your own model
```

| | |
|---|---|
| ![Static analysis and ML lints](docs/img/inspect.png) | ![Remap Workbench and weight health](docs/img/lab-weights.png) |
| ![Profiling results](docs/img/lab-profile.png) | ![Edit page](docs/img/edit.png) |

> **Status: `v1.0`.** All four tiers, the dashboard, Paper Export Studio, the Edit page, report
> bundles and `ci-diff` work. Design notes: `docs/ADR-001.md`; the original brief:
> `archlens_ai_agent_specification.md`.

## What works today

- **Architecture graph without running anything.**
  - Finds `nn.Module` classes, `Sequential`/`ModuleList`/`ModuleDict`, residual adds and concats.
  - Repeated blocks are shown once with a ×N count.
  - Hyperparameters are traced back to their source: a literal, a YAML/TOML/JSON config key, a dataclass default or an argparse default.
- **Training recipe:** optimizers and their param groups, LR schedulers (with analytical LR curves),
  losses including weighted sums, AMP, gradient clipping and frozen modules.
- **ML linter and train-vs-eval drift audit:**

  | Code | Problem |
  |---|---|
  | `UNUSED_LAYER` | Layer declared but never used in `forward()` |
  | `MISSING_SUPER_INIT` | `super().__init__()` is never called |
  | `PLAIN_CONTAINER_MODULES` | Modules stored in a plain list/dict, so they're never registered |
  | `INPLACE_ON_RESIDUAL` | In-place op overwrites a tensor the skip connection still uses |
  | `NORM_WEIGHT_DECAY` | Weight decay applied to norm weights and biases |
  | `MISSING_EVAL_MODE` | Evaluation runs without `model.eval()` |
  | `MISSING_NO_GRAD` | Evaluation runs with autograd on |
  | `PREPROC_DRIFT` | Train and eval preprocessing differ |
  | `SCHED_STEP_PER_MICROBATCH` | Scheduler steps every micro-batch under gradient accumulation |
  | `BN_WITHOUT_SYNCBN_DDP` | BatchNorm under DDP without SyncBatchNorm |
  | `FORWARD_HOST_SYNC` | `.item()`, `.cpu()` or `.numpy()` inside `forward()` |
  | `FORWARD_PRINT` | `print()` of a tensor inside `forward()` |
  | `DATA_DEPENDENT_BRANCH` | `if`/`while` on tensor values inside `forward()` |

- **Dashboard** (`archlens inspect <repo>` / `archlens demo`):
  - **Inspect view.** A collapsible graph with ×N blocks, color-by, click-to-source with
    `__init__` and `forward()` side by side, and parameter provenance chips.
  - **Side tabs.** Training recipe with LR curve, diagnostics, and git status/diff.
  - **Light / dark / auto theme** (header button; auto follows your OS and the choice is remembered).
  - **Open model…** Browse to any `.py` file, pick the `nn.Module` class (the top-level model is
    suggested) and analyze it next to the current project. The repo root is guessed from the
    package layout and can be changed. `archlens inspect path/to/model.py` does the same from the CLI.
- **Paper Export Studio** (dashboard tab, or headless `archlens export`):
  - **Views.** Macro, module and detailed-op views. Macro view adds a zoom callout that expands one block.
  - **Look.** A clutter filter, orthogonal routing with outer rails for skip connections, and the
    `neurips_pastel` / `okabe_ito` / `grayscale` presets with sans or serif type.
  - **Labels.** Double-click a node to relabel it. Labels are saved to `.archlens.layout.json`;
    your code is never changed.
  - **Formats.** Tight-cropped SVG and PDF, PNG at 300 or 600 DPI, and a LaTeX `booktabs` table.

- **Tier 2: exact shapes without using memory** (needs a Python with torch; see below).
  - Builds your model on PyTorch's `meta` device and runs `forward()` on FakeTensors. No real
    weights or activations are ever allocated, on CPU or GPU.
  - Adds exact parameter counts, per-layer input/output shapes, FLOPs, activation memory and the
    receptive field. Loops over `nn.ModuleList`s are unrolled exactly.
  - An input-size sweep catches encoder–decoder skip misalignment (e.g. a U-Net that breaks at 65 px).
  - **Roofline tab:** pick a GPU (RTX 3060/4090, V100, A100, H100, Jetson Orin, Apple M3 Max) and a
    batch size to see which blocks are compute- vs memory-bound and how much memory activation
    checkpointing would save.
  - If the worker cannot run (no torch, or your repo imports a package that is missing), you still
    get the full Tier 1 graph plus a banner saying exactly what to install.
- **Tier 3: checkpoint weights** (Jobs panel, or `archlens inspect <repo> --weights ckpt.safetensors`).
  - Reads `.safetensors` (memory-mapped; works even without the `safetensors` package), `.pt` /
    `.pth` / `.ckpt` (with `weights_only=True`; files that pickle arbitrary objects are refused
    unless you pass `--allow-unsafe-pickle`) and `.onnx`.
  - Per tensor: NaN/Inf and zero counts, dead output units, outlier ratio, and SVD-based spectral
    norm, condition number, effective rank and ESD power-law alpha (on your GPU when there is one).
  - **Remap Workbench:** matches checkpoint keys to the model (exact, renamed/prefix drift such as
    `module.` or `_orig_mod.`, shape mismatch, missing, orphan) and writes a copy-pasteable
    `remap_state_dict()` with input-channel-inflation and head-swap stubs. For `.safetensors` this
    works without any torch environment.
  - Compare two checkpoints (`--weights-before`) for per-layer drift: frozen layers that moved,
    layers that stalled.
- **Tier 4: real measurements** (Jobs panel or `--tier 4`; CPU, CUDA or Apple MPS):
  - **Latency & memory:** warmed-up forward/backward time per layer and measured peak memory (CUDA
    allocator; exact tensor accounting on CPU), plus the GPU allocator timeline.
  - **Max batch size:** real out-of-memory search on GPU (extrapolated from measured memory on CPU)
    and the measured memory/time trade-off of activation checkpointing.
  - **Gradients & mixed precision:** a few real training steps: per-layer gradient norms, dead
    activations, attention entropy, and per-layer bf16/fp16 drift vs fp32.
  - **Quantization:** INT8 / INT4 / FP8 fake-quant drift per layer, exported as a keep-list
    (JSON/YAML).
  - **Compile & ONNX:** `torch.compile` graph breaks pinned to source lines, ONNX export checked
    against onnxruntime.
  - **Effective receptive field** heatmap for image models.
  - Jobs run in the background with live progress, can be cancelled (the whole process tree is
    killed, freeing GPU memory), and repeated runs come from a content-addressed cache.
  - Results colour the graph (latency, memory, gradient flow, dead units, drift, …) and appear in
    the **Lab** tab.
- **Edit page** (dashboard tab):
  - Drag a block onto any wire; the upstream width is filled in for you. The palette has:
    - **Blocks:**
      - **Attention:** single-head, multi-head, masked/causal, linear attention, attention pooling.
      - **Transformer:** encoder and causal (GPT) blocks.
      - **MLP:** MLP, residual MLP, SwiGLU, GEGLU, top-k Mixture-of-Experts.
      - **CNN:** ResNet basic and bottleneck, depthwise-separable, MBConv, ConvNeXt, SE, Conv-BN-Act.
      - **Recurrent:** LSTM, bidirectional LSTM, GRU, RNN.
      - **Graph:** GCN, GAT, GraphSAGE, EdgeConv. These take node features `(B, N, dim)` and an
        optional `adj`; without one they build a k-NN graph.
      - **Other:** sinusoidal and learned positions, DropPath.
    - **Layers:** 46 built-in `torch.nn` layers (linear, conv 1–3D and transposed, normalization,
      15 activations, pooling and resampling, dropout, embedding, `TransformerEncoderLayer`).
    - **Repo:** your own modules.
  - Blocks are generated as clean classes in a managed region of your file. Each takes one tensor
    and returns one, needs no extra imports, and traces on the meta device. Search finds a block
    across all tabs.
  - The insert dialog warns when a wire's shape can't feed the block, e.g. attention on a 2-D
    vector instead of tokens.
  - Edit parameters with their provenance in view. For a value that comes from a config file,
    choose *update the config globally* or *detach and hardcode it here*.
  - Delete (with bypass) and reorder blocks, with undo/redo. Mismatched widths turn the wire red,
    and **Auto-Propagate Dimensions** fixes them.
  - **Verify & Save** runs 5 checks on a shadow copy (rules such as `embed_dim % num_heads`,
    patch + re-analysis, a Tier 2 forward shape check, an optional real-hardware benchmark of the
    current vs the edited code, and a diff with a git-dirty warning). Only then is anything written, atomically, with a snapshot for one-click
    **Revert last edit**.
  - Changes are surgical (LibCST + ruamel.yaml): comments, formatting and untouched code stay
    byte-for-byte identical. Template classes go inside `# archlens:managed:start/end` regions.

## Quick start

```bash
uv sync                                   # dev env (no torch needed)
uv run archlens init --non-interactive --tier 1
uv run archlens demo                                 # dashboard: both examples + a 4-tier report
uv run archlens inspect examples/buggy_cnn          # analyze + open dashboard
uv run archlens inspect examples/mini_dit --json ir.json   # headless IR
uv run archlens inspect path/to/repo/model.py       # a single model file (root + class are guessed)
uv run archlens export examples/mini_dit -o fig.pdf --preset okabe_ito --level macro
uv run archlens export examples/mini_dit -o table.tex
```

PNG export from the CLI needs the optional renderer, installed with `pip install 'archlens[png]'`.
The dashboard can also rasterize PNGs in the browser.

To use Tiers 2–4, point ArchLens at any interpreter that has torch installed.
ArchLens never installs anything into it: it runs a small stdlib-only worker there.

```bash
uv run archlens config --venv /path/to/venv/bin/python
uv run archlens inspect path/to/repo --tier 2
```

If ArchLens cannot guess your model's inputs, or your model takes a dict/batch, tell it in the
repo's `.archlens.toml`:

```toml
[model]
input_shapes = { x = [2, 3, 224, 224] }                 # or nested: { "batch.images" = [2, 3, 224, 224] }
input_dtypes = { tokens = "int64" }
init_kwargs  = { num_classes = 10 }                     # constructor args static analysis missed
sweep_sizes  = [225, 256]                               # extra spatial sizes to test
default_dtype = "bfloat16"                              # normally detected from torch.set_default_dtype(...)
```

Things ArchLens works out on its own, and tells you about in the Issues tab:

- **Config objects.** For `__init__(self, config)` (Hugging Face style, nanoGPT, dataclass configs),
  ArchLens builds the config class from the YAML/JSON/TOML section that matches its fields (e.g. a
  Hydra `model.yaml`), or from the class defaults. Override single fields with
  `init_kwargs = { config = { with_encoder = false } }`.
- **No downloads.** Workers run with `HF_HUB_OFFLINE=1`, so pretrained weights are never fetched
  during analysis; already-cached ones still load. If a model needs a download, the banner names the
  switch that turns the pretrained part off.
- **Repo-local imports.** Script-style folders (`from kernel import ...` next to `model.py`) and
  packages under a subfolder (`model/tiny_llm`) import as they do when you run the scripts.
- **Mixture-of-Experts.** Routing that depends on tensor values (`torch.bincount`, `.tolist()`) can't
  be traced without real data. Shapes and FLOPs are exact up to the first MoE layer, and parameter
  counts are exact for the whole model.

ArchLens keeps its local state (Tier 2–4 cache, edit history) in `<repo>/.archlens/`, which
contains its own `.gitignore`.

Tier 3 and Tier 4 from the command line:

```bash
uv run archlens inspect path/to/repo --weights runs/ckpt.pt --weights-before runs/ckpt_early.pt
uv run archlens inspect path/to/repo --tier 4 --profile all --json report.json   # headless
```

## Report bundles: analyze on a GPU box, look anywhere

```bash
# on the machine with the GPU and the repo
archlens analyze path/to/repo --tier 4 --weights runs/ckpt.pt -o report.archlens
# on your laptop (no repo, no torch)
archlens view report.archlens
```

A bundle is one small zip file (the example report is 29 KB). It holds:

- the full graph with all tiers;
- the weights and profiling results, so the Lab tab, Remap Workbench and heatmaps work;
- the source files the graph points at, so click-to-source works;
- the device and torch version it was measured with.

Bundles are deterministic: the same analysis gives byte-identical files. Absolute paths from the
machine that made the bundle are removed. `archlens view` is read-only.

## Architecture diffs on pull requests

```bash
archlens ci-diff main..HEAD --out comment.md --svg diff.svg
```

It reports added, removed and replaced modules, changed repeat counts, changed hyperparameters
(with the file:line each new value comes from), new and resolved lint findings, and the change in
parameters, training memory and FLOPs. By default it runs static analysis only, so no PR code
executes. See `docs/ci-diff.md` for a ready-to-use GitHub Actions workflow.

## Development

```bash
cd frontend && npm ci && npm run build && cd ..   # builds src/archlens/web_dist (end users never need Node)
npm --prefix frontend run gen:types                # regenerate TS types from the Pydantic contracts
uv run pytest            # full suite (CPU only; about a minute with a torch worker, seconds without)
uv run pytest tests/tier1  # the torch-free gate
uv run ruff check src tests
```

Tests marked `torch` run against the interpreter in `ARCHLENS_TEST_WORKER_PYTHON`, and are skipped
when it isn't set:

```bash
ARCHLENS_TEST_WORKER_PYTHON=/path/to/torch/python uv run pytest tests/tier2 tests/tier3 tests/tier4
```

Maintenance scripts:

```bash
WORKER=/path/to/torch/python scripts/make_demo_report.sh            # rebuild examples/mini_dit.archlens
uv run --with playwright python scripts/screenshots.py --chrome /usr/bin/google-chrome   # README images
```

Releases: bump `src/archlens/version.py`, tag `vX.Y.Z`, push the tag. `.github/workflows/release.yml`
builds the dashboard and wheel, smoke-tests it, and publishes to PyPI via trusted publishing.
