<div align="center">

# ArchLens

**Point it at a model's source code and see the exact architecture — without running anything.**

[![CI](https://github.com/akshat-1/archlens-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/akshat-1/archlens-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![Platforms](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey)
![Frameworks](https://img.shields.io/badge/PyTorch%20%7C%20Keras%20%7C%20JAX-analysis-EE4C2C?logo=pytorch&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Features](#features) · [Accuracy](#accuracy) · [Installation](#installation) · [Usage](#usage) · [Development](#development)

![60-second tour: static graph and lints, DeepSeek-V3 counted from code, the 4-tier report, a verified visual edit](docs/media/demo.gif)

</div>

ArchLens reads a model repo and draws its architecture as an interactive graph, with every layer's
hyperparameters traced back to the line that sets them, its parameter count, and training-bug lints.
It reads the code instead of running it: no weights, no GPU, no imports of your project. DeepSeek-V3's
671,067,257,432 parameters are counted exactly from its inference code, and torchvision's ResNet, VGG,
ViT and Swin match PyTorch to the parameter ([validation](docs/VALIDATION.md)).

When you want more, each step is optional:

- **Exact shapes and FLOPs** for every layer, traced on a zero-memory meta device in your own torch,
  TensorFlow or JAX environment.
- **Checkpoint health and real profiling**: weight statistics, per-layer latency and memory on your CPU/GPU.
- **Edits back into your source**, verified first and comment-preserving; **new models** block by block.
- **Paper figures**, a shareable report bundle, and architecture diffs on pull requests.

Works for PyTorch, TensorFlow / Keras and JAX / Flax ([details](#tensorflow-and-jax)). [Full video (2 min)](https://akshat-1.github.io/assets/archlens-demo.mp4) · [Sample report](https://akshat-1.github.io/archlens/)

Everything runs on your machine. ArchLens itself never imports torch and never installs anything
into your environments.

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Accuracy](#accuracy)
- [Installation](#installation)
  - [Requirements](#requirements)
  - [Linux](#linux) · [macOS](#macos) · [Windows](#windows)
  - [Enable Tiers 2–4 (a torch environment)](#enable-tiers-24-a-torch-environment)
- [Usage](#usage)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Project layout](#project-layout)
- [License](#license)

## Features

ArchLens works in four tiers. Each is optional and each adds detail:

| Tier | Needs | Gives you |
|---|---|---|
| **1 · static** | nothing (no torch, no code is run) | graph, hyperparameter provenance, training recipe, ML lints |
| **2 · exact shapes** | a Python with torch, Keras or JAX + Flax, **no data** | exact shapes, parameters, FLOPs, roofline |
| **3 · weights** | a checkpoint | NaN/dead units, spectral health, drift, key remapping |
| **4 · hardware** | a CPU or GPU | latency, memory, max batch, gradients, quantization, compile/ONNX |

| | |
|---|---|
| 🔎 **Inspect** | Collapsible graph with ×N repeated blocks, colour-by metrics, click-to-source (`__init__` and `forward()` side by side), and every hyperparameter traced to its literal, config key, dataclass default or argparse default. |
| 🩺 **Lint & drift audit** | 15 ML-specific checks, e.g. layers never used, missing `model.eval()`, weight decay on norms, train/eval preprocessing drift, host syncs inside `forward()` ([full list](#lint-codes)). |
| 📈 **Training recipe** | Optimizers and param groups, LR schedulers with analytical curves, composite losses, AMP, gradient clipping, frozen modules. |
| 🧮 **Exact shapes (Tier 2)** | Builds the model on PyTorch's `meta` device with FakeTensors: exact parameters, per-layer shapes, FLOPs, activation memory, receptive field and a roofline for common GPUs — without allocating a single weight. |
| ⚖️ **Weights (Tier 3)** | `.safetensors`, `.pt/.pth/.ckpt` (safe `weights_only` loading) and `.onnx`: NaN/Inf, dead units, outliers, spectral norm, effective rank, ESD α, checkpoint drift, and a **Remap Workbench** that writes `remap_state_dict()` for you. |
| ⏱️ **Profiling (Tier 4)** | Per-layer forward/backward latency, peak memory, max batch search, activation checkpointing trade-off, gradient norms, bf16/fp16 drift, INT8/INT4/FP8 sensitivity, `torch.compile` graph breaks and ONNX export checks. |
| 📄 **Paper Export Studio** | Macro/module/op views, zoom callouts, colour-blind-safe presets, tight-cropped **SVG / PDF / PNG** and a LaTeX `booktabs` table — from the dashboard or headless. |
| ✏️ **Edit page** | Drop blocks onto any wire (attention, transformer, MLP/MoE, ResNet/MBConv/ConvNeXt, LSTM/GRU, GCN/GAT, …), edit parameters, delete and reorder. Every edit is verified on a shadow copy before your files change, written surgically, and revertible in one click. |
| 🧱 **Start from scratch** | Build a new model block by block with live shapes and parameter counts, then save runnable **PyTorch**, **TensorFlow/Keras** or **JAX/Flax** code. Saved models open straight into Inspect. |
| 📦 **Report bundles** | Analyze on a GPU server, open the result anywhere: one small, deterministic, path-scrubbed `.archlens` file. |
| 🔀 **PR architecture diffs** | `archlens ci-diff` reports module, hyperparameter, lint, parameter, memory and FLOP changes as a Markdown PR comment. |
| 🌗 **Light / dark theme** | Follows your OS, or pick one; the choice is remembered. |

## Screenshots

| Static analysis and ML lints | Training recipe with LR curve |
|---|---|
| ![Inspect view with the Issues tab](docs/img/inspect.png) | ![Recipe tab: optimizer groups, LR schedule, losses](docs/img/recipe.png) |
| **Roofline: compute- vs memory-bound blocks** | **Remap Workbench and weight health** |
| ![Roofline tab for an A100](docs/img/roofline.png) | ![Lab: checkpoint key matching and weight health](docs/img/lab-weights.png) |
| **Measured latency and memory** | **Paper Export Studio** |
| ![Lab: profiling results](docs/img/lab-profile.png) | ![Paper Studio figure preview](docs/img/paper-studio.png) |
| **Edit page with the block library** | **Dark theme** |
| ![Edit page palette and graph](docs/img/edit.png) | ![Latency heatmap in dark mode](docs/img/dark.png) |

**Start from scratch** — pick a framework and a starter, build block by block, read the generated code:

| | |
|---|---|
| ![New model dialog](docs/img/new-model.png) | ![Builder: layer stack with live shapes](docs/img/builder.png) |

![Builder code tab: the generated model.py](docs/img/builder-code.png)

## Accuracy

Parameter and FLOP counts are checked against PyTorch, torchinfo and fvcore on 12 well-known models
(ResNet, VGG, DenseNet, MobileNet, EfficientNet, ConvNeXt, ViT, Swin, GPT-2, BERT):

- **Tier 2** matches PyTorch's parameter count and FLOP counter on all 12.
- **Tier 1**, reading torchvision's source without running anything, gets the exact parameter count for 5 of
  the 10 torchvision models. For the other 5 it gives a lower bound and names the parts Tier 2 must size;
  it never reports a wrong total.

Full tables and how to rerun them: [docs/VALIDATION.md](docs/VALIDATION.md).

## Installation

### Requirements

| | Needed for | Notes |
|---|---|---|
| **Python 3.10 – 3.13** | everything | ArchLens' own install is small and torch-free. |
| **Git** | installing from source, `ci-diff` | |
| **Node.js 20+** | installing from source only | builds the dashboard once; not needed after installation or for PyPI installs. |
| A Python **with torch** | Tiers 2–4 (optional) | any existing venv/conda env; ArchLens only runs a small stdlib worker in it. |

> **PyPI:** releases are published as **`archlens-ml`** (the name `archlens` belongs to an unrelated
> project). Once a release is out, the whole installation is `pipx install archlens-ml` (or
> `uv tool install archlens-ml`) on every OS, no Node.js needed; the command is still `archlens`.
> Until then, install from source as below.

The recommended way to install a CLI tool is into its own isolated environment with
[uv](https://docs.astral.sh/uv/) (`uv tool install`) or [pipx](https://pipx.pypa.io/). Plain
`pip install .` inside a virtual environment works too.

### Linux

```bash
# 1. tools (Debian/Ubuntu shown; use your distro's package manager otherwise)
sudo apt install git nodejs npm          # Node 20+; if your distro's is older, use https://nodejs.org
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. get the code and build the dashboard
git clone https://github.com/akshat-1/archlens-ml.git
cd archlens-ml
npm --prefix frontend ci && npm --prefix frontend run build

# 3. install the `archlens` command
uv tool install .                        # or: pipx install .

# 4. try it
archlens demo
```

### macOS

```bash
# 1. tools (Homebrew)
brew install git node uv

# 2. get the code and build the dashboard
git clone https://github.com/akshat-1/archlens-ml.git
cd archlens-ml
npm --prefix frontend ci && npm --prefix frontend run build

# 3. install the `archlens` command
uv tool install .                        # or: pipx install .

# 4. try it
archlens demo
```

Works on Apple silicon and Intel Macs. Tier 4 profiles on the Apple GPU (MPS) when your torch build
supports it.

### Windows

In **PowerShell**:

```powershell
# 1. tools
winget install Git.Git OpenJS.NodeJS.LTS astral-sh.uv
# open a new terminal so the tools are on PATH

# 2. get the code and build the dashboard
git clone https://github.com/akshat-1/archlens-ml.git
cd archlens-ml
npm --prefix frontend ci; npm --prefix frontend run build

# 3. install the `archlens` command
uv tool install .                        # or: pipx install .

# 4. try it
archlens demo
```

If `archlens` is not found after installing, run `uv tool update-shell` (or `pipx ensurepath`) and
open a new terminal.

### Enable Tiers 2–4 (a torch environment)

Tier 1 needs nothing else. For exact shapes, weights and profiling, point ArchLens at **any Python
that has torch** — typically the environment you already train in:

| OS | Typical interpreter path |
|---|---|
| Linux / macOS | `/path/to/project/.venv/bin/python` |
| Windows | `C:\path\to\project\.venv\Scripts\python.exe` |
| conda (any OS) | output of `conda run -n myenv python -c "import sys; print(sys.executable)"` |

```bash
archlens config --venv /path/to/.venv/bin/python     # remembered globally
archlens inspect path/to/repo --tier 2               # or let --tier auto pick the best available
```

No torch environment yet? Create one with the official command for your platform from
[pytorch.org/get-started](https://pytorch.org/get-started/locally/), for example:

```bash
# Linux / Windows with an NVIDIA GPU — CUDA wheels (see pytorch.org for your CUDA version)
python -m venv torch-env && torch-env/bin/pip install torch          # Windows: torch-env\Scripts\pip
# CPU only (any OS)
python -m venv torch-env && torch-env/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
# macOS (Apple silicon uses MPS automatically)
python3 -m venv torch-env && torch-env/bin/pip install torch
```

Or let ArchLens do it: `archlens init` detects your GPU (NVIDIA, AMD ROCm or Apple), offers to
create a venv with the matching torch build, and saves the choice.

ArchLens never installs anything into your environment. It runs a small, stdlib-only worker there
in a separate process, so your code and its dependencies stay exactly as they are.

## Usage

### Quick start

```bash
archlens demo                             # example repos + a full 4-tier report (no torch or GPU needed)
archlens inspect path/to/repo             # analyze your repo and open the dashboard
archlens inspect path/to/model.py         # a single model file (repo root and class are guessed)
```

The dashboard opens in your browser at `http://127.0.0.1:8765`. Use **Open model…** to analyze
another file or repo next to the current one, and **New model…** to start from scratch.

### Commands

| Command | What it does |
|---|---|
| `archlens demo` | Dashboard preloaded with the bundled examples (including the full 671B DeepSeek-V3) and a 4-tier report. |
| `archlens inspect <repo \| file.py>` | Analyze and open the dashboard. `--json out.json` for headless output, `--tier 1/2/3/4/auto`, `--weights ckpt`, `--port`, `--no-browser`. |
| `archlens analyze <repo> -o report.archlens` | Headless analysis (e.g. on a GPU server) into a portable report bundle. |
| `archlens view report.archlens` | Open a bundle read-only; needs neither the repo nor torch. Add `--static site/` to write it as a static website. |
| `archlens export <repo> -o fig.pdf` | Paper figure (`.svg`, `.pdf`, `.png`) or LaTeX table (`.tex`). |
| `archlens ci-diff main..HEAD` | Architecture diff between two git refs as Markdown (and an SVG). |
| `archlens init` | Onboarding: choose or create the torch environment. |
| `archlens config` | View or change the global settings (`--venv` sets the torch interpreter). |

Run `archlens <command> --help` for every option.

### Inspect and lint

```bash
archlens inspect examples/buggy_cnn                    # a repo with one example of every bug class
archlens inspect path/to/repo --json ir.json           # machine-readable graph + diagnostics
```

<a id="lint-codes"></a>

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
| `KERAS_TRAINING_HARDCODED` | Keras Dropout/BatchNorm called with `training=True`, so it never switches to inference |
| `FLAX_MODE_FLAG_MISSING` | Flax Dropout/BatchNorm without `deterministic` / `use_running_average` |

### TensorFlow and JAX

`archlens inspect` also reads **Keras** (subclassed `keras.Model`/`Layer`, `Sequential`, and
Functional models built in a function such as `build_model()`) and **Flax** (linen `setup()` and
`@nn.compact`, and `nnx`). TensorFlow and JAX don't need to be installed. You get:

- the graph with click-to-source, using the same layer names as Keras and Flax;
- parameter counts with each framework's own conventions (Keras counts BatchNorm moving statistics;
  Flax counts the `params` collection);
- the training recipe: `compile()`/`fit()`, Keras optimizers and LR schedules, optax optimizers,
  schedules, `optax.chain` and gradient clipping;
- the lints that apply to the framework (PyTorch-only checks such as `model.eval()` are skipped).

Keras and Flax layers work out their input size on the first call (`Dense(64)` has no input width),
so give ArchLens the input shape in `.archlens.toml`, batch first, channels last
(`input_shapes = { x = [1, 32, 32, 3] }`). Models saved from the builder carry it already.
Try `archlens inspect examples/keras_cnn` or `examples/flax_mlp`.

**Exact shapes (Tier 2).** Point ArchLens at a Python that has the framework:

```bash
archlens config --venv /path/to/tf-env/bin/python --framework tf     # keras or tensorflow installed
archlens config --venv /path/to/jax-env/bin/python --framework jax   # jax and flax installed
```

(A repo's own `.venv` is used automatically when it has the framework.) You then get every layer's
input/output shapes, exact parameter counts and FLOPs, the same as for PyTorch:

- **JAX / Flax** runs abstractly (`jax.eval_shape`): no array is allocated, no data is computed.
  The model's FLOPs come from XLA's cost analysis.
- **Keras** is called on symbolic `keras.Input` tensors, so no data is computed either, but Keras
  creates the weights on that call, in CPU memory (the GPU is not used).
- Per-layer FLOPs count each layer's own weights math (dense, convolution, attention). Custom tensor
  ops inside a Keras layer are not counted, and XLA counts a `scan` loop (Flax RNNs) once.

Weights, profiling and the Edit page are PyTorch-only for now; the dashboard greys them out for other
frameworks.

### Weights and profiling (Tiers 3–4)

From the dashboard's **Jobs** panel, or the command line:

```bash
archlens inspect path/to/repo --weights runs/ckpt.pt --weights-before runs/ckpt_early.pt   # health + drift
archlens inspect path/to/repo --tier 4 --profile all --json report.json                     # headless profiling
```

- `.safetensors` files are memory-mapped and work even without the `safetensors` package.
- `.pt/.pth/.ckpt` load with `weights_only=True`; files that pickle arbitrary objects are refused
  unless you pass `--allow-unsafe-pickle`.
- Jobs run in the background with live progress, can be cancelled (the whole process tree is
  stopped, freeing GPU memory), and repeat runs come from a content-addressed cache.
- Devices: CPU, NVIDIA CUDA and Apple MPS.

### Paper figures

```bash
archlens export examples/mini_dit -o fig.pdf --preset okabe_ito --level macro
archlens export examples/mini_dit -o fig.svg
archlens export examples/mini_dit -o table.tex          # booktabs table with params and FLOPs per block
```

Presets: `neurips_pastel`, `okabe_ito` (colour-blind safe), `grayscale`; sans or serif type.
Relabel nodes by double-clicking in Paper Studio — labels live in `.archlens.layout.json`, your
code is never touched. PNG export from the CLI needs `pip install 'archlens-ml[png]'`; the dashboard
can rasterize PNGs in the browser without it.

### Edit an existing model

Open the **Edit** tab:

1. Drag a block from the palette onto a wire. The upstream width is filled in, and the dialog warns
   when the wire's shape can't feed the block.
2. Change parameters with their provenance in view. For a value from a config file, choose to
   update the config globally or to detach and hardcode it at this call site.
3. Delete (with bypass) or reorder blocks; undo/redo as you go. **Auto-Propagate Dimensions** fixes
   widths that no longer match.
4. **Verify & Save** checks the edit on a shadow copy (rule checks, re-analysis, a Tier 2 forward
   shape check, an optional benchmark, and a diff with a git-dirty warning). Only then is anything
   written — atomically, with one-click **Revert last edit**.

Edits are surgical (LibCST + ruamel.yaml): comments, formatting and untouched code stay
byte-for-byte identical. New block classes go into a `# archlens:managed:start/end` region.

### Start from scratch

Click **New model…**, choose a framework (PyTorch, TensorFlow/Keras or JAX/Flax), an input
(image, sequence, token ids, vector or graph) and a starter (blank, MLP, CNN, transformer
encoder, GPT-style decoder, LSTM, GCN). Then in the **Build** tab:

- add blocks from the palette (only those that fit the current tensor are listed by default);
- reorder by dragging, duplicate, delete; mark any block **residual** (`x + f(x)`) or **repeat ×N**;
- watch shapes and parameter counts update live, with plain-language errors such as
  *"LSTM needs a sequence (T, D); this point carries an image"*;
- read the generated code in the **Code** tab, then **Save code…**.

Saving writes `model.py` (with a runnable smoke test), `archlens_model.json` (the design, to reopen
and keep editing) and `requirements.txt` if the folder has none. Existing files are never
overwritten unless you allow it. Saved designs open straight into Inspect (and Edit, for PyTorch); the full PyTorch
block library (ResNet, MBConv, ConvNeXt, SE, MoE, GAT, …) is available there too.

### Report bundles

```bash
# on the machine with the GPU and the repo
archlens analyze path/to/repo --tier 4 --weights runs/ckpt.pt -o report.archlens
# anywhere else (no repo, no torch)
archlens view report.archlens
# or publish it: a static website for GitHub Pages or any file server
archlens view report.archlens --static site/
```

A bundle is a single small zip (the example is 29 KB) with the graph, every tier's results, the
source files the graph links to, and the device and torch version it was measured with. Bundles
are byte-for-byte reproducible and contain no absolute paths from the machine that made them.
A static site shows the same dashboard read-only, with click-to-source, the roofline for every
hardware preset, the Lab results and pre-rendered Paper Studio figures
([live example](https://akshat-1.github.io/archlens/)).

### Architecture diffs on pull requests

```bash
archlens ci-diff main..HEAD --out comment.md --svg diff.svg
```

Reports added/removed/replaced modules, changed repeat counts and hyperparameters (with the
`file:line` of each new value), new and resolved lints, and the change in parameters, training
memory and FLOPs. By default only static analysis runs, so no PR code executes.
[`docs/ci-diff.md`](docs/ci-diff.md) has a ready-to-use GitHub Actions workflow.

## Configuration

Settings are merged in this order (later wins): global config → repo `.archlens.toml` → command
line.

| | Location |
|---|---|
| Global config (Linux, macOS) | `~/.config/archlens/config.toml` (respects `$XDG_CONFIG_HOME`) |
| Global config (Windows) | `%APPDATA%\archlens\config.toml` |
| Per-repo settings | `<repo>/.archlens.toml` |
| Per-repo state (cache, edit history) | `<repo>/.archlens/` (has its own `.gitignore`) |

If ArchLens can't infer your model's inputs, or the model takes a dict or batch object, describe
them in the repo's `.archlens.toml`:

```toml
[model]
entry         = "model.py:MyModel"                  # which class to analyze
input_shapes  = { x = [2, 3, 224, 224] }            # or nested: { "batch.images" = [2, 3, 224, 224] }
input_dtypes  = { tokens = "int64" }
init_kwargs   = { num_classes = 10 }                # constructor args static analysis missed
sweep_sizes   = [225, 256]                          # extra spatial sizes for the skip-alignment check
default_dtype = "bfloat16"                          # normally detected from torch.set_default_dtype(...)
```

ArchLens also works these out on its own and reports what it did in the **Issues** tab:

- **Config objects** — for `__init__(self, config)` (Hugging Face style, nanoGPT, dataclasses) it
  builds the config from the matching YAML/JSON/TOML section or the class defaults. Override single
  fields with `init_kwargs = { config = { with_encoder = false } }`.
- **No downloads** — workers run with `HF_HUB_OFFLINE=1`; already-cached weights still load.
- **Repo-local imports** — script-style folders and packages in subfolders import as they do when
  you run your scripts.
- **Mixture-of-Experts** — value-dependent routing can't be traced without data: shapes and FLOPs
  are exact up to the first MoE layer, parameter counts for the whole model.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Browser says *"The dashboard bundle (`web_dist/`) was not found"* | The package was installed without building the frontend. From the repo: `npm --prefix frontend ci && npm --prefix frontend run build`, then reinstall (`uv tool install --reinstall .`). |
| `archlens: command not found` | `uv tool update-shell` or `pipx ensurepath`, then open a new terminal. |
| Banner *"Tier 2 unavailable"* | No interpreter with the model's framework is configured, or it can't import your repo; the banner names the missing package. Set one with `archlens config --venv …` (add `--framework tf` or `--framework jax` for TensorFlow / JAX models). Tier 1 results are still shown. |
| Shapes missing for a model with unusual inputs | Add `input_shapes` / `init_kwargs` to `.archlens.toml` (see [Configuration](#configuration)). |
| Port 8765 already in use | `archlens inspect <repo> --port 8790`. |

## Development

```bash
git clone https://github.com/akshat-1/archlens-ml.git && cd archlens-ml
uv sync                                             # dev environment (no torch)
npm --prefix frontend ci && npm --prefix frontend run build   # builds src/archlens/web_dist
uv run archlens demo
```

| Task | Command |
|---|---|
| Run the tests | `uv run pytest` |
| Torch-free gate | `uv run pytest -m "not torch"` |
| Tier 2–4 tests | `ARCHLENS_TEST_WORKER_PYTHON=/path/to/torch/python uv run pytest` |
| Lint | `uv run ruff check src tests` |
| Frontend dev server | `npm --prefix frontend run dev` |
| Regenerate TS types from the Pydantic contracts | `npm --prefix frontend run gen:types` |
| Rebuild the demo report | `WORKER=/path/to/torch/python scripts/make_demo_report.sh` |
| Regenerate these screenshots | `uv run --with playwright python scripts/screenshots.py --chrome /path/to/chrome` |

Tests marked `torch` run against the interpreter in `ARCHLENS_TEST_WORKER_PYTHON` and are skipped
when it isn't set. Builder tests can also run the generated TensorFlow and JAX code when
`ARCHLENS_TEST_TF_PYTHON` / `ARCHLENS_TEST_JAX_PYTHON` point at interpreters with those frameworks.
CI runs lint, the torch-free suite and a CPU-torch suite on Linux, macOS and Windows, plus a wheel
smoke test.

**Releasing:** bump `src/archlens/version.py`, tag `vX.Y.Z` and push the tag.
`.github/workflows/release.yml` builds the dashboard and wheel, smoke-tests it and publishes to
PyPI via trusted publishing.

How it works, and the known false positives: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
Design notes live in [`docs/ADR-001.md`](docs/ADR-001.md); the original brief is
[`archlens_ai_agent_specification.md`](archlens_ai_agent_specification.md).

## Project layout

```text
src/archlens/
  analyzers/      tier1_ast/ (static), tier2_meta/, tier3_weights/, tier4_profile/, orchestrator
  editor/         LibCST/YAML patchers, block library, 5-stage verifier, history/revert
  exporter/       layout engine and SVG/PDF/PNG/LaTeX writers
  scratch/        start-from-scratch builder: design format, shape engine, PyTorch/TF/JAX generators
  jobs/           background job runner, worker launcher, content-addressed cache
  ir/             frozen IR schema, merge and diff
  bundle.py  ci_diff.py  server.py  cli.py
frontend/         React + React Flow dashboard (built into src/archlens/web_dist)
examples/         mini_dit (clean), deepseek_v3 (671B, MIT code), buggy_cnn (one of every lint), keras_cnn, flax_mlp, demo report bundle
tests/            per-tier, editor, exporter, jobs, bundle, CLI and builder tests
```

## License

Released under the [MIT License](LICENSE).
