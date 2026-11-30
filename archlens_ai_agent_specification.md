# ArchLens — AI Coding Agent Master Specification

## 1. Mission & Asymmetric Compute Principle

Build **ArchLens**, an open-source, local-first visual analyzer, profiler, publication figure generator, and bidirectional editor for PyTorch neural architectures and training pipelines—packaged for one-command GitHub/PyPI installation (`uv tool install archlens` / `pipx install archlens`).

Design the entire codebase around one core operating asymmetry:

* **Development & CI Compute (Strict Low-Compute):** Building, testing, and verifying the entire repository must require **zero model training, zero pretrained weight downloads, and zero GPU requirement in CI**. All automated tests must run on a standard CPU laptop in under 60 seconds using synthetic micro-models (under 100K parameters) and generated micro-checkpoints (under 200 KB). GPU-accelerated code paths must execute cleanly through a device abstraction layer (`cuda` / `rocm` / `mps` / `cpu`) so every feature is testable on CPU during development.
* **User Runtime Compute (Unrestricted):** End users have no compute ceiling. The system must scale seamlessly from zero-dependency static inspection on a laptop (**Tier 1**) all the way to full-GPU empirical profiling, exact SVD spectral analysis, calibration-based quantization sweeps, and remote cluster batch bundling on RTX, V100, A100, or H100 hardware (**Tiers 2–4**).

---

## 2. Fixed Architectural Boundaries & Tech Stack

Before writing production code, produce a brief **ADR (`docs/ADR-001.md`)** confirming package versions and exact interfaces. Do not violate these fixed boundaries:

| Subsystem | Mandatory Technology / Pattern | Hard Guardrail |
|---|---|---|
| **CLI & Backend** | Python 3.10+, Typer (or Click), FastAPI, Pydantic v2 | Tier 1 must depend **only** on Python stdlib + lightweight non-ML packages. Never require `torch` to install or run Tier 1. |
| **Static Parsing & Safe Code Editing** | Python `ast` (read) + **`LibCST`** (Python write) + **`ruamel.yaml` / `tomlkit`** (config write) | **Never** use `ast.unparse()` to overwrite user code. Untouched lines, comments, and formatting must remain byte-for-byte identical. |
| **Heavy Execution (Tiers 2–4)** | Isolated subprocess worker invoked via user's configured `python_path` | Never import target-repo code or `torch` inside the main CLI/server process. Communicate over typed JSON via stdin/stdout or temp files. |
| **Frontend & Packaging** | React + TypeScript + **React Flow** + **ELK.js** (`elkjs`) | Compile `frontend/` into `src/archlens/web_dist/` during release CI and ship inside the Python wheel. End users must never need Node.js. |
| **Background Jobs & Cache** | Local async job manager + content-addressed disk cache (`.archlens/cache/`) | Tiers 3–4 run asynchronously with live SSE/WebSocket progress and hard subprocess cancellation (releasing VRAM immediately). |

---

## 3. Repository Layout & CLI Surface

```text
archlens/
├── pyproject.toml                   # Hatchling build bundling src/archlens/web_dist/
├── .github/workflows/
│   ├── ci.yml                       # CPU-only pytest (Tiers 1-4) + frontend build check
│   └── release.yml                  # Build web_dist -> build wheel -> publish PyPI
├── src/archlens/
│   ├── cli.py                       # CLI entry point
│   ├── config.py                    # TOML config hierarchy + venv auto-scanner
│   ├── ir/
│   │   ├── schema.py                # Frozen Pydantic Unified Architecture IR
│   │   └── patch_schema.py          # Frozen Edit Operation & Verification schemas
│   ├── analyzers/
│   │   ├── tier1_ast/               # AST graph, training recipe, ML lints, drift audit
│   │   ├── tier2_meta/              # Standalone worker: meta device + FakeTensorProp
│   │   ├── tier3_weights/           # Standalone worker: safetensors/pt/onnx + SVD + diff
│   │   └── tier4_profile/           # Standalone worker: profiler, grads, AMP, quant, compile
│   ├── editor/
│   │   ├── cst_patcher.py           # LibCST & ruamel.yaml surgical mutations
│   │   ├── verifier.py              # 5-stage shadow verification & atomic rollback
│   │   └── managed_synth.py         # Code synthesis inside # archlens:managed regions
│   ├── exporter/
│   │   ├── paper_svg.py             # Clean orthogonal SVG/PDF/PNG renderer
│   │   └── latex_table.py           # Booktabs LaTeX summary generator
│   ├── jobs/
│   │   ├── runner.py                # Subprocess job queue, SSE streaming, cancellation
│   │   └── cache.py                 # Content-addressed artifact cache
│   ├── bundle.py                    # Portable .archlens archive pack/unpack
│   ├── server.py                    # FastAPI API + bundled web_dist/ static server
│   └── web_dist/                    # Built frontend assets (gitignored; populated in CI)
├── frontend/                        # React + TS + React Flow + ELK.js
├── examples/                        # Bundled micro-repos for `archlens demo`
│   ├── mini_dit/                    # Clean toy Diffusion Transformer + config + recipe
│   ├── buggy_cnn/                   # Intentional dead layer, eval drift, norm decay bug
│   └── micro_weights.safetensors    # Generated <200 KB checkpoint with 1 NaN + 1 dead channel
└── tests/                           # Fast CPU-only test suite covering all 4 tiers + editor
```

### Required CLI Commands

* `archlens init` — Interactive environment onboarding wizard (also auto-triggers once if no global config exists, unless `--non-interactive` or `--tier 1` is passed).
* `archlens inspect <repo_path> [--entry model.py:Class] [--weights path] [--weights-before path] [--tier auto|1|2|3|4] [--port 8765]` — Runs analysis and launches local dashboard.
* `archlens analyze <repo_path> --tier 4 [--weights path] [--sample-data path] --out report.archlens` — Headless execution (designed for remote GPU servers/clusters) outputting a portable report bundle.
* `archlens view <report.archlens>` — Opens any portable `.archlens` bundle locally in the dashboard with zero GPU or repo code required.
* `archlens export <repo_path> --preset neurips_pastel --format pdf|svg|png|tex -o out.pdf` — Headless research-paper figure/table export.
* `archlens ci-diff <base_ref>..<head_ref> [--format github-md]` — Headless architecture/lint/VRAM diff for GitHub Actions PR comments.
* `archlens demo` — Opens the full dashboard preloaded with `examples/` so first-time GitHub users see all 4 tiers, heatmaps, Edit Mode, and Paper Export in under 15 seconds.

---

## 4. Onboarding, Environment Config & Worker Isolation

### First-Run Interactive Setup (`archlens init`)

When no global config exists at `~/.config/archlens/config.toml` (respecting `XDG_CONFIG_HOME`), present three explicit options:

1. **Link an existing Python environment:** Auto-scan active `$VIRTUAL_ENV`, `./.venv`, `./venv`, Conda/Mamba prefixes, and `uv`/`poetry` envs, plus accept a manual interpreter path. Run a 1-second probe (`python -c "import torch, json; ..."`) to detect `torch` version, CUDA/ROCm/MPS availability, and `safetensors`.
2. **Create a dedicated ArchLens environment:** Create `~/.local/share/archlens/venv` (prefer `uv venv`, fallback `python -m venv`). Auto-detect local GPU (`nvidia-smi` / ROCm / Apple Silicon) and offer **GPU PyTorch** (default if GPU detected) or **lightweight CPU-only PyTorch**, plus `safetensors` and `onnx`.
3. **Skip (Tier 1 Static Only):** Write `mode = "static_only"` and `python_path = ""` so the user is never prompted again. Allow upgrading anytime via `archlens config --venv /path/to/python`.

### Configuration Precedence & Schema

Precedence: **CLI flags** override **repo-local `.archlens.toml`**, which overrides **global `~/.config/archlens/config.toml`**.

```toml
[environment]
mode = "auto"                        # "static_only" | "auto" | "strict"
python_path = "/path/to/venv/bin/python"
auto_detect_repo_venv = true         # Prefer target repo's own .venv if valid

[security]
allow_unsafe_pickle = false          # Enforce weights_only=True on .pt/.pth/.ckpt

[defaults]
device = "auto"                      # "auto" | "cuda" | "mps" | "cpu"
paper_theme = "neurips_pastel"       # "neurips_pastel" | "okabe_ito" | "grayscale"
cache_dir = ".archlens/cache"
```

### Subprocess Worker Contract

All Tier 2–4 workers are standalone Python scripts invocable via `python -m archlens.analyzers.tierX.worker --request req.json --response res.json`.

* Every worker must return structured JSON containing `status` (`ok` | `partial` | `error`), `warnings`, `payload`, and `timing_ms`.
* If a Tier 2 worker fails due to missing third-party imports in a user repo, the orchestrator must **never crash the session**—log a clear actionable banner in the UI and serve the complete Tier 1 result.

---

## 5. Frozen Data Contracts

Build every analyzer, frontend view, exporter, and CI diff tool against these two strict Pydantic schemas.

### A. Unified Architecture IR (`src/archlens/ir/schema.py`)

```json
{
  "ir_version": "1.0.0",
  "repo_hash": "sha256:...",
  "active_tiers": [1, 2, 3, 4],
  "model_meta": {
    "class_name": "MiniDiT",
    "file_path": "model.py",
    "line_span": [12, 148],
    "total_params": 81400000,
    "trainable_params": 81400000,
    "total_flops": 12400000000
  },
  "nodes": [
    {
      "id": "blocks.0.attn",
      "label": "MultiheadAttention",
      "op_type": "Attention",
      "parent_group_id": "blocks",
      "repeat_count": 12,
      "editability": "editable",
      "source_init": { "file": "model.py", "line": 44, "col": 8 },
      "source_forward": { "file": "model.py", "line": 91, "col": 12 },
      "params_spec": {
        "embed_dim": { "value": 768, "provenance": "config", "ref": "config.yaml:8" },
        "num_heads": { "value": 12, "provenance": "literal", "ref": "model.py:44:34" }
      },
      "tier2_metrics": {
        "param_count": 2362368,
        "trainable": true,
        "flops": 412000000,
        "activation_bytes_fp16": 12582912,
        "receptive_field": null
      },
      "tier3_weights": {
        "match_status": "exact",
        "nan_count": 0,
        "inf_count": 0,
        "dead_unit_pct": 0.0,
        "sparsity_pct": 0.01,
        "l2_norm": 18.42,
        "outlier_ratio": 4.7,
        "spectral_norm": 2.91,
        "effective_rank_ratio": 0.64,
        "checkpoint_drift_rel": 0.14
      },
      "tier4_profile": {
        "device": "cuda:0",
        "fwd_ms": 1.42,
        "bwd_ms": 2.89,
        "peak_vram_bytes": 48234496,
        "grad_l2_norm": 0.031,
        "fp16_cosine_vs_fp32": 0.9998,
        "quant_int8_mse": 0.0004,
        "compile_graph_breaks": []
      }
    }
  ],
  "edges": [
    {
      "id": "e_01",
      "source": "patch_embed",
      "target": "blocks.0.attn",
      "kind": "data",
      "tensor_shape": ["B", 256, 768],
      "dtype": "bfloat16"
    }
  ],
  "training_recipe": {
    "optimizers": [],
    "schedulers": [],
    "losses": [],
    "amp_config": {},
    "grad_clip": null,
    "frozen_modules": []
  },
  "diagnostics": [
    {
      "id": "diag_001",
      "severity": "warning",
      "category": "ml_lint",
      "code": "NORM_WEIGHT_DECAY",
      "node_id": "blocks.0.norm1",
      "file": "train.py",
      "line": 73,
      "message": "LayerNorm weight included in AdamW weight_decay=0.05 parameter group.",
      "suggestion": "Filter 1D parameters into a weight_decay=0.0 param group."
    }
  ]
}
```

*Note: `editability` must be one of `"editable"` (constructor/Sequential/clean forward), `"params_only"` (opaque custom block where hyperparameters can be edited and blocks spliced before/after), or `"managed"` (inside `# archlens:managed` region).*

### B. Declarative Edit Patch Schema (`src/archlens/ir/patch_schema.py`)

The frontend never synthesizes Python code. It submits an ordered transaction:

```json
{
  "base_repo_hash": "sha256:...",
  "operations": [
    {
      "op": "UPDATE_PARAM",
      "node_id": "blocks.0.attn",
      "param": "num_heads",
      "value": 16,
      "scope": "config_global"
    },
    {
      "op": "INSERT_BLOCK_ON_EDGE",
      "edge_id": "e_01",
      "block_type": "torch.nn.LayerNorm",
      "attr_name": "norm_in",
      "params": { "normalized_shape": 768 },
      "wrap_residual": false
    },
    {
      "op": "DELETE_BLOCK",
      "node_id": "blocks.0.dropout",
      "rewire_bypass": true
    },
    {
      "op": "REORDER_CONTAINER",
      "container_node_id": "head_mlp",
      "child_order": ["head_mlp.0", "head_mlp.2", "head_mlp.1"]
    }
  ],
  "run_empirical_benchmark": false
}
```

---

## 6. Detailed Feature Specifications by Subsystem

### Subsystem A: Tier 1 — Pure Static AST, Training Recipe & Preflight Auditor

* **Architecture Graph Extraction:** Parse all `.py` files to index `nn.Module` subclasses, `__init__` layer declarations, `nn.Sequential`/`nn.ModuleList` definitions, and `forward()` execution order (including residual additions `x = x + ...` and concatenations). Resolve hyperparameters from YAML/TOML/Python dataclasses where statically traceable.
* **Training Recipe Extraction:** Parse training scripts for `torch.optim.*` (learning rates, weight decay, betas, param-group filters), LR schedulers (plus analytical curve data for plotting), loss functions & weighted composite sums, `autocast`/`GradScaler`, gradient clipping, and `requires_grad = False` / `.freeze()` patterns.
* **Static ML Linter & Train-vs-Eval Drift Auditor:**
  * Unused layers declared in `__init__` but never invoked in `forward()`.
  * Missing `super().__init__()`, or `nn.Module` instances stored in plain Python `list`/`dict` instead of `nn.ModuleList`/`nn.ModuleDict`.
  * `inplace=True` activations placed directly on tensors shared by residual skips.
  * Weight decay applied to 1D normalization/bias tensors in AdamW.
  * Cross-file drift checks (`train.py` vs. `eval.py`/`infer.py`): missing `model.eval()` or `torch.no_grad()`/`inference_mode()`, mismatched resize/normalization constants, stepping LR scheduler per micro-batch instead of per gradient-accumulation boundary, and `BatchNorm` without `SyncBatchNorm` under DDP.
  * Static export warnings: `.item()`, `.cpu()`, `.numpy()`, `print(tensor)`, or data-dependent branching inside `forward()`.

### Subsystem B: Tier 2 — Zero-Compute Dynamic Tracing (`meta` + `FakeTensor`)

* Instantiate target model under `with torch.device("meta"):` and run `FakeTensorMode` / `FakeTensorProp` using user-provided or inferred dummy input shapes.
* Unroll dynamic `ModuleList` loops, populate exact edge tensor shapes, compute exact parameter counts and theoretical FLOPs, and compute analytical receptive fields + encoder–decoder skip-alignment checks for arbitrary user-tested spatial/temporal input sizes.
* Power the **Target-Hardware Roofline & Checkpointing Simulator** using bundled hardware specs (RTX 3060, RTX 4090, V100, A100, H100, Jetson Orin, Apple Silicon) to classify blocks as Compute-Bound vs. Memory-Bandwidth-Bound and project VRAM savings per toggled checkpoint block.

### Subsystem C: Tier 3 — Weights & Checkpoint Diagnostics

* Support `.safetensors` (`safe_open`), `.pt`/`.pth`/`.ckpt` (`torch.load(..., map_location="cpu", weights_only=True, mmap=True)` by default; require `--allow-unsafe-pickle` to override), and `.onnx`.
* **Weight Surgery & Key-Remap Workbench:** Map checkpoint keys onto the architecture graph showing exact matches, prefix drift (`module.`, `_orig_mod.`), shape mismatches, missing keys, and orphan keys. Auto-generate a copy-pasteable `remap_state_dict()` Python helper (including common input-channel inflation or head-swap stubs).
* **Weight Health & Spectral Lab:** Compute per-layer `NaN`/`Inf`/all-zero counts, dead channels/units (L2 norm below threshold), sparsity %, outlier ratio ($\max(|w|) / \text{median}(|w|)$), and—when accelerated or requested—full GPU/CPU SVD yielding spectral norm, condition number, effective rank ratio, and Empirical Spectral Density (ESD) exponent $\alpha$.
* **Multi-Checkpoint Trajectory Diff (`--weights-before` / `--weights-after`):** Compute per-layer relative update magnitude ($\|\Delta W\|_2 / \|W\|_2$) and cosine drift to expose frozen-layer leaks or stalled/vanishing blocks.

### Subsystem D: Tier 4 — Active Execution & Empirical Profiling (Unrestricted User Compute)

Executed strictly as async background jobs via the job queue with SSE progress, cancel button, and content-addressed caching:

* **Empirical CUDA/CPU Profiler:** Warmed-up forward + backward timing (`torch.cuda.Event` / `torch.profiler`) and real peak VRAM history (`torch.cuda.memory._record_memory_history`), mapped onto graph nodes.
* **Empirical Batch-Size & Checkpointing Solver:** Binary-searches true max batch size on active device and benchmarks measured step-time vs. VRAM delta for activation checkpointing candidates.
* **Activation, Gradient & Mixed-Precision Stress Test:** Runs 1–5 real steps (synthetic batch or `--sample-data`) to measure dead activations, attention entropy, per-layer gradient L2 norms, and `FP32` vs. `BF16`/`FP16` per-layer cosine/max-abs divergence.
* **Empirical Quantization Sensitivity Lab:** Fake-quantizes blocks (`INT8`/`INT4`/`FP8`) on calibration batches, measures output MSE/KL drift, and exports a verified mixed-precision keep-list (JSON/YAML).
* **Real Compiler & Export Dry-Run:** Executes `torch._dynamo.explain()` and `torch.onnx.export()` + `onnxruntime` verification, pinning exact graph-break reasons and `max_abs_diff` onto offending graph nodes.
* **Data-Driven Mechanistic Views:** True Effective Receptive Field (backpropagated center-pixel gradient map) and clickable attention/feature-map previews on sample inputs.

### Subsystem E: Interactive Dashboard & Paper Export Studio

* **Inspect Mode:** React Flow + ELK.js hierarchical canvas with collapsible $\times N$ repeated blocks, edge shape labels, click-to-source split pane (`__init__` + `forward()` side-by-side), **Color-By** selector (Layer Type, Health, Measured Latency, VRAM, Weight Norm, Gradient Flow, Drift), Training Recipe + analytical LR curve tab, Diagnostics tab, and Git Commit Diff tab.
* **Paper Export Studio:** Dedicated publication mode with:
  * **Abstraction Slider:** Macro Paper View (collapses sequential repeats into a single framed $\times N$ container with an optional side Zoom Callout Box expanding one instance), Module View, or Detailed Op View.
  * **Clutter Filter:** Toggle visibility of `Dropout`, `Identity`, `Contiguous`, `Reshape` while keeping skip wiring intact.
  * **Academic Layout Engine:** Strict orthogonal/Manhattan edge routing with dedicated outer rails for residual skip connections and optional edge dimension labels.
  * **Journal Presets:** `neurips_pastel`, `okabe_ito` (colorblind-safe), `grayscale` (print/hatch patterns), plus Sans-Serif / Academic Serif typography toggles.
  * **Non-Destructive Label Overrides:** Double-click nodes to rename display labels for figures without altering code; persist overrides in `.archlens.layout.json`.
  * **Export Targets:** Clean editable Vector **SVG**, tight-cropped LaTeX-ready **PDF**, **300/600 DPI PNG**, and one-click **LaTeX `booktabs` summary table**.

### Subsystem F: Bidirectional Visual Edit Page

Separate top-level tab (**Edit Mode**) with draft state, full Undo/Redo stack, and explicit **Verify & Save** / **Discard** controls:

* **Left Component Palette:** Tabs for **Primitives** (`Linear`, `Conv1d`/`2d`, `LayerNorm`, `RMSNorm`, `BatchNorm2d`, `GroupNorm`, `MultiheadAttention`, `Dropout`, `Embedding`, Pooling, Activations), **Macro Templates** (`Residual Block`, `Pre-Norm Transformer`, `SwiGLU MLP`, `Conv-Norm-Act`, `SE Block`), **Routing Ops** (`Residual Add`, `Concat`, `Flatten`, `Reshape`), and **Auto-Discovered Repo Blocks** (user's own `nn.Module` classes).
* **Center Canvas Interactions:** Edge-drop splicing (auto-fills upstream dimension), instant red-wire mismatch warnings, one-click **Auto-Propagate Dimensions** across downstream compatible layers, and clear visual lock badges on `params_only` custom-code blocks.
* **Right Property Inspector:** Provenance-aware editing (warns when editing a shared config key with choice of *Update Config Globally* vs. *Detach & Hardcode Literal*) plus live param/VRAM/lint delta bar.
* **Surgical Code Mutation (`LibCST` + `ruamel.yaml`):**
  1. *Value Patch:* Replace exact leaf literal/config span.
  2. *Container Patch:* Insert/delete/reorder inside `nn.Sequential` / static `nn.ModuleList`, auto-inserting missing imports cleanly.
  3. *Paired `__init__` + `forward()` Patch:* Generate collision-free attribute name, append constructor in `__init__`, splice call (or residual addition) at target statement in `forward()`.
  4. *Managed Region Synthesis:* Inside `# archlens:managed:start` / `# archlens:managed:end` (or newly created visual module files), synthesize clean PEP 8 PyTorch code for arbitrary multi-branch wiring.
* **5-Stage Pre-Save Verification Gate (Shadow Copy Only):**
  1. Topology, cycle, identifier, and domain rules (`embed_dim % num_heads == 0`, etc.).
  2. Shadow `LibCST` patch + Python `ast` re-parse + Tier 1 static lint check.
  3. Zero-compute Tier 2 `meta`/`FakeTensor` forward shape check inside an isolated shadow overlay directory (falls back to static shape propagation in Tier 1-only mode with clear amber banner).
  4. *(Optional)* User-triggered **Empirical Benchmark** comparing shadow vs. baseline step time, peak VRAM, and gradient sanity.
  5. **Unified Diff Preview Modal** (with `git status` dirty-file warning) -> atomic write (`os.replace`) + automatic pre-edit snapshot in `.archlens/history/` for one-click **Revert Last Edit**. Reject save if `base_repo_hash` drifted externally since entering Edit Mode.

---

## 7. Low-Compute Development & Testing Strategy (For the Coding Agent)

Follow these rules so development and CI stay fast on any standard laptop:

1. **Synthetic Micro-Fixtures Only:** Generate all test models (`MicroLinearNet`, `MicroCNN`, `MicroDiT`, `BuggyModel`) and test checkpoints (`.safetensors` and `.pt` under 200 KB) programmatically inside `tests/fixtures/` or `examples/`. Never commit large binary files or download HuggingFace/torchvision weights in tests.
2. **Device-Agnostic Tier 4 Testing:** Implement all Tier 4 workers (profiler, gradient/AMP stress test, fake-quant sweep, SVD, `dynamo.explain`, ONNX export) to run on `cpu` when CUDA is unavailable (using CPU timing / `tracemalloc` fallbacks where CUDA events are absent). Keep CUDA-specific calls (`torch.cuda.Event`, `_record_memory_history`) behind a tiny `DeviceBackend` interface tested via both CPU integration tests and mocked CUDA unit tests.
3. **Mandatory Editor Round-Trip Invariants:** Every Edit Page test must verify four assertions:
   * Comments, docstrings, blank lines, and untouched functions remain byte-for-byte identical.
   * Re-analyzing the patched file yields the exact requested graph mutation.
   * Invalid edits (e.g., mismatched dimensions, `embed_dim % num_heads != 0`, stale `base_repo_hash`) are blocked before touching disk.
   * One-click Revert restores the exact pre-edit SHA-256 hash.
4. **Bundle Determinism Test:** Verify `archlens analyze` -> `.archlens` bundle -> `archlens view` loads every tier's payloads cleanly in an environment with no repo files and no PyTorch installed.

---

## 8. Phased Execution Roadmap & Exit Gates

Implement strictly in vertical slices. Do not begin the next milestone until all exit gates of the current milestone pass cleanly in `pytest`.

### Milestone 1 — Foundation, Onboarding & Tier 1 AST Engine (`v0.1-alpha`)

* **Build:** Project scaffolding (`pyproject.toml`, Pydantic IR + Patch schemas), `archlens init` wizard + TOML config loader + venv scanner, Tier 1 AST graph extractor, Training Recipe extractor, Static ML Linter + Train-vs-Eval Drift Auditor, and bundled `examples/`.
* **Exit Gate:** `pytest tests/tier1` passes in an environment with **zero `torch` installed**; `archlens init --non-interactive --tier 1` creates valid config; Tier 1 detects every intentional bug in `examples/buggy_cnn/`.

### Milestone 2 — Bundled Dashboard & Paper Export Studio (`v0.1`)

* **Build:** FastAPI server + React/React Flow/ELK.js dashboard (Inspect Mode, collapsible $\times N$ blocks, click-to-source, Training Recipe + LR curve, Diagnostics panel), Paper Export Studio (abstraction slider, clutter filter, 3 journal presets, `.archlens.layout.json`, SVG/PDF/PNG/LaTeX `booktabs`), headless `archlens export`, and `archlens demo`.
* **Exit Gate:** `npm run build` bundles into `src/archlens/web_dist/`; wheel installs in a clean venv with no Node.js and launches `archlens demo`; exported SVG/PDF passes XML/PDF validity checks and crops tightly around the graph.

### Milestone 3 — Isolated Tier 2 Tracing & Bidirectional Edit Page (`v0.2`)

* **Build:** Subprocess Tier 2 worker (`meta` + `FakeTensorProp`, exact shapes/params/FLOPs, theoretical receptive field & skip verifier, hardware roofline/checkpointing simulator) with graceful Tier 1 fallback; Edit Page UI (Palette, edge-drop splicing, live mismatch highlights, Auto-Propagate, Diff Modal); `LibCST` + `ruamel.yaml` surgical patcher + 5-stage shadow verifier + atomic rollback.
* **Exit Gate:** Tier 2 unrolls dynamic `nn.ModuleList` loops with 0 MB GPU allocation; broken-env fallback cleanly serves Tier 1; all Edit Page round-trip invariants (comment preservation, shape rejection before write, stale-hash conflict rejection, atomic rollback) pass.

### Milestone 4 — Async Jobs, Tier 3 Weights & Tier 4 Empirical Profiler (`v0.3`)

* **Build:** Async subprocess job queue (SSE progress, cancel/VRAM release, content-addressed cache); Tier 3 weight auditor (`.safetensors` + safe `weights_only=True` `.pt`, key surgery + `remap_state_dict()`, `NaN`/dead channels/outliers, GPU/CPU SVD, multi-checkpoint drift); Tier 4 empirical profiler (latency/VRAM flamegraph, max-batch/checkpointing solver, grad/AMP divergence stress test, fake-quant keep-list, `dynamo.explain`/ONNX dry-run, ERF); graph Color-By heatmaps; optional Empirical Benchmark inside Edit Page Diff Modal.
* **Exit Gate:** All Tier 3 and Tier 4 workers pass CPU integration tests on micro-models and `examples/micro_weights.safetensors`; cancellation cleanly terminates child PIDs; cache hits return in under 50 ms; unsafe `.pt` pickle files are rejected unless `--allow-unsafe-pickle` is explicitly set.

### Milestone 5 — Remote Cluster Bundles, PR Review Bot & GitHub Release (`v1.0`)

* **Build:** `archlens analyze` -> portable `.archlens` bundle -> `archlens view`; `archlens ci-diff` GitHub Actions PR Markdown + SVG diff thumbnail; GitHub Actions `ci.yml` & `release.yml`; polished `README.md` with architecture GIF/screenshots generated from `archlens demo`.
* **Exit Gate:** End-to-end bundle round-trip passes without PyTorch on the viewer side; `ci-diff` emits valid GitHub Markdown on a two-commit fixture repo; full CI workflow passes green on Ubuntu/macOS/Windows runners.