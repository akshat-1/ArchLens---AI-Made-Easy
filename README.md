# ArchLens

Local-first visual analyzer, profiler, paper-figure generator and bidirectional editor for
PyTorch architectures.

> **Status: `v0.1-alpha` (Milestone 1).** The Tier 1 static engine, onboarding and the CLI work.
> The dashboard, paper export, Tier 2–4 workers and the Edit page are planned. See
> `archlens_ai_agent_specification.md` and `docs/ADR-001.md`.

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

## Quick start

```bash
uv sync                                   # dev env (no torch needed)
uv run archlens init --non-interactive --tier 1
uv run archlens inspect examples/buggy_cnn          # summary + diagnostics
uv run archlens inspect examples/mini_dit --json ir.json
```

To use Tiers 2–4 later, point ArchLens at any interpreter that has torch installed:

```bash
uv run archlens config --venv /path/to/venv/bin/python
```

## Development

```bash
uv run pytest            # full suite (CPU only, ~2 s)
uv run pytest tests/tier1  # the torch-free gate
uv run ruff check src tests
```

Tests marked `torch` run against the interpreter in `ARCHLENS_TEST_WORKER_PYTHON`, and are skipped when it isn't set.
