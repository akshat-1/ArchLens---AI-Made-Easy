# ArchLens architecture

> **Draft fact sheet: rewrite in your own words before publishing.** Each section lists the facts
> and the reasons behind each choice. The wording is deliberately plain so that you can replace it.

## The four tiers

| Tier | Needs | What it does | Code |
|---|---|---|---|
| 1 | nothing (no torch) | Reads the source; graph, parameter counts, training recipe, lints | `analyzers/tier1_ast/` |
| 2 | the project's torch / TF / JAX env | Traces exact shapes, params and FLOPs, using no real memory | `analyzers/tier2_meta/`, `tier2_frameworks/` |
| 3 | a checkpoint | Weight health, key remapping, drift | `analyzers/tier3_weights/` |
| 4 | a GPU | Real profiling and a short training benchmark | `analyzers/tier4_profile/` |

- Each tier only adds detail to the same graph (the IR, `ir/schema.py`); node ids never change
  between tiers. That is why the UI can merge the results of every tier.
- The core imports no torch or numpy, and a test enforces this
  (`tests/tier1/test_no_torch.py`). Tiers 2–4 run as **separate worker processes** in the user's
  own Python, and talk to the core through JSON files (`_wire/`). Why: ArchLens installs anywhere,
  and a crashing model can't take the app down with it.
- More detail: `docs/ADR-001.md`.

## Tier 1: reading `forward()` without running it

- **Indexer** (`indexer.py`): parses every `.py` file in the repo with `ast`. It records the
  classes that derive from `nn.Module` (or a Keras or Flax base), resolves imports across files,
  and records class attributes. Class attributes that are reassigned elsewhere count as unknown.
- **Values** (`values.py`): a small evaluator for constant Python. It handles literals,
  arithmetic, config files (YAML, JSON, TOML, argparse defaults, dataclasses), `functools.partial`,
  and classes held in variables. Anything it can't work out becomes `UNKNOWN`; it never guesses.
- **Module tree** (`module_graph.py`): runs `__init__` symbolically to find each child layer and
  its constructor arguments. It follows `super().__init__`, factory functions, `self._make_layer()`
  helpers, loops that build `nn.ModuleList`, and `Sequential(*layers)`. If a part can't be
  resolved, it is marked *unresolved*. The total is then reported as a **lower bound
  ("≥ N")**, never as a wrong number.
- **Forward flow** (`forward_flow.py`): runs `forward()` on *abstract* values. A tensor is just
  "the set of graph nodes that produced it". The handling of dynamic code:
  - **`if` with a known condition** (a config flag, `self.training`, `x is None`): only the branch
    that is taken is followed.
  - **`if` with an unknown condition**: **both** branches are followed and their results merged.
    The graph therefore shows every layer the code *could* use.
  - **Loops** over known ranges or over `ModuleList`s are unrolled (at most 64 iterations), and
    identical blocks are then folded into one "×N" node.
  - **Submodule calls and local helper functions** are inlined (up to 40 levels deep). A module
    called twice gets two call-site nodes (`relu#2`), so the graph stays acyclic.
  - **In-place ops** are tracked through tensor versions, which is how the `INPLACE_ON_RESIDUAL`
    lint works.
- **Parameter counts** (`static_params.py`): use closed-form formulas per layer type. Tier 1 is
  exact on ResNet, VGG, ViT and Swin (from torchvision); see `docs/VALIDATION.md`.

## Tier 2: tracing on the meta device

- The model is built inside `with torch.device("meta")`. Parameters then have shapes but no
  storage, so even a 671 B-parameter model costs no real memory.
- The forward pass then runs on `FakeTensor`s inside `FakeTensorMode`. Forward hooks record each
  module's input and output shapes, and `FlopCounterMode` counts FLOPs.
- **Autograd stays on while counting.** Under `no_grad`, eval-mode attention switches to a fused
  native kernel that the FLOP counter can't see. With fake tensors, autograd costs nothing.
- **Inputs** come from the config (`input_shapes`), or are guessed from the first layer (an
  embedding gets integer ids, a conv gets an image); several candidate shapes are tried.
- **Code that reads tensor values** (`.item()`, `if mask.any()`) can't run on fake tensors. The
  worker retries with every such read answered as 1 / True, and the result carries a note saying
  so. If the forward still fails, the shapes recorded up to that point are kept
  (`partial_forward`).
- Keras and Flax have their own workers. Flax uses `jax.eval_shape`, which allocates no memory.
  Keras runs on symbolic inputs but does allocate its weights.

## Editing code while keeping comments

- Edits are **declarative operations** on the graph (change a value, insert a block, reorder a
  `Sequential`), not text edits. They are applied with **LibCST**, a concrete syntax tree that
  keeps comments, blank lines and formatting. YAML is edited with `ruamel.yaml` and TOML with
  `tomlkit` for the same reason. Each change touches only the code it must
  (`editor/cst_patcher.py`).
- **Five checks run before anything is written** (`editor/verifier.py`). All of them run on a
  shadow copy of the repo:
  1. Rules: stale base, invalid names, `embed_dim % num_heads`, cycles.
  2. Patch the code, re-parse it, re-run Tier 1, and confirm the requested change appears.
  3. A Tier 2 shape check.
  4. An optional real training step.
  5. A diff preview.
- The repo is written only after all of them pass. Every edit can be undone (`editor/history.py`).

## Known false positives and limits

These come from running the lints on 16 popular repos (nanoGPT, minGPT, DiT, MAE, DINO, DETR,
DeiT, ConvNeXt, Swin, CLIP, guided-diffusion, vit-pytorch, x-transformers,
denoising-diffusion-pytorch, pytorch/examples) and reading every finding.

- **First pass:** 34 findings, 2 of them real issues, both in pytorch/examples:
  - `language_translation` `validate()` runs without `no_grad`;
  - GAT has an unused `nn.Softmax`.
- **After fixing the patterns behind the false positives:** 10 findings. The 2 real issues are
  still reported.
- **What's left:**
  - **`DATA_DEPENDENT_BRANCH` on Python-valued forward arguments.** Every `forward()` argument is
    assumed to be a tensor. DiT's `forward(labels, train)` and x-transformers' ALiBi `forward(i, j)`
    are flagged even though `train`, `i` and `j` are plain Python values.
  - **`UNUSED_LAYER` when a layer is only used through a closure.** minGPT stores
    `m = self.mlp` and calls it from a lambda.
  - **`NORM_WEIGHT_DECAY` is advice, not a bug.** It fires whenever a model with norm layers uses
    weight decay on a single parameter group (pytorch-cifar, the pytorch/examples distributed
    scripts). Many good recipes do this on purpose.
  - **Choosing the entry model.** In repos with many models, Tier 1 prefers the model the
    training scripts build, and otherwise the largest one that isn't a child of another. That
    can be the wrong one; use `--entry file.py:Class` to choose.
  - **Parameter counts are lower bounds ("≥ N")** whenever a layer's size depends on something
    Tier 1 can't evaluate (e.g. DenseNet's growing channel counts, EfficientNet's width
    multipliers). Tier 2 is exact for all of them.

## How this was built

> *Rewrite in your own words.* Suggested facts:
> - Designed and directed by the author, who made the design decisions: the tiers, the frozen IR,
>   the worker isolation and the verification gate.
> - Much of the implementation and tests was written with an AI coding assistant (Claude Code),
>   working milestone by milestone. Every change was reviewed and tested against real models.
> - Accuracy claims are checked against PyTorch, torchinfo and fvcore (`docs/VALIDATION.md`), and
>   the lints against open-source repos (above).
