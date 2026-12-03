"""Cross-file train-vs-eval drift auditor."""

from __future__ import annotations

import ast

from archlens.analyzers.tier1_ast.diagnostics import DiagSink
from archlens.analyzers.tier1_ast.indexer import RepoIndex
from archlens.analyzers.tier1_ast.script_exec import EVAL_FUNC_PREFIXES, CallSite, ScriptFacts


def _is_eval_func(name: str) -> bool:
    n = name.lower()
    return n.startswith(EVAL_FUNC_PREFIXES) or n.startswith("_" + EVAL_FUNC_PREFIXES[0])


def _eval_contexts(f: ScriptFacts) -> list[tuple[str, list[CallSite], list[CallSite]]]:
    """(label, model_calls, eval_calls) per evaluation context in a script."""
    out = []
    if f.role == "eval":
        train_funcs = {"train", "train_one_epoch", "train_step", "training_step", "fit"}
        calls = [c for c in f.model_calls if not (set(c.funcs) & train_funcs)]
        out.append(("script", calls, f.eval_calls))
    elif f.role == "train":
        funcs = {fn for c in f.model_calls for fn in c.funcs if _is_eval_func(fn)}
        for fn in sorted(funcs):
            calls = [c for c in f.model_calls if fn in c.funcs]
            evals = [c for c in f.eval_calls if fn in c.funcs]
            out.append((fn, calls, evals))
    return out


def _final_size(transforms: list[tuple[str, dict, int]]) -> tuple[tuple[int, int] | None, int | None]:
    size, line = None, None
    for name, args, ln in transforms:
        if name in ("Resize", "CenterCrop", "RandomResizedCrop", "RandomCrop"):
            v = args.get("size")
            if v is not None and v.known:
                s = v.value
                if isinstance(s, int):
                    # Resize(int) only fixes the short side; crops fix both.
                    size = (s, s) if name != "Resize" else (s, -1)
                elif isinstance(s, list) and len(s) == 2:
                    size = (int(s[0]), int(s[1]))
                line = ln
    return size, line


def _all_sizes(transforms: list[tuple[str, dict, int]]) -> set[tuple[int, int]]:
    """Every fixed crop size a training script uses (multi-crop: DINO-style global + local crops)."""
    return {sz for i in range(len(transforms)) for sz in [_final_size(transforms[i:i + 1])[0]]
            if sz is not None and -1 not in sz}


def _normalize(transforms: list[tuple[str, dict, int]]) -> tuple[tuple | None, int | None]:
    for name, args, ln in transforms:
        if name == "Normalize":
            m, s = args.get("mean"), args.get("std")
            if m is not None and s is not None and m.known and s.known:
                return (tuple(m.value) if isinstance(m.value, list) else m.value,
                        tuple(s.value) if isinstance(s.value, list) else s.value), ln
            return None, ln
    return None, None


def audit(index: RepoIndex, facts: dict[str, ScriptFacts], has_batchnorm: bool, sink: DiagSink,
          framework: str = "pytorch", mode_sensitive: bool = True) -> None:
    trains = [f for f in facts.values() if f.role == "train"]
    evals = [f for f in facts.values() if f.role == "eval"]

    # ---- eval mode / no-grad (PyTorch: Keras / Flax pass training / deterministic flags instead)
    for f in (facts.values() if framework == "pytorch" else ()):
        for label, calls, evals_ in _eval_contexts(f):
            if not calls:
                continue
            first = min(calls, key=lambda c: c.line)
            if not evals_ and mode_sensitive:
                sink.add(
                    "MISSING_EVAL_MODE", "warning", "drift",
                    f"Model is run for evaluation in `{f.rel}` ({label}) without `model.eval()`; "
                    "Dropout stays active and BatchNorm uses batch statistics.",
                    f.rel, first.line, None, "Call model.eval() before evaluation.",
                )
            ungrad = [c for c in calls if not c.in_no_grad]
            if ungrad:
                c = min(ungrad, key=lambda c: c.line)
                sink.add(
                    "MISSING_NO_GRAD", "warning", "drift",
                    f"Evaluation forward pass in `{f.rel}` ({label}) runs with autograd enabled; "
                    "activations are kept for backward, wasting memory.",
                    f.rel, c.line, None,
                    "Wrap with `with torch.inference_mode():` (or torch.no_grad()).",
                )

    # ---- preprocessing drift
    for tr in trains:
        t_norm, _ = _normalize(tr.transforms)
        t_size, _ = _final_size(tr.transforms)
        t_sizes = _all_sizes(tr.transforms)
        for ev in evals:
            e_norm, e_norm_line = _normalize(ev.transforms)
            if t_norm is not None and e_norm is not None and t_norm != e_norm:
                sink.add(
                    "PREPROC_DRIFT", "warning", "drift",
                    f"Normalize constants differ: {tr.rel} uses mean/std={t_norm} but {ev.rel} uses "
                    f"{e_norm}.",
                    ev.rel, e_norm_line, None, "Share one preprocessing definition between train and eval.",
                )
            e_size, e_size_line = _final_size(ev.transforms)
            if (t_size and e_size and -1 not in t_size and -1 not in e_size and t_size != e_size
                    and e_size not in t_sizes):
                sink.add(
                    "PREPROC_DRIFT", "warning", "drift",
                    f"Final input resolution differs: train {t_size} vs eval {e_size} ({ev.rel}).",
                    ev.rel, e_size_line, None, "Match the eval crop size to the training resolution.",
                )

    # ---- scheduler stepped per micro-batch
    for tr in trains:
        mod = index.by_rel.get(tr.rel)
        if mod is None or mod.tree is None:
            continue
        sched_vars = {s.var for s in tr.schedulers if s.var} | {
            n.id for n in ast.walk(mod.tree) if isinstance(n, ast.Name) and "sched" in n.id.lower()
        }
        opt_vars = {o.var for o in tr.optimizers if o.var} | {
            n.id for n in ast.walk(mod.tree) if isinstance(n, ast.Name) and "opt" in n.id.lower()
        }
        for loop in ast.walk(mod.tree):
            if not isinstance(loop, ast.For | ast.While):
                continue
            accum_ifs = [
                n for n in ast.walk(loop)
                if isinstance(n, ast.If)
                and any(isinstance(b, ast.BinOp) and isinstance(b.op, ast.Mod) for b in ast.walk(n.test))
                and any(_is_step_call(c, opt_vars) for c in ast.walk(n))
            ]
            if not accum_ifs:
                continue
            inside = {id(c) for i in accum_ifs for c in ast.walk(i)}
            for c in _direct_body_calls(loop):
                if _is_step_call(c, sched_vars) and id(c) not in inside:
                    sink.add(
                        "SCHED_STEP_PER_MICROBATCH", "warning", "drift",
                        "LR scheduler is stepped every micro-batch while the optimizer steps only every "
                        "gradient-accumulation boundary; the schedule runs `accum_steps`x too fast.",
                        tr.rel, c.lineno, None,
                        "Move scheduler.step() inside the accumulation-boundary `if`.",
                    )

    # ---- BatchNorm under DDP without SyncBatchNorm
    if framework == "pytorch" and has_batchnorm and not any(f.sync_bn for f in facts.values()):
        for tr in facts.values():
            for line in tr.ddp_lines:
                sink.add(
                    "BN_WITHOUT_SYNCBN_DDP", "warning", "drift",
                    "Model with BatchNorm is wrapped in DistributedDataParallel without SyncBatchNorm; "
                    "each GPU normalizes with its own small per-device batch statistics.",
                    tr.rel, line, None,
                    "Call nn.SyncBatchNorm.convert_sync_batchnorm(model) before wrapping with DDP.",
                )


def _is_step_call(n: ast.AST, names: set[str]) -> bool:
    return (
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "step"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id in names
    )


def _direct_body_calls(loop: ast.For | ast.While) -> list[ast.Call]:
    """Calls inside the loop body, excluding nested loops' bodies."""
    out: list[ast.Call] = []

    def visit(n: ast.AST) -> None:
        for c in ast.iter_child_nodes(n):
            if isinstance(c, ast.For | ast.While | ast.FunctionDef):
                continue
            if isinstance(c, ast.Call):
                out.append(c)
            visit(c)

    for s in loop.body:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            out.append(s.value)
        visit(s)
    return out
