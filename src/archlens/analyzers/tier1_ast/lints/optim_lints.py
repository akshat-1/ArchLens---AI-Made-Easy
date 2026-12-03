"""Optimizer lints."""

from __future__ import annotations

from archlens.analyzers.tier1_ast.diagnostics import DiagSink
from archlens.analyzers.tier1_ast.script_exec import ScriptFacts

# Optimizers whose default weight_decay is > 0.
_DEFAULT_WD = {"AdamW": 0.01, "Lion": 0.0, "LAMB": 0.0}
DECOUPLED_OR_L2 = {"AdamW", "Adam", "SGD", "Lion", "LAMB", "RAdam", "NAdam", "Adafactor", "AdamW8bit", "FusedAdam"}


def lint_optimizers(facts: dict[str, ScriptFacts], norm_node: str | None, sink: DiagSink) -> None:
    if norm_node is None:  # no normalization layers in the model: nothing this advice applies to
        return
    for rel, f in facts.items():
        for opt in f.optimizers:
            if opt.name not in DECOUPLED_OR_L2:
                continue
            wd_v = opt.args.get("weight_decay")
            if wd_v is not None and wd_v.known:
                wd = wd_v.value
            elif wd_v is None:
                wd = _DEFAULT_WD.get(opt.name, 0.0)
            else:
                continue  # unresolved: cannot tell
            groups = opt.groups
            if not groups:
                continue
            if any(g["filter_expr"] == "<opaque>" for g in groups):
                continue
            group_wds = []
            for g in groups:
                o = g["overrides"].get("weight_decay")
                group_wds.append(o.value if o is not None and o.known else wd)
            if not isinstance(wd, int | float) or max(
                (w for w in group_wds if isinstance(w, int | float)), default=0
            ) <= 0:
                continue
            if any(isinstance(w, int | float) and w == 0 for w in group_wds):
                continue  # a no-decay group exists
            if len(groups) == 1 and groups[0]["filter_expr"]:
                continue  # user filtered the params (assume intentional)
            sink.add(
                "NORM_WEIGHT_DECAY", "warning", "ml_lint",
                f"Normalization weights and biases are included in {opt.name} weight_decay="
                f"{max(w for w in group_wds if isinstance(w, int | float))} (single parameter group).",
                rel, opt.line, norm_node,
                "Filter 1D parameters (norm weights, biases) into a weight_decay=0.0 param group.",
            )


def lint_optimizers_framework(facts: dict[str, ScriptFacts], norm_node: str | None, sink: DiagSink,
                              framework: str) -> None:
    """Keras AdamW / optax.adamw decay every weight (norm scales and biases too) unless told not to."""
    if framework == "pytorch" or norm_node is None:
        return
    for rel, f in facts.items():
        for opt in f.optimizers:
            if opt.name not in ("AdamW", "NAdamW", "Lion", "LAMB") or not opt.class_ref:
                continue
            wd = opt.args.get("weight_decay")
            if wd is not None and wd.known and not wd.value:
                continue
            if opt.class_ref.startswith("optax.") and "mask" not in opt.args:
                sink.add("NORM_WEIGHT_DECAY", "warning", "ml_lint",
                         f"optax.{opt.class_ref.rsplit('.', 1)[-1]} applies weight decay to every parameter, "
                         "including LayerNorm/BatchNorm scales and biases (no `mask=`).", rel, opt.line, norm_node,
                         "Pass mask=lambda p: jax.tree_util.tree_map(lambda x: x.ndim > 1, p).")
            elif opt.class_ref.startswith("keras.") and not _mentions(rel, f, "exclude_from_weight_decay"):
                sink.add("NORM_WEIGHT_DECAY", "warning", "ml_lint",
                         f"Keras {opt.name} decays every trainable variable, including normalization scales "
                         "and biases.", rel, opt.line, norm_node,
                         "Call optimizer.exclude_from_weight_decay(var_names=['bias', 'norm', 'gamma', 'beta']).")


def _mentions(rel: str, f: ScriptFacts, text: str) -> bool:
    return text in getattr(f, "source", "")
