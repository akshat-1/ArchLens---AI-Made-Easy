"""Builds the TrainingRecipe from collected script facts."""

from __future__ import annotations

from archlens.analyzers.tier1_ast.lr_curves import lr_curve
from archlens.analyzers.tier1_ast.script_exec import ScriptFacts
from archlens.analyzers.tier1_ast.values import V, to_json
from archlens.ir.schema import (
    AmpConfig,
    FrozenModule,
    GradClip,
    LossSpec,
    LossTerm,
    OptimizerSpec,
    ParamGroupSpec,
    SchedulerSpec,
    TrainingRecipe,
)

_ROLE_ORDER = {"train": 0, "other": 1, "model": 2, "eval": 3}


def _plain_args(args: dict[str, V]) -> dict:
    return {k: to_json(v.value) for k, v in args.items()}


def build_recipe(facts: dict[str, ScriptFacts]) -> TrainingRecipe:
    ordered = sorted(facts.values(), key=lambda f: (_ROLE_ORDER.get(f.role, 9), f.rel))
    optimizers: list[OptimizerSpec] = []
    opt_lr: dict[str, float | None] = {}
    schedulers: list[SchedulerSpec] = []
    losses: list[LossSpec] = []
    amp = AmpConfig()
    clip: GradClip | None = None
    frozen: list[FrozenModule] = []
    for f in ordered:
        for o in f.optimizers:
            lr = o.args.get("lr")
            if o.var:
                opt_lr[o.var] = lr.value if lr is not None and lr.known else None
            optimizers.append(
                OptimizerSpec(
                    name=o.name, class_ref=o.class_ref, var=o.var, file=f.rel, line=o.line,
                    args={k: v.to_param() for k, v in o.args.items()},
                    param_groups=[
                        ParamGroupSpec(
                            params_expr=g["params_expr"], filter_expr=g["filter_expr"],
                            overrides={k: v.to_param() for k, v in g["overrides"].items()},
                        )
                        for g in o.groups
                    ],
                )
            )
        by_var = {s.var: s for s in f.schedulers if s.var}
        nested_vars = {n for s in f.schedulers for n in s.nested}
        for s in f.schedulers:
            if s.var in nested_vars:
                continue
            base = opt_lr.get(s.optimizer_var or "", None)
            if base is None and len(opt_lr) == 1:
                base = next(iter(opt_lr.values()))
            nested = [(by_var[n].name, _plain_args(by_var[n].args)) for n in s.nested if n in by_var]
            curve, note = lr_curve(s.name, _plain_args(s.args), base, nested)
            schedulers.append(
                SchedulerSpec(
                    name=s.name, class_ref=s.class_ref, var=s.var, optimizer_var=s.optimizer_var,
                    file=f.rel, line=s.line, args={k: v.to_param() for k, v in s.args.items()},
                    curve=curve, curve_note=note,
                )
            )
        for loss in f.losses:
            losses.append(
                LossSpec(
                    name=loss.name, class_ref=loss.class_ref, var=loss.var, file=f.rel, line=loss.line,
                    args={k: v.to_param() for k, v in loss.args.items()},
                    terms=[LossTerm(weight=w.to_param() if w else None, term=t) for w, t in loss.terms],
                )
            )
        if f.amp and not amp.enabled and f.role in ("train", "other", "model"):
            amp = AmpConfig(
                enabled=True, dtype=f.amp.get("dtype"), device_type=f.amp.get("device_type"),
                grad_scaler=f.grad_scaler, file=f.rel, line=f.amp.get("line"),
            )
        elif f.grad_scaler and amp.enabled and not amp.grad_scaler:
            amp = amp.model_copy(update={"grad_scaler": True})
        if clip is None and f.clips:
            kind, val, line = f.clips[0]
            clip = GradClip(kind=kind, value=val.to_param(), file=f.rel, line=line)  # type: ignore[arg-type]
        for target, line in f.freezes:
            frozen.append(FrozenModule(target=target, file=f.rel, line=line))
    return TrainingRecipe(
        optimizers=optimizers, schedulers=schedulers, losses=losses, amp_config=amp,
        grad_clip=clip, frozen_modules=frozen,
    )
