"""Static execution of training / evaluation scripts.

Collects facts used by the recipe extractor, the model-binding resolver and the
train-vs-eval drift auditor: model instantiation sites (with config-resolved args), optimizer /
scheduler / loss / AMP / clipping / freezing calls, eval-mode and no-grad contexts, DDP usage
and torchvision preprocessing constants.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
from typing import Any

from archlens.analyzers.tier1_ast.catalog import FUNCTIONAL_LOSSES, TORCH_LOSSES
from archlens.analyzers.tier1_ast.indexer import PyModule, RepoIndex
from archlens.analyzers.tier1_ast.values import ConfigLoader, DictV, Evaluator, V, mapping_items

TRAIN_WORDS = ("train", "finetune", "fine_tune", "pretrain", "fit")
EVAL_WORDS = ("eval", "infer", "predict", "sample", "valid", "demo", "generate", "inference", "test")
EVAL_FUNC_PREFIXES = ("eval", "validat", "val_", "test", "infer", "predict", "sample", "generate")
HF_SCHEDULERS = {
    "get_cosine_schedule_with_warmup",
    "get_linear_schedule_with_warmup",
    "get_constant_schedule_with_warmup",
    "get_cosine_with_hard_restarts_schedule_with_warmup",
}
WRAPPERS = {"DistributedDataParallel", "DataParallel", "DDP", "FullyShardedDataParallel", "FSDP", "compile"}
PEEL_METHODS = {"to", "cuda", "cpu", "half", "float", "bfloat16", "eval", "train", "requires_grad_", "double"}
TRANSFORMS = {"Normalize", "Resize", "CenterCrop", "RandomResizedCrop", "RandomCrop"}


@dataclass
class CallSite:
    line: int
    funcs: tuple[str, ...]
    in_no_grad: bool


@dataclass
class ModuleInit:
    class_key: str
    args: list[V]
    kwargs: dict[str, V]
    line: int
    file: str


@dataclass
class RawOptimizer:
    name: str
    class_ref: str
    var: str | None
    line: int
    args: dict[str, V]
    groups: list[dict[str, Any]]  # {"params_expr", "filter_expr", "overrides": {k: V}}


@dataclass
class RawScheduler:
    name: str
    class_ref: str
    var: str | None
    optimizer_var: str | None
    line: int
    args: dict[str, V]
    nested: list[str] = field(default_factory=list)  # SequentialLR children var names


@dataclass
class RawLoss:
    name: str
    class_ref: str | None
    var: str | None
    line: int
    args: dict[str, V]
    terms: list[tuple[V | None, str]] = field(default_factory=list)


@dataclass
class ScriptFacts:
    rel: str
    role: str = "other"
    model_vars: set[str] = field(default_factory=set)
    model_calls: list[CallSite] = field(default_factory=list)
    eval_calls: list[CallSite] = field(default_factory=list)
    module_inits: list[ModuleInit] = field(default_factory=list)
    optimizers: list[RawOptimizer] = field(default_factory=list)
    schedulers: list[RawScheduler] = field(default_factory=list)
    losses: list[RawLoss] = field(default_factory=list)
    amp: dict[str, Any] = field(default_factory=dict)
    grad_scaler: bool = False
    clips: list[tuple[str, V, int]] = field(default_factory=list)
    freezes: list[tuple[str, int]] = field(default_factory=list)
    ddp_lines: list[int] = field(default_factory=list)
    sync_bn: bool = False
    transforms: list[tuple[str, dict[str, V], int]] = field(default_factory=list)
    backward_calls: int = 0
    opt_steps: int = 0
    source: str = ""


_OPT_ARG_ORDER = {
    "SGD": ("params", "lr", "momentum", "dampening", "weight_decay", "nesterov"),
    "default": ("params", "lr"),
}
_SCHED_ARG_ORDER = {
    "StepLR": ("optimizer", "step_size", "gamma"),
    "MultiStepLR": ("optimizer", "milestones", "gamma"),
    "ExponentialLR": ("optimizer", "gamma"),
    "CosineAnnealingLR": ("optimizer", "T_max", "eta_min"),
    "CosineAnnealingWarmRestarts": ("optimizer", "T_0", "T_mult", "eta_min"),
    "OneCycleLR": ("optimizer", "max_lr", "total_steps", "epochs", "steps_per_epoch", "pct_start", "anneal_strategy"),
    "LinearLR": ("optimizer", "start_factor", "end_factor", "total_iters"),
    "ConstantLR": ("optimizer", "factor", "total_iters"),
    "PolynomialLR": ("optimizer", "total_iters", "power"),
    "SequentialLR": ("optimizer", "schedulers", "milestones"),
    "LambdaLR": ("optimizer", "lr_lambda"),
    "ReduceLROnPlateau": ("optimizer", "mode", "factor", "patience"),
    "get_cosine_schedule_with_warmup": ("optimizer", "num_warmup_steps", "num_training_steps", "num_cycles"),
    "get_linear_schedule_with_warmup": ("optimizer", "num_warmup_steps", "num_training_steps"),
    "get_constant_schedule_with_warmup": ("optimizer", "num_warmup_steps"),
    "get_cosine_with_hard_restarts_schedule_with_warmup": ("optimizer", "num_warmup_steps", "num_training_steps", "num_cycles"),
    # keras.optimizers.schedules.*
    "ExponentialDecay": ("initial_learning_rate", "decay_steps", "decay_rate", "staircase"),
    "CosineDecay": ("initial_learning_rate", "decay_steps", "alpha", "name", "warmup_target", "warmup_steps"),
    "CosineDecayRestarts": ("initial_learning_rate", "first_decay_steps", "t_mul", "m_mul", "alpha"),
    "PiecewiseConstantDecay": ("boundaries", "values"),
    "PolynomialDecay": ("initial_learning_rate", "decay_steps", "end_learning_rate", "power", "cycle"),
    "InverseTimeDecay": ("initial_learning_rate", "decay_steps", "decay_rate", "staircase"),
    # optax schedules
    "constant_schedule": ("value",),
    "linear_schedule": ("init_value", "end_value", "transition_steps", "transition_begin"),
    "cosine_decay_schedule": ("init_value", "decay_steps", "alpha", "exponent"),
    "warmup_cosine_decay_schedule": ("init_value", "peak_value", "warmup_steps", "decay_steps", "end_value", "exponent"),
    "exponential_decay": ("init_value", "transition_steps", "decay_rate", "transition_begin", "staircase", "end_value"),
    "warmup_exponential_decay_schedule": ("init_value", "peak_value", "warmup_steps", "transition_steps", "decay_rate",
                                          "transition_begin", "staircase", "end_value"),
    "polynomial_schedule": ("init_value", "end_value", "power", "transition_steps", "transition_begin"),
    "piecewise_constant_schedule": ("init_value", "boundaries_and_scales"),
    "cosine_onecycle_schedule": ("transition_steps", "peak_value", "pct_start", "div_factor", "final_div_factor"),
    "join_schedules": ("schedules", "boundaries"),
}
KERAS_SCHEDULES = {k for k in _SCHED_ARG_ORDER if k[:1].isupper() and k.endswith(("Decay", "Restarts"))}
OPTAX_SCHEDULES = {k for k in _SCHED_ARG_ORDER if k.endswith("_schedule") or k in ("exponential_decay", "join_schedules")}
OPTAX_OPTIMIZERS = {
    "adam": "Adam", "adamw": "AdamW", "sgd": "SGD", "lion": "Lion", "adafactor": "Adafactor", "rmsprop": "RMSprop",
    "lamb": "LAMB", "adagrad": "Adagrad", "adabelief": "AdaBelief", "nadam": "NAdam", "nadamw": "NAdamW",
    "radam": "RAdam", "lars": "LARS", "adamax": "Adamax", "novograd": "NovoGrad", "sm3": "SM3", "yogi": "Yogi",
    "noisy_sgd": "SGD", "adan": "Adan", "muon": "Muon",
}
KERAS_LOSS_STRINGS = {
    "sparse_categorical_crossentropy", "categorical_crossentropy", "binary_crossentropy", "mse",
    "mean_squared_error", "mae", "mean_absolute_error", "huber", "kl_divergence", "kld", "hinge",
    "cosine_similarity", "log_cosh", "poisson",
}


def script_role(rel: str, facts: ScriptFacts, defines_modules: bool, is_entry_script: bool = True) -> str:
    stem = PurePosixPath(rel).stem.lower()
    if any(w in stem for w in TRAIN_WORDS):
        return "train"
    if any(w in stem for w in EVAL_WORDS):
        return "eval"
    # Content-based roles only for runnable scripts: library modules (solvers, utils) that
    # merely call a `model` argument are not evaluation scripts.
    if is_entry_script and facts.backward_calls and facts.opt_steps:
        return "train"
    if is_entry_script and facts.model_calls and not defines_modules:
        return "eval"
    return "model" if defines_modules else "other"


class ScriptExecutor:
    def __init__(self, index: RepoIndex, mod: PyModule, configs: ConfigLoader):
        self.index = index
        self.mod = mod
        self.env: dict[str, V] = {}
        self.ev = Evaluator(index, mod, self.env, configs)
        self.facts = ScriptFacts(mod.rel, source=mod.source)
        self.assigned: dict[str, ast.expr] = {}
        self.func_stack: list[str] = []
        self.no_grad_funcs: list[bool] = []
        self.no_grad_depth = 0
        self.loop_targets: dict[str, ast.expr] = {}
        self._seen_calls: set[int] = set()

    # ----------------------------------------------------------------- run
    def run(self) -> ScriptFacts:
        if self.mod.tree is None:
            return self.facts
        self.block(self.mod.tree.body)
        return self.facts

    def block(self, body: list[ast.stmt]) -> None:
        for s in body:
            self.stmt(s)

    def stmt(self, s: ast.stmt) -> None:
        if isinstance(s, ast.ClassDef):
            ci = self.mod.classes.get(s.name)
            if ci is not None and ci.is_module:
                return
            for b in s.body:
                if isinstance(b, ast.FunctionDef | ast.AsyncFunctionDef):
                    self.function(b)
            return
        if isinstance(s, ast.FunctionDef | ast.AsyncFunctionDef):
            self.function(s)
            return
        if isinstance(s, ast.With | ast.AsyncWith):
            ng = 0
            for item in s.items:
                self.visit_calls(item.context_expr)
                if _is_no_grad(self.index, self.mod, item.context_expr):
                    ng = 1
                if item.optional_vars is not None and isinstance(item.optional_vars, ast.Name):
                    v = self.ev.eval(item.context_expr)
                    self.env[item.optional_vars.id] = v
            self.no_grad_depth += ng
            self.block(s.body)
            self.no_grad_depth -= ng
            return
        if isinstance(s, ast.For | ast.AsyncFor):
            self.visit_calls(s.iter)
            if isinstance(s.target, ast.Name):
                self.loop_targets[s.target.id] = s.iter
                self.env[s.target.id] = V(expr=s.target.id)
            self.block(s.body)
            self.block(s.orelse)
            return
        if isinstance(s, ast.While):
            self.visit_calls(s.test)
            self.block(s.body)
            return
        if isinstance(s, ast.If):
            self.visit_calls(s.test)
            t = self.ev.eval(s.test)
            if _is_main_guard(s.test) or not t.known:
                self.block(s.body)
                self.block(s.orelse)
            else:
                self.block(s.body if t.value else s.orelse)
            return
        if isinstance(s, ast.Try):
            self.block(s.body)
            for h in s.handlers:
                self.block(h.body)
            self.block(s.orelse)
            self.block(s.finalbody)
            return
        if isinstance(s, ast.Assign):
            for t in s.targets:  # layer.trainable = False (Keras freezing)
                if (isinstance(t, ast.Attribute) and t.attr == "trainable" and isinstance(s.value, ast.Constant)
                        and s.value.value is False):
                    self.facts.freezes.append((self._strip_model(t.value), s.lineno))
            self.visit_calls(s.value, targets=s.targets)
            val = self.ev.eval(s.value)
            for t in s.targets:
                self.bind(t, s.value, val)
            return
        if isinstance(s, ast.AnnAssign) and s.value is not None:
            self.visit_calls(s.value, targets=[s.target])
            self.bind(s.target, s.value, self.ev.eval(s.value))
            return
        if isinstance(s, ast.AugAssign):
            self.visit_calls(s.value)
            return
        if isinstance(s, ast.Expr):
            self.visit_calls(s.value)
            if isinstance(s.value, ast.Call):
                self.ev.eval(s.value)  # side effects, e.g. parser.add_argument(...)
            return
        if isinstance(s, ast.Return) and s.value is not None:
            self.visit_calls(s.value)

    def function(self, fdef: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        snap = dict(self.env)
        a = fdef.args
        for p in a.posonlyargs + a.args + a.kwonlyargs:
            self.env[p.arg] = V(expr=p.arg)
            lname = p.arg.lower()
            if lname in ("model", "net", "network", "ema_model") or lname.endswith("_model"):
                self.facts.model_vars.add(p.arg)
        names = [p.arg for p in a.posonlyargs + a.args]
        offset = len(names) - len(a.defaults)
        for i, n in enumerate(names):
            if i >= offset:
                self.env[n] = self.ev.eval(a.defaults[i - offset])
        self.func_stack.append(fdef.name)
        self.no_grad_funcs.append(any(_is_no_grad(self.index, self.mod, d) for d in fdef.decorator_list))
        self.block(fdef.body)
        self.func_stack.pop()
        self.no_grad_funcs.pop()
        # Keep config-like values discovered inside functions (e.g. main()).
        for k, v in list(self.env.items()):
            if k not in snap and v.prov in ("config", "argparse") and k not in names:
                snap[k] = v
        self.env.clear()
        self.env.update(snap)

    def bind(self, target: ast.expr, value: ast.expr, val: V) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = val
            self.assigned[target.id] = value
            if self._is_model_expr(value, target.id):
                self.facts.model_vars.add(target.id)
            self._composite_loss(target.id, value)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            # model_args['vocab_size'] = meta_vocab_size if ... else 50304  (a later override)
            cur = self.env.get(target.value.id)
            key = self.ev.eval(target.slice)
            if cur is not None and isinstance(cur.value, DictV):
                items = dict(cur.value.items_)
                if key.known:
                    items[str(key.value)] = val
                else:  # unknown key: any entry may have changed
                    items = {k: V(expr=f"{target.value.id}[?]") for k in items}
                self.env[target.value.id] = replace(cur, value=DictV(items))
            elif cur is not None and isinstance(cur.value, dict) and key.known:
                d = dict(cur.value)
                if val.known:
                    d[key.value] = val.value
                    self.env[target.value.id] = replace(cur, value=d)
                else:
                    self.env[target.value.id] = V(DictV({str(k): V(v, cur.prov, cur.ref) for k, v in d.items()}
                                                        | {str(key.value): val}), cur.prov, cur.ref)
        elif isinstance(target, ast.Tuple | ast.List):
            # model, opt = accelerator.prepare(model, opt)
            if isinstance(value, ast.Call) and value.args:
                for t, a in zip(target.elts, value.args, strict=False):
                    if isinstance(t, ast.Name) and isinstance(a, ast.Name) and a.id in self.facts.model_vars:
                        self.facts.model_vars.add(t.id)
            for t in target.elts:
                if isinstance(t, ast.Name):
                    self.env[t.id] = V(expr=t.id)

    # ----------------------------------------------------------- model vars
    def _is_model_expr(self, e: ast.expr, name: str) -> bool:
        cur = e
        for _ in range(8):
            if isinstance(cur, ast.Name):
                return cur.id in self.facts.model_vars
            if not isinstance(cur, ast.Call):
                return False
            f = cur.func
            q = self.index.qualname(self.mod, f)
            ci = self.index.class_for(q)
            if ci is not None and ci.is_module:
                return True
            fn = self.index.function_for(q)
            if fn is not None and _returns_module(self.index, *fn):
                return True
            tail = (q or "").rsplit(".", 1)[-1] if q else (f.attr if isinstance(f, ast.Attribute) else "")
            if isinstance(f, ast.Attribute) and f.attr in PEEL_METHODS:
                cur = f.value
                continue
            if tail in WRAPPERS or tail == "prepare":
                if cur.args:
                    cur = cur.args[0]
                    continue
                return False
            lname = name.lower()
            return lname in ("model", "net", "network", "ema", "ema_model") or lname.endswith("model")
        return False

    # ------------------------------------------------------------ calls
    def visit_calls(self, e: ast.expr, targets: list[ast.expr] | None = None) -> None:
        for node in _calls_in_order(e):
            if id(node) in self._seen_calls:
                continue
            self._seen_calls.add(id(node))
            self.on_call(node, targets if node is e else None)

    def _target_name(self, targets: list[ast.expr] | None) -> str | None:
        if targets and isinstance(targets[0], ast.Name):
            return targets[0].id
        return None

    def _kwargs(self, call: ast.Call, order: tuple[str, ...]) -> dict[str, V]:
        out: dict[str, V] = {}
        for i, a in enumerate(call.args):
            if isinstance(a, ast.Starred):
                break
            name = order[i] if i < len(order) else f"arg{i}"
            out[name] = self.ev.eval(a)
        for kw in call.keywords:
            if kw.arg:
                out[kw.arg] = self.ev.eval(kw.value)
            else:
                out.update(dict(mapping_items(self.ev.eval(kw.value))))
        return out

    # ------------------------------------------------------ Keras / optax / JAX
    def _framework_call(self, call: ast.Call, q: str, tail: str, var: str | None) -> bool:
        facts, line = self.facts, call.lineno
        if (q.startswith("keras.optimizers.") and tail[:1].isupper() and "schedules" not in q
                and tail not in ("Optimizer", "LossScaleOptimizer")):
            order = {"SGD": ("learning_rate", "momentum", "nesterov"),
                     "AdamW": ("learning_rate", "weight_decay", "beta_1", "beta_2", "epsilon")}.get(
                tail, ("learning_rate", "beta_1", "beta_2", "epsilon"))
            args = self._kwargs(call, order)
            lr = args.get("learning_rate")
            if lr is not None:
                args["lr"] = lr
            self._link_schedule(call, var)
            facts.optimizers.append(RawOptimizer(tail, q, var, line, args, []))
            self._clip_kwargs(args, line)
            return True
        if q.startswith("keras.optimizers.schedules.") or (q.startswith("keras.") and tail in KERAS_SCHEDULES):
            args = self._kwargs(call, _SCHED_ARG_ORDER.get(tail, ()))
            facts.schedulers.append(RawScheduler(tail, q, var, None, line, args))
            return True
        if q.startswith("keras.losses.") and tail[:1].isupper():
            facts.losses.append(RawLoss(tail, q, var, line, self._kwargs(call, ())))
            return True
        if q.startswith("keras.mixed_precision.") and tail in ("set_global_policy", "Policy"):
            pol = self.ev.eval(call.args[0]) if call.args else V()
            if pol.known and isinstance(pol.value, str) and "mixed" in pol.value:
                facts.amp = {"enabled": True, "dtype": pol.value.replace("mixed_", ""), "device_type": None, "line": line}
            return True
        if q.startswith("optax."):
            if "cross_entropy" in tail or tail in ("l2_loss", "huber_loss", "squared_error", "cosine_distance",
                                                    "hinge_loss", "log_cosh", "ctc_loss", "kl_divergence"):
                facts.losses.append(RawLoss(f"optax.{tail}", q, var, line, {}))
                return True
            if tail in OPTAX_SCHEDULES:
                args = self._kwargs(call, _SCHED_ARG_ORDER.get(tail, ()))
                nested: list[str] = []
                sch = call.args[0] if tail == "join_schedules" and call.args else next(
                    (k.value for k in call.keywords if k.arg == "schedules"), None)
                if isinstance(sch, ast.List | ast.Tuple):
                    nested = [x.id for x in sch.elts if isinstance(x, ast.Name)]
                    args.pop("schedules", None)
                facts.schedulers.append(RawScheduler(tail, q, var, None, line, args, nested))
                return True
            if tail in OPTAX_OPTIMIZERS:
                args = self._kwargs(call, ("learning_rate", "b1", "b2", "eps") if tail != "sgd" else
                                    ("learning_rate", "momentum", "nesterov"))
                if "learning_rate" in args:
                    args["lr"] = args["learning_rate"]
                self._link_schedule(call, var)
                facts.optimizers.append(RawOptimizer(OPTAX_OPTIMIZERS[tail], q, var, line, args, []))
                return True
            if tail in ("clip_by_global_norm", "clip"):
                val = self.ev.eval(call.args[0]) if call.args else next(
                    (self.ev.eval(k.value) for k in call.keywords if k.arg in ("max_norm", "max_delta")), V())
                facts.clips.append(("norm" if "norm" in tail else "value", val, line))
                return True
            if tail == "apply_updates":
                facts.opt_steps += 1
                return True
            return tail in ("chain", "inject_hyperparams", "masked", "multi_transform")
        if q in ("jax.grad", "jax.value_and_grad", "flax.nnx.grad", "flax.nnx.value_and_grad"):
            facts.backward_calls += 1
            return True
        if q.startswith("tensorflow.") and tail == "GradientTape":
            facts.backward_calls += 1
            return True
        return False

    def _link_schedule(self, call: ast.Call, opt_var: str | None) -> None:
        """``Adam(learning_rate=sched)``: the schedule drives this optimizer."""
        lr = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "learning_rate"), None)
        if isinstance(lr, ast.Name) and opt_var:
            for sch in self.facts.schedulers:
                if sch.var == lr.id and sch.optimizer_var is None:
                    sch.optimizer_var = opt_var

    def _clip_kwargs(self, args: dict[str, V], line: int) -> None:
        for key, kind in (("clipnorm", "norm"), ("global_clipnorm", "norm"), ("clipvalue", "value")):
            if key in args:
                self.facts.clips.append((kind, args[key], line))

    def _keras_compile_fit(self, call: ast.Call, method: str) -> bool:
        facts, line = self.facts, call.lineno
        if method == "fit":
            facts.backward_calls += 1
            facts.opt_steps += 1
            return True
        kw = {k.arg: k.value for k in call.keywords if k.arg}
        if "optimizer" not in kw and "loss" not in kw:
            return False
        opt = kw.get("optimizer")
        if isinstance(opt, ast.Constant) and isinstance(opt.value, str):
            name = {"adam": "Adam", "adamw": "AdamW", "sgd": "SGD", "rmsprop": "RMSprop", "adagrad": "Adagrad",
                    "nadam": "Nadam", "adamax": "Adamax", "lion": "Lion"}.get(opt.value.lower(), opt.value)
            facts.optimizers.append(RawOptimizer(name, f"keras.optimizers.{name}", None, line, {}, []))
        loss = kw.get("loss")
        if isinstance(loss, ast.Constant) and isinstance(loss.value, str):
            facts.losses.append(RawLoss(loss.value, None, None, line, {}))
        return True

    def on_call(self, call: ast.Call, targets: list[ast.expr] | None) -> None:
        f = call.func
        q = self.index.qualname(self.mod, f)
        tail = q.rsplit(".", 1)[-1] if q else (f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else ""))
        var = self._target_name(targets)
        facts = self.facts
        line = call.lineno
        ci = self.index.class_for(q)
        if ci is not None and ci.is_module:
            args = [self.ev.eval(a) for a in call.args if not isinstance(a, ast.Starred)]
            kwargs: dict[str, V] = {}
            for kw in call.keywords:
                if kw.arg:
                    kwargs[kw.arg] = self.ev.eval(kw.value)
                else:
                    kwargs.update(dict(mapping_items(self.ev.eval(kw.value))))
            facts.module_inits.append(ModuleInit(ci.key, args, kwargs, line, self.mod.rel))
            return
        if q and q.startswith(("keras.", "optax.", "tensorflow.", "jax.")) and self._framework_call(call, q, tail, var):
            return
        if isinstance(f, ast.Attribute) and f.attr in ("compile", "fit") and not (q or "").startswith("torch."):
            if self._keras_compile_fit(call, f.attr):
                return
        # Optimizers
        if q and (
            (q.startswith("torch.optim.") and not q.startswith("torch.optim.lr_scheduler") and tail[:1].isupper())
            or (".optim." in q and tail[:1].isupper() and "lr_scheduler" not in q and "Scheduler" not in tail)
        ):
            order = _OPT_ARG_ORDER.get(tail, _OPT_ARG_ORDER["default"])
            args = self._kwargs(call, order)
            params_node = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "params"), None)
            groups = self._param_groups(params_node)
            args.pop("params", None)
            facts.optimizers.append(RawOptimizer(tail, q, var, line, args, groups))
            return
        if q and (q.startswith("torch.optim.lr_scheduler.") or tail in HF_SCHEDULERS):
            order = _SCHED_ARG_ORDER.get(tail, ("optimizer",))
            args = self._kwargs(call, order)
            opt_node = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "optimizer"), None)
            opt_var = opt_node.id if isinstance(opt_node, ast.Name) else None
            nested: list[str] = []
            sch_node = next((k.value for k in call.keywords if k.arg == "schedulers"), call.args[1] if tail == "SequentialLR" and len(call.args) > 1 else None)
            if isinstance(sch_node, ast.List | ast.Tuple):
                nested = [x.id for x in sch_node.elts if isinstance(x, ast.Name)]
            args.pop("optimizer", None)
            args.pop("schedulers", None)
            facts.schedulers.append(RawScheduler(tail, q, var, opt_var, line, args, nested))
            return
        if q and (q.startswith("torch.nn.") and tail in TORCH_LOSSES):
            facts.losses.append(RawLoss(tail, q, var, line, self._kwargs(call, ())))
            return
        if q and q.startswith("torch.nn.functional.") and tail in FUNCTIONAL_LOSSES:
            facts.losses.append(RawLoss(f"F.{tail}", q, var, line, {k: v for k, v in self._kwargs(call, ("input", "target")).items() if k not in ("input", "target")}))
            return
        if tail == "autocast":
            args = self._kwargs(call, ("device_type",))
            dtype = args.get("dtype")
            enabled = args.get("enabled")
            if not (enabled is not None and enabled.known and enabled.value is False):
                dev = args.get("device_type")
                if dev is None and q and "cuda.amp" in q:
                    dev = V("cuda", "literal")
                facts.amp = {
                    "enabled": True,
                    "dtype": (dtype.value if dtype and dtype.known else ("float16" if dtype is None else None)),
                    "device_type": dev.value if dev is not None and dev.known else None,
                    "line": line,
                }
            return
        if tail == "GradScaler":
            facts.grad_scaler = True
            return
        if tail in ("clip_grad_norm_", "clip_grad_value_"):
            kind = "norm" if "norm" in tail else "value"
            key = "max_norm" if kind == "norm" else "clip_value"
            val = next((self.ev.eval(k.value) for k in call.keywords if k.arg == key), None)
            if val is None and len(call.args) > 1:
                val = self.ev.eval(call.args[1])
            facts.clips.append((kind, val or V(), line))
            return
        if isinstance(f, ast.Attribute) and f.attr == "requires_grad_":
            arg = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "requires_grad"), None)
            if isinstance(arg, ast.Constant) and arg.value is False:
                facts.freezes.append((self._strip_model(f.value), line))
            return
        if tail in ("DistributedDataParallel", "DDP") or (q and q.endswith("parallel.DistributedDataParallel")):
            facts.ddp_lines.append(line)
            return
        if tail == "convert_sync_batchnorm":
            facts.sync_bn = True
            return
        if tail in TRANSFORMS and (q is None or "transforms" in q or q.startswith("T.") or "torchvision" in q or "albumentations" in q):
            order = {"Normalize": ("mean", "std"), "Resize": ("size",), "CenterCrop": ("size",),
                     "RandomResizedCrop": ("size",), "RandomCrop": ("size",)}[tail]
            facts.transforms.append((tail, self._kwargs(call, order), line))
            return
        if isinstance(f, ast.Attribute):
            if f.attr == "backward":
                facts.backward_calls += 1
                return
            if f.attr == "step":
                if isinstance(f.value, ast.Name) and any(o.var == f.value.id for o in facts.optimizers):
                    facts.opt_steps += 1
                elif isinstance(f.value, ast.Name) and "opt" in f.value.id.lower():
                    facts.opt_steps += 1
                return
            root = _root_name(f.value)
            if f.attr in ("eval",) and root in facts.model_vars:
                facts.eval_calls.append(self._site(line))
                return
            if f.attr == "train" and root in facts.model_vars and call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value is False:
                facts.eval_calls.append(self._site(line))
                return
            if f.attr in ("forward",) and root in facts.model_vars:
                facts.model_calls.append(self._site(line))
                return
        if isinstance(f, ast.Name) and f.id in facts.model_vars:
            facts.model_calls.append(self._site(line))
            return
        if isinstance(f, ast.Attribute) and f.attr == "module" and _root_name(f) in facts.model_vars:
            facts.model_calls.append(self._site(line))

    def _site(self, line: int) -> CallSite:
        return CallSite(line, tuple(self.func_stack), self.no_grad_depth > 0 or any(self.no_grad_funcs))

    def _strip_model(self, e: ast.expr) -> str:
        text = self.mod.segment(e)
        root = _root_name(e)
        if root and root in self.facts.model_vars:
            text = text[len(root):].lstrip(".")
            if text.startswith("module."):
                text = text[len("module."):]
        return text or "<all>"

    # -------------------------------------------------------- param groups
    def _param_groups(self, node: ast.expr | None) -> list[dict[str, Any]]:
        if node is None:
            return []
        if isinstance(node, ast.Name) and node.id in self.assigned:
            inner = self.assigned[node.id]
            if isinstance(inner, ast.List | ast.Tuple) and any(isinstance(x, ast.Dict) for x in inner.elts):
                return self._param_groups(inner)
            return [{"params_expr": self.mod.segment(node), "filter_expr": self._filter_of(inner), "overrides": {}}]
        if isinstance(node, ast.List | ast.Tuple) and node.elts and all(isinstance(x, ast.Dict) for x in node.elts):
            groups = []
            for d in node.elts:
                assert isinstance(d, ast.Dict)
                g: dict[str, Any] = {"params_expr": "", "filter_expr": None, "overrides": {}}
                for k, v in zip(d.keys, d.values, strict=False):
                    if not isinstance(k, ast.Constant):
                        continue
                    if k.value == "params":
                        g["params_expr"] = self.mod.segment(v)
                        src = self.assigned.get(v.id) if isinstance(v, ast.Name) else v
                        g["filter_expr"] = self._filter_of(src) if src is not None else None
                    else:
                        g["overrides"][str(k.value)] = self.ev.eval(v)
                groups.append(g)
            return groups
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("parameters", "named_parameters"):
            return [{"params_expr": self.mod.segment(node), "filter_expr": None, "overrides": {}}]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "filter" and len(node.args) == 2:
            return [{"params_expr": self.mod.segment(node), "filter_expr": self.mod.segment(node.args[0]), "overrides": {}}]
        return [{"params_expr": self.mod.segment(node), "filter_expr": "<opaque>", "overrides": {}}]

    def _filter_of(self, e: ast.expr | None) -> str | None:
        if isinstance(e, ast.ListComp | ast.GeneratorExp):
            conds = [self.mod.segment(c) for g in e.generators for c in g.ifs]
            return " and ".join(conds) if conds else None
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr in ("parameters",):
            return None
        if e is None:
            return None
        return "<opaque>"

    # ------------------------------------------------------- composite loss
    def _composite_loss(self, name: str, value: ast.expr) -> None:
        if "loss" not in name.lower() or not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Add):
            return
        terms: list[tuple[V | None, str]] = []

        def flatten(e: ast.expr) -> None:
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
                flatten(e.left)
                flatten(e.right)
            elif isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
                lv, rv = self.ev.eval(e.left), self.ev.eval(e.right)
                if lv.known and isinstance(lv.value, int | float):
                    terms.append((lv, self.mod.segment(e.right)))
                elif rv.known and isinstance(rv.value, int | float):
                    terms.append((rv, self.mod.segment(e.left)))
                else:
                    terms.append((None, self.mod.segment(e)))
            else:
                terms.append((None, self.mod.segment(e)))

        flatten(value)
        if len(terms) >= 2:
            self.facts.losses.append(RawLoss("composite", None, name, value.lineno, {}, terms))


def _calls_in_order(e: ast.expr) -> list[ast.Call]:
    """Calls in evaluation order (inner calls first)."""
    out: list[ast.Call] = []

    def visit(n: ast.AST) -> None:
        for c in ast.iter_child_nodes(n):
            if isinstance(c, ast.Lambda | ast.FunctionDef):
                continue
            visit(c)
        if isinstance(n, ast.Call):
            out.append(n)

    visit(e)
    return out


def _root_name(e: ast.expr) -> str | None:
    while isinstance(e, ast.Attribute | ast.Subscript | ast.Call):
        e = e.func if isinstance(e, ast.Call) else e.value
    return e.id if isinstance(e, ast.Name) else None


def _is_test_module(rel: str, tree: ast.Module) -> bool:
    """Unit tests (pytest / unittest) call models to check them, not to evaluate them."""
    p = PurePosixPath(rel)
    if not (p.stem.startswith("test") or p.stem.endswith("_test") or "tests" in p.parts[:-1]):
        return False
    return any(isinstance(n, ast.Import | ast.ImportFrom)
               and any((a.name if isinstance(n, ast.Import) else (n.module or "")).split(".")[0]
                       in ("unittest", "pytest") for a in n.names)
               for n in ast.walk(tree))


def _is_no_grad(index: RepoIndex, mod: PyModule, e: ast.expr) -> bool:
    """An explicit grad-mode context. `enable_grad()` counts too: gradients there are deliberate
    (e.g. classifier guidance during sampling), so the missing-no_grad lint must not fire."""
    target = e.func if isinstance(e, ast.Call) else e
    q = index.qualname(mod, target) or ""
    tail = q.rsplit(".", 1)[-1] if q else (target.attr if isinstance(target, ast.Attribute) else "")
    if tail in ("no_grad", "inference_mode", "enable_grad"):
        return True
    if tail == "set_grad_enabled" and isinstance(e, ast.Call) and e.args:
        a = e.args[0]
        return isinstance(a, ast.Constant) and isinstance(a.value, bool)
    return False


def _is_main_guard(test: ast.expr) -> bool:
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
    )


def _returns_module(index: RepoIndex, mod: PyModule, fdef: ast.FunctionDef) -> bool:
    for n in ast.walk(fdef):
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Call):
            ci = index.class_for(index.qualname(mod, n.value.func))
            if ci is not None and ci.is_module:
                return True
    return False


def collect_facts(index: RepoIndex, configs: ConfigLoader) -> dict[str, ScriptFacts]:
    out: dict[str, ScriptFacts] = {}
    for rel, mod in sorted(index.by_rel.items()):
        if mod.tree is None:
            continue
        facts = ScriptExecutor(index, mod, configs).run()
        defines_modules = any(c.is_module for c in mod.classes.values())
        is_entry = any(isinstance(st, ast.If) and _is_main_guard(st.test) for st in mod.tree.body)
        facts.role = "other" if _is_test_module(rel, mod.tree) else script_role(rel, facts, defines_modules, is_entry)
        out[rel] = facts
    return out
