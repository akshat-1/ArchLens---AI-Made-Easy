"""Closed-form learning-rate curves for common schedulers (pure Python, no torch)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

MAX_POINTS = 500
DEFAULT_HORIZON = 100


def _num(args: dict[str, Any], key: str, default: Any = None) -> Any:
    v = args.get(key, default)
    return v if isinstance(v, int | float) and not isinstance(v, bool) else default


def _sample(fn: Callable[[int], float], total: int) -> list[tuple[int, float]]:
    total = max(1, int(total))
    stride = max(1, math.ceil(total / MAX_POINTS))
    pts = [(s, float(fn(s))) for s in range(0, total + 1, stride)]
    if pts[-1][0] != total:
        pts.append((total, float(fn(total))))
    return pts


def scheduler_fn(name: str, args: dict[str, Any], base_lr: float) -> tuple[Callable[[int], float], int] | None:
    """Return (lr(step), horizon) or None if the schedule is not closed-form."""
    if name == "StepLR":
        step = _num(args, "step_size")
        g = _num(args, "gamma", 0.1)
        if not step:
            return None
        return (lambda t: base_lr * g ** (t // step)), step * 4
    if name == "MultiStepLR":
        ms = args.get("milestones")
        g = _num(args, "gamma", 0.1)
        if not isinstance(ms, list) or not ms:
            return None
        ms = sorted(int(m) for m in ms)
        return (lambda t: base_lr * g ** sum(1 for m in ms if t >= m)), int(ms[-1] * 1.25) + 1
    if name == "ExponentialLR":
        g = _num(args, "gamma")
        if g is None:
            return None
        return (lambda t: base_lr * g**t), DEFAULT_HORIZON
    if name == "CosineAnnealingLR":
        tmax = _num(args, "T_max")
        eta = _num(args, "eta_min", 0.0)
        if not tmax:
            return None
        return (lambda t: eta + (base_lr - eta) * (1 + math.cos(math.pi * (t % (2 * tmax)) / tmax)) / 2), tmax
    if name == "CosineAnnealingWarmRestarts":
        t0 = _num(args, "T_0")
        tm = _num(args, "T_mult", 1)
        eta = _num(args, "eta_min", 0.0)
        if not t0:
            return None

        def f(t: int) -> float:
            ti, tc = t0, t
            while tc >= ti:
                tc -= ti
                ti *= tm
            return eta + (base_lr - eta) * (1 + math.cos(math.pi * tc / ti)) / 2

        horizon = t0 * (1 + tm + tm * tm) if tm > 1 else t0 * 3
        return f, horizon
    if name == "OneCycleLR":
        max_lr = _num(args, "max_lr", base_lr)
        total = _num(args, "total_steps")
        if total is None:
            ep, spe = _num(args, "epochs"), _num(args, "steps_per_epoch")
            total = ep * spe if ep and spe else None
        if not total:
            return None
        pct = _num(args, "pct_start", 0.3)
        div = _num(args, "div_factor", 25.0)
        fdiv = _num(args, "final_div_factor", 1e4)
        strat = args.get("anneal_strategy", "cos")
        init, final = max_lr / div, max_lr / div / fdiv
        up = float(pct * total) - 1

        def anneal(a: float, b: float, p: float) -> float:
            if strat == "linear":
                return a + (b - a) * p
            return b + (a - b) * (1 + math.cos(math.pi * p)) / 2

        def f(t: int) -> float:
            if t <= up:
                return anneal(init, max_lr, t / up if up > 0 else 1.0)
            return anneal(max_lr, final, (t - up) / max(1.0, total - 1 - up))

        return f, total
    if name == "LinearLR":
        sf = _num(args, "start_factor", 1 / 3)
        ef = _num(args, "end_factor", 1.0)
        n = _num(args, "total_iters", 5)
        return (lambda t: base_lr * (sf + (ef - sf) * min(t, n) / n)), max(n * 2, 10)
    if name == "ConstantLR":
        fac = _num(args, "factor", 1 / 3)
        n = _num(args, "total_iters", 5)
        return (lambda t: base_lr * (fac if t < n else 1.0)), max(n * 2, 10)
    if name == "PolynomialLR":
        n = _num(args, "total_iters", 5)
        p = _num(args, "power", 1.0)
        return (lambda t: base_lr * (1 - min(t, n) / n) ** p), n
    if name in ("get_cosine_schedule_with_warmup", "get_linear_schedule_with_warmup",
                "get_constant_schedule_with_warmup", "get_cosine_with_hard_restarts_schedule_with_warmup"):
        w = _num(args, "num_warmup_steps", 0)
        total = _num(args, "num_training_steps")
        cycles = _num(args, "num_cycles", 0.5 if "hard" not in name else 1)
        if name == "get_constant_schedule_with_warmup":
            return (lambda t: base_lr * (t / max(1, w) if t < w else 1.0)), max(w * 4, 10)
        if not total:
            return None

        def f(t: int) -> float:
            if t < w:
                return base_lr * t / max(1, w)
            prog = (t - w) / max(1, total - w)
            if name == "get_linear_schedule_with_warmup":
                return base_lr * max(0.0, 1 - prog)
            if "hard" in name:
                if prog >= 1.0:
                    return 0.0
                return base_lr * max(0.0, 0.5 * (1 + math.cos(math.pi * ((cycles * prog) % 1.0))))
            return base_lr * max(0.0, 0.5 * (1 + math.cos(math.pi * cycles * 2.0 * prog)))

        return f, total
    return _framework_schedule(name, args)


def _framework_schedule(name: str, a: dict[str, Any]) -> tuple[Callable[[int], float], int] | None:
    """Keras ``optimizers.schedules.*`` and optax schedules: they carry their own learning rates."""
    if name == "ExponentialDecay" or name == "InverseTimeDecay":
        lr0, steps, rate = _num(a, "initial_learning_rate"), _num(a, "decay_steps"), _num(a, "decay_rate")
        if None in (lr0, steps, rate) or not steps:
            return None
        stair = a.get("staircase") is True

        def f(t: int) -> float:
            p = t // steps if stair else t / steps
            return lr0 * rate**p if name == "ExponentialDecay" else lr0 / (1 + rate * p)

        return f, int(steps * 5)
    if name == "CosineDecay":
        lr0, steps = _num(a, "initial_learning_rate"), _num(a, "decay_steps")
        alpha, wt, ws = _num(a, "alpha", 0.0), _num(a, "warmup_target"), _num(a, "warmup_steps", 0)
        if lr0 is None or not steps:
            return None
        peak = wt if wt is not None else lr0

        def f(t: int) -> float:
            if ws and t < ws:
                return lr0 + (peak - lr0) * t / ws
            p = min(t - ws, steps) / steps
            return peak * ((1 - alpha) * 0.5 * (1 + math.cos(math.pi * p)) + alpha)

        return f, int(ws + steps)
    if name == "CosineDecayRestarts":
        lr0, first = _num(a, "initial_learning_rate"), _num(a, "first_decay_steps")
        tm, mm, alpha = _num(a, "t_mul", 2.0), _num(a, "m_mul", 1.0), _num(a, "alpha", 0.0)
        if lr0 is None or not first:
            return None

        def f(t: int) -> float:
            length, start, scale = first, 0, 1.0
            while t >= start + length:
                start += length
                length *= tm
                scale *= mm
            p = (t - start) / length
            return lr0 * scale * ((1 - alpha) * 0.5 * (1 + math.cos(math.pi * p)) + alpha)

        return f, int(first * (1 + tm + tm * tm))
    if name == "PiecewiseConstantDecay":
        b, v = a.get("boundaries"), a.get("values")
        if not isinstance(b, list) or not isinstance(v, list) or len(v) != len(b) + 1:
            return None
        return (lambda t: v[sum(1 for x in b if t > x)]), int(b[-1] * 1.25) + 1 if b else 10
    if name == "PolynomialDecay":
        lr0, steps = _num(a, "initial_learning_rate"), _num(a, "decay_steps")
        end, pw = _num(a, "end_learning_rate", 0.0001), _num(a, "power", 1.0)
        if lr0 is None or not steps:
            return None
        return (lambda t: (lr0 - end) * (1 - min(t, steps) / steps) ** pw + end), int(steps * 1.2)
    # ---- optax
    if name == "constant_schedule":
        v = _num(a, "value")
        return ((lambda t: v), DEFAULT_HORIZON) if v is not None else None
    if name == "linear_schedule":
        i, e, n, b = _num(a, "init_value"), _num(a, "end_value"), _num(a, "transition_steps"), _num(a, "transition_begin", 0)
        if None in (i, e) or not n:
            return None
        return (lambda t: i + (e - i) * min(max(t - b, 0), n) / n), int(b + n * 1.2)
    if name == "cosine_decay_schedule":
        i, n, alpha, ex = _num(a, "init_value"), _num(a, "decay_steps"), _num(a, "alpha", 0.0), _num(a, "exponent", 1.0)
        if i is None or not n:
            return None
        return (lambda t: i * ((1 - alpha) * (0.5 * (1 + math.cos(math.pi * min(t, n) / n))) ** ex + alpha)), n
    if name == "warmup_cosine_decay_schedule":
        i, pk, w, n = _num(a, "init_value"), _num(a, "peak_value"), _num(a, "warmup_steps"), _num(a, "decay_steps")
        end, ex = _num(a, "end_value", 0.0), _num(a, "exponent", 1.0)
        if None in (i, pk, w) or not n:
            return None

        def f(t: int) -> float:
            if t < w:
                return i + (pk - i) * t / max(1, w)
            p = min(t - w, n - w) / max(1, n - w)
            return end + (pk - end) * (0.5 * (1 + math.cos(math.pi * p))) ** ex

        return f, n
    if name in ("exponential_decay", "warmup_exponential_decay_schedule"):
        warm = name.startswith("warmup")
        i, n, rate = _num(a, "init_value"), _num(a, "transition_steps"), _num(a, "decay_rate")
        pk, w = _num(a, "peak_value", i), _num(a, "warmup_steps", 0) if warm else 0
        b, end, stair = _num(a, "transition_begin", 0), _num(a, "end_value"), a.get("staircase") is True
        if None in (i, rate) or not n:
            return None
        start = pk if warm else i

        def f(t: int) -> float:
            if warm and t < w:
                return i + (pk - i) * t / max(1, w)
            s = max(t - w - b, 0)
            v = start * rate ** ((s // n) if stair else s / n)
            if end is not None:
                v = max(v, end) if rate < 1 else min(v, end)
            return v

        return f, int(w + b + n * 5)
    if name == "polynomial_schedule":
        i, e, pw, n, b = (_num(a, "init_value"), _num(a, "end_value"), _num(a, "power", 1.0),
                          _num(a, "transition_steps"), _num(a, "transition_begin", 0))
        if None in (i, e) or not n:
            return None
        return (lambda t: (i - e) * (1 - min(max(t - b, 0), n) / n) ** pw + e), int(b + n * 1.2)
    if name == "piecewise_constant_schedule":
        i, bs = _num(a, "init_value"), a.get("boundaries_and_scales")
        if i is None or not isinstance(bs, dict):
            return None
        marks = sorted((int(k), float(v)) for k, v in bs.items())

        def f(t: int) -> float:
            v = i
            for m, sc in marks:
                if t >= m:
                    v *= sc
            return v

        return f, int(marks[-1][0] * 1.25) + 1 if marks else 10
    if name == "cosine_onecycle_schedule":
        n, pk = _num(a, "transition_steps"), _num(a, "peak_value")
        if not n or pk is None:
            return None
        return scheduler_fn("OneCycleLR", {"max_lr": pk, "total_steps": n, "pct_start": _num(a, "pct_start", 0.3),
                                           "div_factor": _num(a, "div_factor", 25.0),
                                           "final_div_factor": _num(a, "final_div_factor", 1e4)}, pk)
    return None


def lr_curve(
    name: str,
    args: dict[str, Any],
    base_lr: float | None,
    nested: list[tuple[str, dict[str, Any]]] | None = None,
) -> tuple[list[tuple[int, float]] | None, str | None]:
    """Compute a sampled curve; returns (points, note)."""
    own_lr = name[:1].isupper() and name.endswith(("Decay", "Restarts")) or name.endswith("_schedule") or name in (
        "exponential_decay", "join_schedules")  # Keras / optax schedules carry their own learning rates
    if (base_lr is None or not isinstance(base_lr, int | float)) and not own_lr:
        base_lr = 1.0
        note = "base LR unresolved; curve normalized to 1.0"
    elif base_lr is None or not isinstance(base_lr, int | float):
        base_lr, note = 1.0, None
    else:
        note = None
    if name in ("SequentialLR", "join_schedules") and nested:
        ms = args.get("milestones", args.get("boundaries"))
        if not isinstance(ms, list) or len(ms) != len(nested) - 1:
            return None, "SequentialLR milestones unresolved"
        fns = []
        for n, a in nested:
            r = scheduler_fn(n, a, base_lr)
            if r is None:
                return None, f"nested scheduler {n} is not closed-form"
            fns.append(r)
        bounds = [0, *[int(m) for m in ms]]
        horizon = bounds[-1] + fns[-1][1]

        def f(t: int) -> float:
            i = max(j for j, b in enumerate(bounds) if t >= b)
            return fns[i][0](t - bounds[i])

        return _sample(f, horizon), note
    r = scheduler_fn(name, args, base_lr)
    if r is None:
        return None, f"{name}: curve not statically computable"
    fn, horizon = r
    return _sample(fn, horizon), note
