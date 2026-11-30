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
    return None


def lr_curve(
    name: str,
    args: dict[str, Any],
    base_lr: float | None,
    nested: list[tuple[str, dict[str, Any]]] | None = None,
) -> tuple[list[tuple[int, float]] | None, str | None]:
    """Compute a sampled curve; returns (points, note)."""
    if base_lr is None or not isinstance(base_lr, int | float):
        base_lr = 1.0
        note = "base LR unresolved; curve normalized to 1.0"
    else:
        note = None
    if name == "SequentialLR" and nested:
        ms = args.get("milestones")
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
