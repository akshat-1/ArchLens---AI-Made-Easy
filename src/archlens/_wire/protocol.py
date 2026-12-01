"""Worker side of the subprocess protocol (STDLIB ONLY: runs inside the user's interpreter).

    python -m archlens.analyzers.tierX.worker --request req.json --response res.json

* The request is a JSON object written by the host.
* The response is always written (even on failure) as
  ``{"protocol", "status", "warnings", "payload", "timing_ms", "error"}`` where ``status`` is
  ``ok`` | ``partial`` | ``error`` and ``error`` is ``{"type", "message", "missing_module",
  "traceback"}`` or null.
* Progress events are JSON lines on the *real* stdout: ``{"event": "progress", "pct", "msg"}``.
  While user code runs, ``sys.stdout`` is redirected to stderr so stray prints can never corrupt
  the event stream.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any

PROTOCOL_VERSION = 1


class PartialResult(Exception):
    """Raise from a worker body to return a usable payload together with an error."""

    def __init__(self, payload: dict[str, Any], exc: BaseException):
        super().__init__(str(exc))
        self.payload = payload
        self.exc = exc


class Ctx:
    """Handed to the worker body: request, warnings sink and progress reporter."""

    def __init__(self, request: dict[str, Any], events: Any):
        self.request = request
        self.warnings: list[str] = []
        self._events = events

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def progress(self, pct: float, msg: str = "") -> None:
        try:
            self._events.write(json.dumps({"event": "progress", "pct": round(float(pct), 1), "msg": msg}) + "\n")
            self._events.flush()
        except (OSError, ValueError):  # pragma: no cover - host closed the pipe
            pass


def error_info(exc: BaseException) -> dict[str, Any]:
    missing = None
    cur: BaseException | None = exc
    while cur is not None and missing is None:
        if isinstance(cur, ModuleNotFoundError) and cur.name:
            missing = cur.name.split(".")[0]
        cur = cur.__cause__ or cur.__context__
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return {
        "type": type(exc).__name__,
        "message": str(exc)[:4000],
        "missing_module": missing,
        "traceback": tb[-12000:],
    }


def _write_json(path: str, data: dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, default=_default)
    os.replace(tmp, path)


def _default(o: Any) -> Any:
    if isinstance(o, set | frozenset | tuple):
        return list(o)
    return repr(o)


def run_worker(body: Callable[[Ctx], dict[str, Any]], argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--response", required=True)
    args = ap.parse_args(argv)

    events = sys.stdout
    sys.stdout = sys.stderr  # user code prints go to stderr
    t0 = time.perf_counter()
    status, payload, error = "ok", {}, None
    ctx = Ctx({}, events)
    try:
        with open(args.request, encoding="utf-8") as f:
            ctx.request = json.load(f)
        payload = body(ctx)
    except PartialResult as pr:
        status, payload, error = "partial", pr.payload, error_info(pr.exc)
    except BaseException as exc:  # noqa: BLE001 - report everything, never crash silently
        if isinstance(exc, KeyboardInterrupt):
            raise
        status, error = "error", error_info(exc)
    resp = {
        "protocol": PROTOCOL_VERSION,
        "status": status,
        "warnings": ctx.warnings,
        "payload": payload,
        "timing_ms": round((time.perf_counter() - t0) * 1000, 1),
        "error": error,
    }
    _write_json(args.response, resp)
    sys.stdout = events
    return 0 if status != "error" else 1
