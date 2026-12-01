"""Background job queue for Tier 3/4 work: progress events, cancellation, cached results.

A job is a callable run on a worker thread; the heavy lifting happens in a *subprocess* (the Tier
3/4 worker in the user's interpreter) that the job starts through ``run_worker``. Cancelling sets
the job's event, which kills the worker's whole process group (and so frees GPU memory).

Events (``progress`` / ``log`` / ``done``) are kept per job and streamed to the dashboard over
Server-Sent Events by ``server.py``.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

TERMINAL = ("done", "failed", "cancelled")


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    project: str
    kind: str
    title: str
    params: dict[str, Any]
    status: str = "queued"  # queued | running | done | failed | cancelled
    pct: float = 0.0
    msg: str = ""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    pid: int | None = None
    cached: bool = False
    error: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _cond: threading.Condition = field(default_factory=threading.Condition)

    # ---- called from the job thread
    def progress(self, pct: float, msg: str = "") -> None:
        self.pct, self.msg = round(float(pct), 1), msg
        self._emit({"event": "progress", "pct": self.pct, "msg": msg})

    def log(self, msg: str) -> None:
        self._emit({"event": "log", "msg": msg})

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled()

    def _emit(self, ev: dict[str, Any]) -> None:
        with self._cond:
            ev = {**ev, "seq": len(self.events), "t": round(time.time(), 3)}
            self.events.append(ev)
            self._cond.notify_all()

    # ---- readers
    def public(self) -> dict[str, Any]:
        return {
            "id": self.id, "project": self.project, "kind": self.kind, "title": self.title, "params": self.params,
            "status": self.status, "pct": self.pct, "msg": self.msg, "created": self.created,
            "started": self.started, "finished": self.finished, "pid": self.pid, "cached": self.cached,
            "error": self.error, "summary": self.summary,
            "duration_s": round((self.finished or time.time()) - self.started, 3) if self.started else None,
        }

    def stream(self, after: int = -1, heartbeat: float = 15.0) -> Iterator[dict[str, Any] | None]:
        """Yield events with seq > ``after`` until the job ends (None = heartbeat)."""
        i = after + 1
        while True:
            with self._cond:
                if i >= len(self.events) and self.status not in TERMINAL:
                    self._cond.wait(timeout=heartbeat)
                batch = self.events[i:]
                ended = self.status in TERMINAL
            if not batch and not ended:
                yield None
            yield from batch
            i += len(batch)
            if ended and i >= len(self.events):
                return


class JobManager:
    """Runs at most ``concurrency`` jobs at once (one device job at a time by default)."""

    def __init__(self, concurrency: int = 1, keep: int = 200):
        self.jobs: dict[str, Job] = {}
        self._ids = itertools.count(1)
        self._slots = threading.Semaphore(concurrency)
        self._lock = threading.Lock()
        self._keep = keep
        self.on_done: list[Callable[[Job], None]] = []

    def submit(self, project: str, kind: str, title: str, params: dict[str, Any],
               fn: Callable[[Job], dict[str, Any]], quick: Callable[[Job], dict[str, Any] | None] | None = None) -> Job:
        """``quick`` (e.g. a cache lookup) runs inline: if it returns a result the job finishes
        immediately without queueing."""
        with self._lock:
            jid = f"job-{next(self._ids):04d}"
            job = Job(jid, project, kind, title, params)
            self.jobs[jid] = job
            self._trim()
        if quick is not None:
            try:
                res = quick(job)
            except Exception:  # noqa: BLE001 - a broken cache must never block real work
                res = None
            if res is not None:
                job.started = time.time()
                job.cached = True
                self._finish(job, "done", res)
                return job
        threading.Thread(target=self._run, args=(job, fn), name=jid, daemon=True).start()
        return job

    def _run(self, job: Job, fn: Callable[[Job], dict[str, Any]]) -> None:
        with self._slots:
            if job.cancel_event.is_set():
                self._finish(job, "cancelled", None)
                return
            job.status, job.started = "running", time.time()
            job._emit({"event": "status", "status": "running"})
            try:
                res = fn(job)
            except JobCancelled:
                self._finish(job, "cancelled", None)
                return
            except Exception as e:  # noqa: BLE001 - surface every failure in the UI
                job.error = f"{type(e).__name__}: {e}"
                self._finish(job, "failed", None)
                return
            if job.cancel_event.is_set():
                self._finish(job, "cancelled", None)
            else:
                self._finish(job, "done", res)

    def _finish(self, job: Job, status: str, result: dict[str, Any] | None) -> None:
        job.result = result
        if result is not None:
            job.summary = dict(result.get("summary") or {})
        job.status, job.finished = status, time.time()
        if status == "done":
            job.pct = 100.0
        job._emit({"event": "done", "status": status, "error": job.error, "summary": job.summary, "cached": job.cached})
        for cb in self.on_done:
            try:
                cb(job)
            except Exception:  # noqa: BLE001
                pass

    def cancel(self, jid: str) -> bool:
        job = self.jobs.get(jid)
        if job is None or job.status in TERMINAL:
            return False
        job.cancel_event.set()
        job._emit({"event": "log", "msg": "cancelling…"})
        if job.status == "queued":
            self._finish(job, "cancelled", None)
        return True

    def list(self, project: str | None = None) -> list[Job]:
        return [j for j in reversed(self.jobs.values()) if project is None or j.project == project]

    def wait(self, jid: str, timeout: float | None = None) -> Job:
        job = self.jobs[jid]
        end = None if timeout is None else time.time() + timeout
        with job._cond:
            while job.status not in TERMINAL:
                left = None if end is None else end - time.time()
                if left is not None and left <= 0:
                    break
                job._cond.wait(timeout=left)
        return job

    def _trim(self) -> None:
        done = [j for j in self.jobs.values() if j.status in TERMINAL]
        for j in done[: max(0, len(self.jobs) - self._keep)]:
            self.jobs.pop(j.id, None)
