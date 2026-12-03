"""Job queue: lifecycle, SSE event stream, cancellation of the whole process tree, cache hits."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from archlens.jobs.runner import JobCancelled, JobManager
from archlens.jobs.worker_launcher import run_worker

pytestmark = pytest.mark.notorch


def test_job_lifecycle_events_and_failure():
    mgr = JobManager()

    def work(job):
        for i in range(3):
            job.progress(i * 30, f"step {i}")
        return {"summary": {"n": 3}}

    j = mgr.submit("p", "profile", "t", {}, work)
    mgr.wait(j.id, 5)
    assert j.status == "done" and j.pct == 100 and j.summary == {"n": 3}
    evs = list(j.stream())
    assert [e["event"] for e in evs].count("progress") == 3 and evs[-1]["event"] == "done"
    assert [e["seq"] for e in evs] == list(range(len(evs)))
    bad = mgr.submit("p", "profile", "t", {}, lambda job: 1 / 0)
    mgr.wait(bad.id, 5)
    assert bad.status == "failed" and "ZeroDivisionError" in bad.error
    assert [x.id for x in mgr.list("p")] == [bad.id, j.id]


def test_queue_runs_one_at_a_time_and_cancels_queued_jobs():
    mgr = JobManager(concurrency=1)
    gate = threading.Event()

    def slow(job):
        while not gate.is_set():
            job.check_cancelled()
            time.sleep(0.01)
        return {}

    a = mgr.submit("p", "profile", "a", {}, slow)
    b = mgr.submit("p", "profile", "b", {}, slow)
    time.sleep(0.1)
    assert a.status == "running" and b.status == "queued"
    assert mgr.cancel(b.id) and b.status == "cancelled"
    assert mgr.cancel(a.id)
    mgr.wait(a.id, 5)
    assert a.status == "cancelled"
    gate.set()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie still answers kill(0): treat it as gone
        with open(f"/proc/{pid}/stat", encoding="ascii") as f:
            return f.read().split()[2] != "Z"
    except OSError:  # no /proc (macOS): ask ps
        import subprocess

        st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return bool(st) and not st.startswith("Z")


@pytest.mark.skipif(os.name != "posix", reason="process-group semantics")
def test_cancel_kills_worker_and_its_children(tmp_path, monkeypatch):
    """Exit gate: cancelling terminates the worker *and* any process it spawned."""
    monkeypatch.setenv("ARCHLENS_CACHE_HOME", str(tmp_path / "rt"))
    pkg = tmp_path / "fake"
    pkg.mkdir()
    pidfile = tmp_path / "child.pid"
    (pkg / "sleeper.py").write_text(
        "import subprocess, sys, time\n"
        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(c.pid))\n"
        "print('{\"event\": \"progress\", \"pct\": 5, \"msg\": \"sleeping\"}', flush=True)\n"
        "time.sleep(120)\n")
    monkeypatch.setenv("PYTHONPATH", str(pkg))
    mgr = JobManager()
    pids: dict[str, int] = {}

    def work(job):
        res = run_worker(sys.executable, "sleeper", {}, tmp_path, timeout=120, on_progress=job.progress,
                         cancel=job.cancel_event, on_start=lambda pid: pids.setdefault("worker", pid))
        if res.response.error and res.response.error.type == "Cancelled":
            raise JobCancelled()
        return {}

    job = mgr.submit("p", "profile", "sleep", {}, work)
    deadline = time.time() + 20
    while not pidfile.exists() or job.pct < 5:
        assert time.time() < deadline, "worker never started"
        time.sleep(0.05)
    child = int(pidfile.read_text(encoding="utf-8"))
    assert _alive(pids["worker"]) and _alive(child)
    t0 = time.time()
    mgr.cancel(job.id)
    mgr.wait(job.id, 15)
    assert job.status == "cancelled"
    while (_alive(pids["worker"]) or _alive(child)) and time.time() - t0 < 10:
        time.sleep(0.05)
    assert not _alive(pids["worker"]) and not _alive(child)
    assert time.time() - t0 < 6  # SIGTERM, SIGKILL after 3 s at most


def test_weights_job_cache_hit_under_50ms(tmp_path, examples, monkeypatch):
    """Exit gate: a repeated job is answered from the content-addressed cache in < 50 ms."""
    from archlens.analyzers.tier1_ast.analyze import analyze_tier1
    from archlens.config import Settings
    from archlens.jobs import tasks as T
    from archlens.jobs.cache import ResultCache

    monkeypatch.setenv("ARCHLENS_CACHE_DIR", str(tmp_path / "cache"))
    repo = examples / "buggy_cnn"
    t1 = analyze_tier1(repo)
    ctx = T.JobContext(repo, Settings(), sys.executable, t1, t1.ir)  # any interpreter works for the key
    params = {"weights": str(examples / "micro_weights.safetensors")}
    req, path, before = T._weights_request(ctx, params)
    key = T._weights_key(ctx, req, path, before)
    payload = {"format": "safetensors", "tensors": {"stem.conv.weight": {"shape": [8, 3, 3, 3], "nan": 1, "numel": 216}}}
    ResultCache(ctx.cache_dir() / "tier3").put(key, payload)
    mgr = JobManager()
    t0 = time.perf_counter()
    job = mgr.submit("p", "weights", "w", params, lambda job: pytest.fail("must not run the worker"),
                     quick=lambda job: T.weights_quick(ctx, params))
    dt = (time.perf_counter() - t0) * 1000
    assert job.status == "done" and job.cached
    assert dt < 50, f"cache hit took {dt:.1f} ms"
    assert job.result["summary"]["nonfinite_tensors"] == 1
    assert Path(job.result["path"]).name == "micro_weights.safetensors"
