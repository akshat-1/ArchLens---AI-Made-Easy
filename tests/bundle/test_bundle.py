"""Portable .archlens bundles: determinism, integrity, and torch-free viewing of all four tiers."""

from __future__ import annotations

import importlib.util
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from archlens.analyzers.tier1_ast.analyze import analyze_tier1
from archlens.bundle import BundleError, read_bundle, scrub_paths, snapshot_sources, write_bundle
from archlens.server import AppState, add_bundle, create_app

pytestmark = pytest.mark.notorch


def test_view_loads_every_tier_without_torch_or_repo(examples, tmp_path):
    """Exit gate: the shipped 4-tier report opens with no repo and no torch installed."""
    assert importlib.util.find_spec("torch") is None
    bundle = tmp_path / "report.archlens"
    bundle.write_bytes((examples / "mini_dit.archlens").read_bytes())  # no repo next to it
    state = AppState({}, read_only=True)
    p = add_bundle(state, bundle, tmp_path / "x")
    c = TestClient(create_app(state))
    ir = c.get(f"/api/projects/{p.id}/ir").json()
    assert ir["active_tiers"] == [1, 2, 3, 4]
    nodes = {n["id"]: n for n in ir["nodes"]}
    lin = nodes["blocks.0.mlp.0"]
    assert lin["tier2_metrics"]["param_count"] and lin["tier3_weights"]["l2_norm"] and lin["tier4_profile"]["fwd_ms"]
    w = c.get(f"/api/projects/{p.id}/results/weights").json()
    assert w["summary"]["dead_unit_tensors"] == 1 and "def remap_state_dict" in w["remap"]["code"]
    prof = c.get(f"/api/projects/{p.id}/results/profile").json()
    assert set(prof["payload"]["tasks"]) == {"profile", "batch", "stress", "quant", "compile", "erf"}
    src = c.get(f"/api/projects/{p.id}/source", params={"file": "model.py", "line": 100}).json()
    assert src["lines"]  # click-to-source from the snapshot
    assert c.get(f"/api/projects/{p.id}/roofline", params={"hardware": "a100"}).status_code == 200
    svg = c.post(f"/api/projects/{p.id}/export", json={"format": "svg"})
    assert svg.status_code == 200 and b"<svg" in svg.content  # Paper Studio works on a report too
    meta = c.get("/api/meta").json()["projects"][0]
    assert meta["bundle"]["tiers"] == [1, 2, 3, 4] and meta["root"] is None
    # frozen and read-only: no re-analysis, edits, jobs or layout writes
    assert c.post(f"/api/projects/{p.id}/reanalyze").json()["repo_hash"] == ir["repo_hash"]
    assert c.post(f"/api/projects/{p.id}/jobs", json={"kind": "profile", "params": {}}).status_code == 403
    assert c.put(f"/api/projects/{p.id}/layout-overrides", json={"version": 1, "labels": {}, "hidden": [],
                                                                  "settings": {}}).status_code == 403


def _write(examples, out, results=None):
    repo = examples / "mini_dit"
    ir = analyze_tier1(repo).ir
    return write_bundle(out, ir, results or {}, snapshot_sources(repo, ir), "mini_dit", repo=repo)


def test_deterministic_and_complete(examples, tmp_path):
    a, b = _write(examples, tmp_path / "a.archlens"), _write(examples, tmp_path / "b.archlens")
    assert a.read_bytes() == b.read_bytes()
    with zipfile.ZipFile(a) as z:
        names = z.namelist()
        assert names[0] == "manifest.json" and names[1:] == sorted(names[1:])
        assert {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    bd = read_bundle(a)
    assert {"model.py", "train.py", "config.yaml"} <= set(bd.sources)
    assert bd.manifest["tiers"] == [1] and bd.manifest["model"]["class"] == "MiniDiT"


def test_integrity_and_version_checks(examples, tmp_path):
    good = _write(examples, tmp_path / "g.archlens")
    with zipfile.ZipFile(good) as z:
        items = {n: z.read(n) for n in z.namelist()}
    bad = tmp_path / "bad.archlens"
    with zipfile.ZipFile(bad, "w") as z:
        for n, data in items.items():
            z.writestr(n, data.replace(b"MiniDiT", b"MaxiDiT") if n == "ir.json" else data)
    with pytest.raises(BundleError, match="corrupted"):
        read_bundle(bad)
    newer = tmp_path / "newer.archlens"
    m = json.loads(items["manifest.json"])
    m["bundle_version"] = 99
    with zipfile.ZipFile(newer, "w") as z:
        for n, data in items.items():
            z.writestr(n, json.dumps(m) if n == "manifest.json" else data)
    with pytest.raises(BundleError, match="newer ArchLens"):
        read_bundle(newer)
    (tmp_path / "nope.archlens").write_text("hello")
    with pytest.raises(BundleError, match="not an ArchLens bundle"):
        read_bundle(tmp_path / "nope.archlens")


def test_extraction_never_escapes(examples, tmp_path):
    from archlens.bundle import Bundle, extract_sources

    b = read_bundle(_write(examples, tmp_path / "g.archlens"))
    evil = Bundle(b.manifest, b.ir, {}, {"../../outside.py": b"x", "ok/model.py": b"y"})
    root = extract_sources(evil, tmp_path / "ex")
    assert (root / "ok" / "model.py").exists() and not (tmp_path / "outside.py").exists()


def test_paths_are_scrubbed(tmp_path):
    from pathlib import Path

    repo = tmp_path / "repo"
    home = str(Path.home())
    doc = {"a": str(repo / "pkg" / "m.py"), "b": f"{home}/ckpt/w.pt", "c": "/opt/data/x.bin",
           "msg": f"failed at {repo}/pkg/m.py:12 while reading {home}/ckpt/w.pt"}
    out = scrub_paths(doc, repo)
    assert out["a"] == "pkg/m.py" and out["b"] == "~/ckpt/w.pt" and out["c"] == "x.bin"
    assert str(tmp_path) not in json.dumps(out) and home not in json.dumps(out)
