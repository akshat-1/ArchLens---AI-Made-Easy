import shutil

import pytest
from fastapi.testclient import TestClient

from archlens.server import create_app, make_state

pytestmark = pytest.mark.notorch


@pytest.fixture
def repo(tmp_path, examples):
    dst = tmp_path / "mini_dit"
    shutil.copytree(examples / "mini_dit", dst)
    return dst


@pytest.fixture
def client(repo, examples):
    state = make_state([repo, examples / "buggy_cnn"], tier="1")
    return TestClient(create_app(state))


def test_meta_and_projects(client):
    m = client.get("/api/meta").json()
    assert [p["id"] for p in m["projects"]] == ["mini-dit", "buggy-cnn"]
    assert m["read_only"] is False


def test_ir_and_reanalyze(client, repo):
    ir = client.get("/api/projects/mini-dit/ir").json()
    assert ir["model_meta"]["class_name"] == "MiniDiT"
    (repo / "model.py").write_text((repo / "model.py").read_text(encoding="utf-8").replace("depth: int = 4", "depth: int = 4  # edited"))
    ir2 = client.post("/api/projects/mini-dit/reanalyze").json()
    assert ir2["repo_hash"] != ir["repo_hash"]
    assert client.get("/api/projects/nope/ir").status_code == 404


def test_source_returns_enclosing_function_and_is_sandboxed(client):
    r = client.get("/api/projects/mini-dit/source", params={"file": "model.py", "line": 51}).json()
    assert r["lines"][0].lstrip().startswith("def __init__") and r["start"] <= 51 <= r["end"]
    assert "MultiheadAttention" in r["lines"][51 - r["start"]]
    assert client.get("/api/projects/mini-dit/source", params={"file": "../../etc/passwd", "line": 1}).status_code == 403
    assert client.get("/api/projects/mini-dit/source", params={"file": "nope.py", "line": 1}).status_code == 404


@pytest.mark.parametrize(("fmt", "ctype", "magic"), [
    ("svg", "image/svg+xml", b"<?xml"), ("pdf", "application/pdf", b"%PDF"), ("tex", "application/x-tex", b"% Generated"),
])
def test_export_formats(client, fmt, ctype, magic):
    r = client.post("/api/projects/mini-dit/export", json={"format": fmt, "level": "module", "theme": "grayscale"})
    assert r.status_code == 200 and r.headers["content-type"].startswith(ctype)
    assert r.content.startswith(magic)


def test_export_rejects_bad_settings(client):
    assert client.post("/api/projects/mini-dit/export", json={"level": "galaxy"}).status_code == 422


def test_layout_overrides_affect_export(client, repo):
    ov = {"version": 1, "labels": {"blocks.0": "Fancy Block"}, "hidden": [], "settings": {}}
    assert client.put("/api/projects/mini-dit/layout-overrides", json=ov).status_code == 200
    assert (repo / ".archlens.layout.json").is_file()
    assert client.get("/api/projects/mini-dit/layout-overrides").json()["labels"] == {"blocks.0": "Fancy Block"}
    svg = client.post("/api/projects/mini-dit/export", json={"format": "svg"}).text
    assert "Fancy Block" in svg


def test_read_only_blocks_writes(examples):
    c = TestClient(create_app(make_state([examples / "mini_dit"], read_only=True)))
    r = c.put("/api/projects/mini-dit/layout-overrides", json={"version": 1, "labels": {}, "hidden": [], "settings": {}})
    assert r.status_code == 403


def test_git_endpoint(client, repo):
    assert client.get("/api/projects/mini-dit/git").json() == {"is_repo": False}


def test_spa_fallback(client):
    r = client.get("/some/deep/link")
    assert r.status_code == 200 and "<html" in r.text.lower()
    assert client.get("/api/unknown").status_code == 404


# ----------------------------------------------------------------------------- edit page API
def test_edit_verify_apply_history_revert(client, repo):
    from archlens.repo import sha256_file

    ir = client.get("/api/projects/mini-dit/ir").json()
    before = sha256_file(repo / "model.py")
    patch = {"base_repo_hash": ir["repo_hash"],
             "operations": [{"op": "UPDATE_PARAM", "node_id": "blocks.0.norm1", "param": "eps", "value": 1e-5}]}
    quick = client.post("/api/projects/mini-dit/edit/verify", params={"quick": True}, json=patch).json()
    assert quick["report"]["ok"] and quick["ir"]["nodes"]
    assert "eps=1e-5" in quick["report"]["diffs"][0]["unified_diff"]
    assert sha256_file(repo / "model.py") == before  # verify never writes

    r = client.post("/api/projects/mini-dit/edit/apply", json=patch)
    assert r.status_code == 200 and r.json()["applied"]
    assert "eps=1e-5" in (repo / "model.py").read_text(encoding="utf-8")
    hist = client.get("/api/projects/mini-dit/edit/history").json()
    assert len(hist) == 1 and hist[0]["files"] == ["model.py"]
    assert (repo / ".archlens" / ".gitignore").read_text(encoding="utf-8").strip().endswith("*")

    # Re-applying the same (now stale) patch is rejected.
    r2 = client.post("/api/projects/mini-dit/edit/apply", json=patch)
    assert r2.status_code == 422 and "changed on disk" in r2.json()["report"]["stages"][0]["messages"][0]

    rv = client.post("/api/projects/mini-dit/edit/revert").json()
    assert rv["files"] == ["model.py"] and sha256_file(repo / "model.py") == before
    assert client.post("/api/projects/mini-dit/edit/revert").status_code == 404


def test_edit_rejects_invalid_and_reports_shape_issues(client, repo):
    ir = client.get("/api/projects/mini-dit/ir").json()
    patch = {"base_repo_hash": ir["repo_hash"], "operations": [
        {"op": "UPDATE_PARAM", "node_id": "t_embedder.mlp.0", "param": "out_features", "value": 48,
         "scope": "detach_literal"}]}
    res = client.post("/api/projects/mini-dit/edit/verify", params={"quick": True}, json=patch).json()
    assert not res["report"]["ok"]
    assert res["shape_issues"] and res["shape_issues"][0]["node_id"] == "t_embedder.mlp.2"
    r = client.post("/api/projects/mini-dit/edit/apply", json=patch)
    assert r.status_code == 422 and not r.json()["applied"]


def test_palette_and_roofline_need_tier2(client):
    pal = client.get("/api/projects/mini-dit/edit/palette").json()
    assert {"primitives", "templates", "routing", "repo"} <= set(pal)
    assert any(t["type"] == "archlens.templates.SwiGLUMLP" for t in pal["templates"])
    assert {r["label"] for r in pal["repo"]} >= {"DiTBlock", "PatchEmbed"}
    assert client.get("/api/projects/mini-dit/roofline").status_code == 409


def test_read_only_blocks_edits(examples):
    c = TestClient(create_app(make_state([examples / "mini_dit"], tier="1", read_only=True)))
    ir = c.get("/api/projects/mini-dit/ir").json()
    patch = {"base_repo_hash": ir["repo_hash"],
             "operations": [{"op": "UPDATE_PARAM", "node_id": "blocks.0.norm1", "param": "eps", "value": 1e-5}]}
    assert c.post("/api/projects/mini-dit/edit/verify", params={"quick": True}, json=patch).json()["report"]["ok"]
    assert c.post("/api/projects/mini-dit/edit/apply", json=patch).status_code == 403
    assert c.post("/api/projects/mini-dit/edit/revert").status_code == 403
    assert not (examples / "mini_dit" / ".archlens").exists()


def test_project_adopt_keeps_worker_python(repo):
    from types import SimpleNamespace

    p = next(iter(make_state([repo], tier="1").projects.values()))
    p.adopt(SimpleNamespace(ir="IR", banners=[], effective_tier=2, worker_python="/x/python"))
    assert (p.ir, p.effective_tier, p.worker_python) == ("IR", 2, "/x/python")


# ----------------------------------------------------------------------------- open model
def _pkg_repo(root):
    (root / "pkg" / "sub").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "sub" / "__init__.py").write_text("")
    (root / "pkg" / "sub" / "net.py").write_text('''\
import torch.nn as nn


class Out:
    """Not a module."""


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)

    def forward(self, x):
        return self.fc(x)


class Net(nn.Module):
    """The top model."""

    def __init__(self):
        super().__init__()
        self.a = Block()
        self.b = Block()

    def forward(self, x):
        return self.b(self.a(x))
''')
    return root / "pkg" / "sub" / "net.py"


def test_open_model_browse_inspect_and_add(client, tmp_path):
    f = _pkg_repo(tmp_path / "other")
    ls = client.get("/api/fs/browse", params={"path": str(f.parent)}).json()
    assert {e["name"] for e in ls["entries"]} == {"__init__.py", "net.py"} and ls["parent"]
    info = client.get("/api/fs/model-file", params={"path": str(f)}).json()
    assert info["root"] == str((tmp_path / "other").resolve()) and info["rel"] == "pkg/sub/net.py"
    assert info["suggested"] == "Net"
    assert {c["name"]: c["is_module"] for c in info["classes"]} == {"Out": False, "Block": True, "Net": True}
    r = client.post("/api/projects", json={"path": str(f), "tier": "1"}).json()
    assert r["existing"] is False and r["name"] == "Net · other"
    assert client.post("/api/projects", json={"path": str(f), "tier": "1"}).json()["existing"] is True
    ir = client.get(f"/api/projects/{r['id']}/ir").json()
    assert ir["model_meta"]["class_name"] == "Net" and ir["model_meta"]["file_path"] == "pkg/sub/net.py"
    meta = client.get("/api/meta").json()
    assert any(p["id"] == r["id"] and p["entry"] == "pkg/sub/net.py:Net" for p in meta["projects"])
    # choosing another class works; bad input is a 400, not a crash
    blk = client.post("/api/projects", json={"path": str(f), "class_name": "Block", "tier": "1"}).json()
    assert client.get(f"/api/projects/{blk['id']}/ir").json()["model_meta"]["class_name"] == "Block"
    assert client.post("/api/projects", json={"path": str(f), "class_name": "Nope"}).status_code == 400
    assert client.get("/api/fs/model-file", params={"path": str(tmp_path / "missing.py")}).status_code == 400
    assert client.get("/api/fs/browse", params={"path": str(tmp_path / "nope")}).status_code == 400


def test_open_model_disabled_when_read_only(examples, tmp_path):
    c = TestClient(create_app(make_state([examples / "mini_dit"], tier="1", read_only=True)))
    assert c.get("/api/fs/browse").status_code == 403
    assert c.post("/api/projects", json={"path": str(tmp_path)}).status_code == 403


# ----------------------------------------------------------------------------- jobs (Tier 3 / 4)
@pytest.fixture
def cnn_client(tmp_path, examples, monkeypatch):
    import shutil as _sh

    monkeypatch.setenv("ARCHLENS_CACHE_DIR", str(tmp_path / "cache"))
    repo = tmp_path / "buggy_cnn"
    _sh.copytree(examples / "buggy_cnn", repo)
    _sh.copy(examples / "micro_weights.safetensors", repo / "ckpt.safetensors")
    state = make_state([repo], tier="1")  # no torch env: the weights job uses the header-only path
    return TestClient(create_app(state)), state


def test_weights_job_lite_remap_and_sse(cnn_client):
    import json as _json

    c, state = cnn_client
    j = c.post("/api/projects/buggy-cnn/jobs", json={"kind": "weights", "params": {"weights": "ckpt.safetensors"}})
    assert j.status_code == 200, j.text
    jid = j.json()["id"]
    state.job_manager().wait(jid, 30)
    job = c.get(f"/api/jobs/{jid}").json()
    assert job["status"] == "done" and job["summary"]["keys_exact"] == 62 and job["summary"]["lite"]
    with c.stream("GET", f"/api/jobs/{jid}/events") as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        evs = [_json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert evs[-1]["event"] == "done" and evs[-1]["status"] == "done"
    res = c.get("/api/projects/buggy-cnn/results/weights").json()
    assert res["remap"]["counts"]["exact"] == 62 and "def remap_state_dict" in res["remap"]["code"]
    ir = c.get("/api/projects/buggy-cnn/ir").json()
    assert 3 in ir["active_tiers"]
    assert next(n for n in ir["nodes"] if n["id"] == "stem.conv")["tier3_weights"]["match_status"] == "exact"
    assert [x["id"] for x in c.get("/api/jobs", params={"project": "buggy-cnn"}).json()] == [jid]


def test_job_validation_and_errors(cnn_client, examples):
    c, _ = cnn_client
    bad = c.post("/api/projects/buggy-cnn/jobs", json={"kind": "weights", "params": {"weights": "nope.pt"}})
    assert bad.status_code == 400 and "not found" in bad.json()["detail"]
    prof = c.post("/api/projects/buggy-cnn/jobs", json={"kind": "profile", "params": {"tasks": ["profile"]}})
    assert prof.status_code == 400 and "input" in prof.json()["detail"]
    r = c.get("/api/projects/buggy-cnn/results/profile")
    assert r.status_code == 200 and r.json() is None  # "no results yet" is not an error
    assert c.get("/api/projects/buggy-cnn/quant-keep-list").status_code == 404
    assert c.post("/api/jobs/job-9999/cancel").status_code == 404
    assert c.get("/api/fs/browse", params={"path": str(examples), "kind": "weights"}).json()["entries"][-1]["name"] \
        == "micro_weights.safetensors"
    ro = TestClient(create_app(make_state([examples / "mini_dit"], tier="1", read_only=True)))
    assert ro.post("/api/projects/mini-dit/jobs", json={"kind": "weights", "params": {}}).status_code == 403
