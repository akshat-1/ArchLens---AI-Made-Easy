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
    (repo / "model.py").write_text((repo / "model.py").read_text().replace("depth: int = 4", "depth: int = 4  # edited"))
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
    assert "eps=1e-5" in (repo / "model.py").read_text()
    hist = client.get("/api/projects/mini-dit/edit/history").json()
    assert len(hist) == 1 and hist[0]["files"] == ["model.py"]
    assert (repo / ".archlens" / ".gitignore").read_text().strip().endswith("*")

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
