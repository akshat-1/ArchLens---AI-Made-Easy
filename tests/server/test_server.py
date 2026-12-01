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
