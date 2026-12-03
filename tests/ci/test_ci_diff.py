"""archlens ci-diff on a two-commit fixture repo: snapshot + structural Markdown checks."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from typer.testing import CliRunner

from archlens.ci_diff import MARKER, run_ci_diff, thumbnail_svg, to_json, to_markdown
from archlens.cli import app

pytestmark = [pytest.mark.notorch, pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")]
SNAP = Path(__file__).with_name("snapshots") / "mini_dit_diff.md"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.email=ci@example.com", "-c", "user.name=ci",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path, examples):
    r = tmp_path / "proj"
    shutil.copytree(examples / "mini_dit", r)
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "base")
    cfg = (r / "config.yaml").read_text(encoding="utf-8")
    (r / "config.yaml").write_text(cfg.replace("depth: 4", "depth: 6").replace("num_heads: 4", "num_heads: 8"))
    m = (r / "model.py").read_text(encoding="utf-8")
    m = m.replace("        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)\n",
                  "        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)\n"
                  "        self.out_drop = nn.Dropout(0.1)\n", 1)
    m = m.replace("        x = self.x_embedder(x) + self.pos_embed\n",
                  "        x = self.x_embedder(x) + self.pos_embed\n        print(x.mean())\n", 1)
    (r / "model.py").write_text(m)
    _git(r, "commit", "-qam", "deeper, more heads, dropout, debug print")
    return r


def _normalize(md: str) -> str:
    from archlens.version import __version__

    return re.sub(r"`[0-9a-f]{7}`", "`<sha>`", md).replace(f"ArchLens {__version__}", "ArchLens <version>")


def _check_markdown(md: str) -> None:
    """GitHub tables are well formed and <details> blocks balance."""
    assert md.startswith(MARKER) and md.count("<details>") == md.count("</details>")
    lines = md.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|(\s*:?-+:?\s*\|)+$", lines[i + 1]):
            cols = ln.count("|") - ln.count("\\|")
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                assert lines[j].count("|") - lines[j].count("\\|") == cols, lines[j]
                j += 1
            assert lines[i + 1].count("|") == cols, lines[i + 1]


def test_markdown_snapshot(repo):
    r = run_ci_diff(repo, "HEAD~1..HEAD")
    md = to_markdown(r)
    _check_markdown(md)
    got = _normalize(md)
    if not SNAP.exists():  # first run writes the snapshot; review it, then it is enforced
        SNAP.parent.mkdir(exist_ok=True)
        SNAP.write_text(got, encoding="utf-8")
    assert got == SNAP.read_text(encoding="utf-8")
    assert not _git(repo, "status", "--porcelain")  # the checkout was never touched


def test_content_json_and_thumbnail(repo):
    r = run_ci_diff(repo, "HEAD~1..HEAD")
    d = r.diff
    assert [n.id for n in d.added] == ["out_drop"]
    assert d.repeats == [("blocks.0", 4, 6)]
    heads = [c for c in d.params if c.param.endswith("num_heads") or c.param.endswith("heads")]
    assert heads and heads[0].after == 8 and heads[0].ref.startswith("config.yaml:")
    assert {x.code for x in d.lints_new} == {"FORWARD_PRINT", "UNUSED_LAYER"}
    j = to_json(r)
    json.dumps(j)
    assert j["totals"]["params"]["head"] > j["totals"]["params"]["base"]
    svg = thumbnail_svg(r)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg") and 'g[data-node-id="out_drop"] rect' in svg
    assert 'g[data-node-id="blocks.0"] rect' in svg


def test_no_change_and_worktree(repo):
    r = run_ci_diff(repo, "HEAD..HEAD")
    assert r.diff.empty and "No architecture, hyperparameter or lint changes" in to_markdown(r)
    (repo / "model.py").write_text((repo / "model.py").read_text(encoding="utf-8").replace("        print(x.mean())\n", ""))
    w = run_ci_diff(repo, "HEAD")  # single ref: compare with the working tree
    assert w.head_sha == "worktree" and [x.code for x in w.diff.lints_resolved] == ["FORWARD_PRINT"]


def test_broken_head_is_flagged(repo):
    (repo / "model.py").write_text((repo / "model.py").read_text(encoding="utf-8").replace("def forward(self, x, t, y):", "def forward(self, x, t, y)"))
    md = to_markdown(run_ci_diff(repo, "HEAD"))
    assert "could not be analyzed" in md and "SYNTAX_ERROR" in md


def test_cli_formats_and_fail_on(repo, tmp_path):
    run = CliRunner().invoke(app, ["ci-diff", "HEAD~1..HEAD", "--repo", str(repo), "--out", str(tmp_path / "c.md"),
                                   "--svg", str(tmp_path / "d.svg"), "--fail-on", "new-lints"])
    assert run.exit_code == 1, run.output
    assert (tmp_path / "c.md").read_text(encoding="utf-8").startswith(MARKER) and (tmp_path / "d.svg").exists()
    ok = CliRunner().invoke(app, ["ci-diff", "HEAD~1..HEAD", "--repo", str(repo), "--format", "json",
                                  "--fail-on", "new-errors"])
    assert ok.exit_code == 0 and json.loads(ok.stdout)["added"] == ["out_drop"]
    bad = CliRunner().invoke(app, ["ci-diff", "nope..HEAD", "--repo", str(repo)])
    assert bad.exit_code == 2 and "git rev-parse" in bad.output
