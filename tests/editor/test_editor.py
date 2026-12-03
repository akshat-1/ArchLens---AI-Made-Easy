"""Edit Page round-trip invariants (spec section 7.3), checked for every operation type:

1. comments, docstrings, blank lines and untouched functions stay byte-for-byte identical;
2. re-analyzing the patched repo shows exactly the requested graph mutation;
3. invalid edits (bad dims, embed_dim % num_heads, stale base hash) are blocked before disk;
4. one-click revert restores the exact pre-edit SHA-256.
"""

from __future__ import annotations

import ast
import difflib
import shutil
import subprocess
from pathlib import Path

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1
from archlens.config import Settings
from archlens.editor import EditError
from archlens.editor.history import entries, revert_last
from archlens.editor.verifier import StaleBaseError, apply_patch, verify
from archlens.ir.patch_schema import EditPatch
from archlens.repo import repo_hash, sha256_file

pytestmark = pytest.mark.notorch

MODEL = '''\
"""A model file full of things an editor must not disturb."""

import torch
import torch.nn as nn  # the canonical alias


def helper(x):
    # an untouched helper with odd   spacing
    return x  *  2


class Block(nn.Module):
    """Docstring that must survive."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        # attention first
        self.norm = nn.LayerNorm(dim, eps=1e-6)   # trailing comment
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

        self.drop = nn.Dropout(0.1)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),  # expand
            nn.GELU(),
            nn.Linear(4 * dim, dim),  # project
        )

    def forward(self, x):
        h = self.norm(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = self.drop(x)
        x = x + self.mlp(x)
        return x


class Net(nn.Module):
    def __init__(self, dim: int = 32, depth: int = 2, heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(16, dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        x = self.embed(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)
'''

CONFIG = '''\
# experiment config (comment must survive)
model:
  dim: 32      # width
  depth: 2
  heads: 4

train:
  lr: 3.0e-4
'''

TRAIN = '''\
import yaml
from model import Net

cfg = yaml.safe_load(open("config.yaml"))
model = Net(dim=cfg["model"]["dim"], depth=cfg["model"]["depth"], heads=cfg["model"]["heads"])
'''


@pytest.fixture
def repo(tmp_path) -> Path:
    r = tmp_path / "proj"
    r.mkdir()
    (r / "model.py").write_text(MODEL, encoding="utf-8")
    (r / "config.yaml").write_text(CONFIG, encoding="utf-8")
    (r / "train.py").write_text(TRAIN, encoding="utf-8")
    return r


def _snapshot(repo: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in repo.iterdir() if p.is_file()}


def _ir(repo: Path):
    return analyze_tier1(repo).ir


def _patch(repo: Path, *ops: dict) -> EditPatch:
    return EditPatch.model_validate({"base_repo_hash": repo_hash(repo), "operations": list(ops)})


def _apply(repo: Path, *ops: dict):
    p = _patch(repo, *ops)
    res = verify(repo, p, Settings(), base_ir=_ir(repo))
    assert res.report.ok, [s for s in res.report.stages if s.status == "failed"]
    apply_patch(repo, res, p)
    return res


def _changed_lines(before: str, after: str) -> tuple[list[str], list[str]]:
    removed, added = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, before.splitlines(), after.splitlines()).get_opcodes():
        if tag != "equal":
            removed += before.splitlines()[i1:i2]
            added += after.splitlines()[j1:j2]
    return removed, added


def _assert_preserved(before: str, after: str, max_removed: int, max_added: int) -> None:
    removed, added = _changed_lines(before, after)
    assert len(removed) <= max_removed and len(added) <= max_added, (removed, added)
    # Invariant 1: every comment / docstring / blank line that was not edited survives verbatim.
    for line in before.splitlines():
        if (line.strip().startswith("#") or '"""' in line or not line.strip()) and line not in removed:
            assert line in after.splitlines()
    tb, ta = ast.parse(before), ast.parse(after)
    fb = {n.name: ast.get_source_segment(before, n) for n in tb.body if isinstance(n, ast.FunctionDef)}
    fa = {n.name: ast.get_source_segment(after, n) for n in ta.body if isinstance(n, ast.FunctionDef)}
    assert fb == fa  # untouched top-level functions identical


def _revert_and_check(repo: Path, snap: dict[str, str], h0: str) -> None:
    revert_last(repo)
    assert _snapshot(repo) == snap  # invariant 4: exact pre-edit SHA-256
    assert repo_hash(repo) == h0


# ----------------------------------------------------------------------------- value patches
def test_literal_value_patch(repo):
    before, snap, h0 = (repo / "model.py").read_text(encoding="utf-8"), _snapshot(repo), repo_hash(repo)
    _apply(repo, {"op": "UPDATE_PARAM", "node_id": "blocks.0.norm", "param": "eps", "value": 1e-5})
    after = (repo / "model.py").read_text(encoding="utf-8")
    _assert_preserved(before, after, 1, 1)
    assert "self.norm = nn.LayerNorm(dim, eps=1e-5)   # trailing comment" in after
    n = {x.id: x for x in _ir(repo).nodes}
    assert n["blocks.0.norm"].params_spec["eps"].value == 1e-5  # invariant 2
    _revert_and_check(repo, snap, h0)


def test_config_global_patch_keeps_yaml_comments(repo):
    before, snap, h0 = (repo / "config.yaml").read_text(encoding="utf-8"), _snapshot(repo), repo_hash(repo)
    _apply(repo, {"op": "UPDATE_PARAM", "node_id": "embed", "param": "out_features", "value": 64,
                  "scope": "config_global"})
    after = (repo / "config.yaml").read_text(encoding="utf-8")
    assert after == before.replace("dim: 32      # width", "dim: 64      # width")
    nodes = {x.id: x for x in _ir(repo).nodes}
    assert nodes["embed"].params_spec["out_features"].value == 64
    assert nodes["blocks.0.attn"].params_spec["embed_dim"].value == 64  # every user of the key
    assert (repo / "model.py").read_text(encoding="utf-8") == MODEL
    _revert_and_check(repo, snap, h0)


def test_detach_literal_hardcodes_one_call_site(repo):
    before = (repo / "model.py").read_text(encoding="utf-8")
    _apply(repo, {"op": "UPDATE_PARAM", "node_id": "head", "param": "out_features", "value": 7,
                  "scope": "detach_literal"})
    after = (repo / "model.py").read_text(encoding="utf-8")
    _assert_preserved(before, after, 1, 1)
    assert "self.head = nn.Linear(dim, 7)" in after
    assert (repo / "config.yaml").read_text(encoding="utf-8") == CONFIG


def test_config_value_needs_explicit_scope(repo):
    snap = _snapshot(repo)
    p = _patch(repo, {"op": "UPDATE_PARAM", "node_id": "embed", "param": "out_features", "value": 64})
    res = verify(repo, p, Settings())
    assert not res.report.ok
    assert "Update config globally" in res.report.stages[0].messages[0]
    assert _snapshot(repo) == snap


# ----------------------------------------------------------------------------- container patches
def test_sequential_insert_delete_reorder(repo):
    before, snap, h0 = (repo / "model.py").read_text(encoding="utf-8"), _snapshot(repo), repo_hash(repo)
    ir = _ir(repo)
    e = next(e for e in ir.edges if e.source == "blocks.0.mlp.0" and e.target == "blocks.0.mlp.1")
    _apply(repo, {"op": "INSERT_BLOCK_ON_EDGE", "edge_id": e.id, "block_type": "torch.nn.Dropout",
                  "params": {"p": 0.2}})
    after = (repo / "model.py").read_text(encoding="utf-8")
    _assert_preserved(before, after, 0, 1)
    assert "            nn.Linear(dim, 4 * dim),  # expand\n            nn.Dropout(p=0.2),\n" in after
    kids = sorted((n for n in _ir(repo).nodes if n.parent_group_id == "blocks.0.mlp"), key=lambda n: n.id)
    assert [k.label for k in kids] == ["Linear", "Dropout", "GELU", "Linear"]
    _revert_and_check(repo, snap, h0)

    _apply(repo, {"op": "DELETE_BLOCK", "node_id": "blocks.0.mlp.1"})
    after = (repo / "model.py").read_text(encoding="utf-8")
    _assert_preserved(before, after, 1, 0)
    assert "nn.GELU()" not in after and "# project" in after
    _revert_and_check(repo, snap, h0)

    _apply(repo, {"op": "REORDER_CONTAINER", "container_node_id": "blocks.0.mlp",
                  "child_order": ["blocks.0.mlp.1", "blocks.0.mlp.0", "blocks.0.mlp.2"]})
    kids = sorted((n for n in _ir(repo).nodes if n.parent_group_id == "blocks.0.mlp"), key=lambda n: n.id)
    assert [k.label for k in kids] == ["GELU", "Linear", "Linear"]
    _revert_and_check(repo, snap, h0)


# ----------------------------------------------------------------------------- paired patches
def test_paired_insert_and_residual(repo):
    before, snap, h0 = (repo / "model.py").read_text(encoding="utf-8"), _snapshot(repo), repo_hash(repo)
    ir = _ir(repo)
    e = next(e for e in ir.edges if e.source == "embed")
    _apply(repo, {"op": "INSERT_BLOCK_ON_EDGE", "edge_id": e.id, "block_type": "torch.nn.LayerNorm",
                  "attr_name": "embed_norm", "params": {"normalized_shape": 32}})
    after = (repo / "model.py").read_text(encoding="utf-8")
    _assert_preserved(before, after, 1, 2)
    assert "        self.embed_norm = nn.LayerNorm(normalized_shape=32)\n" in after
    nodes = {n.id: n for n in _ir(repo).nodes}
    assert "embed_norm" in nodes
    edges = {(x.source, x.target) for x in _ir(repo).edges}
    assert ("embed", "embed_norm") in edges
    _revert_and_check(repo, snap, h0)

    e = next(e for e in ir.edges if e.source == "blocks.0.norm" and e.target == "blocks.0.attn")
    _apply(repo, {"op": "INSERT_BLOCK_ON_EDGE", "edge_id": e.id, "block_type": "torch.nn.Linear",
                  "attr_name": "adapter", "params": {"in_features": 32, "out_features": 32},
                  "wrap_residual": True})
    after = (repo / "model.py").read_text(encoding="utf-8")
    assert "(h + self.adapter(h))" in after
    assert {n.id for n in _ir(repo).nodes} >= {"blocks.0.adapter"}
    _revert_and_check(repo, snap, h0)


def test_delete_with_bypass(repo):
    before, snap, h0 = (repo / "model.py").read_text(encoding="utf-8"), _snapshot(repo), repo_hash(repo)
    _apply(repo, {"op": "DELETE_BLOCK", "node_id": "blocks.0.drop"})
    after = (repo / "model.py").read_text(encoding="utf-8")
    _assert_preserved(before, after, 2, 0)
    assert "self.drop" not in after
    assert "blocks.0.drop" not in {n.id for n in _ir(repo).nodes}
    _revert_and_check(repo, snap, h0)


def test_template_goes_into_managed_region(repo):
    snap, h0 = _snapshot(repo), repo_hash(repo)
    ir = _ir(repo)
    e = next(e for e in ir.edges if e.source == "embed")
    _apply(repo, {"op": "INSERT_BLOCK_ON_EDGE", "edge_id": e.id, "block_type": "archlens.templates.SwiGLUMLP",
                  "params": {"dim": 32}})
    after = (repo / "model.py").read_text(encoding="utf-8")
    assert "# archlens:managed:start SwiGLUMLP" in after and "class SwiGLUMLP(nn.Module):" in after
    assert "self.swiglu = SwiGLUMLP(dim=32)" in after
    nodes = {n.id: n for n in _ir(repo).nodes}
    assert nodes["swiglu.w1"].editability == "managed"
    _revert_and_check(repo, snap, h0)


def test_import_is_added_when_missing(tmp_path):
    r = tmp_path / "p"
    r.mkdir()
    (r / "m.py").write_text(
        "import torch\nfrom torch.nn import Module, Linear\n\n\nclass M(Module):\n"
        "    def __init__(self):\n        super().__init__()\n        self.fc = Linear(4, 4)\n\n"
        "    def forward(self, x):\n        return self.fc(x)\n", encoding="utf-8")
    ir = _ir(r)
    e = next(e for e in ir.edges if e.target == "fc")
    _apply(r, {"op": "INSERT_BLOCK_ON_EDGE", "edge_id": e.id, "block_type": "torch.nn.LayerNorm",
               "params": {"normalized_shape": 4}})
    text = (r / "m.py").read_text(encoding="utf-8")
    assert "self.layer_norm = torch.nn.LayerNorm(normalized_shape=4)" in text
    assert "return self.fc(self.layer_norm(x))" in text


def test_crlf_and_bom_preserved(tmp_path):
    r = tmp_path / "p"
    r.mkdir()
    src = MODEL.replace("\n", "\r\n").encode("utf-8")
    (r / "model.py").write_bytes(b"\xef\xbb\xbf" + src)
    _apply(r, {"op": "UPDATE_PARAM", "node_id": "head", "param": "out_features", "value": 3,
               "scope": "detach_literal"})
    data = (r / "model.py").read_bytes()
    assert data.startswith(b"\xef\xbb\xbf")
    assert data.count(b"\r\n") == src.count(b"\r\n") and b"\n" not in data.replace(b"\r\n", b"")
    assert b"self.head = nn.Linear(dim, 3)\r\n" in data


# ----------------------------------------------------------------------------- invariant 3: blocked edits
@pytest.mark.parametrize("ops,stage,needle", [
    ([{"op": "UPDATE_PARAM", "node_id": "blocks.0.attn", "param": "num_heads", "value": 5,
       "scope": "config_global"}], "rules", "embed_dim % num_heads"),
    ([{"op": "UPDATE_PARAM", "node_id": "blocks.0.mlp.0", "param": "out_features", "value": 100,
       "scope": "detach_literal"}], "shape_check", "expects in_features=128"),
    ([{"op": "INSERT_BLOCK_ON_EDGE", "edge_id": "e_999", "block_type": "torch.nn.ReLU"}], "rules", "unknown edge"),
    ([{"op": "UPDATE_PARAM", "node_id": "blocks.0.norm", "param": "eps", "value": 1e-5}] * 1
     + [{"op": "INSERT_BLOCK_ON_EDGE", "edge_id": "e_001", "block_type": "torch.nn.Linear",
         "attr_name": "class"}], "rules", "not a valid Python identifier"),
])
def test_invalid_edits_never_touch_disk(repo, ops, stage, needle):
    snap = _snapshot(repo)
    p = _patch(repo, *ops)
    res = verify(repo, p, Settings())
    assert not res.report.ok
    failed = next(s for s in res.report.stages if s.status == "failed")
    assert failed.name == stage and any(needle in m for m in failed.messages), failed
    with pytest.raises(EditError):
        apply_patch(repo, res, p)
    assert _snapshot(repo) == snap
    assert not entries(repo)


def test_stale_base_hash_rejected(repo):
    snap = _snapshot(repo)
    p = _patch(repo, {"op": "UPDATE_PARAM", "node_id": "blocks.0.norm", "param": "eps", "value": 1e-5})
    res = verify(repo, p, Settings())
    assert res.report.ok
    (repo / "train.py").write_text(TRAIN + "# edited elsewhere\n", encoding="utf-8")  # external change
    with pytest.raises(StaleBaseError):
        apply_patch(repo, res, p)
    assert (repo / "model.py").read_text(encoding="utf-8") == MODEL
    res2 = verify(repo, p, Settings())
    assert not res2.report.ok and "changed on disk" in res2.report.stages[0].messages[0]
    assert snap["model.py"] == sha256_file(repo / "model.py")


def test_revert_refuses_when_file_changed_after_edit(repo):
    _apply(repo, {"op": "UPDATE_PARAM", "node_id": "blocks.0.norm", "param": "eps", "value": 1e-5})
    (repo / "model.py").write_text((repo / "model.py").read_text(encoding="utf-8") + "\n# later\n", encoding="utf-8")
    with pytest.raises(EditError, match="modified after the edit"):
        revert_last(repo)


def test_multi_op_transaction_composes(repo):
    snap, h0 = _snapshot(repo), repo_hash(repo)
    ir = _ir(repo)
    e = next(e for e in ir.edges if e.source == "embed")
    res = _apply(
        repo,
        {"op": "UPDATE_PARAM", "node_id": "blocks.0.norm", "param": "eps", "value": 1e-5},
        {"op": "INSERT_BLOCK_ON_EDGE", "edge_id": e.id, "block_type": "torch.nn.GELU", "attr_name": "act_in"},
        {"op": "DELETE_BLOCK", "node_id": "blocks.0.drop"},
    )
    assert len(res.report.diffs) == 1
    ids = {n.id for n in _ir(repo).nodes}
    assert "act_in" in ids and "blocks.0.drop" not in ids
    _revert_and_check(repo, snap, h0)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_dirty_warning(repo):
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    (repo / "model.py").write_text(MODEL + "\n", encoding="utf-8")
    p = _patch(repo, {"op": "UPDATE_PARAM", "node_id": "blocks.0.norm", "param": "eps", "value": 1e-5})
    res = verify(repo, p, Settings())
    assert res.report.ok and res.report.dirty_files == ["model.py"]
    assert res.report.stages[4].status == "warning"
    assert (repo / ".archlens").exists() is False or (repo / ".archlens" / ".gitignore").exists()


def test_insert_after_repeated_blocks_goes_in_outer_forward(repo):
    """The wire from the last block into the head is spliced once, in Net.forward, not in every Block."""
    before, snap, h0 = (repo / "model.py").read_text(encoding="utf-8"), _snapshot(repo), repo_hash(repo)
    ir = _ir(repo)
    e = next(e for e in ir.edges if e.target == "head" and e.source.startswith("blocks.0"))
    res = _apply(repo, {"op": "INSERT_BLOCK_ON_EDGE", "edge_id": e.id, "block_type": "torch.nn.LayerNorm",
                        "attr_name": "final_norm", "params": {"normalized_shape": 32}})
    after = (repo / "model.py").read_text(encoding="utf-8")
    _assert_preserved(before, after, 1, 2)
    assert "        return self.head(self.final_norm(x))\n" in after
    assert "x = x + self.mlp(x)\n" in after  # Block.forward untouched
    assert any("Net.forward" in m for s in res.report.stages for m in s.messages)
    nodes = {n.id: n for n in _ir(repo).nodes}
    assert "final_norm" in nodes and nodes["final_norm"].repeat_count == 1
    _revert_and_check(repo, snap, h0)


def test_static_width_needs_every_operand_known():
    """`x + gate * f(x)` with an unknown gate must not inherit a stray width from another operand."""
    from archlens.editor.shape_rules import propagate
    from archlens.ir.schema import ArchIR, Edge, Node, ParamValue

    def lin(i, o, name):
        return Node(id=name, label=name, op_type="Linear", kind="module", class_ref="torch.nn.Linear",
                    params_spec={"in_features": ParamValue(value=i, provenance="literal"),
                                 "out_features": ParamValue(value=o, provenance="literal")})

    nodes = [
        Node(id="input:x", label="x", op_type="Input", kind="input"),
        lin(8, 96, "ada"),            # chunked into 12 gates of width 8 (chunk is not in the IR)
        Node(id="mystery", label="f", op_type="External", kind="module"),
        Node(id="@mul", label="*", op_type="Mul", kind="op"),
        lin(8, 8, "out"),
    ]
    edges = [Edge(id="e1", source="input:x", target="ada"), Edge(id="e2", source="input:x", target="mystery"),
             Edge(id="e3", source="ada", target="@mul"), Edge(id="e4", source="mystery", target="@mul"),
             Edge(id="e5", source="@mul", target="out")]
    ir = ArchIR(repo_hash="sha256:x", nodes=nodes, edges=edges)
    width, issues = propagate(ir)
    assert "@mul" not in width
    assert not issues


def test_default_edit_warns_about_shadowing_yaml(tmp_path):
    from archlens.editor.cst_patcher import config_twins

    (tmp_path / "conf").mkdir()
    (tmp_path / "conf" / "model.yaml").write_text("# hydra\nmodel:\n  num_heads: 16\n  depth: 12\n", encoding="utf-8")
    (tmp_path / "other.yaml").write_text("num_heads: 8\nflag: true\n", encoding="utf-8")
    assert config_twins(tmp_path, "num_heads", 16) == ["conf/model.yaml:3"]
    assert config_twins(tmp_path, "depth", 12) == ["conf/model.yaml:4"]
    assert config_twins(tmp_path, "flag", 1) == []  # True is not 1 here
