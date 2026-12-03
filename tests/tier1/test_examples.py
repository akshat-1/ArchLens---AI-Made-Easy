"""Exit gate: every intentional bug in examples/buggy_cnn is detected; mini_dit is clean."""

import re
from pathlib import Path

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1

pytestmark = pytest.mark.notorch
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
BUG_RE = re.compile(r"#\s*BUG:\s*([A-Z0-9_,\s]+)$")


def _markers() -> list[tuple[str, int, str]]:
    out = []
    for py in sorted((EXAMPLES / "buggy_cnn").glob("*.py")):
        for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            m = BUG_RE.search(line)
            if m:
                for code in m.group(1).split(","):
                    out.append((py.name, i, code.strip()))
    return out


MARKERS = _markers()


@pytest.fixture(scope="module")
def buggy():
    return analyze_tier1(EXAMPLES / "buggy_cnn").ir


@pytest.fixture(scope="module")
def mini():
    return analyze_tier1(EXAMPLES / "mini_dit").ir


def test_marker_inventory_covers_all_lint_families():
    codes = {c for _, _, c in MARKERS}
    assert codes >= {
        "UNUSED_LAYER", "MISSING_SUPER_INIT", "PLAIN_CONTAINER_MODULES", "INPLACE_ON_RESIDUAL",
        "NORM_WEIGHT_DECAY", "MISSING_EVAL_MODE", "MISSING_NO_GRAD", "PREPROC_DRIFT",
        "SCHED_STEP_PER_MICROBATCH", "BN_WITHOUT_SYNCBN_DDP", "FORWARD_HOST_SYNC", "FORWARD_PRINT",
        "DATA_DEPENDENT_BRANCH",
    }


@pytest.mark.parametrize(("file", "line", "code"), MARKERS, ids=[f"{c}@{f}:{ln}" for f, ln, c in MARKERS])
def test_each_intentional_bug_is_reported_at_its_line(buggy, file, line, code):
    found = {(d.file, d.line, d.code) for d in buggy.diagnostics}
    assert (file, line, code) in found, sorted(found)


def test_no_unexpected_diagnostics(buggy):
    expected = {(f, ln, c) for f, ln, c in MARKERS}
    extra = [(d.file, d.line, d.code) for d in buggy.diagnostics if (d.file, d.line, d.code) not in expected]
    assert not extra


def test_mini_dit_is_clean(mini):
    assert [d for d in mini.diagnostics if d.severity in ("warning", "error")] == []


def test_mini_dit_graph(mini):
    nodes = {n.id: n for n in mini.nodes}
    assert mini.model_meta.class_name == "MiniDiT"
    assert mini.model_meta.total_params == 84912
    blk = nodes["blocks.0"]
    assert blk.repeat_count == 4 and blk.parent_group_id == "blocks"
    attn = nodes["blocks.0.attn"]
    assert attn.op_type == "Attention" and attn.repeat_count == 4
    assert attn.params_spec["embed_dim"].value == 32
    assert attn.params_spec["embed_dim"].provenance == "config"
    assert attn.params_spec["embed_dim"].ref == "config.yaml:6"
    assert attn.params_spec["embed_dim"].config_key == "model.hidden_size"
    assert attn.source_init.file == "model.py" and attn.source_forward is not None
    skips = [e for e in mini.edges if e.kind == "skip"]
    assert len(skips) == 2  # two residual adds in DiTBlock (collapsed x4)
    assert nodes["pos_embed"].kind == "param"
    assert {"input:x", "input:t", "input:y", "output"} <= set(nodes)


def test_mini_dit_graph_is_acyclic(mini):
    adj: dict[str, list[str]] = {}
    for e in mini.edges:
        adj.setdefault(e.source, []).append(e.target)
    state: dict[str, int] = {}

    def dfs(u: str) -> None:
        state[u] = 1
        for v in adj.get(u, []):
            assert state.get(v) != 1, f"cycle via {u}->{v}"
            if v not in state:
                dfs(v)
        state[u] = 2

    for n in list(adj):
        if n not in state:
            dfs(n)


def test_mini_dit_recipe(mini):
    rec = mini.training_recipe
    (opt,) = rec.optimizers
    assert opt.name == "AdamW"
    assert opt.args["lr"].value == pytest.approx(3e-4) and opt.args["lr"].ref == "config.yaml:13"
    assert [g.overrides["weight_decay"].value for g in opt.param_groups] == [0.05, 0.0]
    assert opt.param_groups[0].filter_expr == "p.ndim >= 2"
    (sched,) = rec.schedulers
    assert sched.name == "SequentialLR" and sched.curve
    lrs = dict(sched.curve)
    assert lrs[0] == pytest.approx(3e-6)
    assert max(lr for _, lr in sched.curve) == pytest.approx(3e-4, rel=1e-3)
    names = [loss.name for loss in rec.losses]
    assert "F.mse_loss" in names and "composite" in names
    comp = next(loss for loss in rec.losses if loss.name == "composite")
    assert [(t.weight.value, t.term) for t in comp.terms] == [(1.0, "loss_flow"), (0.01, "loss_reg")]
    assert rec.amp_config.enabled and rec.amp_config.dtype == "bfloat16"
    assert rec.grad_clip.value.value == 1.0 and rec.grad_clip.value.provenance == "config"


def test_buggy_cnn_structure(buggy):
    nodes = {n.id: n for n in buggy.nodes}
    assert nodes["aux_heads"].editability == "params_only"  # unregistered plain list
    assert nodes["stage2.0"].repeat_count == 2
    assert nodes["stem.act"].params_spec["inplace"].value is True
    assert buggy.model_meta.class_name == "BuggyCNN"


def test_repo_hash_is_stable_and_content_sensitive(tmp_path, examples):
    import shutil

    from archlens.repo import repo_hash

    a = repo_hash(examples / "mini_dit")
    assert a == repo_hash(examples / "mini_dit")
    shutil.copytree(examples / "mini_dit", tmp_path / "m")
    assert repo_hash(tmp_path / "m") == a
    (tmp_path / "m" / "model.py").write_text((tmp_path / "m" / "model.py").read_text(encoding="utf-8") + "\n# touched\n")
    assert repo_hash(tmp_path / "m") != a
