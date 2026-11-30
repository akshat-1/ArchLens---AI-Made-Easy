import hashlib

import pytest

from archlens._fixtures import buggy_cnn_state, make_micro_weights
from archlens.analyzers.tier1_ast.safetensors_header import read_header

pytestmark = pytest.mark.notorch


def test_micro_weights_is_small_and_deterministic(examples, tmp_path):
    committed = examples / "micro_weights.safetensors"
    assert committed.stat().st_size < 200 * 1024
    fresh = make_micro_weights(tmp_path / "w.safetensors")
    assert hashlib.sha256(fresh.read_bytes()).hexdigest() == hashlib.sha256(committed.read_bytes()).hexdigest()


def test_header_matches_buggy_cnn_keys(examples):
    tensors, meta = read_header(examples / "micro_weights.safetensors")
    assert meta["archlens_fixture"] == "buggy_cnn"
    assert tensors["stem.conv.weight"].shape == (8, 3, 3, 3)
    assert tensors["stage2.0.conv2.weight"].shape == (16, 16, 3, 3)
    assert tensors["stem.bn.num_batches_tracked"].dtype == "I64"
    assert "aux_heads.0.weight" not in tensors  # unregistered plain list never reaches state_dict


def test_fixture_defects():
    state = buggy_cnn_state()
    vals = state["stem.conv.weight"][2]
    assert sum(1 for v in vals if v != v) == 1
    _, shape, w = state["stage2.0.conv2.weight"]
    per = shape[1] * shape[2] * shape[3]
    assert all(v == 0.0 for v in w[3 * per:4 * per])
    assert any(v != 0.0 for v in w[2 * per:3 * per])
