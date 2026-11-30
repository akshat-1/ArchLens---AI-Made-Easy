import math

import pytest

from archlens.analyzers.tier1_ast.lr_curves import lr_curve

pytestmark = pytest.mark.notorch


def at(curve, step):
    return dict(curve)[step]


def test_step_and_multistep():
    c, _ = lr_curve("StepLR", {"step_size": 10, "gamma": 0.5}, 1.0)
    assert at(c, 0) == 1.0 and at(c, 10) == 0.5 and at(c, 39) == 0.125
    c, _ = lr_curve("MultiStepLR", {"milestones": [5, 8], "gamma": 0.1}, 1.0)
    assert at(c, 4) == 1.0 and at(c, 5) == pytest.approx(0.1) and at(c, 8) == pytest.approx(0.01)


def test_cosine_endpoints():
    c, _ = lr_curve("CosineAnnealingLR", {"T_max": 100, "eta_min": 0.0}, 2.0)
    assert at(c, 0) == pytest.approx(2.0) and at(c, 50) == pytest.approx(1.0) and at(c, 100) == pytest.approx(0.0, abs=1e-12)


def test_onecycle_peaks_at_max_lr():
    c, _ = lr_curve("OneCycleLR", {"max_lr": 0.1, "total_steps": 1000}, 0.1)
    peak = max(c, key=lambda p: p[1])
    assert peak[1] == pytest.approx(0.1, rel=1e-3) and 280 <= peak[0] <= 310
    assert at(c, 0) == pytest.approx(0.1 / 25)


def test_hf_cosine_with_warmup_and_sampling_cap():
    c, _ = lr_curve("get_cosine_schedule_with_warmup", {"num_warmup_steps": 100, "num_training_steps": 10000}, 1e-3)
    assert len(c) <= 502
    assert at(c, 0) == 0.0 and at(c, 100) == pytest.approx(1e-3)
    assert c[-1][1] == pytest.approx(0.0, abs=1e-9)


def test_unknown_or_unresolved():
    c, note = lr_curve("LambdaLR", {}, 1.0)
    assert c is None and "not statically computable" in note
    c, note = lr_curve("StepLR", {"step_size": 3}, None)
    assert c is not None and "normalized" in note
    assert not any(math.isnan(v) for _, v in c)
