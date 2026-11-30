"""Cross-check the torch-free fixture writer against real torch in the worker env (read-only)."""

import subprocess

import pytest

pytestmark = pytest.mark.torch

SCRIPT = r"""
import json, struct, sys, torch
path = sys.argv[1]
raw = open(path, "rb").read()
n = struct.unpack("<Q", raw[:8])[0]
hdr = json.loads(raw[8:8 + n]); hdr.pop("__metadata__", None)
data = raw[8 + n:]
dt = {"F32": torch.float32, "I64": torch.int64}
out = {}
for k, v in hdr.items():
    a, b = v["data_offsets"]
    out[k] = torch.frombuffer(bytearray(data[a:b]), dtype=dt[v["dtype"]]).reshape(v["shape"])
w = out["stage2.0.conv2.weight"]
dead = (w.flatten(1).norm(dim=1) == 0).nonzero().flatten().tolist()
nans = sum(int(t.isnan().sum()) for t in out.values() if t.is_floating_point())
print(json.dumps({"nans": nans, "dead": dead, "n": len(out)}))
"""


def test_micro_weights_defects_under_real_torch(torch_python, examples):
    res = subprocess.run(
        [torch_python, "-I", "-c", SCRIPT, str(examples / "micro_weights.safetensors")],
        capture_output=True, text=True, timeout=120, check=True,
    )
    import json

    data = json.loads(res.stdout.strip().splitlines()[-1])
    assert data == {"nans": 1, "dead": [3], "n": 62}
