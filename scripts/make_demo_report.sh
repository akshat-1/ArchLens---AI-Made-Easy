#!/usr/bin/env bash
# Regenerate examples/mini_dit.archlens: a 4-tier report of the example model, so `archlens demo`
# shows weight-health and profiling heatmaps on machines without torch or a GPU.
# Needs a Python with torch: WORKER=/path/to/python scripts/make_demo_report.sh
set -euo pipefail
WORKER="${WORKER:?set WORKER to a python interpreter that has torch}"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cp -r examples/mini_dit "$tmp/mini_dit"
printf '[environment]\npython_path = "%s"\n' "$WORKER" > "$tmp/mini_dit/.archlens.toml"
"$WORKER" -B - "$tmp" <<'PY'
import sys, torch
root = sys.argv[1]
sys.path.insert(0, f"{root}/mini_dit")
import model as M
torch.manual_seed(0)
m = M.MiniDiT()
torch.save(m.state_dict(), f"{root}/step0.pt")
with torch.no_grad():
    for p in m.parameters():
        p.add_(torch.randn_like(p) * 0.02)
    dict(m.named_parameters())["blocks.2.mlp.0.weight"][7].zero_()  # one dead unit to find
torch.save(m.state_dict(), f"{root}/step1000.pt")
PY
ARCHLENS_CACHE_DIR="$tmp/cache" uv run archlens analyze "$tmp/mini_dit" --tier 4 \
  --weights "$tmp/step1000.pt" --weights-before "$tmp/step0.pt" -o examples/mini_dit.archlens
