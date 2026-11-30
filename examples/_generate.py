"""Regenerate examples/micro_weights.safetensors deterministically (no torch required).

    uv run python examples/_generate.py
"""

from pathlib import Path

from archlens._fixtures import make_micro_weights

if __name__ == "__main__":
    out = make_micro_weights(Path(__file__).with_name("micro_weights.safetensors"))
    print(f"wrote {out} ({out.stat().st_size} bytes)")
