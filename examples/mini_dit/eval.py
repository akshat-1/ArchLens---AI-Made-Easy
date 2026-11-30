"""Euler sampler for MiniDiT."""

import torch
import yaml

from model import MiniDiT


@torch.inference_mode()
def sample(model, n=8, steps=20, device="cpu"):
    x = torch.randn(n, 3, 16, 16, device=device)
    y = torch.randint(0, 10, (n,), device=device)
    for i in range(steps, 0, -1):
        t = torch.full((n,), i / steps, device=device)
        v = model(x, t, y)
        x = x - v / steps
    return x


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    model = MiniDiT(**cfg["model"])
    model.load_state_dict(torch.load("mini_dit.pt", map_location="cpu", weights_only=True))
    model.eval()
    images = sample(model)
    print(images.shape)


if __name__ == "__main__":
    main()
