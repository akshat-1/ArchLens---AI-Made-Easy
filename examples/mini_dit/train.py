"""Toy rectified-flow training loop for MiniDiT (parsed statically by ArchLens; never run in tests)."""

import argparse

import torch
import torch.nn.functional as F
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from model import MiniDiT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MiniDiT(**cfg["model"]).to(device)
    tcfg = cfg["train"]

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": tcfg["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tcfg["lr"],
        betas=(0.9, 0.95),
    )
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=tcfg["warmup_steps"])
    cosine = CosineAnnealingLR(optimizer, T_max=tcfg["total_steps"] - tcfg["warmup_steps"])
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[tcfg["warmup_steps"]])

    model.train()
    for _step in range(tcfg["total_steps"]):
        x0 = torch.randn(tcfg["batch_size"], 3, 16, 16, device=device)
        y = torch.randint(0, 10, (tcfg["batch_size"],), device=device)
        t = torch.rand(tcfg["batch_size"], device=device)
        noise = torch.randn_like(x0)
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * noise
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(xt, t, y)
            loss_flow = F.mse_loss(pred, noise - x0)
            loss_reg = pred.pow(2).mean()
            loss = 1.0 * loss_flow + 0.01 * loss_reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()
        scheduler.step()


if __name__ == "__main__":
    main()
