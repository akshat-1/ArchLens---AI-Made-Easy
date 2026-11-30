"""DDP training script for BuggyCNN with intentional bugs (see `# BUG:` markers)."""

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision.transforms as T
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from model import BuggyCNN

ACCUM_STEPS = 4

train_tf = T.Compose(
    [
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
    ]
)


def main():
    dist.init_process_group("nccl")
    rank = int(os.environ["LOCAL_RANK"])
    model = BuggyCNN(num_classes=10).cuda(rank)
    model = DDP(model, device_ids=[rank])  # BUG: BN_WITHOUT_SYNCBN_DDP
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)  # BUG: NORM_WEIGHT_DECAY
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    dataset = CIFAR10("data", train=True, download=True, transform=train_tf)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    for _epoch in range(10):
        for i, (images, labels) in enumerate(loader):
            images, labels = images.cuda(rank), labels.cuda(rank)
            logits, _ = model(images)
            loss = criterion(logits, labels) / ACCUM_STEPS
            loss.backward()
            if (i + 1) % ACCUM_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
            scheduler.step()  # BUG: SCHED_STEP_PER_MICROBATCH


if __name__ == "__main__":
    main()
