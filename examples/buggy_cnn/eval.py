"""Evaluation script for BuggyCNN with intentional train/eval drift (see `# BUG:` markers)."""

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from model import BuggyCNN

eval_tf = T.Compose(
    [
        T.ToTensor(),
        T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),  # BUG: PREPROC_DRIFT
    ]
)


def main():
    model = BuggyCNN(num_classes=10)
    model.load_state_dict(torch.load("buggy_cnn.pt", map_location="cpu", weights_only=True))
    loader = DataLoader(CIFAR10("data", train=False, transform=eval_tf), batch_size=256)
    correct = total = 0
    for images, labels in loader:
        logits, _ = model(images)  # BUG: MISSING_EVAL_MODE, MISSING_NO_GRAD
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.numel()
    print(f"accuracy: {correct / total:.3f}")


if __name__ == "__main__":
    main()
