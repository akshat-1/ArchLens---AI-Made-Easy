"""BuggyCNN: a small CIFAR CNN with intentional bugs for ArchLens' linter.

Every intentional bug is marked with a `# BUG: <CODE>` comment on the line ArchLens reports.
"""

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.act = nn.ReLU(inplace=True)
        self.conv1 = ConvBNAct(ch, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        identity = x
        x = self.act(x)  # BUG: INPLACE_ON_RESIDUAL
        x = self.bn2(self.conv2(self.conv1(x)))
        return x + identity


class Head(nn.Module):
    def __init__(self, ch, num_classes):  # BUG: MISSING_SUPER_INIT
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(ch, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(x), 1))


class BuggyCNN(nn.Module):
    def __init__(self, num_classes=10, width=8):
        super().__init__()
        self.stem = ConvBNAct(3, width)
        self.stage1 = nn.Sequential(ResBlock(width), ResBlock(width))
        self.down = ConvBNAct(width, width * 2, stride=2)
        self.stage2 = nn.Sequential(*[ResBlock(width * 2) for _ in range(2)])
        self.aux_heads = [nn.Linear(width * 2, num_classes) for _ in range(2)]  # BUG: PLAIN_CONTAINER_MODULES
        self.dropout = nn.Dropout(0.2)  # BUG: UNUSED_LAYER
        self.head = Head(width * 2, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        if x.mean() > 0:  # BUG: DATA_DEPENDENT_BRANCH
            x = x * 0.5
        x = self.down(x)
        x = self.stage2(x)
        print(x)  # BUG: FORWARD_PRINT
        scale = x.abs().max().item()  # BUG: FORWARD_HOST_SYNC
        logits = self.head(x / scale)
        aux = [h(x.mean((2, 3))) for h in self.aux_heads]
        return logits, aux
