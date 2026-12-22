"""
CNN architectures for the Face Recognition project.

Phase 2 uses a small from-scratch **baseline CNN**:

* 7 convolution layers (3x3, ReLU) arranged in 4 blocks,
* a stride-2 first convolution followed by 2x2 max-pooling after each block,
* global average pooling + one linear classifier (50 Public Figures classes),
* **no** BatchNorm, Dropout, weight decay or data augmentation and **no**
  pretrained weights -- those are deliberate omissions because this model is
  the baseline that Phase 3 will try to improve.

Trainable parameter count: 595,026  (assignment limit: < 1,000,000).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import config


def _conv_relu(in_channels: int, out_channels: int, stride: int = 1) -> list:
    """A 3x3 convolution (padding 1) followed by ReLU."""
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
        nn.ReLU(inplace=True),
    ]


class BaselineCNN(nn.Module):
    """
    From-scratch CNN baseline for Public Figures classification.

    Input : 3 x 224 x 224 (normalised with mean = std = 0.5)
    Output: logits for ``num_classes`` identities
    """

    def __init__(self, num_classes: int | None = None):
        super().__init__()
        if num_classes is None:
            num_classes = config.PHASE2_NUM_CLASSES
        self.num_classes = int(num_classes)

        self.features = nn.Sequential(
            # Block 1: 224x224x3 -> 112x112x32 (stride-2 conv) -> 56x56x32 (pool)
            *_conv_relu(3, 32, stride=2),
            *_conv_relu(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 56x56x32 -> 28x28x64
            *_conv_relu(32, 64),
            *_conv_relu(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 28x28x64 -> 14x14x128
            *_conv_relu(64, 128),
            *_conv_relu(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 4: 14x14x128 -> 7x7x256
            *_conv_relu(128, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, self.num_classes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Number of (trainable) parameters in *model*."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def model_summary_text(model: nn.Module) -> str:
    """Human-readable architecture + parameter-count summary (for reports)."""
    trainable = count_parameters(model, trainable_only=True)
    total = count_parameters(model, trainable_only=False)
    lines = [
        str(model),
        "",
        f"Trainable parameters : {trainable:,}",
        f"Total parameters     : {total:,}",
    ]
    return "\n".join(lines)
