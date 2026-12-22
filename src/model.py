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


def model_summary_text(model: nn.Module,
                       input_size: tuple = (1, 3, 224, 224)) -> str:
    """
    Human-readable architecture table + parameter-count breakdown (for reports).

    Runs one dummy forward pass to record each leaf layer's output shape, and
    reports every layer's parameter count plus totals split into convolution /
    classifier weights and biases.
    """
    trainable = count_parameters(model, trainable_only=True)
    total = count_parameters(model, trainable_only=False)

    # ---- per-layer table (in execution order) ---------------------------
    rows: list[tuple[str, str, str, int]] = []
    handles = []

    def _make_hook(layer_name):
        def _hook(module, inputs, output):
            if isinstance(output, (tuple, list)):
                output = output[0]
            shape = "x".join(str(d) for d in output.shape[1:])
            params = sum(p.numel() for p in module.parameters(recurse=False))
            rows.append((layer_name, type(module).__name__, shape, params))
        return _hook

    for name, module in model.named_modules():
        if name and not any(True for _ in module.children()):
            handles.append(module.register_forward_hook(_make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            model(torch.zeros(input_size, device=device))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    # ---- parameter breakdown: weights vs biases, conv vs classifier -----
    buckets = {
        "Convolution layers (Conv2d)": {"count": 0, "weights": 0, "biases": 0},
        "Classifier (Linear)": {"count": 0, "weights": 0, "biases": 0},
    }
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            key = "Convolution layers (Conv2d)"
        elif isinstance(module, nn.Linear):
            key = "Classifier (Linear)"
        else:
            continue
        bucket = buckets[key]
        bucket["count"] += 1
        if module.weight is not None:
            bucket["weights"] += module.weight.numel()
        if module.bias is not None:
            bucket["biases"] += module.bias.numel()

    name_w = max([10] + [len(r[0]) for r in rows])
    type_w = max([4] + [len(r[1]) for r in rows])
    shape_w = max([12] + [len(r[2]) for r in rows])
    param_w = max([10] + [len(f"{r[3]:,}") for r in rows])
    line_w = name_w + 1 + type_w + 1 + shape_w + 1 + param_w

    lines = [
        f"{'Layer':<{name_w}} {'Type':<{type_w}} {'Output shape':>{shape_w}} {'Params':>{param_w}}",
        "-" * line_w,
        f"{'input':<{name_w}} {'-':<{type_w}} {'x'.join(str(d) for d in input_size[1:]):>{shape_w}} {0:>{param_w},}",
    ]
    for layer_name, type_name, shape, params in rows:
        lines.append(
            f"{layer_name:<{name_w}} {type_name:<{type_w}} {shape:>{shape_w}} {params:>{param_w},}"
        )
    lines.append("-" * line_w)

    # ---- summary ---------------------------------------------------------
    total_w = total_b = 0
    bd_w = 29 + 1 + 6 + 1 + 10 + 1 + 8 + 1 + 10
    lines.append("")
    lines.append("Parameter breakdown")
    lines.append("-" * bd_w)
    lines.append(f"{'Component':<29} {'Layers':>6} {'Weights':>10} {'Biases':>8} {'Total':>10}")
    lines.append("-" * bd_w)
    for key, bucket in buckets.items():
        total_w += bucket["weights"]
        total_b += bucket["biases"]
        lines.append(
            f"{key:<29} {bucket['count']:>6} {bucket['weights']:>10,} "
            f"{bucket['biases']:>8,} {bucket['weights'] + bucket['biases']:>10,}"
        )
    lines.append("-" * bd_w)
    lines.append(
        f"{'All layers':<29} {'':>6} {total_w:>10,} {total_b:>8,} {total_w + total_b:>10,}"
    )
    lines.append("")
    lines.append(f"Trainable parameters : {trainable:,}")
    lines.append(f"Total parameters     : {total:,}")
    return "\n".join(lines)
