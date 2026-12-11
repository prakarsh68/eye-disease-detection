"""Network definitions.

The web app imports this file unchanged. `build_model(arch, ...)` builds any model
listed in an export's `arch` field, so Phase B models plug in without app changes.

Every model exposes:
    forward_features(x) -> feature map (B, C, H, W)   (the Grad-CAM target)
    head(features)      -> logits (B, num_classes)
"""
from __future__ import annotations

import torch
import torch.nn as nn


def conv_bn_relu(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class BasicBlock(nn.Module):
    """3x3 -> 3x3 residual block. Downsampling shortcut = avg-pool + 1x1 conv (ResNet-D)."""

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.bn2.is_last_bn = True  # zero-initialised: each block starts as identity
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or cin != cout:
            layers: list[nn.Module] = []
            if stride != 1:
                layers.append(nn.AvgPool2d(stride, stride, ceil_mode=True, count_include_pad=False))
            layers += [nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)]
            self.shortcut: nn.Module = nn.Sequential(*layers)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ScratchResNet(nn.Module):
    """Our CNN, trained from scratch (no pretrained weights).

    Stem: 3 x conv3x3 (first with stride 2). Four stages of BasicBlocks with
    width, 2w, 4w, 8w channels and stride 2 between stages. Head: global
    average pool -> dropout -> linear. ~11.2 M parameters at width 64.
    """

    def __init__(
        self,
        num_classes: int = 4,
        in_channels: int = 1,
        width: int = 64,
        blocks: tuple[int, ...] = (2, 2, 2, 2),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.stem = nn.Sequential(
            conv_bn_relu(in_channels, width // 2, stride=2),
            conv_bn_relu(width // 2, width // 2),
            conv_bn_relu(width // 2, width),
        )
        stages, cin = [], width
        for i, n in enumerate(blocks):
            cout = width * 2**i
            stage = [BasicBlock(cin, cout, stride=1 if i == 0 else 2)]
            stage += [BasicBlock(cout, cout) for _ in range(n - 1)]
            stages.append(nn.Sequential(*stage))
            cin = cout
        self.stages = nn.Sequential(*stages)
        self.num_features = cin
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(cin, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 0.0 if getattr(m, "is_last_bn", False) else 1.0)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))

    def head(self, feats: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(torch.flatten(self.pool(feats), 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class TorchvisionResNet(nn.Module):
    """torchvision ResNet with a new head and the same forward_features/head interface (Phase B)."""

    def __init__(self, name: str = "resnet18", num_classes: int = 4, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        import torchvision

        weights = "DEFAULT" if pretrained else None
        net = getattr(torchvision.models, name)(weights=weights)
        self.body = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4
        )
        self.num_features = net.fc.in_features
        self.in_channels = 3
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.num_features, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:  # grayscale scan -> 3 channels
            x = x.expand(-1, 3, -1, -1)
        return self.body(x)

    def head(self, feats: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(torch.flatten(self.pool(feats), 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def build_model(arch: str, num_classes: int = 4, **kwargs) -> nn.Module:
    """Build a network from the `arch` field of a checkpoint or export."""
    if arch == "scratch_resnet":
        return ScratchResNet(
            num_classes=num_classes,
            in_channels=kwargs.get("in_channels", 1),
            width=kwargs.get("width", 64),
            blocks=tuple(kwargs.get("blocks", (2, 2, 2, 2))),
            dropout=kwargs.get("dropout", 0.2),
        )
    if arch == "resnet18_imagenet":
        return TorchvisionResNet("resnet18", num_classes, pretrained=kwargs.get("pretrained", True),
                                 dropout=kwargs.get("dropout", 0.2))
    raise ValueError(f"unknown arch {arch!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
