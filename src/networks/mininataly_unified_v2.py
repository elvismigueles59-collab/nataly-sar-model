import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class MiniNatalyUnifiedV2(nn.Module):
    """Modelo propio NATALY v2: backbone ancho + 3 cabezas (det, seg, scene)."""

    def __init__(self, num_scene_classes=4):
        super().__init__()
        self.stage1 = nn.Sequential(
            ConvBNReLU(3, 32, 3),
            ConvBNReLU(32, 32, 3),
            ConvBNReLU(32, 32, 3),
        )
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBNReLU(32, 64, 3),
            ConvBNReLU(64, 64, 3),
            ConvBNReLU(64, 64, 3),
        )
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBNReLU(64, 128, 3),
            ConvBNReLU(128, 128, 3),
            ConvBNReLU(128, 128, 3),
        )
        self.stage4 = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBNReLU(128, 256, 3),
            ConvBNReLU(256, 256, 3),
            ConvBNReLU(256, 256, 3),
        )
        self.head_det = nn.Sequential(
            ConvBNReLU(256, 256, 1),
            nn.Conv2d(256, 5, 1),
        )
        self.head_seg = nn.Sequential(
            ConvBNReLU(256, 256, 1),
            nn.Conv2d(256, 1, 1),
        )
        self.head_scene = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_scene_classes),
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head_det(x), self.head_seg(x), self.head_scene(x)
