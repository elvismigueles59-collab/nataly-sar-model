import torch
import torch.nn as nn


class MiniNatalyUnified(nn.Module):
    """Modelo propio NATALY: backbone compartido + 3 cabezas (det, seg, scene)."""

    def __init__(self, num_scene_classes=4):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.head_det = nn.Conv2d(64, 5, kernel_size=1)
        self.head_seg = nn.Conv2d(64, 1, kernel_size=1)
        self.head_scene = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_scene_classes),
        )

    def forward(self, x):
        feat = self.backbone(x)
        det = self.head_det(feat)
        seg = self.head_seg(feat)
        scene = self.head_scene(feat)
        return det, seg, scene
