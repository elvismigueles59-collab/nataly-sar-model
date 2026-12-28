import torch
import torch.nn as nn
import torch.nn.functional as F


class CBR(nn.Module):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class MiniNatalyUnifiedV3(nn.Module):
    """v3: stem /2 + backbone 32-64-128-256 + FPN (strides 8/16/32)
    + 3 cabezas det multi-escala + seg en P3 + scene en P5."""

    def __init__(self, num_scene_classes=4, fpn_ch=128):
        super().__init__()
        self.stem = CBR(3, 32, 3, s=2)
        self.s1 = nn.Sequential(CBR(32, 32), CBR(32, 32))
        self.s2 = nn.Sequential(nn.MaxPool2d(2), CBR(32, 64), CBR(64, 64))
        self.s3 = nn.Sequential(nn.MaxPool2d(2), CBR(64, 128), CBR(128, 128))
        self.s4 = nn.Sequential(nn.MaxPool2d(2), CBR(128, 256), CBR(256, 256))
        self.s5 = nn.Sequential(nn.MaxPool2d(2), CBR(256, 256))

        self.lat3 = nn.Conv2d(128, fpn_ch, 1)
        self.lat4 = nn.Conv2d(256, fpn_ch, 1)
        self.lat5 = nn.Conv2d(256, fpn_ch, 1)
        self.f3 = CBR(fpn_ch, fpn_ch)
        self.f4 = CBR(fpn_ch, fpn_ch)
        self.f5 = CBR(fpn_ch, fpn_ch)

        self.det3 = nn.Sequential(CBR(fpn_ch, fpn_ch, 1), nn.Conv2d(fpn_ch, 5, 1))
        self.det4 = nn.Sequential(CBR(fpn_ch, fpn_ch, 1), nn.Conv2d(fpn_ch, 5, 1))
        self.det5 = nn.Sequential(CBR(fpn_ch, fpn_ch, 1), nn.Conv2d(fpn_ch, 5, 1))

        self.seg = nn.Sequential(CBR(fpn_ch, fpn_ch, 1), nn.Conv2d(fpn_ch, 1, 1))
        self.scene = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(fpn_ch, 64), nn.ReLU(inplace=True),
            nn.Linear(64, num_scene_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.s1(x)
        x = self.s2(x)
        c3 = self.s3(x)
        c4 = self.s4(c3)
        c5 = self.s5(c4)

        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="nearest")

        p3 = self.f3(p3)
        p4 = self.f4(p4)
        p5 = self.f5(p5)

        det3 = self.det3(p3)
        det4 = self.det4(p4)
        det5 = self.det5(p5)
        seg = self.seg(p3)
        scene = self.scene(p5)
        return det3, det4, det5, seg, scene
