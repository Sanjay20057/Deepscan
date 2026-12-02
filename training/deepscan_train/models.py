"""The two detectors.

ScratchNet: our own network, trained from random weights (no pretrained
knowledge). It has two branches:
  * an RGB branch that looks at the picture itself (faces, lighting, edges), and
  * a noise branch that first removes the picture content with fixed
    high-pass filters (SRM filters from image forensics) and then looks only
    at the leftover pixel noise, which is where generators, upscalers and
    face-swap blending leave their fingerprints.
  * (v3) an NPR branch: each pixel minus its neighbours after a 2x
    down-and-up step. Generators and upscalers build images by up-sampling,
    which leaves a fixed pattern between neighbouring pixels that this
    branch sees directly ("Neighboring Pixel Relationships", Tan et al.,
    CVPR 2024). It works best on full-resolution crops, which v3 trains on.
The three are joined before the classifier.

Fine-tuned: a pretrained backbone from timm with a new 4-class head.
Recommended for v3: CLIP ViT-B/16 ("vit_base_patch16_clip_224.openai").
CLIP was trained on 400M image-text pairs, and detectors built on it
generalise best to generators they never saw (Ojha et al. CVPR 2023;
the DF40 benchmark found the same). ConvNeXt-Tiny is the lighter option.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _srm_kernels() -> torch.Tensor:
    """Three classic 5x5 SRM high-pass filters (Fridrich & Kodovsky 2012)."""
    k1 = np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], np.float32) / 4
    k2 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12
    k3 = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2
    return torch.from_numpy(np.stack([k1, k2, k3]))[:, None]  # (3, 1, 5, 5)


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1, groups=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class ResBlock(nn.Module):
    """Two 3x3 convs with a shortcut, plus squeeze-and-excitation."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = ConvBNAct(cin, cout, 3, stride)
        self.c2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cout, max(8, cout // 8), 1), nn.SiLU(inplace=True),
                                nn.Conv2d(max(8, cout // 8), cout, 1), nn.Sigmoid())
        self.short = nn.Identity() if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.c2(self.c1(x))
        return F.silu(y * self.se(y) + self.short(x))


def _stage(cin, cout, blocks, stride):
    layers = [ResBlock(cin, cout, stride)] + [ResBlock(cout, cout, 1) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)


class ScratchNet(nn.Module):
    def __init__(self, num_classes=4, width=1.0, drop=0.3):
        super().__init__()
        c = lambda n: int(n * width)
        # RGB branch
        self.rgb = nn.Sequential(
            ConvBNAct(3, c(32), 3, 2),
            _stage(c(32), c(48), 2, 2),
            _stage(c(48), c(96), 2, 2),
            _stage(c(96), c(160), 3, 2),
            _stage(c(160), c(256), 2, 2),
        )
        # Noise branch: fixed SRM filters on each colour channel, then convs.
        self.register_buffer("srm", _srm_kernels().repeat(3, 1, 1, 1))  # (9,1,5,5) applied per channel
        self.noise = nn.Sequential(
            ConvBNAct(9, c(32), 3, 2),
            _stage(c(32), c(48), 1, 2),
            _stage(c(48), c(96), 2, 2),
            _stage(c(96), c(160), 2, 2),
            _stage(c(160), c(192), 1, 2),
        )
        # NPR branch (v3)
        self.npr = nn.Sequential(
            ConvBNAct(3, c(32), 3, 1),
            _stage(c(32), c(48), 1, 2),
            _stage(c(48), c(96), 2, 2),
            _stage(c(96), c(128), 2, 2),
            _stage(c(128), c(160), 1, 2),
        )
        feat = c(256) + c(192) + c(160)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(feat, c(256)), nn.SiLU(inplace=True),
                                  nn.Dropout(drop / 2), nn.Linear(c(256), num_classes))

    def forward(self, x):
        # x is ImageNet-normalised RGB. The noise branch works on residuals, so
        # normalisation doesn't matter there; the filters are fixed (not trained).
        res = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), self.srm, groups=3)
        res = torch.clamp(res, -3, 3)
        a = F.adaptive_avg_pool2d(self.rgb(x), 1).flatten(1)
        b = F.adaptive_avg_pool2d(self.noise(res), 1).flatten(1)
        h, w = x.shape[-2] // 2 * 2, x.shape[-1] // 2 * 2
        xe = x[..., :h, :w]
        npr = xe - F.interpolate(F.interpolate(xe, scale_factor=0.5, mode="nearest"), scale_factor=2.0, mode="nearest")
        d = F.adaptive_avg_pool2d(self.npr(npr * 4.0), 1).flatten(1)
        return self.head(torch.cat([a, b, d], 1))


def build_model(kind: str, arch: str = "convnext_tiny.fb_in22k_ft_in1k", num_classes=4, pretrained=True) -> nn.Module:
    if kind == "scratch":
        return ScratchNet(num_classes)
    import timm
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, drop_rate=0.2)


def count_params(m: nn.Module) -> str:
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return f"{n / 1e6:.1f}M"
