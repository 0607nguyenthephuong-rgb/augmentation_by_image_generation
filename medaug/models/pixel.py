import math
from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn


class TimeBlock(nn.Module):
    """Residual block with scale and bias conditioned on time and class."""

    def __init__(self, cin, cout, ctx):
        super().__init__()
        self.first = nn.Sequential(
            nn.GroupNorm(8, cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1)
        )
        self.affine = nn.Sequential(nn.SiLU(), nn.Linear(ctx, 2 * cout))
        self.norm = nn.GroupNorm(8, cout, affine=False)
        self.last = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x, ctx):
        a, b = self.affine(ctx).chunk(2, dim=1)
        h = self.norm(self.first(x)) * (1 + a[:, :, None, None]) + b[:, :, None, None]
        return self.skip(x) + self.last(F.silu(h))


class PixelUNet(nn.Module):
    def __init__(self, w, in_channels, n_classes):
        super().__init__()
        d = 4 * w
        self.register_buffer("freq", math.pi * torch.logspace(0, 2, 32))
        self.time = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.label = nn.Embedding(n_classes, d)
        self.start = nn.Conv2d(in_channels, w, 3, padding=1)
        widths = [w, 2 * w, 3 * w, d]
        self.enc = nn.ModuleList([TimeBlock(c, c, d) for c in widths[:3]])
        self.down = nn.ModuleList([nn.Conv2d(a, b, 4, 2, 1) for a, b in pairwise(widths)])
        self.mid1, self.mid2 = TimeBlock(d, d, d), TimeBlock(d, d, d)
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.up = nn.ModuleList(
            [nn.Conv2d(b, a, 3, padding=1) for a, b in reversed(list(pairwise(widths)))]
        )
        self.dec = nn.ModuleList([TimeBlock(2 * c, c, d) for c in reversed(widths[:3])])
        self.end = nn.Sequential(
            nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, in_channels, 3, padding=1)
        )

    def forward(self, x, t, y):
        phase = t[:, None] * self.freq
        ctx = self.label(y) + self.time(torch.cat([phase.sin(), phase.cos()], 1))
        skips = []
        h = self.start(x)
        for block, down in zip(self.enc, self.down):
            h = block(h, ctx)
            skips.append(h)
            h = down(h)
        h = self.mid1(h, ctx)
        q = self.norm(h.flatten(2).transpose(1, 2))
        h = h + self.attn(q, q, q, need_weights=False)[0].transpose(1, 2).reshape_as(h)
        h = self.mid2(h, ctx)
        for up, block, skip in zip(self.up, self.dec, reversed(skips)):
            h = up(F.interpolate(h, scale_factor=2, mode="nearest"))
            h = block(torch.cat([h, skip], 1), ctx)
        return self.end(h)


class ImageCritic(nn.Module):
    """D takes images only. It receives no target label, time or noise."""

    def __init__(self, w, in_channels, n_classes):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers = []
        for a, b in [(in_channels, w), (w, w * 2), (w * 2, w * 4), (w * 4, w * 4)]:
            layers.extend([sn(nn.Conv2d(a, b, 4, 2, 1)), nn.LeakyReLU(0.2)])
        self.trunk = nn.Sequential(*layers)
        self.patch = sn(nn.Conv2d(w * 4, 1, 3, padding=1))
        self.classifier = sn(nn.Linear(w * 4, n_classes))

    def forward(self, x):
        h = self.trunk(x)
        return self.patch(h), self.classifier(h.mean((2, 3)))
