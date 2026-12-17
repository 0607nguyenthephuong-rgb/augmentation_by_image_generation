import math

import torch
from torch import nn


class FlowBlock(nn.Module):
    def __init__(self, c=96):
        super().__init__()
        self.pre = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))
        self.norm = nn.GroupNorm(8, c, affine=False)
        self.film = nn.Linear(192, 2 * c)
        self.post = nn.Sequential(nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x, ctx):
        scale, shift = self.film(ctx).chunk(2, dim=1)
        h = self.norm(self.pre(x)) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return x + self.post(h)


class Velocity(nn.Module):
    def __init__(self, n_classes, latent_channels):
        super().__init__()
        self.src = nn.Embedding(n_classes + 1, 32)
        self.dst = nn.Embedding(n_classes, 32)
        self.register_buffer("freq", math.pi * torch.logspace(0, 2, 32))
        self.cond = nn.Sequential(nn.Linear(128, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU())
        self.head = nn.Conv2d(latent_channels, 96, 3, padding=1)
        self.blocks = nn.ModuleList([FlowBlock() for _ in range(6)])
        self.tail = nn.Sequential(
            nn.GroupNorm(8, 96), nn.SiLU(), nn.Conv2d(96, latent_channels, 3, padding=1)
        )

    def forward(self, z, t, src, dst):
        phase = t.reshape(-1, 1) * self.freq
        ctx = self.cond(torch.cat((phase.sin(), phase.cos(), self.src(src), self.dst(dst)), 1))
        h = self.head(z)
        for block in self.blocks:
            h = block(h, ctx)
        return self.tail(h)
