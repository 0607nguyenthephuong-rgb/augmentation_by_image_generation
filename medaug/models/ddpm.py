"""Conditional U-Net from notebook 04."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb, drop=0.1):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb, cout * 2)
        self.n2 = nn.GroupNorm(8, cout)
        self.drop = nn.Dropout(drop)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        sc, sh = self.emb(F.silu(e))[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + sc) + sh
        h = self.c2(self.drop(F.silu(h)))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, Cc, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, 1, Cc, H * W).transpose(-1, -2).unbind(1)
        o = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(o.transpose(-1, -2).reshape(B, Cc, H, W))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.c(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))


def run_blk(blk, h, e):
    for layer in blk:
        h = layer(h, e) if isinstance(layer, ResBlock) else layer(h)
    return h


class UNet(nn.Module):
    def __init__(self, in_ch, n_classes, base=32, mult=(1, 2, 4, 8), attn_levels=(3,)):
        super().__init__()
        emb = base * 4
        self.emb_dim = emb
        self.t_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.cls = nn.Embedding(n_classes, emb)
        self.inc = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base * m for m in mult]
        skip = [base]
        ch = base
        self.down = nn.ModuleList()
        for i, c in enumerate(chs):
            for _ in range(2):
                blk = nn.ModuleList([ResBlock(ch, c, emb)])
                ch = c
                if i in attn_levels:
                    blk.append(Attn(ch))
                self.down.append(blk)
                skip.append(ch)
            if i < len(chs) - 1:
                self.down.append(nn.ModuleList([Down(ch)]))
                skip.append(ch)
        self.mid = nn.ModuleList([ResBlock(ch, ch, emb), Attn(ch), ResBlock(ch, ch, emb)])
        self.up = nn.ModuleList()
        for i, c in reversed(list(enumerate(chs))):
            for j in range(3):
                blk = nn.ModuleList([ResBlock(ch + skip.pop(), c, emb)])
                ch = c
                if i in attn_levels:
                    blk.append(Attn(ch))
                if i > 0 and j == 2:
                    blk.append(Up(ch))
                self.up.append(blk)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, y):
        e = self.t_mlp(timestep_embedding(t, self.emb_dim)) + self.cls(y)
        h = self.inc(x)
        hs = [h]
        for blk in self.down:
            h = run_blk(blk, h, e)
            hs.append(h)
        h = run_blk(self.mid, h, e)
        for blk in self.up:
            h = run_blk(blk, torch.cat([h, hs.pop()], 1), e)
        return self.out(h)
