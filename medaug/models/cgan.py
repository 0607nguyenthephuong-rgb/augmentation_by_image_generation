"""Projection cGAN adapted from the DermaMNIST cGAN and Flow Matching notebook."""

import math

import torch
from torch import nn


class ConditionalGenerator(nn.Module):
    def __init__(self, z_dim=128, width=64, n_classes=7, n_channels=3):
        super().__init__()
        self.embedding = nn.Embedding(n_classes, 32)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim + 32, width * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(width * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(width * 8, width * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(width * 4, width * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(width * 2, width, 4, 2, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(True),
            nn.ConvTranspose2d(width, n_channels, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z, y):
        return self.net(torch.cat([z, self.embedding(y)], dim=1)[:, :, None, None])


class ProjectionDiscriminator(nn.Module):
    def __init__(self, width=64, n_classes=7, n_channels=3):
        super().__init__()
        sn = nn.utils.spectral_norm
        blocks = []
        inc = n_channels
        for outc in [width, width * 2, width * 4, width * 8]:
            blocks.extend([sn(nn.Conv2d(inc, outc, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=False)])
            inc = outc
        self.features = nn.Sequential(*blocks)
        self.score = sn(nn.Linear(width * 8, 1))
        self.embedding = sn(nn.Embedding(n_classes, width * 8))

    def forward(self, x, y):
        h = self.features(x).mean(dim=(2, 3))
        return self.score(h).squeeze(1) + (h * self.embedding(y)).sum(dim=1) / math.sqrt(h.shape[1])
