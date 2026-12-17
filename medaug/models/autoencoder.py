from torch import nn

from ..config import LATENT_SHAPE


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + self.layers(x)


class Autoencoder(nn.Module):
    def __init__(self, in_channels, latent_shape=LATENT_SHAPE):
        super().__init__()
        self.latent_shape = tuple(latent_shape)
        channels = self.latent_shape[0]
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, 2, 1),
            ResBlock(32),
            nn.Conv2d(32, 64, 4, 2, 1),
            ResBlock(64),
            nn.Conv2d(64, 96, 3, 1, 1),
            ResBlock(96),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, channels, 3, padding=1),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(channels, 96, 3, padding=1),
            ResBlock(96),
            nn.Conv2d(96, 64, 3, padding=1),
            ResBlock(64),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 32, 3, padding=1),
            ResBlock(32),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(32, in_channels, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        latent = self.enc(x)
        if tuple(latent.shape[1:]) != self.latent_shape:
            raise RuntimeError(f"Encoder returned {tuple(latent.shape)}")
        y = self.dec(latent)
        if y.shape != x.shape:
            raise RuntimeError(f"Decoder returned {tuple(y.shape)}")
        return y
