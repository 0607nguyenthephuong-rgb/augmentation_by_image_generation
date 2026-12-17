"""
Conditional DCGAN (cDCGAN) for 64x64 MedMNIST+ medical image synthesis.
Generator    : concat(z, class embedding) -> transposed conv + upsampling -> 64x64.
Discriminator: projection of the class embedding onto image features plus a source logit.
References: Radford et al. (DCGAN, 2015); Mirza & Osindero (Conditional GAN, 2014).
"""

import copy
from typing import Dict

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


def init_dcgan_weights(module: nn.Module) -> None:
    """Standard DCGAN weight initialization."""
    classname = module.__class__.__name__
    if "Conv" in classname or "Linear" in classname:
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight.data, 0.0, 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.zeros_(module.bias.data)
    elif "BatchNorm" in classname:
        nn.init.normal_(module.weight.data, 1.0, 0.02)
        nn.init.zeros_(module.bias.data)


class CDCGANGenerator(nn.Module):
    """Lightweight convolutional Generator upsampling 4 -> 8 -> 16 -> 32 -> 64."""

    def __init__(
        self, z_dim: int, n_classes: int, n_channels: int, embed_dim: int = 32, ngf: int = 64
    ):
        super().__init__()
        self.z_dim = z_dim
        self.n_classes = n_classes
        self.n_channels = n_channels
        self.label_emb = nn.Embedding(n_classes, embed_dim)
        in_dim = z_dim + embed_dim

        def up_block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.net = nn.Sequential(
            # [B, in_dim, 1, 1] -> [B, ngf*8, 4, 4]
            nn.ConvTranspose2d(in_dim, ngf * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(inplace=True),
            up_block(ngf * 8, ngf * 4),  # 4  -> 8
            up_block(ngf * 4, ngf * 2),  # 8  -> 16
            up_block(ngf * 2, ngf),  # 16 -> 32
            nn.Upsample(scale_factor=2, mode="nearest"),  # 32 -> 64
            nn.Conv2d(ngf, n_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )
        self.apply(init_dcgan_weights)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)
        x = torch.cat([z, emb], dim=1).unsqueeze(-1).unsqueeze(-1)
        return self.net(x)


class CDCGANDiscriminator(nn.Module):
    """
    Conditional Discriminator with a single real/fake logit (NO auxiliary class head).
    Feature extractor = the same conv stack as the ACGAN discriminator (64 -> 32 -> 16 -> 8 -> 4 -> 1),
    so the only architectural difference to ACGAN is HOW the label enters D:
        ACGAN  : auxiliary class head predicts the label from the features
        cDCGAN : projection conditioning  logit = w.f(x) + <embed(y), f(x)>   (Miyato & Koyama, 2018)
    """

    def __init__(
        self,
        n_classes: int,
        n_channels: int,
        ndf: int = 64,
        use_spectral_norm: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.n_channels = n_channels

        def maybe_sn(layer: nn.Module) -> nn.Module:
            return spectral_norm(layer) if use_spectral_norm else layer

        self.features = nn.Sequential(
            maybe_sn(nn.Conv2d(n_channels, ndf, kernel_size=4, stride=2, padding=1)),  # 64 -> 32
            nn.LeakyReLU(0.2, inplace=True),
            maybe_sn(nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1)),  # 32 -> 16
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout),
            maybe_sn(nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1)),  # 16 -> 8
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout),
            maybe_sn(nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1)),  # 8 -> 4
            nn.LeakyReLU(0.2, inplace=True),
            maybe_sn(nn.Conv2d(ndf * 8, ndf * 8, kernel_size=4, stride=1, padding=0)),  # 4 -> 1
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.source_head = maybe_sn(nn.Linear(ndf * 8, 1))
        self.label_proj = maybe_sn(nn.Embedding(n_classes, ndf * 8))
        self.apply(init_dcgan_weights)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)  # [B, ndf*8]
        out = self.source_head(h).squeeze(1)  # unconditional term
        out = out + (self.label_proj(labels) * h).sum(dim=1)  # class-conditional projection term
        return out  # [B] real/fake logit


class EMAModel:
    """Exponential Moving Average wrapper for stabilizing Generator sampling."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))  # warmup decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self) -> Dict:
        return self.ema.state_dict()

    def load_state_dict(self, state_dict: Dict) -> None:
        self.ema.load_state_dict(state_dict)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
