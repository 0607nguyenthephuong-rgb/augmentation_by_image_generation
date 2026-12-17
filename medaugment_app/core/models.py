"""
Exact PyTorch model definitions matching the official project checkpoints:
- ReACGANv5Generator (bit-for-bit identical to 02d / 02j4 / 02k2 checkpoints)
- ResNet-18 64x64 (bit-for-bit identical to shared 05 evaluator)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torchvision import models


class ConditionalBatchNorm2d(nn.Module):
    def __init__(self, num_features: int, embed_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, affine=False)
        self.gamma = nn.Linear(embed_dim, num_features)
        self.beta = nn.Linear(embed_dim, num_features)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        out = self.bn(x)
        g = self.gamma(emb).unsqueeze(-1).unsqueeze(-1)
        b = self.beta(emb).unsqueeze(-1).unsqueeze(-1)
        return g * out + b


class ResUpBlockBilinear(nn.Module):
    def __init__(self, in_c: int, out_c: int, embed_dim: int):
        super().__init__()
        self.cbn1 = ConditionalBatchNorm2d(in_c, embed_dim)
        self.conv1 = spectral_norm(nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1))
        self.cbn2 = ConditionalBatchNorm2d(out_c, embed_dim)
        self.conv2 = spectral_norm(nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1))
        self.skip = spectral_norm(nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0))

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.cbn1(x, emb), inplace=False)
        h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.conv1(h)
        h = F.relu(self.cbn2(h, emb), inplace=False)
        h = self.conv2(h)
        s = self.skip(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return h + s


class ReACGANv5Generator(nn.Module):
    def __init__(
        self,
        z_dim: int = 100,
        n_classes: int = 7,
        n_channels: int = 3,
        embed_dim: int = 64,
        ngf: int = 64,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.n_classes = n_classes
        self.n_channels = n_channels
        self.embed_dim = embed_dim
        self.ngf = ngf

        self.label_emb = nn.Embedding(n_classes, embed_dim)
        self.fc = spectral_norm(nn.Linear(z_dim + embed_dim, ngf * 8 * 4 * 4))
        self.up1 = ResUpBlockBilinear(ngf * 8, ngf * 4, embed_dim)
        self.up2 = ResUpBlockBilinear(ngf * 4, ngf * 2, embed_dim)
        self.up3 = ResUpBlockBilinear(ngf * 2, ngf, embed_dim)
        self.up4 = ResUpBlockBilinear(ngf, ngf // 2, embed_dim)
        self.bn_out = nn.BatchNorm2d(ngf // 2)
        self.conv_out = spectral_norm(nn.Conv2d(ngf // 2, n_channels, kernel_size=3, stride=1, padding=1))

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)
        h = self.fc(torch.cat([z, emb], dim=1)).view(-1, self.ngf * 8, 4, 4)
        h = self.up1(h, emb)
        h = self.up2(h, emb)
        h = self.up3(h, emb)
        h = self.up4(h, emb)
        h = F.relu(self.bn_out(h), inplace=False)
        return torch.tanh(self.conv_out(h))


@torch.no_grad()
def fix_spectral_norm_ema(model: nn.Module, n_iters: int = 30) -> None:
    """Re-synchronize SpectralNorm singular vectors u/v with weight_orig."""
    for m in model.modules():
        if hasattr(m, "weight_orig") and hasattr(m, "weight_u") and hasattr(m, "weight_v"):
            w_mat = m.weight_orig.reshape(m.weight_orig.size(0), -1)
            u = F.normalize(m.weight_u, dim=0, eps=1e-12)
            v = F.normalize(m.weight_v, dim=0, eps=1e-12)
            for _ in range(n_iters):
                v = F.normalize(torch.mv(w_mat.t(), u), dim=0, eps=1e-12)
                u = F.normalize(torch.mv(w_mat, v), dim=0, eps=1e-12)
            m.weight_u.copy_(u)
            m.weight_v.copy_(v)


def build_resnet18_64(n_channels: int, n_classes: int) -> nn.Module:
    """Standard shared 05 ResNet-18 adapted for 64x64 medical images."""
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(n_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model
