"""ReACGAN v5 architecture and loss functions from notebook 02."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def init_ortho_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.orthogonal_(module.weight)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.zeros_(module.bias)


class ConditionalBatchNorm2d(nn.Module):
    def __init__(self, num_features: int, embed_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, affine=False)
        self.gamma = nn.Linear(embed_dim, num_features)
        self.beta = nn.Linear(embed_dim, num_features)
        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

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
        self, z_dim: int, n_classes: int, n_channels: int, embed_dim: int = 64, ngf: int = 64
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
        self.conv_out = spectral_norm(
            nn.Conv2d(ngf // 2, n_channels, kernel_size=3, stride=1, padding=1)
        )

        self.apply(init_ortho_weights)
        for m in self.modules():
            if isinstance(m, ConditionalBatchNorm2d):
                nn.init.zeros_(m.gamma.weight)
                nn.init.ones_(m.gamma.bias)
                nn.init.zeros_(m.beta.weight)
                nn.init.zeros_(m.beta.bias)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = self.label_emb(labels)
        h = self.fc(torch.cat([z, emb], dim=1)).view(-1, self.ngf * 8, 4, 4)
        h = self.up1(h, emb)
        h = self.up2(h, emb)
        h = self.up3(h, emb)
        h = self.up4(h, emb)
        h = F.relu(self.bn_out(h), inplace=False)
        return torch.tanh(self.conv_out(h))


class ResDownBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, first: bool = False):
        super().__init__()
        self.first = first
        self.conv1 = spectral_norm(nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1))
        self.conv2 = spectral_norm(nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1))
        self.skip = spectral_norm(nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x if self.first else F.leaky_relu(x, 0.2, inplace=False)
        h = self.conv1(x_in)
        h = F.leaky_relu(h, 0.2, inplace=False)
        h = self.conv2(h)
        h = F.avg_pool2d(h, 2)
        s = F.avg_pool2d(self.skip(x_in), 2) if self.first else self.skip(F.avg_pool2d(x_in, 2))
        return h + s


class ReACGANv5Discriminator(nn.Module):
    def __init__(self, n_classes: int, n_channels: int, ndf: int = 64, proj_dim: int = 128):
        super().__init__()
        self.b1 = ResDownBlock(n_channels, ndf // 2, first=True)
        self.b2 = ResDownBlock(ndf // 2, ndf)
        self.b3 = ResDownBlock(ndf, ndf * 2)
        self.b4 = ResDownBlock(ndf * 2, ndf * 4)
        self.b5 = ResDownBlock(ndf * 4, ndf * 8)
        self.source_head = spectral_norm(nn.Linear(ndf * 8, 1))
        self.embed_head = spectral_norm(nn.Linear(ndf * 8, proj_dim))
        self.class_proxies = nn.Parameter(torch.randn(n_classes, proj_dim) * 0.1)
        self.apply(init_ortho_weights)
        nn.init.normal_(self.class_proxies, mean=0.0, std=0.1)

    def forward(self, x: torch.Tensor, return_feats: bool = False):
        h1 = self.b1(x)
        h2 = self.b2(h1)  # [B, ndf, 16, 16]
        h3 = self.b3(h2)
        h4 = self.b4(h3)  # [B, ndf*4, 4, 4]
        h5 = self.b5(h4)
        h5_act = F.leaky_relu(h5, 0.2, inplace=False)
        feat = h5_act.sum(dim=(2, 3))
        src_logit = self.source_head(feat).squeeze(1)
        embed = F.normalize(self.embed_head(feat), dim=1)
        proxies = F.normalize(self.class_proxies, dim=1)
        if return_feats:
            return src_logit, embed, proxies, (h2, h4)
        return src_logit, embed, proxies


@torch.no_grad()
def fix_spectral_norm_ema(model: nn.Module, n_iters: int = 30) -> None:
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


class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if k.endswith("weight_u") or k.endswith("weight_v"):
                v.copy_(msd[k])
            elif v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def sync_spectral_norm(self) -> None:
        fix_spectral_norm_ema(self.ema, n_iters=30)

    def state_dict(self):
        return self.ema.state_dict()


def d2d_ce_loss_d(
    embed: torch.Tensor,
    proxies: torch.Tensor,
    labels: torch.Tensor,
    tau: float = 0.25,
    m_p: float = 0.80,
) -> torch.Tensor:
    B, C = embed.size(0), proxies.size(0)
    device = embed.device
    cos_proxy = embed @ proxies.T
    pos_cos = cos_proxy[torch.arange(B, device=device), labels]
    pos_logit = torch.clamp(pos_cos, max=m_p) / tau

    neg_proxy_logits = (cos_proxy / tau).masked_fill(F.one_hot(labels, num_classes=C).bool(), -1e4)
    same_cls = labels.unsqueeze(1) == labels.unsqueeze(0)
    neg_d2d_logits = ((embed @ embed.T) / tau).masked_fill(same_cls, -1e4)
    n_neg_d2d = (~same_cls).sum(dim=1).clamp(min=1).float()
    d2d_lse = torch.logsumexp(neg_d2d_logits, dim=1) - torch.log(n_neg_d2d)

    denom = torch.logsumexp(
        torch.cat([pos_logit.unsqueeze(1), neg_proxy_logits, d2d_lse.unsqueeze(1)], dim=1), dim=1
    )
    return (denom - pos_logit).mean()


def d2d_ce_loss_g(
    embed: torch.Tensor,
    proxies: torch.Tensor,
    labels: torch.Tensor,
    tau: float = 0.25,
    m_p: float = 0.80,
) -> torch.Tensor:
    B, C = embed.size(0), proxies.size(0)
    device = embed.device
    cos_proxy = embed @ proxies.detach().T
    pos_cos = cos_proxy[torch.arange(B, device=device), labels]
    pos_logit = torch.clamp(pos_cos, max=m_p) / tau
    neg_proxy_logits = (cos_proxy / tau).masked_fill(F.one_hot(labels, num_classes=C).bool(), -1e4)
    denom = torch.logsumexp(torch.cat([pos_logit.unsqueeze(1), neg_proxy_logits], dim=1), dim=1)
    return (denom - pos_logit).mean()


def diff_augment_channel_aware(x: torch.Tensor, p: float = 0.70) -> torch.Tensor:
    """Exact verbatim Channel-Aware Medical DiffAugment from 02d (reflection grid_sample, mild per-image aug)."""
    if p <= 0.0:
        return x
    B, C, H, W = x.shape
    device = x.device
    out = x
    is_gray = C == 1

    b_amp = 0.08 if is_gray else 0.24
    c_amp = 0.10 if is_gray else 0.24
    mask_bc = (torch.rand(B, 1, 1, 1, device=device) < p).float()
    b_shift = (torch.rand(B, 1, 1, 1, device=device) - 0.5) * b_amp
    c_scale = (1.0 - 0.5 * c_amp) + torch.rand(B, 1, 1, 1, device=device) * c_amp
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    aug_bc = (out - mean) * c_scale + mean + b_shift
    out = mask_bc * aug_bc + (1.0 - mask_bc) * out

    tr_max = 0.095 if is_gray else 0.125
    mask_tr = (torch.rand(B, device=device) < p).float()
    tx = (torch.rand(B, device=device) * 2.0 - 1.0) * tr_max * mask_tr
    ty = (torch.rand(B, device=device) * 2.0 - 1.0) * tr_max * mask_tr
    theta = torch.zeros(B, 2, 3, device=device, dtype=out.dtype)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, out.size(), align_corners=False)
    out = F.grid_sample(out, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    if not is_gray:
        cut_h, cut_w = max(4, H // 5), max(4, W // 5)
        mask_cut = torch.ones(B, 1, H, W, device=device, dtype=out.dtype)
        apply_cut = torch.rand(B, device=device) < (p * 0.5)
        cx = torch.randint(0, W, (B,), device=device)
        cy = torch.randint(0, H, (B,), device=device)
        for i in range(B):
            if apply_cut[i]:
                y0 = max(0, int(cy[i]) - cut_h // 2)
                y1 = min(H, y0 + cut_h)
                x0 = max(0, int(cx[i]) - cut_w // 2)
                x1 = min(W, x0 + cut_w)
                mask_cut[i, :, y0:y1, x0:x1] = 0.0
        out = out * mask_cut

    return out.clamp(-1.0, 1.0)


def forward_multiscale_resnet(resnet: nn.Module, x: torch.Tensor):
    h = resnet.conv1(x)
    h = resnet.bn1(h)
    h = resnet.relu(h)
    h = resnet.maxpool(h)
    f1 = resnet.layer1(h)
    f2 = resnet.layer2(f1)
    f3 = resnet.layer3(f2)
    f4 = resnet.layer4(f3)
    pooled = resnet.avgpool(f4)
    feat = torch.flatten(pooled, 1)
    return resnet.fc(feat), F.normalize(feat, dim=1), (f2, f3, f4)
