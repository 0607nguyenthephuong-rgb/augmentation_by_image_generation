"""Measure distances to class centers in the E0 feature space."""

import torch
import torch.nn.functional as F
from torch import nn

from .artifacts import reference_config
from .checkpoints import folder, read_pt, recover
from .classifier import run_resnet
from .context import Context
from .evaluation import classifier, normalize
from .files import sha


def ratio_test(z1, centers, k, alpha):
    """Euclidean distance from image features to each E0 training class center."""
    if not (0 < alpha <= 1):
        raise ValueError("Set 0 < ALPHA <= 1 to favor the target center.")
    zf = z1.detach().cpu().double().flatten(1)
    mu = centers.detach().cpu().double().flatten(1)
    if not 0 <= k < len(mu) or len(mu) < 2 or zf.shape[1] != mu.shape[1]:
        raise ValueError("Check the number of classes and feature dimensions")
    dist = (zf[:, None, :] - mu[None, :, :]).norm(dim=2)
    if not torch.isfinite(dist).all():
        raise FloatingPointError("Non-finite distance.")
    target = dist[:, k]
    rivals = dist.clone()
    rivals[:, k] = torch.inf
    other, j = rivals.min(dim=1)
    # Use strict inequality and avoid division by zero in the acceptance test.
    passed = target < alpha * other
    ratio = torch.where(other > 0, target / other, torch.full_like(target, torch.inf))
    return passed, target, other, j, ratio, dist


@torch.no_grad()
def features(ctx: Context, model, b):
    return F.normalize(model(normalize(ctx, b)).flatten(1), dim=1).cpu()


def prepare_reference(ctx: Context, seed):
    if ctx.cfg.filter_mode == "off":
        return None
    sig = reference_config(ctx, seed)
    path = folder(ctx, "resnet_E0", sig) / "best.pt"
    if not recover(ctx, path).is_file():
        if ctx.cfg.phase == "generate":
            raise FileNotFoundError("Missing E0 ResNet for filtering. Run E0 or use --phase all.")
        print("Training E0 ResNet for filtering. Class centers use real training images only.")
        run_resnet(ctx, seed, "E0", allow_test=False)
    model = classifier(ctx)
    model.load_state_dict(read_pt(path, sig)["model"])
    model.fc = nn.Identity()
    model.eval().requires_grad_(False)
    f = torch.cat([features(ctx, model, b) for b in ctx.images.split(ctx.cfg.eval_batch)])
    return model, torch.stack([f[ix].mean(0) for ix in ctx.pool]), sha(path)
