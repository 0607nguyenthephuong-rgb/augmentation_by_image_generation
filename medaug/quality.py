"""Measure within-class pixel distances on training data only."""

import torch

from .images import grid


def diversity(ctx, imgs, real, k, out, *, intra_limit=150):
    r = real.float().flatten(1).div_(255).to(ctx.device)
    s = imgs.float().flatten(1).div_(255).to(ctx.device)
    dist = torch.cat([torch.cdist(b, r) for b in s.split(64)])
    ds, ids = dist.min(1)
    rr = torch.cdist(r[:100], r)
    rr.fill_diagonal_(float("inf"))
    base = rr.min(1).values.mean().item() if len(r) > 1 else 0.0
    intra = torch.pdist(s[:intra_limit]).mean().item() if len(s) > 1 else 0.0
    grid(
        [imgs[:4], real[ids[:4].cpu()]],
        ["Synthetic", "Nearest real"],
        out / f"nearest_{k}.png",
        ctx.names[k],
    )
    return dict(
        class_id=k,
        n_real=len(real),
        n_synthetic=len(imgs),
        mean_nn_l2_to_real=ds.mean().item(),
        min_nn_l2_to_real=ds.min().item(),
        mean_intra_syn_l2=intra,
        unique_nearest_real_neighbors=int(ids.unique().numel()),
        nn_dist_synth=ds[:100].mean().item(),
        nn_dist_real_baseline=base,
        ratio=ds[:100].mean().item() / max(1e-8, base),
    )
