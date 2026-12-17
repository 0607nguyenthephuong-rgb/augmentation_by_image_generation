"""Compute Inception pool3 FID for classes with generated images. Exclude oversampled real images."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .files import sha

WEIGHTS = "weights-inception-2015-12-05-6726825d.pth"
WEIGHTS_SHA = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def inception(cfg, device):
    from torch_fidelity.feature_extractor_inceptionv3 import (
        URL_INCEPTION_V3,
        FeatureExtractorInceptionV3,
    )

    path = (
        Path(cfg.fid_weights).expanduser()
        if cfg.fid_weights
        else Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS
    )
    if not path.is_file():
        if cfg.fid_weights or not cfg.allow_download:
            raise FileNotFoundError(
                f"Missing {path}. Specify --fid-weights or allow the download of {WEIGHTS}."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL_INCEPTION_V3, str(path), hash_prefix=WEIGHTS_SHA)
    if sha(path) != WEIGHTS_SHA:
        raise ValueError(f"Incorrect SHA-256 checksum for FID weights {path}.")
    return (
        FeatureExtractorInceptionV3(
            "inception-v3-compat", ["2048"], feature_extractor_weights_path=str(path)
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )


@torch.inference_mode()
def features(model, images, batch_size, device):
    result = []
    for batch in images.split(batch_size):
        if batch.size(1) == 1:
            batch = batch.repeat(1, 3, 1, 1)
        value = model(batch.contiguous().to(device))[0].reshape(len(batch), 2048)
        if not torch.isfinite(value).all():
            raise FloatingPointError("Inception returned non-finite features.")
        result.append(value.cpu())
    return torch.cat(result)


@torch.no_grad()
def frechet(a, b, device="cpu"):
    """Use SVD for small samples and symmetric eigenvalues for large covariance matrices."""
    if min(len(a), len(b)) < 2:
        return float("nan")
    x, y = [torch.as_tensor(v, device=device, dtype=torch.float64) for v in (a, b)]
    diff = x.mean(0) - y.mean(0)
    x = (x - x.mean(0)) / (len(x) - 1) ** 0.5
    y = (y - y.mean(0)) / (len(y) - 1) ** 0.5
    if max(len(x), len(y)) <= x.shape[1]:
        cross = torch.linalg.svdvals(x @ y.T).sum()
    else:
        c1 = x.T @ x
        w, u = torch.linalg.eigh((c1 + c1.T) * 0.5)
        root = (u * w.clamp_min(0).sqrt()) @ u.T
        p = root @ (y.T @ y) @ root
        cross = torch.linalg.eigvalsh((p + p.T) * 0.5).clamp_min(0).sqrt().sum()
    value = diff.dot(diff) + x.square().sum() + y.square().sum() - 2 * cross
    if not torch.isfinite(value):
        raise FloatingPointError("Non-finite FID.")
    return value.clamp_min(0).item()


def scores(ctx, model, real, labels, condition, seed, fakes, targets):
    fake = features(model, fakes, ctx.cfg.fid_batch, ctx.device)
    per = []
    for k in sorted(ctx.quota):
        r, s = real[labels == k], fake[targets == k]
        per.append(
            dict(
                dataset=ctx.cfg.dataset,
                condition=condition,
                seed=seed,
                class_id=k,
                n_real=len(r),
                n_syn=len(s),
                fid_class=frechet(r, s, ctx.device),
            )
        )
    vals = [t["fid_class"] for t in per if np.isfinite(t["fid_class"])]
    row = dict(
        dataset=ctx.cfg.dataset,
        condition=condition,
        seed=seed,
        n_real_minority=len(real),
        n_syn_total=len(fake),
        fid_minority_pool=frechet(real, fake, ctx.device),
        fid_macro_per_class=float(np.mean(vals)) if vals else float("nan"),
        fid_backend="torch_fidelity_inception_v3_2048",
        protocol=ctx.cfg.protocol,
        smoke=ctx.cfg.smoke,
    )
    print("FID", row, flush=True)
    return row, per


def save_tables(rows, classes, dest):
    if not rows:
        raise ValueError("No valid generated images for FID.")
    runs = pd.DataFrame(rows)
    runs.to_csv(dest / "fid_per_run.csv", index=False)
    pd.DataFrame(classes).to_csv(dest / "fid_per_class.csv", index=False)
    stats = runs.groupby(["dataset", "condition"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        fid_minority_pool_mean=("fid_minority_pool", "mean"),
        fid_minority_pool_std=("fid_minority_pool", "std"),
        fid_macro_per_class_mean=("fid_macro_per_class", "mean"),
        fid_macro_per_class_std=("fid_macro_per_class", "std"),
    )
    stats.to_csv(dest / "fid_scores.csv", index=False)
