"""Train the E9 autoencoder, check reconstructions and normalize latent features."""

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .checkpoints import folder, save_pt
from .config import LATENT_SHAPE
from .context import Context
from .files import key
from .images import gradient_xy, grid, pixels, unit
from .models.autoencoder import Autoencoder
from .training import fit, seed_all


def ae_config(ctx: Context, seed):
    return dict(
        data=key(ctx.data),
        seed=seed,
        stage="ae_latent16x16x16_l1",
        latent_shape=LATENT_SHAPE,
        stream=1,
        steps=ctx.cfg.ae_steps,
        interval=ctx.cfg.check_every,
        lr=ctx.cfg.ae_lr,
        batch=ctx.cfg.ae_batch,
    )


@torch.no_grad()
def recon_scores(ctx: Context, net):
    errs = []
    for b in ctx.val[0].split(ctx.cfg.eval_batch):
        x = unit(ctx, b)
        errs.append((net(x) - x).abs().mean((1, 2, 3)).cpu().numpy())
    err = np.concatenate(errs)
    return np.array([err[ctx.val[1] == k].mean() for k in range(ctx.n_classes)])


@torch.no_grad()
def inspect_reconstructions(ctx: Context, ae, step, out, seed):
    # Compare the same validation IDs before rounding to uint8.
    models = [("16×16×16", ae, step)]
    rows = []
    for name, net, best_step in models:
        batches = []
        for batch in ctx.val[0].split(ctx.cfg.eval_batch):
            xx = unit(ctx, batch)
            yy = net.dec(net.enc(xx))
            gx, gy = gradient_xy(xx), gradient_xy(yy)
            batches.append(
                torch.stack(
                    [
                        (xx - yy).abs().flatten(1).mean(1),
                        (gx - gy).abs().mean(1),
                        gx.abs().mean(1),
                        gy.abs().mean(1),
                    ],
                    1,
                ).cpu()
            )
        values = torch.cat(batches).numpy()
        for k in range(ctx.n_classes):
            sub = values[ctx.val[1] == k]
            l1, grad, ref_edge, rec_edge = sub.mean(0)
            rows.append(
                dict(
                    latent=name,
                    step=best_step,
                    class_id=k,
                    name=ctx.names[k],
                    n=len(sub),
                    val_l1=l1,
                    gradient_mae=grad,
                    edge_real=ref_edge,
                    edge_recon=rec_edge,
                )
            )
    frame = pd.DataFrame(rows)
    summary = frame.groupby("latent", sort=False)[
        ["val_l1", "gradient_mae", "edge_real", "edge_recon"]
    ].mean()
    frame.to_csv(out / "detail_per_class.csv", index=False)
    summary.to_csv(out / "detail_macro.csv")
    print(f"Unweighted mean across {ctx.n_classes} validation classes\n", summary.round(6).to_string())
    for k in ctx.labels:
        ix = np.flatnonzero(ctx.val[1] == k)[: min(6, ctx.cfg.preview_n)]
        im = ctx.val[0][ix]
        shown, caps = [im], ["Real images"]
        for name, net, best_step in models:
            shown.append(pixels(net.dec(net.enc(unit(ctx, im)))))
            caps.append(name)
        grid(
            shown,
            caps,
            out / f"details_{k}.png",
            f"Validation · class {k} ({ctx.names[k]}) · same ID within each column",
        )


def train_ae(ctx: Context, seed):
    seed_all(seed)
    sig = ae_config(ctx, seed)
    out = folder(ctx, "ae", sig)
    prob = ctx.counts[ctx.targets].astype(float) ** (-0.5)
    prob /= prob.sum()

    def loss(net, rng, step):
        idx = rng.choice(len(ctx.targets), size=ctx.cfg.ae_batch, replace=True, p=prob)
        x = unit(ctx, ctx.images[idx])
        return F.l1_loss(net(x), x)

    def validate(net):
        err = float(recon_scores(ctx, net).mean())
        return -err, {"val_macro_l1": err}

    ae, step = fit(
        ctx,
        Autoencoder(ctx.channels).to(ctx.device),
        out,
        sig,
        loss,
        validate,
        ctx.cfg.phase != "generate",
    )
    ae.requires_grad_(False)
    with torch.no_grad():
        ix = [np.flatnonzero(ctx.val[1] == k)[0] for k in ctx.labels]
        a = ctx.val[0][ix]
        grid(
            [a, pixels(ae(unit(ctx, a)))],
            ["Real", "Reconstruction"],
            out / "recon.png",
            "Validation · order " + " / ".join(ctx.names),
        )
        df = pd.DataFrame(
            {"class_id": ctx.labels, "name": ctx.names, "val_l1": recon_scores(ctx, ae)}
        )
        df.to_csv(out / "reconstruction.csv", index=False)
        print("Best autoencoder at step", step, "\n", df.round(4).to_string(index=False))
    inspect_reconstructions(ctx, ae, step, out, seed)
    return ae, out


@torch.no_grad()
def encode_train(ctx: Context, ae, out):
    z = torch.cat([ae.enc(unit(ctx, b)).cpu() for b in ctx.images.split(ctx.cfg.eval_batch)])
    m, s = z.mean((0, 2, 3), keepdim=True), z.std((0, 2, 3), keepdim=True).clamp_min(1e-5)
    z = (z - m) / s
    assert tuple(z.shape) == (len(ctx.targets), *LATENT_SHAPE) and torch.isfinite(z).all()
    print("Latent train", tuple(z.shape), "·", math.prod(LATENT_SHAPE), "values per image")
    save_pt(out / "latent_stats.pt", dict(mean=m, std=s))
    return z, m.to(ctx.device), s.to(ctx.device)
