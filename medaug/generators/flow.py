"""E9 uses latent features. E12 and E14 use pixels. Only E14 updates the critic."""

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..autoencoder import ae_config, encode_train, train_ae
from ..checkpoints import cpu_dict, folder, read_pt, recover, save_pt
from ..config import LATENT_SHAPE
from ..context import Context
from ..files import key, sha
from ..images import pixels, unit
from ..models.latent import Velocity
from ..models.pixel import ImageCritic, PixelUNet
from ..training import seed_all
from .base import TrainedGenerator


def make_generator(ctx: Context, method):
    if method == "E9":
        return Velocity(ctx.n_classes, LATENT_SHAPE[0])
    return PixelUNet(ctx.cfg.unet_width, ctx.channels, ctx.n_classes)


def velocity(ctx: Context, net, z, t, y, method):
    if method == "E9":
        return net(z, t, torch.full_like(y, ctx.n_classes), y)
    return net(z, t, y)


def image_endpoint(endpoint, latent):
    if latent is None:
        return endpoint.clamp(-1, 1)
    # Decode E9 latent features during sampling.
    ae, m, s = latent["ae"], latent["mean"], latent["std"]
    return ae.dec(endpoint * s + m)


def gen_config(ctx: Context, seed, method):
    sig = dict(
        version="med6_gen_v1",
        data=key(ctx.data),
        seed=seed,
        method=method,
        batch=ctx.cfg.flow_batch,
        steps=ctx.cfg.flow_steps,
        lr=ctx.cfg.flow_lr,
        ema=ctx.cfg.ema_decay,
        interval=ctx.cfg.check_every,
    )
    if method == "E9":
        sig.update(ae=key(ae_config(ctx, seed)), architecture="velocity96")
    else:
        sig.update(width=ctx.cfg.unet_width, architecture="pixel-unet")
    if method == "E14":
        sig.update(
            d_lr=ctx.cfg.d_lr,
            d_width=ctx.cfg.d_width,
            weight_adv=ctx.cfg.lambda_adv,
            weight_cls=ctx.cfg.lambda_cls,
            tmin=ctx.cfg.aux_t_min,
            warmup=ctx.cfg.warmup_steps,
            ramp=ctx.cfg.ramp_steps,
        )
    return sig


def draw_batch(ctx: Context, rng, n):
    # Balance labels within each batch using only the selected training IDs.
    labs = np.concatenate(
        [rng.permutation(ctx.n_classes) for _ in range(math.ceil(n / ctx.n_classes))]
    )[:n]
    ix = np.array([ctx.pool[k][rng.integers(len(ctx.pool[k]))] for k in labs])
    return ix, torch.as_tensor(labs, device=ctx.device, dtype=torch.long)


def train_generator(ctx: Context, seed, method, latent):
    seed_all(seed + 1)
    cfg = gen_config(ctx, seed, method)
    out = folder(ctx, "gen_" + method, cfg)
    sig = dict(cfg, ae_hash=latent["hash"] if latent else None)
    last, final = out / "last.pt", out / "ema.pt"
    g = make_generator(ctx, method).to(ctx.device)
    if recover(ctx, final).is_file():
        ck = read_pt(final, sig)
        g.load_state_dict(ck["model"])
        pd.DataFrame(ck["history"]).to_csv(out / "history.csv", index=False)
        print("Reusing", final)
        return g.eval(), sha(final)
    if ctx.cfg.phase == "generate":
        raise FileNotFoundError(f"Missing {final}. Check --resume-root or run train_gen first.")
    ema = copy.deepcopy(g).eval().requires_grad_(False)
    d = (
        ImageCritic(ctx.cfg.d_width, ctx.channels, ctx.n_classes).to(ctx.device)
        if method == "E14"
        else None
    )
    go = torch.optim.AdamW(g.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    do = (
        torch.optim.Adam(d.parameters(), lr=ctx.cfg.d_lr, betas=(0.5, 0.99))
        if d is not None
        else None
    )
    start, history = 0, []
    if recover(ctx, last).is_file():
        ck = read_pt(last, sig)
        for obj, name in ((g, "g"), (ema, "ema"), (go, "go"), (d, "d"), (do, "do")):
            if obj is not None:
                obj.load_state_dict(ck[name])
        start, history = ck["step"], ck["history"]
        print("Resuming", method, "from step", start)
        del ck
    total = cfg["steps"]
    print(method, "·", total, "steps ·", sum(p.numel() for p in g.parameters()), "generator parameters")
    tic = time.monotonic()
    metrics = []
    for step in range(start + 1, total + 1):
        rng = np.random.default_rng([seed, step, 177])
        ix, y = draw_batch(ctx, rng, ctx.cfg.flow_batch)
        gen = torch.Generator(device=ctx.device).manual_seed(int(rng.integers(2**62)))
        lr = cfg["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - 1) / total)))
        go.param_groups[0]["lr"] = lr
        go.zero_grad(set_to_none=True)
        zero = torch.zeros((), device=ctx.device)
        fm = la = lc = ld = zero
        scale = min(1.0, max(0.0, (step - ctx.cfg.warmup_steps) / ctx.cfg.ramp_steps))
        fake = None
        target = latent["z"][ix].to(ctx.device) if latent else unit(ctx, ctx.images[ix])
        z0 = torch.randn(target.shape, device=ctx.device, generator=gen)
        # Sample one random time per interval and shuffle independently of the class.
        t = (
            torch.randperm(len(y), device=ctx.device, generator=gen)
            + torch.rand(len(y), device=ctx.device, generator=gen)
        ) / len(y)
        xt = torch.lerp(z0, target, t[:, None, None, None])
        v = velocity(ctx, g, xt, t, y, method)
        fm = F.mse_loss(v, target - z0)
        if d is not None and scale > 0:
            keep = t >= ctx.cfg.aux_t_min
            if keep.any():
                endpoint = xt[keep] + (1 - t[keep, None, None, None]) * v[keep]
                fake = endpoint.clamp(-1, 1)
                real, y_aux = unit(ctx, ctx.images[ix])[keep], y[keep]
        loss = fm
        if fake is not None:
            # 1. Detach the generator graph. D takes images only. Labels enter the loss.
            d.train().requires_grad_(True)
            do.zero_grad(set_to_none=True)
            src, logits = d(torch.cat([real, fake.detach()]))
            sr, sf = src.chunk(2)
            cr, _ = logits.chunk(2)
            ld = 0.5 * (F.softplus(-sr).mean() + F.softplus(sf).mean()) + F.cross_entropy(cr, y_aux)
            if not torch.isfinite(ld):
                raise FloatingPointError(f"D at step {step}")
            ld.backward()
            do.step()
            do.zero_grad(set_to_none=True)
            # 2. Freeze D while updating G. Keep gradients through the generated images.
            d.eval().requires_grad_(False)
            sf, cf = d(fake)
            la = F.softplus(-sf).mean()
            lc = F.cross_entropy(cf, y_aux)
            loss = fm + scale * (cfg["weight_adv"] * la + cfg["weight_cls"] * lc)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"G at step {step}")
        loss.backward()
        go.step()
        with torch.no_grad():
            rate = min(ctx.cfg.ema_decay, (1 + step) / (10 + step))
            for ep, gp in zip(ema.parameters(), g.parameters()):
                ep.lerp_(gp, 1 - rate)
        metrics.append(
            torch.stack([loss.detach(), fm.detach(), la.detach(), lc.detach(), ld.detach()])
        )
        if step % ctx.cfg.check_every and step != total:
            continue
        avg = torch.stack(metrics).mean(0).cpu().tolist()
        row = dict(
            step=step,
            lr=lr,
            scale=scale,
            **dict(zip(["total_g", "fm", "adv", "cls", "total_d"], avg)),
        )
        history.append(row)
        metrics.clear()
        print(
            method,
            " ".join(f"{k}={v:.5g}" for k, v in row.items()),
            f"· {time.monotonic() - tic:.0f}s",
            flush=True,
        )
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        save_pt(
            last,
            dict(
                signature=key(sig),
                step=step,
                history=history,
                g=g.state_dict(),
                ema=ema.state_dict(),
                go=go.state_dict(),
                d=d.state_dict() if d else None,
                do=do.state_dict() if do else None,
            ),
        )
    save_pt(final, dict(signature=key(sig), model=cpu_dict(ema), step=total, history=history))
    return ema.eval(), sha(final)


@torch.no_grad()
def draw_images(ctx: Context, g, method, k, b, rng, latent):
    shape = LATENT_SHAPE if latent else (ctx.channels, 64, 64)
    x = torch.from_numpy(rng.standard_normal((b, *shape), dtype=np.float32)).to(ctx.device)
    labels = torch.full((b,), k, device=ctx.device, dtype=torch.long)
    h = 1.0 / ctx.cfg.ode_steps
    for i in range(ctx.cfg.ode_steps):
        t = torch.full((b,), i * h, device=ctx.device)
        v = velocity(ctx, g, x, t, labels, method)
        v2 = velocity(ctx, g, x + h * v, t + h, labels, method)
        x = x + 0.5 * h * (v + v2)
    if not torch.isfinite(x).all():
        raise FloatingPointError(f"Non-finite ODE output for class {k}")
    return pixels(image_endpoint(x, latent))


def sampling_config(ctx: Context, method: str) -> dict:
    return {"heun_steps": ctx.cfg.ode_steps}


def prepare(ctx: Context, seed: int, method: str) -> TrainedGenerator:
    if method not in ("E9", "E12", "E14"):
        raise ValueError(f"Unsupported method {method} for Flow Matching.")
    latent = None
    if method == "E9":
        ae, ae_out = train_ae(ctx, seed)
        z, m, s = encode_train(ctx, ae, ae_out)
        latent = dict(z=z, mean=m, std=s, ae=ae, hash=sha(ae_out / "best.pt"))
    model, weights = train_generator(ctx, seed, method, latent)
    if latent is not None:
        del latent["z"]

    def sample(k, b, rng):
        return draw_images(ctx, model, method, k, b, rng, latent)

    return TrainedGenerator(sample, weights)
