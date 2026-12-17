"""Train a projection cGAN and sample the lowest-scoring eligible generator."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..checkpoints import cpu_dict, folder, read_pt, recover, save_pt
from ..files import key, sha, write_json
from ..images import pixels, unit
from ..models.cgan import ConditionalGenerator, ProjectionDiscriminator
from ..training import seed_all
from .base import TrainedGenerator
from .cdcgan import NO_FLIP_DATASETS


def gen_config(ctx, seed, method):
    c = ctx.cfg
    return dict(
        method=method,
        model_name="cGAN",
        architecture="projection_cgan_logistic_sn_v1",
        seed=seed,
        data=key(ctx.data),
        dataset=c.dataset,
        n_channels=ctx.channels,
        n_classes=ctx.n_classes,
        steps=c.cgan_steps,
        select_after=c.cgan_best_after,
        batch=c.cgan_batch,
        width=64,
        z_dim=128,
        lr=2e-4,
        betas=(0.5, 0.999),
        ema_decay=0.999,
        sampling="uniform_class_replacement",
        flip_h=c.dataset not in NO_FLIP_DATASETS,
        flip_v=c.dataset not in NO_FLIP_DATASETS and c.dataset != "octmnist",
        selection="min_d_squared_plus_g_squared",
    )


def sampling_config(ctx, method):
    return dict(weights="best_raw_generator", sampler="normal_by_class_v1")


def build_generator(cfg):
    return ConditionalGenerator(cfg["z_dim"], cfg["width"], cfg["n_classes"], cfg["n_channels"])


def augment(x, cfg):
    for dim, enabled in [(-1, cfg["flip_h"]), (-2, cfg["flip_v"])]:
        if enabled:
            mask = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
            x = torch.where(mask, x.flip(dim), x)
    return x


@torch.no_grad()
def update_ema(ema, model, decay):
    for target, source in zip(ema.parameters(), model.parameters()):
        target.lerp_(source, 1 - decay)
    for target, source in zip(ema.buffers(), model.buffers()):
        target.copy_(source)


def update(g, d, opt_g, opt_d, real, y, cfg):
    real = augment(real, cfg)
    opt_g.zero_grad(set_to_none=True)
    d.train().requires_grad_(True)
    opt_d.zero_grad(set_to_none=True)
    fake = g(torch.randn(len(y), cfg["z_dim"], device=real.device), y)
    dl = F.softplus(-d(real, y)).mean() + F.softplus(d(augment(fake.detach(), cfg), y)).mean()
    if not torch.isfinite(dl):
        raise FloatingPointError("Non-finite cGAN discriminator loss.")
    dl.backward()
    opt_d.step()
    # Freeze both the discriminator parameters and spectral normalization updates.
    d.eval().requires_grad_(False)
    gl = F.softplus(-d(augment(fake, cfg), y)).mean()
    if not torch.isfinite(gl):
        raise FloatingPointError("Non-finite cGAN generator loss.")
    gl.backward()
    opt_g.step()
    return dl.item(), gl.item()


def train(ctx, cfg, out):
    device = ctx.device
    seed_all(cfg["seed"])
    best = out / "gan_best.pt"
    last = out / "gan_last.pt"
    g = build_generator(cfg).to(device)
    if recover(ctx, best).exists():
        state = read_pt(best, cfg)
        if (
            state["step"] == cfg["steps"]
            and cfg["select_after"] < state["best_step"] <= cfg["steps"]
        ):
            g.load_state_dict(state["best_state"])
            for file in ("gan_history.csv", "selection.json"):
                recover(ctx, out / file)
            print("Loaded cGAN generator from step", state["best_step"], best)
            return g.eval(), sha(best)
        raise ValueError(f"Incomplete or ineligible cGAN checkpoint at {best}")
    if ctx.cfg.phase == "generate":
        raise FileNotFoundError(f"Missing {best}. Run --methods CGAN --phase train_gen first.")

    d = ProjectionDiscriminator(cfg["width"], cfg["n_classes"], cfg["n_channels"]).to(device)
    ema = deepcopy(g).eval().requires_grad_(False)
    opt_g = torch.optim.Adam(g.parameters(), lr=cfg["lr"], betas=cfg["betas"])
    opt_d = torch.optim.Adam(d.parameters(), lr=cfg["lr"], betas=cfg["betas"])
    modules = dict(model=g, discriminator=d, ema_model=ema, optimizer=opt_g, optimizer_d=opt_d)
    start, history, best_state, best_step, best_score = 0, [], None, 0, None
    if recover(ctx, last).exists():
        state = read_pt(last, cfg)
        for name, module in modules.items():
            module.load_state_dict(state[name])
        start, history = state["step"], state["history"]
        best_state, best_step, best_score = (
            state["best_state"],
            state["best_step"],
            state["best_score"],
        )
        torch.set_rng_state(state["rng_torch"])
        if device.type == "cuda" and state["rng_cuda"] is not None:
            torch.cuda.set_rng_state(state["rng_cuda"], device)
        del state
        print("Resuming cGAN after step", start)

    # Sample each class uniformly, then draw real examples with replacement.
    # A step-specific NumPy stream keeps the training indices reproducible on resume.
    for step in range(start + 1, cfg["steps"] + 1):
        rng = np.random.default_rng([cfg["seed"], step, 104])
        classes = rng.integers(cfg["n_classes"], size=cfg["batch"])
        indices = np.empty_like(classes)
        for k in np.unique(classes):
            mask = classes == k
            indices[mask] = rng.choice(ctx.pool[k], size=mask.sum(), replace=True)
        real = unit(ctx, ctx.images[indices])
        y = torch.as_tensor(classes, dtype=torch.long, device=device)
        dl, gl = update(g, d, opt_g, opt_d, real, y, cfg)
        update_ema(ema, g, cfg["ema_decay"])
        score = dl**2 + gl**2
        eligible = step > cfg["select_after"]
        history.append(
            dict(step=step, d_loss=dl, g_loss=gl, selection_score=score, eligible=eligible)
        )
        if eligible and (best_score is None or score < best_score):
            best_state, best_step, best_score = cpu_dict(g), step, score
        if step % 100 == 0 or step == cfg["steps"]:
            print(
                f"cGAN {step}/{cfg['steps']} · D={dl:.4f} G={gl:.4f} · best step {best_step or 'pending'}",
                flush=True,
            )
        if step % ctx.cfg.cgan_save_every == 0 or step == cfg["steps"]:
            payload = {name: module.state_dict() for name, module in modules.items()}
            save_pt(
                last,
                dict(
                    **payload,
                    signature=key(cfg),
                    step=step,
                    history=history,
                    best_state=best_state,
                    best_step=best_step,
                    best_score=best_score,
                    rng_torch=torch.get_rng_state(),
                    rng_cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                ),
            )
            pd.DataFrame(history).to_csv(out / "gan_history.csv", index=False)

    if best_state is None:
        raise RuntimeError("No eligible cGAN step. Check --cgan-best-after and --cgan-steps.")
    g.load_state_dict(best_state)
    selection = dict(
        step=cfg["steps"],
        best_step=best_step,
        best_score=best_score,
        select_after=cfg["select_after"],
        selection=cfg["selection"],
    )
    write_json(out / "selection.json", selection)
    save_pt(best, dict(signature=key(cfg), config=cfg, best_state=best_state, **selection))
    return g.eval(), sha(best)


def prepare(ctx, seed, method):
    cfg = gen_config(ctx, seed, method)
    net, checksum = train(ctx, cfg, folder(ctx, "gen_" + method, cfg))

    @torch.no_grad()
    def sample(k, b, rng):
        stream = torch.Generator(device=ctx.device).manual_seed(int(rng.integers(2**63 - 1)))
        z = torch.randn(b, cfg["z_dim"], generator=stream, device=ctx.device)
        y = torch.full((b,), int(k), dtype=torch.long, device=ctx.device)
        return pixels(net(z, y))

    return TrainedGenerator(sample, checksum)
