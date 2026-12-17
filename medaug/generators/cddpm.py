"""G4. Train a noise predictor and sample with DDPM using EMA weights."""

import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from ..checkpoints import folder, read_pt, recover, save_pt
from ..evaluation import NO_FLIP
from ..files import key, sha
from ..images import pixels, plot_save
from ..models.ddpm import UNet
from ..training import seed_all
from .base import TrainedGenerator


def gen_config(ctx, seed, method):
    cfg = ctx.cfg
    return dict(
        method=method,
        seed=seed,
        data=key(ctx.data),
        version="cddpm04_v1",
        SIZE=64,
        BATCH=cfg.ddpm_batch,
        LR=1e-4,
        MAX_STEPS=cfg.ddpm_steps,
        CKPT_EVERY=cfg.ddpm_ckpt_every,
        BASE_CH=32,
        T_STEPS=cfg.ddpm_timesteps,
        BALANCED=True,
        EMA_DECAY=0.9995,
        flip=cfg.dataset not in NO_FLIP,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
    )


def sampling_config(ctx, method):
    return dict(scheduler="ddpm_ancestral", sample_batch=ctx.cfg.ddpm_sample_batch, min_std=3)


def train(ctx, cfg, out, sched):
    DEVICE = ctx.device
    C, K = ctx.channels, ctx.n_classes
    model = UNet(C, K, cfg["BASE_CH"]).to(DEVICE)
    final = out / "ema.pt"
    if recover(ctx, final).exists():
        model.load_state_dict(read_pt(final, cfg)["model"])
        print("Reloaded", final)
        return model.eval(), sha(final)
    if ctx.cfg.phase == "generate":
        raise FileNotFoundError(f"Missing {final}. Run --phase train_gen first.")
    X = ctx.images.to(DEVICE)
    Y = torch.as_tensor(ctx.targets, device=DEVICE)
    use_flip = cfg["flip"]
    DDPM_CFG = cfg
    w = (1.0 / torch.bincount(Y, minlength=K).float())[Y]

    opt = torch.optim.AdamW(model.parameters(), lr=DDPM_CFG["LR"], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    ckpt_path = out / "ckpt.pt"
    step, loss_log, train_secs = 0, [], 0.0

    if recover(ctx, ckpt_path).exists():
        ck = read_pt(ckpt_path, cfg)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])

        if DEVICE.type == "cuda" and ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        step, loss_log, train_secs = ck["step"], ck["loss_log"], ck["train_secs"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if DEVICE.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())

        print("Resuming CDDPM from step", step)
        del ck

    def save_ckpt():
        save_pt(
            ckpt_path,
            dict(
                signature=key(cfg),
                model=model.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                scaler=scaler.state_dict(),
                step=step,
                loss_log=loss_log,
                train_secs=train_secs,
                rng_cpu=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None,
                config=dict(DATASET=ctx.cfg.dataset, SEED=cfg["seed"], **cfg),
            ),
        )

    model.train()
    t0 = time.time()
    run_loss = []
    while step < cfg["MAX_STEPS"]:
        idx = (
            torch.multinomial(w, DDPM_CFG["BATCH"], replacement=True)
            if DDPM_CFG["BALANCED"]
            else torch.randint(0, len(X), (DDPM_CFG["BATCH"],), device=DEVICE)
        )
        x0 = X[idx].float() / 127.5 - 1.0
        y = Y[idx]
        if use_flip:
            f = torch.rand(DDPM_CFG["BATCH"], device=DEVICE) < 0.5
            x0 = torch.where(f[:, None, None, None], x0.flip(3), x0)

        t = torch.randint(0, DDPM_CFG["T_STEPS"], (DDPM_CFG["BATCH"],), device=DEVICE)
        noise = torch.randn_like(x0)
        xt = sched.add_noise(x0, noise, t)

        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            pred = model(xt, t, y)
        loss = F.mse_loss(pred.float(), noise)

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite CDDPM loss")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        step += 1
        d = min(DDPM_CFG["EMA_DECAY"], (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - d)

        run_loss.append(loss.item())

        if step % cfg["CKPT_EVERY"] == 0 or step == cfg["MAX_STEPS"]:
            avg = float(np.mean(run_loss))
            loss_log.append((step, avg))
            run_loss.clear()
            train_secs += time.time() - t0
            print(f"CDDPM {step}/{cfg['MAX_STEPS']} MSE={avg:.5f}", flush=True)
            save_ckpt()
            pd.DataFrame(loss_log, columns=["step", "mse"]).to_csv(out / "history.csv", index=False)
            t0 = time.time()
    fig, ax = plt.subplots()
    ax.plot(*zip(*loss_log))
    ax.set(xlabel="Step", ylabel="MSE")
    plot_save(fig, out / "loss_curve.png")
    save_pt(
        final,
        dict(
            signature=key(cfg), model=ema.state_dict(), step=step, config=cfg, train_secs=train_secs
        ),
    )
    return ema.eval(), sha(final)


def prepare(ctx, seed, method):
    from diffusers import DDPMScheduler

    seed_all(seed)
    DDPM_CFG = gen_config(ctx, seed, method)
    out = folder(ctx, "gen_" + method, DDPM_CFG)
    DEVICE, C = ctx.device, ctx.channels
    sched = DDPMScheduler(
        num_train_timesteps=DDPM_CFG["T_STEPS"],
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
        clip_sample=True,
    )

    ema, weights = train(ctx, DDPM_CFG, out, sched)

    @torch.no_grad()
    def sample_batch(labels, gen):
        B = len(labels)
        y_b = torch.as_tensor(labels, device=DEVICE, dtype=torch.long)
        x_b = torch.randn(B, C, DDPM_CFG["SIZE"], DDPM_CFG["SIZE"], generator=gen, device=DEVICE)
        sched.set_timesteps(DDPM_CFG["T_STEPS"])
        for t_step in sched.timesteps:
            tb = torch.full((B,), int(t_step), device=DEVICE, dtype=torch.long)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                eps = ema(x_b, tb, y_b)
            x_b = sched.step(eps.float(), t_step, x_b, generator=gen).prev_sample
        return x_b.clamp(-1, 1)

    def sample(k, b, rng):
        gen = torch.Generator(device=DEVICE).manual_seed(int(rng.integers(2**62)))
        return pixels(sample_batch([k] * b, gen))

    return TrainedGenerator(sample, weights)
