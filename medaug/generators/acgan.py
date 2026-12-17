"""G3_v5. ReACGAN with D2D-CE, DiffAugment, EMA and SLERP sampling."""

import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from ..checkpoints import folder, read_pt, recover, save_pt
from ..files import key, sha
from ..models.reacgan import (
    EMAModel,
    ReACGANv5Discriminator,
    ReACGANv5Generator,
    d2d_ce_loss_d,
    d2d_ce_loss_g,
    diff_augment_channel_aware,
    fix_spectral_norm_ema,
)
from ..training import seed_all
from .base import TrainedGenerator
from .slerp import make_sampler, selection_config

Z_DIM = 100
EMBED_DIM = 64
NGF = 64
NDF = 64
PROJ_DIM = 128


LR_G = 1e-4
LR_D = 3e-4
BETAS = (0.0, 0.999)
AUX_WEIGHT_D = 0.50
AUX_WEIGHT_G = 0.40
D2D_TAU = 0.25
D2D_MARGIN_POS = 0.80
DIFFAUG_PROB = 0.70
EMA_DECAY = 0.999

LAMBDA_MS = 0.05


def gen_config(ctx, seed, method):
    batch = ctx.cfg.gan_batch
    per_epoch = max(1, len(ctx.targets) // batch)
    epochs = min(400, max(ctx.cfg.gan_epochs, int(np.ceil(ctx.cfg.gan_min_steps / per_epoch))))
    return dict(
        seed=seed,
        model_seed=seed,
        method=method,
        data=key(ctx.data),
        dataset=ctx.cfg.dataset,
        n_classes=ctx.n_classes,
        n_channels=ctx.channels,
        model_name="ReACGAN_v5",
        z_dim=Z_DIM,
        embed_dim=EMBED_DIM,
        ngf=NGF,
        ndf=NDF,
        proj_dim=PROJ_DIM,
        lr_g=LR_G,
        lr_d=LR_D,
        betas=BETAS,
        aux_d=AUX_WEIGHT_D,
        aux_g=AUX_WEIGHT_G,
        tau=D2D_TAU,
        margin=D2D_MARGIN_POS,
        diffaug=DIFFAUG_PROB,
        ema=EMA_DECAY,
        ms=LAMBDA_MS,
        epochs=epochs,
        batch=batch,
        steps_per_epoch=per_epoch,
        steps=2 if ctx.cfg.smoke else epochs * per_epoch,
    )


def sampling_config(ctx, method):
    return selection_config(ctx)


def train(ctx, cfg, out):
    DEVICE = ctx.device
    n_classes, n_channels = ctx.n_classes, ctx.channels
    dataset_flag = ctx.cfg.dataset
    model_seed = cfg["seed"]
    seed_all(model_seed)
    final = out / "final_reacgan_v5.pt"
    last = out / "last.pt"
    G = ReACGANv5Generator(Z_DIM, n_classes, n_channels, EMBED_DIM, NGF).to(DEVICE)
    D = ReACGANv5Discriminator(n_classes, n_channels, NDF, PROJ_DIM).to(DEVICE)

    if recover(ctx, final).exists():
        ck = read_pt(final, cfg)
        G.load_state_dict(ck["G_state_dict"])
        D.load_state_dict(ck["D_state_dict"])
        print("Reloaded", final)
        return G.eval(), D.eval(), sha(final)
    if ctx.cfg.phase == "generate":
        raise FileNotFoundError(f"Missing {final}. Run --phase train_gen first.")
    G_ema = EMAModel(G, decay=EMA_DECAY)

    opt_G = torch.optim.Adam(G.parameters(), lr=LR_G, betas=BETAS)
    opt_D = torch.optim.Adam(D.parameters(), lr=LR_D, betas=BETAS)

    history = []
    global_step = 0
    start = 0
    if recover(ctx, last).exists():
        ck = read_pt(last, cfg)
        for module, name in [(G, "G"), (D, "D"), (G_ema.ema, "ema"), (opt_G, "og"), (opt_D, "od")]:
            module.load_state_dict(ck[name])
        global_step, start, history = ck["step"], ck["epoch"], ck["history"]
        del ck
    grid_dir = out / "sample_grids"
    grid_dir.mkdir(exist_ok=True)
    run_epochs = cfg["epochs"]
    grid_rng = torch.Generator(device=DEVICE).manual_seed(model_seed)
    fixed_z = torch.randn(n_classes * 8, Z_DIM, generator=grid_rng, device=DEVICE)
    fixed_y = torch.arange(n_classes, device=DEVICE).repeat_interleave(8)

    start_time = time.time()
    print("ReACGAN v5", cfg["steps"], "steps · starting at", global_step)
    for epoch in range(start + 1, run_epochs + 1):
        seed_all((model_seed + epoch - 1) % (2**32))
        G.train()
        D.train()
        ep_d_src = ep_d_cls = ep_g_src = ep_r_acc = ep_f_acc = 0.0
        n_batches = 0

        rng = np.random.default_rng([model_seed, epoch])
        for _ in range(min(cfg["steps_per_epoch"], cfg["steps"] - global_step)):
            labs = rng.integers(n_classes, size=cfg["batch"])
            ix = np.array([rng.choice(ctx.pool[k]) for k in labs])
            real_imgs = ctx.images[ix].to(DEVICE).float() / 127.5 - 1
            real_labels = torch.as_tensor(labs, device=DEVICE, dtype=torch.long)
            bsz = real_imgs.size(0)

            if dataset_flag not in {
                "organamnist",
                "organcmnist",
                "organsmnist",
                "chestmnist",
                "pneumoniamnist",
            }:
                if random.random() < 0.5:
                    real_imgs = torch.flip(real_imgs, dims=[3])
                if dataset_flag != "octmnist" and random.random() < 0.5:
                    real_imgs = torch.flip(real_imgs, dims=[2])

            # 1. Update D (Hinge + ReACGAN D2D-CE)
            opt_D.zero_grad(set_to_none=True)
            r_src, r_emb, proxies = D(diff_augment_channel_aware(real_imgs, p=DIFFAUG_PROB))
            d_src_real = F.relu(1.0 - r_src).mean()
            d_cls_real = d2d_ce_loss_d(r_emb, proxies, real_labels, tau=D2D_TAU, m_p=D2D_MARGIN_POS)

            z = torch.randn(bsz, Z_DIM, device=DEVICE)
            gen_labels = torch.randint(0, n_classes, (bsz,), device=DEVICE)
            with torch.no_grad():
                fake_det = G(z, gen_labels)
            f_src_d, _, _ = D(diff_augment_channel_aware(fake_det, p=DIFFAUG_PROB))
            d_src_fake = F.relu(1.0 + f_src_d).mean()

            d_src_loss = 0.5 * (d_src_real + d_src_fake)
            (d_src_loss + AUX_WEIGHT_D * d_cls_real).backward()
            opt_D.step()

            # 2. Update G (Hinge + ReACGAN Proxy-CE + Gentle MSGAN)
            opt_G.zero_grad(set_to_none=True)
            for p in D.parameters():
                p.requires_grad_(False)

            half = bsz // 2
            y_half = torch.randint(0, n_classes, (half,), device=DEVICE)
            gen_labels2 = torch.cat([y_half, y_half], dim=0)
            z2 = torch.randn(bsz, Z_DIM, device=DEVICE)
            fake_imgs = G(z2, gen_labels2)

            g_src, g_emb, g_proxies = D(diff_augment_channel_aware(fake_imgs, p=DIFFAUG_PROB))
            g_src_loss = -g_src.mean()
            g_cls_loss = d2d_ce_loss_g(
                g_emb, g_proxies, gen_labels2, tau=D2D_TAU, m_p=D2D_MARGIN_POS
            )

            img_diff = torch.mean(torch.abs(fake_imgs[:half] - fake_imgs[half:]))
            z_diff = torch.mean(torch.abs(z2[:half] - z2[half:]))
            g_ms_loss = 1.0 / (img_diff / (z_diff + 1e-5) + 0.1)

            (g_src_loss + AUX_WEIGHT_G * g_cls_loss + LAMBDA_MS * g_ms_loss).backward()
            if not torch.isfinite(d_src_loss + g_src_loss + d_cls_real + g_cls_loss + g_ms_loss):
                raise FloatingPointError("Non-finite ReACGAN loss")
            opt_G.step()

            for p in D.parameters():
                p.requires_grad_(True)

            global_step += 1
            G_ema.update(G, global_step)

            with torch.no_grad():
                ep_r_acc += float(
                    ((r_emb @ proxies.T).argmax(1) == real_labels).float().mean().item()
                )
                ep_f_acc += float(
                    ((g_emb @ g_proxies.T).argmax(1) == gen_labels2).float().mean().item()
                )
            ep_d_src += float(d_src_loss.item())
            ep_d_cls += float(d_cls_real.item())
            ep_g_src += float(g_src_loss.item())
            n_batches += 1

        elapsed = time.time() - start_time
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "d_src_loss": ep_d_src / n_batches,
            "d_cls_loss": ep_d_cls / n_batches,
            "g_src_loss": ep_g_src / n_batches,
            "d_real_cls_acc": ep_r_acc / n_batches,
            "d_fake_cls_acc": ep_f_acc / n_batches,
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(row)

        if epoch == 1 or epoch % 25 == 0 or epoch == run_epochs:
            G_ema.sync_spectral_norm()
            with torch.no_grad():
                G_ema.ema.eval()
                imgs_g = (G_ema.ema(fixed_z, fixed_y).clamp(-1.0, 1.0) + 1.0) * 0.5
                save_image(imgs_g, grid_dir / f"grid_ema_epoch_{epoch:03d}.png", nrow=8, padding=2)
            print(
                f"  Epoch {epoch:3d}/{run_epochs} | D_src={row['d_src_loss']:.3f}, D_cls={row['d_cls_loss']:.3f} | "
                f"G_src={row['g_src_loss']:.3f} | D_acc={row['d_real_cls_acc']:.3f}, G_acc={row['d_fake_cls_acc']:.3f} | {elapsed:.1f}s"
            )

        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if epoch % 5 == 0 or epoch == 1 or epoch == run_epochs:
            save_pt(
                last,
                dict(
                    signature=key(cfg),
                    epoch=epoch,
                    step=global_step,
                    history=history,
                    G=G.state_dict(),
                    D=D.state_dict(),
                    ema=G_ema.state_dict(),
                    og=opt_G.state_dict(),
                    od=opt_D.state_dict(),
                ),
            )
    G_ema.sync_spectral_norm()
    fix_spectral_norm_ema(G, n_iters=30)
    save_pt(
        final,
        dict(
            signature=key(cfg),
            G_state_dict=G.state_dict(),
            D_state_dict=D.state_dict(),
            G_ema_state_dict=G_ema.state_dict(),
            config=cfg,
            step=global_step,
        ),
    )
    return G.eval(), D.eval(), sha(final)


def prepare(ctx, seed, method):
    cfg = gen_config(ctx, seed, method)
    out = folder(ctx, "gen_" + method, cfg)
    g, d, weights = train(ctx, cfg, out)
    return TrainedGenerator(make_sampler(ctx, seed, g, d, out), weights)
