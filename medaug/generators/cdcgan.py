"""Quyet's cDCGAN from notebook 03. Train on real images and sample with EMA."""

import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torchvision.utils import save_image

from ..checkpoints import folder, read_pt, recover, save_pt
from ..files import key, sha
from ..models.cdcgan import CDCGANDiscriminator, CDCGANGenerator, EMAModel
from ..training import seed_all
from .base import TrainedGenerator

NO_FLIP_DATASETS = {"organamnist", "organcmnist", "organsmnist", "chestmnist", "pneumoniamnist"}


def gen_config(ctx, seed, method):
    cfg = ctx.cfg
    per_epoch = max(1, len(ctx.targets) // cfg.cdcgan_batch)
    epochs = min(400, max(cfg.cdcgan_epochs, math.ceil(cfg.cdcgan_min_steps / per_epoch)))
    if cfg.smoke:
        epochs, per_epoch = 1, 2
    return dict(
        method=method,
        seed=seed,
        dataset=cfg.dataset,
        data=key(ctx.data),
        model_name="cDCGAN",
        n_classes=ctx.n_classes,
        n_channels=ctx.channels,
        z_dim=100,
        embed_dim=32,
        ngf=64,
        ndf=64,
        d_conditioning="projection",
        use_spectral_norm=True,
        d_dropout=0.1,
        lr_g=2e-4,
        lr_d=2e-4,
        betas=(0.5, 0.999),
        real_label_smooth=0.9,
        ema_decay=0.999,
        lambda_ms=0.25,
        use_flip=cfg.dataset not in NO_FLIP_DATASETS,
        batch_size=cfg.cdcgan_batch,
        epochs=epochs,
        steps_per_epoch=per_epoch,
        steps=per_epoch * epochs,
    )


def sampling_config(ctx, method):
    return dict(weights="ema", sampler="class_seed_normal_v1")


def build_generator(cfg):
    return CDCGANGenerator(
        cfg["z_dim"], cfg["n_classes"], cfg["n_channels"], cfg["embed_dim"], cfg["ngf"]
    )


def save_checkpoint(
    path: Path, epoch: int, global_step: int, state_bundle: Dict, history: List[Dict]
) -> None:
    """Save the full training state (written via a temp file so an interruption cannot corrupt the checkpoint)."""
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "G_state_dict": state_bundle["G"].state_dict(),
        "G_ema_state_dict": state_bundle["G_ema"].state_dict(),
        "D_state_dict": state_bundle["D"].state_dict(),
        "opt_G_state_dict": state_bundle["opt_G"].state_dict(),
        "opt_D_state_dict": state_bundle["opt_D"].state_dict(),
        "rng_python": random.getstate(),
        "signature": key(state_bundle["run_config"]),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "history": history,
        "config": state_bundle["run_config"],
    }
    save_pt(path, state)


def load_checkpoint(path: Path, state_bundle: Dict) -> Tuple[int, int, List[Dict]]:
    """Restore a checkpoint; returns (last finished epoch, global_step, history)."""
    ckpt = read_pt(path, state_bundle["run_config"])
    state_bundle["G"].load_state_dict(ckpt["G_state_dict"])
    state_bundle["G_ema"].load_state_dict(ckpt["G_ema_state_dict"])
    state_bundle["D"].load_state_dict(ckpt["D_state_dict"])
    state_bundle["opt_G"].load_state_dict(ckpt["opt_G_state_dict"])
    state_bundle["opt_D"].load_state_dict(ckpt["opt_D_state_dict"])
    random.setstate(ckpt["rng_python"])
    torch.set_rng_state(ckpt["rng_torch"].cpu())
    if ckpt.get("rng_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_cuda"]])
    return int(ckpt["epoch"]), int(ckpt["global_step"]), list(ckpt.get("history", []))


def save_loss_curves(df_hist: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(df_hist["epoch"], df_hist["d_loss"], label="D_loss")
    axes[0].plot(df_hist["epoch"], df_hist["g_loss"], label="G_loss")
    axes[0].set_title("Adversarial Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(df_hist["epoch"], df_hist["d_real_score"], label="D(real)")
    axes[1].plot(df_hist["epoch"], df_hist["d_fake_score"], label="D(fake)")
    axes[1].set_title("Discriminator Scores (prob. of 'real')")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_dir / "loss_curves.png", dpi=150)
    plt.close(fig)


def train(ctx, cfg, out_dir):
    DEVICE = ctx.device
    dataset_flag, model_seed = cfg["dataset"], cfg["seed"]
    n_classes, Z_DIM = cfg["n_classes"], cfg["z_dim"]
    REAL_LABEL_SMOOTH, LAMBDA_MS = cfg["real_label_smooth"], cfg["lambda_ms"]
    seed_all(model_seed)
    G = build_generator(cfg).to(DEVICE)
    final_ckpt_path = out_dir / "final_cdcgan.pt"
    latest_ckpt = out_dir / "latest_checkpoint.pt"
    if recover(ctx, final_ckpt_path).exists():
        obj = read_pt(final_ckpt_path, cfg)
        G.load_state_dict(obj["G_ema_state_dict"])
        for name in ("train_history.csv", "loss_curves.png"):
            recover(ctx, out_dir / name)
        print("Reloaded EMA", final_ckpt_path)
        return G.eval(), sha(final_ckpt_path)
    if ctx.cfg.phase == "generate":
        raise FileNotFoundError(
            f"Missing {final_ckpt_path}. Run --methods CDCGAN --phase train_gen first."
        )

    D = CDCGANDiscriminator(
        n_classes, cfg["n_channels"], cfg["ndf"], cfg["use_spectral_norm"], cfg["d_dropout"]
    ).to(DEVICE)
    G_ema = EMAModel(G, cfg["ema_decay"])
    opt_G = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=cfg["betas"])
    opt_D = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"], betas=cfg["betas"])
    state_bundle = dict(G=G, D=D, G_ema=G_ema, opt_G=opt_G, opt_D=opt_D, run_config=cfg)
    src_criterion = nn.BCEWithLogitsLoss()
    batch = cfg["batch_size"]
    run_epochs = cfg["epochs"]
    steps_per_ep = cfg["steps_per_epoch"]
    save_every = max(10, run_epochs // 6)
    print(f"cDCGAN · {run_epochs} epoch · {cfg['steps']} steps · batch {batch}")
    grid_dir = out_dir / "sample_grids"
    grid_dir.mkdir(exist_ok=True)
    # Sample with replacement and weight each image by the inverse of its class count.
    targets = torch.as_tensor(ctx.targets, dtype=torch.long)
    weights = torch.bincount(targets)[targets].double().reciprocal()

    samples_per_class_grid = 8
    grid_rng = torch.Generator(device=DEVICE).manual_seed(model_seed)
    fixed_z = torch.randn(
        n_classes * samples_per_class_grid, Z_DIM, generator=grid_rng, device=DEVICE
    )
    fixed_y = torch.arange(n_classes, device=DEVICE).repeat_interleave(samples_per_class_grid)

    @torch.no_grad()
    def save_fixed_class_grid(generator: nn.Module, save_path: Path) -> None:
        generator.eval()
        imgs = torch.cat(
            [generator(z, y).cpu() for z, y in zip(fixed_z.split(batch), fixed_y.split(batch))]
        )
        imgs = (imgs.clamp(-1.0, 1.0) + 1.0) * 0.5
        save_image(imgs, save_path, nrow=samples_per_class_grid, padding=2)

    history: List[Dict] = []
    global_step = 0
    start_epoch = 1
    prior_elapsed = 0.0
    if recover(ctx, latest_ckpt).exists():
        last_epoch, global_step, history = load_checkpoint(latest_ckpt, state_bundle)
        start_epoch = last_epoch + 1
        prior_elapsed = history[-1]["elapsed_sec"] if history else 0.0
        print(
            f"[RESUME] Loaded {latest_ckpt.name}: continuing from epoch {start_epoch} (global_step={global_step})"
        )

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
    start_time = time.time() - prior_elapsed

    use_flip = cfg["use_flip"]

    collapse_streak = 0
    for record in reversed(history):
        if record["epoch"] < 8 or abs(record["d_real_score"] - record["d_fake_score"]) >= 0.02:
            break
        collapse_streak += 1
    for epoch in range(start_epoch, run_epochs + 1):
        G.train()
        D.train()
        ep_d = ep_g = ep_d_real = ep_d_fake = ep_logit_std = ep_ms = 0.0
        n_batches = 0

        ids = torch.multinomial(weights, batch * steps_per_ep, replacement=True)
        for indices in ids.split(batch):
            real_imgs = ctx.images[indices].to(DEVICE, dtype=torch.float32).div_(127.5).sub_(1)
            real_labels = targets[indices].to(DEVICE)
            bsz = real_imgs.size(0)

            if use_flip:
                if random.random() < 0.5:
                    real_imgs = torch.flip(real_imgs, dims=[3])
                if dataset_flag != "octmnist" and random.random() < 0.5:
                    real_imgs = torch.flip(real_imgs, dims=[2])

            real_targets = torch.full((bsz,), REAL_LABEL_SMOOTH, device=DEVICE)
            fake_targets = torch.zeros(bsz, device=DEVICE)

            # ---------- 1. Discriminator update ----------
            opt_D.zero_grad(set_to_none=True)
            real_logit = D(real_imgs, real_labels)
            d_loss_real = src_criterion(real_logit, real_targets)

            z = torch.randn(bsz, Z_DIM, device=DEVICE)
            gen_labels = torch.randint(0, n_classes, (bsz,), device=DEVICE)
            with torch.no_grad():
                fake_imgs_detached = G(z, gen_labels)  # detached: G is not updated in this step
            fake_logit = D(fake_imgs_detached, gen_labels)
            d_loss_fake = src_criterion(fake_logit, fake_targets)

            d_loss = 0.5 * (d_loss_real + d_loss_fake)
            d_loss.backward()
            opt_D.step()

            # ---------- 2. Generator update ----------
            opt_G.zero_grad(set_to_none=True)
            for p in D.parameters():
                p.requires_grad_(False)  # freeze D during the G step

            # Paired batch (as in ACGAN): 2 different z per label so the mode-seeking term can compare them
            half = bsz // 2
            y_half = torch.randint(0, n_classes, (half,), device=DEVICE)
            gen_labels2 = torch.cat([y_half, y_half], dim=0)
            z2 = torch.randn(bsz, Z_DIM, device=DEVICE)
            fake_imgs = G(z2, gen_labels2)
            g_logit = D(fake_imgs, gen_labels2)
            g_loss = src_criterion(
                g_logit, torch.ones(bsz, device=DEVICE)
            )  # adversarial part (logged)

            img_diff = torch.mean(torch.abs(fake_imgs[:half] - fake_imgs[half:]))
            z_diff = torch.mean(torch.abs(z2[:half] - z2[half:]))
            g_ms_loss = 1.0 / (img_diff / (z_diff + 1e-5) + 0.1)
            (g_loss + LAMBDA_MS * g_ms_loss).backward()
            opt_G.step()

            for p in D.parameters():
                p.requires_grad_(True)

            global_step += 1
            G_ema.update(G, global_step)

            ep_d += float(d_loss.item())
            ep_g += float(g_loss.item())
            ep_d_real += float(torch.sigmoid(real_logit).mean().item())
            ep_d_fake += float(torch.sigmoid(fake_logit).mean().item())
            ep_logit_std += float(real_logit.detach().std().item())
            ep_ms += float(g_ms_loss.item())
            n_batches += 1

        elapsed = time.time() - start_time
        row = {
            "epoch": epoch,
            "global_step": global_step,
            "d_loss": ep_d / n_batches,
            "g_loss": ep_g / n_batches,
            "d_real_score": ep_d_real / n_batches,
            "d_fake_score": ep_d_fake / n_batches,
            "d_logit_std": ep_logit_std / n_batches,
            "g_ms_loss": ep_ms / n_batches,
            "elapsed_sec": round(elapsed, 2),
        }
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError(f"cDCGAN encountered NaN/Inf at epoch {epoch}.")
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "train_history.csv", index=False)

        # ---- collapse guard: a dead D outputs the same value for every image ----
        dead = epoch >= 8 and abs(row["d_real_score"] - row["d_fake_score"]) < 0.02
        collapse_streak = collapse_streak + 1 if dead else 0
        if collapse_streak >= 5:
            msg = (
                f"[COLLAPSE] D(real) ~ D(fake) for 5 epochs, now at epoch {epoch} "
                f"(D(real)={row['d_real_score']:.3f}, D(fake)={row['d_fake_score']:.3f}, "
                f"logit_std={row['d_logit_std']:.4f}). Generator cannot learn."
            )
            print(msg)
            save_loss_curves(pd.DataFrame(history), out_dir)
            raise RuntimeError(msg + " Check the training history and try a different seed.")

        if epoch == 1 or epoch % save_every == 0 or epoch == run_epochs:
            save_checkpoint(
                final_ckpt_path if epoch == run_epochs else latest_ckpt,
                epoch,
                global_step,
                state_bundle,
                history,
            )
            save_fixed_class_grid(G_ema.ema, grid_dir / f"grid_epoch_{epoch:03d}.png")
            print(
                f"Epoch {epoch:3d}/{run_epochs} | "
                f"D_loss={row['d_loss']:.4f}, G_loss={row['g_loss']:.4f} | "
                f"D(real)={row['d_real_score']:.3f}, D(fake)={row['d_fake_score']:.3f}, logit_std={row['d_logit_std']:.3f}, MS={row['g_ms_loss']:.2f} | "
                f"time={elapsed:.1f}s"
            )

    save_loss_curves(pd.DataFrame(history), out_dir)
    latest_ckpt.unlink(missing_ok=True)
    return G_ema.ema.eval(), sha(final_ckpt_path)


def prepare(ctx, seed, method):
    cfg = gen_config(ctx, seed, method)
    net, checksum = train(ctx, cfg, folder(ctx, "gen_" + method, cfg))

    @torch.no_grad()
    def sample(k, b, rng):
        local = torch.Generator(device=ctx.device).manual_seed(int(rng.integers(2**63 - 1)))
        z = torch.randn(b, cfg["z_dim"], device=ctx.device, generator=local)
        y = torch.full((b,), int(k), device=ctx.device, dtype=torch.long)
        x = net(z, y)
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"cDCGAN generated NaN/Inf for class {k}. Check the checkpoint.")
        return ((x.clamp(-1, 1) + 1) * 127.5).round().to(device="cpu", dtype=torch.uint8)

    return TrainedGenerator(sample, checksum)
