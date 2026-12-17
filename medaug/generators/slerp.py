"""Gradient-based latent inversion, interpolation and sample selection using real training data."""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..checkpoints import read_pt, recover, save_pt
from ..evaluation import classifier, group_transform
from ..files import key, write_json
from ..models.reacgan import forward_multiscale_resnet
from ..training import seed_all

Z_DIM = 100
FILTER_CLF_LR = 1e-3

INVERT_LR_START = 0.07
INVERT_LR_END = 0.004

LATENT_KNN_K = 5
SLERP_ALPHA_MIN = 0.15
SLERP_ALPHA_MAX = 0.40
SLERP_NOISE_SIGMA = 0.20
SHELL_SCALE_MIN = 0.95
SHELL_SCALE_MAX = 1.05

VALID_MARGIN_STRICT = 0.05
SAMPLING_BATCH = 128


def selection_config(ctx):
    return dict(
        sampler="joint_slerp_v5",
        bank=ctx.cfg.gan_bank,
        iterations=ctx.cfg.gan_invert_steps,
        inversion_batch=ctx.cfg.gan_invert_batch,
        candidates=ctx.cfg.gan_candidates,
        filter_steps=ctx.cfg.gan_filter_steps,
        filter_lr=FILTER_CLF_LR,
        knn=LATENT_KNN_K,
        alpha=[SLERP_ALPHA_MIN, SLERP_ALPHA_MAX],
        sigma=SLERP_NOISE_SIGMA,
        radius=[SHELL_SCALE_MIN, SHELL_SCALE_MAX],
        margin=VALID_MARGIN_STRICT,
        inversion_lr=[INVERT_LR_START, INVERT_LR_END],
    )


def train_filter(ctx, seed, out):
    sig = dict(seed=seed, steps=ctx.cfg.gan_filter_steps, lr=FILTER_CLF_LR, data=key(ctx.data))
    path = out / ("filter_" + key(sig) + ".pt")
    seed_all((seed + 9000) % (2**32))
    clf = classifier(ctx)
    if recover(ctx, path).exists():
        clf.load_state_dict(read_pt(path, sig)["model"])
        return clf.eval()
    opt = torch.optim.AdamW(clf.parameters(), lr=FILTER_CLF_LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sig["steps"])
    rng = np.random.default_rng(seed + 9000)
    clf.train()
    for _ in range(sig["steps"]):
        labs = rng.integers(ctx.n_classes, size=4 if ctx.cfg.smoke else 32)
        ids = np.array([rng.choice(ctx.pool[k]) for k in labs])
        x = group_transform(ctx, ctx.images[ids], rng)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(clf(x), torch.as_tensor(labs, dtype=torch.long, device=ctx.device))
        loss.backward()
        opt.step()
        sch.step()
    save_pt(path, dict(signature=key(sig), model=clf.state_dict()))
    return clf.eval()


def slerp_batch(z_a: torch.Tensor, z_b: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    a_norm = F.normalize(z_a, dim=1, eps=1e-8)
    b_norm = F.normalize(z_b, dim=1, eps=1e-8)
    dot = (a_norm * b_norm).sum(dim=1, keepdim=True).clamp(-0.9995, 0.9995)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega).clamp(min=1e-6)
    s_a = torch.sin((1.0 - alpha) * omega) / sin_omega
    s_b = torch.sin(alpha * omega) / sin_omega
    near_col = (omega.abs() < 1e-3).float()
    w_a = near_col * (1.0 - alpha) + (1.0 - near_col) * s_a
    w_b = near_col * alpha + (1.0 - near_col) * s_b
    out_dir = F.normalize(w_a * a_norm + w_b * b_norm, dim=1, eps=1e-8)
    r_a = z_a.norm(dim=1, keepdim=True)
    r_b = z_b.norm(dim=1, keepdim=True)
    return out_dir * ((1.0 - alpha) * r_a + alpha * r_b)


@torch.enable_grad()
def invert_real_minority_latents_joint(
    ctx,
    G_model: nn.Module,
    D_model: nn.Module,
    filter_clf: nn.Module,
    real_imgs_m11: torch.Tensor,
    cls_id: int,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    DEVICE = ctx.device
    USE_AMP = DEVICE.type == "cuda"
    INIT_POOL_SIZE = ctx.cfg.gan_bank
    INVERT_STEPS = ctx.cfg.gan_invert_steps
    INVERT_BATCH = ctx.cfg.gan_invert_batch
    G_model.eval()
    D_model.eval()
    filter_clf.eval()
    for mod in [G_model, D_model, filter_clf]:
        for p in mod.parameters():
            p.requires_grad_(False)

    N = real_imgs_m11.size(0)
    rng = torch.Generator(device=DEVICE).manual_seed(seed + cls_id * 53)

    with torch.no_grad():
        z_bank = torch.randn(INIT_POOL_SIZE, Z_DIM, generator=rng, device=DEVICE)
        bank_feats, bank_pix16 = [], []
        for st in range(0, INIT_POOL_SIZE, SAMPLING_BATCH):
            zb = z_bank[st : st + SAMPLING_BATCH]
            yb = torch.full((zb.size(0),), cls_id, dtype=torch.long, device=DEVICE)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                xb_g = G_model(zb, yb).clamp(-1.0, 1.0)
                xb_01 = (xb_g + 1.0) * 0.5
                _, pf, _ = forward_multiscale_resnet(filter_clf, (xb_01 - mean_t) / std_t)
                p16 = F.normalize(F.avg_pool2d(xb_g, 4).flatten(1), dim=1, eps=1e-8)
            bank_feats.append(pf.float())
            bank_pix16.append(p16.float())
        bank_feats_t = torch.cat(bank_feats, dim=0)
        bank_pix16_t = torch.cat(bank_pix16, dim=0)

        real_feats_list, z_init_list = [], []
        for st in range(0, N, INVERT_BATCH):
            xr = real_imgs_m11[st : st + INVERT_BATCH].to(DEVICE)
            xr_01 = (xr + 1.0) * 0.5
            _, rf, _ = forward_multiscale_resnet(filter_clf, (xr_01 - mean_t) / std_t)
            r16 = F.normalize(F.avg_pool2d(xr, 4).flatten(1), dim=1, eps=1e-8)
            score = 0.60 * (rf @ bank_feats_t.T) + 0.40 * (r16 @ bank_pix16_t.T)
            z_init_list.append(z_bank[score.argmax(dim=1)].detach().clone())
            real_feats_list.append(rf.detach().cpu())

        z_init_all = torch.cat(z_init_list, dim=0)
        real_feats_all = torch.cat(real_feats_list, dim=0)
        del z_bank, bank_feats_t, bank_pix16_t

    z_out_list = []
    rec_l1_sum = 0.0
    rec_cos_sum = 0.0
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    for st in range(0, N, INVERT_BATCH):
        xb = real_imgs_m11[st : st + INVERT_BATCH].to(DEVICE)
        bsz = xb.size(0)
        yb = torch.full((bsz,), cls_id, dtype=torch.long, device=DEVICE)
        xb_norm = ((xb + 1.0) * 0.5 - mean_t) / std_t

        with torch.no_grad():
            _, r_pen, (r_f2, r_f3, r_f4) = forward_multiscale_resnet(filter_clf, xb_norm)
            _, _, _, (r_dh2, r_dh4) = D_model(xb, return_feats=True)
            r_pen, r_f2, r_f3, r_f4 = r_pen.detach(), r_f2.detach(), r_f3.detach(), r_f4.detach()
            r_dh2, r_dh4 = r_dh2.detach(), r_dh4.detach()

        z = z_init_all[st : st + bsz].detach().float().clone().requires_grad_(True)
        opt_z = torch.optim.Adam([z], lr=INVERT_LR_START)
        sch_z = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_z, T_max=INVERT_STEPS, eta_min=INVERT_LR_END
        )

        for _ in range(INVERT_STEPS):
            opt_z.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                x_rec = G_model(z, yb)
                x_rec_norm = ((x_rec + 1.0) * 0.5 - mean_t) / std_t
                _, f_pen, (f_f2, f_f3, f_f4) = forward_multiscale_resnet(filter_clf, x_rec_norm)
                _, _, _, (f_dh2, f_dh4) = D_model(x_rec, return_feats=True)

                loss_pix = F.l1_loss(x_rec, xb)
                loss_res_ms = (
                    F.l1_loss(f_f2, r_f2) + F.l1_loss(f_f3, r_f3) + F.l1_loss(f_f4, r_f4)
                ) / 3.0
                loss_res_cos = (1.0 - (f_pen * r_pen).sum(dim=1)).mean()
                loss_d_feat = 0.5 * F.l1_loss(f_dh2, r_dh2) + 0.5 * F.l1_loss(f_dh4, r_dh4)
                loss_shell = (z.pow(2).mean(dim=1) - 1.0).pow(2).mean()

                loss = (
                    0.45 * loss_pix
                    + 0.25 * loss_res_ms
                    + 0.50 * loss_res_cos
                    + 0.25 * loss_d_feat
                    + 0.02 * loss_shell
                )
            scaler.scale(loss).backward()
            scaler.step(opt_z)
            scaler.update()
            sch_z.step()

        with torch.no_grad():
            x_fin = G_model(z, yb).clamp(-1.0, 1.0)
            _, f_fin, _ = forward_multiscale_resnet(
                filter_clf, ((x_fin + 1.0) * 0.5 - mean_t) / std_t
            )
            rec_l1_sum += float(F.l1_loss(x_fin, xb, reduction="sum").item()) / (xb[0].numel())
            rec_cos_sum += float((f_fin * r_pen).sum(dim=1).sum().item())

        z_out_list.append(z.detach().cpu())

    z_inv = torch.cat(z_out_list, dim=0)
    with torch.no_grad():
        zn = F.normalize(z_inv, dim=1)
        sim_z = zn @ zn.T
        tri_mask = torch.triu(torch.ones_like(sim_z, dtype=torch.bool), diagonal=1)
        mean_z_cos = float(sim_z[tri_mask].mean().item()) if N > 1 else 0.0

    for mod in [G_model, D_model, filter_clf]:
        for p in mod.parameters():
            p.requires_grad_(True)

    return (
        z_inv,
        real_feats_all,
        {
            "rec_l1": rec_l1_sum / max(1, N),
            "rec_feat_cos": rec_cos_sum / max(1, N),
            "z_inv_pw_cos": mean_z_cos,
        },
    )


@torch.no_grad()
def select_zero_noise_diverse_anchor_balanced(
    anchor_ids: np.ndarray,
    margins: np.ndarray,
    d_srcs: np.ndarray,
    c_feats: torch.Tensor,
    target_count: int,
    strict_margin: float,
    np_rng: np.random.Generator,
) -> List[int]:
    buckets: Dict[int, List[int]] = {}
    for idx, aid in enumerate(anchor_ids):
        buckets.setdefault(int(aid), []).append(idx)

    anchors = list(buckets.keys())
    strict_buckets = {
        a: [i for i in idxs if margins[i] > strict_margin] for a, idxs in buckets.items()
    }
    pos_buckets = {
        a: [i for i in idxs if 0.0 < margins[i] <= strict_margin] for a, idxs in buckets.items()
    }

    DEVICE = c_feats.device
    c_feats_dev = c_feats.to(DEVICE)
    min_dist = torch.full((len(anchor_ids),), 2.0, device=DEVICE)
    used_mask = np.zeros(len(anchor_ids), dtype=bool)
    chosen: List[int] = []

    def run_pass(bucket_map: Dict[int, List[int]]):
        nonlocal min_dist
        while len(chosen) < target_count:
            progressed = False
            np_rng.shuffle(anchors)
            for aid in anchors:
                if len(chosen) >= target_count:
                    break
                avail = [i for i in bucket_map[aid] if not used_mask[i]]
                if not avail:
                    continue
                if len(chosen) == 0:
                    pick = max(avail, key=lambda i: float(d_srcs[i]))
                else:
                    dists = min_dist[avail]
                    pick = avail[int(torch.argmax(dists).item())]
                used_mask[pick] = True
                chosen.append(pick)
                progressed = True
                min_dist = torch.minimum(min_dist, 1.0 - (c_feats_dev @ c_feats_dev[pick]))
            if not progressed:
                break

    run_pass(strict_buckets)
    if len(chosen) < target_count:
        run_pass(pos_buckets)
    if len(chosen) < target_count:
        for idx in np.argsort(margins)[::-1]:
            if not used_mask[idx]:
                chosen.append(int(idx))
                used_mask[idx] = True
                if len(chosen) >= target_count:
                    break
    return chosen


def make_sampler(ctx, seed, G_raw, D_model, out):
    DEVICE = ctx.device
    USE_AMP = DEVICE.type == "cuda"
    mean_t, std_t = ctx.mean, ctx.std
    filter_clf = None
    cache = {}
    remaining = {}
    OVERGEN_SLERP = ctx.cfg.gan_candidates
    config = selection_config(ctx)

    def sample(cls_id, b, rng):
        nonlocal filter_clf
        if filter_clf is None:
            with torch.enable_grad():
                filter_clf = train_filter(ctx, seed, out)
        if cls_id in remaining and len(remaining[cls_id]) >= b:
            ret = remaining[cls_id][:b]
            remaining[cls_id] = remaining[cls_id][b:]
            return ret
        if cls_id not in cache:
            cls_real_t = ctx.images[ctx.pool[cls_id]].float() / 127.5 - 1
            cache[cls_id] = invert_real_minority_latents_joint(
                ctx, G_raw, D_model, filter_clf, cls_real_t, cls_id, mean_t, std_t, seed
            )
        z_inv, real_cfeat, diag = cache[cls_id]
        n_real_cls = len(z_inv)
        target_count = ctx.quota[cls_id] if cls_id not in remaining else b
        sampling_seed = int(rng.integers(2**61))
        np_rng = np.random.default_rng(sampling_seed)
        with torch.no_grad():
            sim_mat = real_cfeat @ real_cfeat.T
            sim_mat.fill_diagonal_(-1e9)
            k_eff = min(LATENT_KNN_K, max(1, n_real_cls - 1))
            knn_idx = torch.topk(sim_mat, k=k_eff, dim=1).indices.numpy()

            n_pool = max(target_count * 2, int(target_count * OVERGEN_SLERP))
            reps = int(np.ceil(n_pool / n_real_cls))
            anchor_ids = np.concatenate([np_rng.permutation(n_real_cls) for _ in range(reps)])[
                :n_pool
            ]
            nbr_choices = np_rng.integers(0, k_eff, size=n_pool)
            partner_ids = knn_idx[anchor_ids, nbr_choices]
            alphas = torch.from_numpy(
                np_rng.uniform(SLERP_ALPHA_MIN, SLERP_ALPHA_MAX, size=(n_pool, 1)).astype(
                    np.float32
                )
            )
            r_scales = torch.from_numpy(
                np_rng.uniform(SHELL_SCALE_MIN, SHELL_SCALE_MAX, size=(n_pool, 1)).astype(
                    np.float32
                )
            )

            z_slerp = slerp_batch(z_inv[anchor_ids], z_inv[partner_ids], alphas)
            eps = (
                torch.randn(
                    n_pool,
                    Z_DIM,
                    generator=torch.Generator().manual_seed(sampling_seed + cls_id * 131),
                )
                * SLERP_NOISE_SIGMA
            )
            z_slerp = F.normalize(z_slerp + eps, dim=1, eps=1e-8) * (
                float(np.sqrt(Z_DIM)) * r_scales
            )

            s_u8, s_margin, s_dsrc, s_cfeat = [], [], [], []
            for st in range(0, n_pool, SAMPLING_BATCH):
                zb = z_slerp[st : st + SAMPLING_BATCH].to(DEVICE)
                yb = torch.full((zb.size(0),), cls_id, dtype=torch.long, device=DEVICE)
                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    imgs = G_raw(zb, yb)
                imgs_u8_t = (
                    ((imgs.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
                    .round()
                    .clamp(0, 255)
                    .to(torch.uint8)
                )
                imgs_01 = imgs_u8_t.float() / 255.0
                logits, c_feats, _ = forward_multiscale_resnet(
                    filter_clf, (imgs_01 - mean_t) / std_t
                )
                probs = torch.softmax(logits, dim=1)
                p_tgt = probs[:, cls_id]
                po = probs.clone()
                po[:, cls_id] = -1.0
                margin = p_tgt - po.max(dim=1).values
                d_src, _, _ = D_model(imgs_01 * 2.0 - 1.0)

                s_u8.append(imgs_u8_t.cpu().numpy())
                s_margin.append(margin.cpu().numpy())
                s_dsrc.append(d_src.cpu().numpy())
                s_cfeat.append(c_feats.cpu())

            su8 = np.concatenate(s_u8, axis=0)
            smargin = np.concatenate(s_margin, axis=0)
            sdsrc = np.concatenate(s_dsrc, axis=0)
            scfeat = torch.cat(s_cfeat, dim=0)

            chosen = select_zero_noise_diverse_anchor_balanced(
                anchor_ids,
                smargin,
                sdsrc,
                scfeat,
                target_count,
                VALID_MARGIN_STRICT,
                np.random.default_rng(sampling_seed + cls_id * 11),
            )

            if cls_id not in remaining:
                report = dict(
                    **diag,
                    candidates=n_pool,
                    anchors=int(len(np.unique(anchor_ids[chosen]))),
                    n_selected=len(chosen),
                    positive_fraction=float((smargin[chosen] > 0).mean()),
                    strict_fraction=float((smargin[chosen] > VALID_MARGIN_STRICT).mean()),
                    nonpositive_fallback=int((smargin[chosen] <= 0).sum()),
                )
                write_json(
                    out
                    / f"selection_{key([config, ctx.quota, ctx.cfg.sampling_seed])}_class{cls_id}.json",
                    report,
                )
                print("SLERP", cls_id, report, flush=True)
            batch = torch.from_numpy(su8[chosen])
            remaining[cls_id] = batch[b:]
            return batch[:b]

    return sample
