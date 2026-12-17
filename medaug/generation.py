"""Generate images by quota, remove duplicates, save PNGs and resume by class."""

import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .artifacts import generation_dir, verify_pngs
from .checkpoints import recover
from .context import Context
from .files import key, sha, write_json
from .filtering import features, ratio_test
from .generators.base import TrainedGenerator
from .images import as_array, gradient_xy, grid, image_hash, read_png, unit

NOTEBOOK_MODELS = {
    "CGAN": "cGAN",
    "ACGAN": "ReACGAN_v5_GeodesicSLERP",
    "CDCGAN": "cDCGAN",
    "CDDPM": "cddpm",
}


@torch.no_grad()
def generate(ctx: Context, seed, method, generator: TrainedGenerator, reference):
    out, cfg = generation_dir(ctx, seed, method)
    hashes = dict(generator=generator.weights, reference=reference[2] if reference else None)
    if recover(ctx, out / "complete.json").exists():
        verify_pngs(ctx, seed, method, hashes)
        for k in ctx.quota:
            recover(ctx, out / f"nearest_{k}.png")
            recover(ctx, out / f"preview_{k}.png")
            recover(ctx, out / f"attempts_class_{k}.csv")
        for name in (
            "diagnostics.csv",
            "run_summary.json",
            "minority_diversity_stats.csv",
            "cddpm_synthetic_manifest.csv",
        ):
            recover(ctx, out / name)
        print("Verified and reused", out)
        return
    rows, stats, seen = [], [], set()
    for k, n in ctx.quota.items():
        token = key([cfg, hashes, k])
        marker = recover(ctx, out / f"finished_{k}.json")
        if marker.exists():
            rec = json.loads(marker.read_text(encoding="utf-8"))
            if rec["token"] != token or len(rec["rows"]) != n:
                raise ValueError("Generation checkpoint mismatch")
            for r in rec["rows"]:
                path = recover(ctx, out / r["filepath"])
                if sha(path) != r["sha256"]:
                    raise ValueError("PNG does not match the checkpoint")
                with Image.open(path) as im:
                    seen.add(image_hash(read_png(ctx, im)))
            for name in [f"preview_{k}.png", f"attempts_class_{k}.csv", f"nearest_{k}.png"]:
                recover(ctx, out / name)
            rows.extend(rec["rows"])
            stats.append(rec["summary"])
            continue
        (out / "images" / str(k)).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng([ctx.cfg.sampling_seed, seed, k])
        alpha = ctx.class_alphas[k] if reference else None
        batch_rows, trace, kept = [], [], []
        budget = n * ctx.cfg.max_attempts_per_image
        while len(kept) < n and len(trace) < budget:
            size = ctx.cfg.ddpm_sample_batch if method == "CDDPM" else ctx.cfg.gen_batch
            b = min(
                size,
                budget - len(trace),
                n - len(kept) if method in NOTEBOOK_MODELS else max(4, n - len(kept)),
            )
            batch = generator.sample(k, b, rng)
            if (
                batch.shape != (b, ctx.channels, 64, 64)
                or batch.dtype != torch.uint8
                or batch.device.type != "cpu"
            ):
                raise ValueError(
                    "The generator must return a uint8 CPU tensor of shape [B,C,64,64]."
                )
            if reference:
                ok, dk, dj, other, ratio, _ = ratio_test(
                    features(ctx, reference[0], batch), reference[1], k, alpha
                )
            for i, x in enumerate(batch):
                if len(kept) == n:
                    break
                info = dict(label=k, attempt=len(trace) + 1, alpha=alpha)
                if reference:
                    info.update(
                        d_target=float(dk[i]),
                        d_other_min=float(dj[i]),
                        nearest_other=int(other[i]),
                        ratio=float(ratio[i]),
                        passed=bool(ok[i]),
                    )
                hx = image_hash(x)
                if method == "CDDPM" and x.float().std(unbiased=False) <= 3:
                    decision = "reject_flat"
                elif ctx.cfg.filter_mode == "strict" and not ok[i]:
                    decision = "reject_ratio"
                elif hx in seen or hx in ctx.train_hashes:
                    decision = "reject_duplicate"
                else:
                    decision = "accepted"
                    seen.add(hx)
                    j = len(kept)
                    rel = f"images/{k}/{j:05d}.png"
                    Image.fromarray(as_array(x)).save(out / rel)
                    batch_rows.append(
                        dict(
                            dataset=ctx.cfg.dataset,
                            filepath=rel,
                            generator=method,
                            seed=seed,
                            sampling_seed=ctx.cfg.sampling_seed,
                            sequence=j,
                            sha256=sha(out / rel),
                            **info,
                        )
                    )
                    kept.append(x)
                trace.append(dict(**info, decision=decision))
        logs = pd.DataFrame(trace)
        logs.to_csv(out / f"attempts_class_{k}.csv", index=False)
        if len(kept) != n:
            raise RuntimeError(
                f"{method} class {k} accepted {len(kept)}/{n} images. See {out}/attempts_class_{k}.csv. ResNet training was skipped because the dataset is incomplete."
            )
        imgs = torch.stack(kept)
        real = ctx.images[ctx.pool[k]]
        count = min(ctx.cfg.preview_n, n, len(real))

        def edge(data):
            return (
                torch.cat(
                    [
                        gradient_xy(unit(ctx, part)).abs().mean(1).cpu()
                        for part in data.split(ctx.cfg.eval_batch)
                    ]
                )
                .mean()
                .item()
            )

        sm = dict(
            label=k,
            code=ctx.names[k],
            alpha=alpha,
            accepted=n,
            attempts=len(logs),
            accept_rate=n / len(logs),
            pass_fraction=float(logs.passed.mean()) if reference else None,
            duplicates=int(logs.decision.eq("reject_duplicate").sum()),
            edge_generated=edge(imgs),
            edge_real=edge(real),
        )
        grid(
            [real[:count], imgs[:count]],
            ["Real training images", method],
            out / f"preview_{k}.png",
            f"{method} · {ctx.names[k]} · {n} images" + (" · SMOKE" if ctx.cfg.smoke else ""),
        )
        print(method, ctx.names[k], f"accepted {n}/{len(logs)}", flush=True)
        rows.extend(batch_rows)
        if method in NOTEBOOK_MODELS:
            from .quality import diversity

            sm.update(
                diversity(ctx, imgs, real, k, out, intra_limit=100 if method == "CDCGAN" else 150)
            )
        stats.append(sm)
        write_json(marker, dict(token=token, rows=batch_rows, summary=sm))
    file = out / "synthetic_manifest.csv"
    df = pd.DataFrame(rows)
    if method in NOTEBOOK_MODELS:
        df["model_seed"] = seed
        df["model_name"] = NOTEBOOK_MODELS[method]
        df["class_name"] = [ctx.class_names[k] for k in df.label]
        df["split_manifest_sha256"] = (
            "6deae6d63148fbd7290fafbaf8bbca3d4d223eff5da764ead84d38e308ccc943"
            if not ctx.cfg.smoke
            else "smoke"
        )
        if method in ("CGAN", "CDCGAN") and not ctx.cfg.smoke:
            df["split_manifest_sha256"] = sha(ctx.man) if ctx.man else None
            df["train_ids_hash"] = ctx.data["train_ids"]
        if method == "CDDPM":
            df["train_step"] = ctx.cfg.ddpm_steps
            df["image_path"] = df.filepath
            df["synthetic_id"] = range(len(df))
            df.to_csv(out / "cddpm_synthetic_manifest.csv", index=False)
        pd.DataFrame(stats).to_csv(out / "minority_diversity_stats.csv", index=False)
        write_json(
            out / "run_summary.json",
            dict(
                completed=True,
                quota_met=True,
                method=method,
                seed=seed,
                dataset=ctx.cfg.dataset,
                n_synth=len(rows),
                memorisation=stats,
            ),
        )
    df.to_csv(file, index=False)
    pd.DataFrame(stats).to_csv(out / "diagnostics.csv", index=False)
    write_json(
        out / "complete.json", dict(config=key(cfg), weights=hashes, manifest_sha256=sha(file))
    )
    verify_pngs(ctx, seed, method, hashes)
    print("Verified", len(rows), "images ·", file)
