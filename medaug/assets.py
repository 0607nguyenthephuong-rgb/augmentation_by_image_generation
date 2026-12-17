"""Build FID tables and medaugment_assets_bundle.zip from the selected runs."""

import gc
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import fid
from .artifacts import generation_dir, verify_pngs
from .checkpoints import read_pt, recover, save_pt
from .config import BASELINES, CONDITIONS
from .data import load_dataset, read_split
from .evaluation import classifier, normalize, resnet_config
from .files import key, write_json
from .images import as_array
from .legacy import index_outputs, lookup, read_legacy
from .pool import training_pool


def save_png(x, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(as_array(x)).save(path)


def gallery(ctx, path, syn=None, labels=None):
    rng = np.random.default_rng(42)
    logs = []
    for k, ids in enumerate(ctx.pool):
        real = ctx.images[ids]
        if syn is None:
            pick = sorted(rng.choice(len(ids), min(len(ids), 24), replace=False))
            for j, i in enumerate(pick):
                save_png(real[i], path / f"class_{k}/real_{j:03}.png")
            continue
        idx = np.flatnonzero(labels == k)
        if not len(idx):
            continue
        pick = sorted(rng.choice(idx, min(len(idx), 24), replace=False))
        d = torch.cdist(
            syn[pick].flatten(1).float() / 255,
            real.flatten(1).float() / 255,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        distances, nearest = d.min(1)
        for j, i in enumerate(pick):
            s = f"class_{k}/syn_{j:03}.png"
            r = f"nn_real/class_{k}/nn_{j:03}.png"
            save_png(syn[i], path / s)
            save_png(real[nearest[j]], path / r)
            logs.append(
                dict(
                    class_id=k,
                    syn_file=s,
                    nn_real_file=r,
                    nn_l2_distance=distances[j].item(),
                    original_id=int(ctx.ids[ids[nearest[j].item()]]),
                )
            )
    if syn is not None:
        write_json(path / "nn_audit.json", logs)


def dataset_stats(ctx):
    return dict(
        n_channels=ctx.channels,
        n_classes=ctx.n_classes,
        n_train=len(ctx.targets),
        n_val=len(ctx.val[1]),
        n_test=ctx.spec["lengths"]["test"],
        mean=ctx.mean.flatten().tolist(),
        std=ctx.std.flatten().tolist(),
        minority_classes=sorted(ctx.quota),
        class_names=ctx.class_names,
        protocol=ctx.cfg.protocol,
        smoke=ctx.cfg.smoke,
    )


def generator_checkpoint(ctx, seed, paths, cdir, local):
    from .generators.acgan import gen_config
    from .models.reacgan import ReACGANv5Generator, fix_spectral_norm_ema

    if local:
        cfg = gen_config(ctx, seed, "ACGAN")
        file = recover(
            ctx, ctx.root / f"seed_{seed}" / ("gen_ACGAN_" + key(cfg)) / "final_reacgan_v5.pt"
        )
        if not file.exists():
            return False
        obj = read_pt(file, cfg)
    elif "gen" in paths:
        obj = torch.load(paths["gen"], map_location="cpu", weights_only=True)
        cfg = obj["config"]
    else:
        return False
    spec = dict(
        dataset=ctx.cfg.dataset,
        model_name="ReACGAN_v5",
        n_channels=ctx.channels,
        n_classes=ctx.n_classes,
        z_dim=cfg.get("z_dim", 100),
        embed_dim=cfg.get("embed_dim", 64),
        ngf=cfg.get("ngf", 64),
    )
    net = ReACGANv5Generator(
        spec["z_dim"], ctx.n_classes, ctx.channels, spec["embed_dim"], spec["ngf"]
    )
    net.load_state_dict(obj.get("G_ema_state_dict") or obj["G_state_dict"])
    fix_spectral_norm_ema(net)
    save_pt(cdir / "generator_g3_v5.pt", dict(G_state_dict=net.state_dict(), config=spec))
    return True


@torch.no_grad()
def pack_classifier(ctx, seed, method, paths, cdir, local):
    condition = CONDITIONS.get(method, method)
    if local:
        _, _, ref, _, _ = training_pool(ctx, seed, method)
        sig = resnet_config(ctx, seed, method, ref)
        file = ctx.root / f"seed_{seed}" / f"resnet_{method}_{key(sig)}" / "best.pt"
        if recover(ctx, file).exists():
            raw = read_pt(file, sig)
            sd = raw["model"]
        else:
            return None
    elif "clf_" + condition in paths:
        raw = torch.load(paths["clf_" + condition], map_location="cpu", weights_only=True)
        sd = raw.get("model_state_dict", raw)
    else:
        return None
    model = classifier(ctx)
    model.load_state_dict(sd)
    model.eval()

    def predict(split):
        return torch.cat(
            [model(normalize(ctx, x)).softmax(1).cpu() for x in split[0].split(ctx.cfg.eval_batch)]
        ).numpy()

    from sklearn.metrics import f1_score

    def score(data, p):
        return float(f1_score(data[1], p.argmax(1), average="macro", zero_division=0))

    st = dataset_stats(ctx)
    meta = dict(
        dataset=ctx.cfg.dataset,
        condition=condition,
        seed=seed,
        n_channels=ctx.channels,
        n_classes=ctx.n_classes,
        mean=st["mean"],
        std=st["std"],
        best_step=int(raw.get("step", 0)),
        val_macro_f1=score(ctx.val, predict(ctx.val)),
    )
    probs = None
    if ctx.cfg.run_test:
        if ctx.test is None:
            ctx.test = read_split(ctx, "test")
        probs = predict(ctx.test)
        meta["test_macro_f1"] = score(ctx.test, probs)
    save_pt(cdir / f"clf_{condition}.pt", dict(model_state_dict=sd, **meta))
    return meta, probs


def examples(ctx, base, gan, path):
    y = ctx.test[1]
    pb, pg = base.argmax(1), gan.argmax(1)
    wins = (pb != y) & (pg == y)
    order = sorted(
        np.flatnonzero(wins), key=lambda i: (y[i] not in ctx.quota, base[i, y[i]] - gan[i, y[i]])
    )
    chosen = order[:12]
    for k in ctx.labels:
        good = [i for i in np.flatnonzero((y == k) & (pg == k)) if i not in chosen]
        chosen.extend(sorted(good, key=lambda i: -gan[i, k])[:2])
    rows = []
    path.mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(chosen):
        name = f"test_{j:03}_cls{y[i]}.png"
        save_png(ctx.test[0][i], path / name)
        rows.append(
            dict(
                filename=name,
                test_index=int(ctx.test[2][i]),
                true_label=y[i],
                is_minority=y[i] in ctx.quota,
                b0_pred=pb[i],
                b0_conf=base[i, pb[i]],
                b0_true_prob=base[i, y[i]],
                g3v5_pred=pg[i],
                g3v5_conf=gan[i, pg[i]],
                g3v5_true_prob=gan[i, y[i]],
                is_g3v5_win=wins[i],
            )
        )
    pd.DataFrame(rows).to_csv(path / "test_manifest.csv", index=False)


def process(ctx, net, legacy, stage, pack, rows, classes, summary):
    cfg = ctx.cfg
    ds = cfg.dataset
    if not ctx.quota:
        raise ValueError(f"{ds} has no synthetic image quota for FID.")
    selected = np.flatnonzero(np.isin(ctx.targets, list(ctx.quota)))
    real = fid.features(net, ctx.images[selected], cfg.fid_batch, ctx.device)
    y = ctx.targets[selected]
    primary = 42 if 42 in cfg.seeds else cfg.seeds[0]
    gdir = stage / "gallery" / ds
    cdir = stage / "checkpoints" / ds
    if pack:
        cdir.mkdir(parents=True, exist_ok=True)
        gallery(ctx, gdir / "real")
    for seed in cfg.seeds:
        paths = lookup(legacy, ds, seed)
        methods = list(cfg.generators)
        if "ACGAN" in methods and "G3_v1" in paths:
            methods.append("G3_v1")
        local = set(BASELINES)
        enabled = []
        for method in methods:
            cond = CONDITIONS.get(method, method)
            exists = False
            if method != "G3_v1":
                dest, _ = generation_dir(ctx, seed, method)
                exists = recover(ctx, dest / "complete.json").exists()
            if exists:
                imgs, labels, _ = verify_pngs(ctx, seed, method)
                local.add(method)
            elif cond in paths:
                imgs, labels = read_legacy(ctx, seed, paths[cond])
            elif cfg.legacy_root:
                print("No images found", ds, seed, method)
                continue
            else:
                raise FileNotFoundError(
                    f"Missing images for {ds} {method} seed {seed}. Check --methods, --protocol and --seeds, or run the all phase first."
                )
            enabled.append(method)
            row, per = fid.scores(ctx, net, real, y, cond, seed, imgs, labels)
            rows.append(row)
            classes.extend(per)
            if pack and seed == primary:
                gallery(ctx, gdir / "syn" / cond.lower(), imgs, labels)
        if not enabled:
            raise FileNotFoundError(f"No manifest found for {ds}, seed {seed}.")
        if not pack or seed != primary:
            continue
        if "ACGAN" in enabled and not generator_checkpoint(
            ctx, seed, paths, cdir, "ACGAN" in local
        ):
            print("Missing G3_v5 generator checkpoint", ds)
        if "CGAN" in local:
            from .generators import cgan

            sig = cgan.gen_config(ctx, seed, "CGAN")
            src = recover(ctx, ctx.root / f"seed_{seed}" / ("gen_CGAN_" + key(sig)) / "gan_best.pt")
            if src.exists():
                best = read_pt(src, sig)
                generator = cgan.build_generator(sig)
                generator.load_state_dict(best["best_state"])
                save_pt(
                    cdir / "generator_cgan.pt",
                    dict(
                        G_state_dict=generator.state_dict(),
                        config=sig,
                        best_step=best["best_step"],
                        best_score=best["best_score"],
                    ),
                )
            else:
                print("Missing CGAN generator checkpoint", ds)
        if "CDCGAN" in local:
            from .generators.cdcgan import build_generator, gen_config

            sig = gen_config(ctx, seed, "CDCGAN")
            src = recover(
                ctx, ctx.root / f"seed_{seed}" / ("gen_CDCGAN_" + key(sig)) / "final_cdcgan.pt"
            )
            if src.exists():
                generator = build_generator(sig)
                generator.load_state_dict(read_pt(src, sig)["G_ema_state_dict"])
                save_pt(
                    cdir / "generator_cdcgan.pt",
                    dict(G_state_dict=generator.state_dict(), config=sig),
                )
            else:
                print("Missing CDCGAN generator checkpoint", ds)
        if "CDDPM" in local:
            from .generators.cddpm import gen_config

            sig = gen_config(ctx, seed, "CDDPM")
            src = recover(ctx, ctx.root / f"seed_{seed}" / ("gen_CDDPM_" + key(sig)) / "ema.pt")
            if src.exists():
                read_pt(src, sig)
                shutil.copyfile(src, cdir / "generator_g4.pt")
        probs = {}
        for method in dict.fromkeys(
            ["E0", *cfg.methods, *(m for m in BASELINES if "clf_" + m in paths)]
        ):
            if method not in local and method not in enabled:
                continue
            obj = pack_classifier(ctx, seed, method, paths, cdir, method in local)
            if obj is None and method in local and paths:
                obj = pack_classifier(ctx, seed, method, paths, cdir, False)
            if obj is None and method == "E0" and cfg.train_missing_b0:
                from .classifier import run_resnet

                run_resnet(ctx, seed, "E0", allow_test=False)
                obj = pack_classifier(ctx, seed, method, paths, cdir, True)
            if obj is None:
                print(f"Skipping missing checkpoint for {ds} {method} seed {seed}")
                continue
            meta, probs[method] = obj
            summary.append(meta)
        if cfg.run_test and "ACGAN" in probs and "E0" in probs:
            examples(ctx, probs["E0"], probs["ACGAN"], gdir / "test_samples")


def build_assets(configs, dest, pack):
    cfg = configs[0]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
    )
    legacy = index_outputs(cfg.legacy_root) if cfg.legacy_root else {}
    net = fid.inception(cfg, device)
    rows, classes, summary, stats = [], [], [], {}
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        bench = stage / "benchmarks"
        bench.mkdir()
        for config in configs:
            ctx = load_dataset(config, device)
            stats[config.dataset] = dataset_stats(ctx)
            process(ctx, net, legacy, stage, pack, rows, classes, summary)
            del ctx
            gc.collect()
        fid.save_tables(rows, classes, bench)
        write_json(bench / "dataset_stats.json", stats)
        if summary:
            pd.DataFrame(summary).to_csv(bench / "classifier_scores.csv", index=False)
        for name in ("settings.json", "full_plan.csv", "comparison_all.csv", "summary_all.csv"):
            if (dest / name).exists():
                shutil.copyfile(dest / name, bench / name)
        for p in bench.iterdir():
            if p.name not in (
                "settings.json",
                "full_plan.csv",
                "comparison_all.csv",
                "summary_all.csv",
            ):
                shutil.copyfile(p, dest / p.name)
        print("FID table", dest / "fid_scores.csv")
        if pack:
            bundle = dest / "medaugment_assets_bundle.zip"
            with ZipFile(bundle.with_suffix(".part"), "w", ZIP_DEFLATED, compresslevel=3) as z:
                for file in sorted(stage.rglob("*")):
                    if file.is_file():
                        z.write(file, file.relative_to(stage))
            bundle.with_suffix(".part").replace(bundle)
            print("Application bundle", bundle)
