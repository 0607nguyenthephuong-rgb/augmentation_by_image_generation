"""Coordinate phases by dataset, seed and method."""

import gc

import pandas as pd
import torch

from .autoencoder import train_ae
from .classifier import run_resnet
from .config import Config
from .context import Context
from .data import load_dataset
from .filtering import prepare_reference
from .generation import generate
from .generators.registry import backend
from .pool import export_train
from .reporting import report, visual_comparison


def progress(ctx, seed, method, stage, status):
    path = ctx.root / "PIPELINE_STATUS.csv"
    item = dict(dataset=ctx.cfg.dataset, seed=seed, method=method, stage=stage, status=status)
    pd.DataFrame([item]).to_csv(path, index=False, mode="a", header=not path.exists())


def run_generators(ctx: Context, seed, methods):
    if ctx.cfg.phase == "train_ae":
        train_ae(ctx, seed)
        return
    reference = prepare_reference(ctx, seed) if ctx.cfg.phase != "train_gen" else None
    for method in methods:
        progress(ctx, seed, method, "generator", "started")
        generator = backend(method).prepare(ctx, seed, method)
        progress(ctx, seed, method, "generator", "completed")
        if ctx.cfg.phase != "train_gen":
            progress(ctx, seed, method, "generate", "started")
            generate(ctx, seed, method, generator, reference)
            progress(ctx, seed, method, "generate", "completed")
        del generator
        gc.collect()
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()


def run(ctx: Context):
    gens = ctx.cfg.generators
    rows = []
    for seed in ctx.cfg.seeds:
        print(f"=== Seed {seed} · {ctx.cfg.phase} · {'SMOKE' if ctx.cfg.smoke else 'FULL'} ===")
        if ctx.cfg.phase == "train_ae" or (
            gens and ctx.cfg.phase != "train_resnet" and (ctx.quota or ctx.cfg.phase == "train_gen")
        ):
            run_generators(ctx, seed, gens)
        if ctx.cfg.phase in ("all", "generate"):
            visual_comparison(ctx, seed, gens)
        if ctx.cfg.export_train_npz and ctx.cfg.phase in ("all", "generate", "train_resnet"):
            for method in gens if ctx.cfg.phase == "generate" else ctx.cfg.methods:
                export_train(ctx, seed, method)
        if ctx.cfg.phase in ("all", "train_resnet"):
            for method in ctx.cfg.methods:
                progress(ctx, seed, method, "resnet", "started")
                rows.append(run_resnet(ctx, seed, method))
                progress(ctx, seed, method, "resnet", "completed")
                pd.DataFrame(rows).to_csv(ctx.root / "current_results.csv", index=False)
                gc.collect()
    return pd.DataFrame(rows)


def run_datasets(configs: list[Config], destination):
    cfg = configs[0]
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check your PyTorch installation or select --device cpu."
        )
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
        if not cfg.smoke:
            print("Running on CPU. A GPU is recommended for full training.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print("PyTorch", torch.__version__, device, "·", cfg.run_root)
    rows = []
    for cfg in configs:
        ctx = load_dataset(cfg, device)
        frame = run(ctx)
        if not frame.empty:
            report(ctx, frame)
            rows.append(frame)
            combined = pd.concat(rows, ignore_index=True)
            combined.to_csv(destination / "comparison_all.csv", index=False)
            if "CGAN" in cfg.methods:
                combined[combined.method.eq("CGAN")].to_csv(
                    destination / "CGAN_results.csv", index=False
                )
            if "CDCGAN" in cfg.methods:
                combined[combined.method.eq("CDCGAN")].to_csv(
                    destination / "CDCGAN_results.csv", index=False
                )
            if "CDDPM" in cfg.methods:
                combined[combined.method.eq("CDDPM")].to_csv(
                    destination / "ALL_G4_EVAL_RESULTS.csv", index=False
                )
            if "ACGAN" in cfg.methods:
                combined[combined.method.eq("ACGAN")].to_csv(
                    destination / "G3_v5_results.csv", index=False
                )
            prefix = "test_" if ctx.cfg.run_test else "val_"
            cols = [
                prefix + m
                for m in (
                    "macro_f1",
                    "balanced_accuracy",
                    "accuracy",
                    "macro_ovr_auroc",
                    "macro_ap",
                )
            ]
            cols.extend(
                c
                for c in (prefix + "qwk", prefix + "grade_mae", "val_macro_f1_no_train_overlap")
                if c in combined
            )
            aggregate = combined.groupby(["dataset", "method"], sort=False)[cols].agg(
                ["mean", "std", "count"]
            )
            aggregate.columns = ["_".join(t) for t in aggregate.columns]
            aggregate.to_csv(destination / "summary_all.csv")
        del ctx
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("Output directory", cfg.run_root)
    if rows:
        print("Smoke test results" if cfg.smoke else "Macro-F1 · " + prefix[:-1])
        print(
            combined.pivot_table(
                index="dataset", columns="method", values=prefix + "macro_f1"
            ).round(4)
        )
        print("Overall report", destination)
        return combined
    return pd.DataFrame()
