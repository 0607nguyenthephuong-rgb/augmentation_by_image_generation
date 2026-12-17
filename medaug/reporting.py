"""Export scores, differences by seed and visual comparisons."""

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from .artifacts import generation_dir
from .checkpoints import recover
from .context import Context
from .files import key, sha
from .images import plot_save, read_png, show_img


def visual_comparison(ctx: Context, seed, methods):
    if not ctx.quota or not methods:
        return
    classes = sorted(ctx.quota)
    panels = [[ctx.images[ctx.pool[k][0]] for k in classes]]
    titles = ["Train"] + methods
    signatures = []
    for method in methods:
        out, _ = generation_dir(ctx, seed, method)
        manifest = recover(ctx, out / "synthetic_manifest.csv")
        df = pd.read_csv(manifest)
        signatures.append(sha(manifest))
        row = []
        for k in classes:
            r = df[(df.label == k) & (df.sequence == 0)].iloc[0]
            path = recover(ctx, out / r.filepath)
            if sha(path) != r.sha256:
                raise ValueError("Comparison image hash mismatch.")
            with Image.open(path) as im:
                row.append(read_png(ctx, im))
        panels.append(row)
    fig, axes = plt.subplots(
        len(titles),
        len(classes),
        squeeze=False,
        figsize=(max(4, 1.38 * len(classes) + 1.1), 1.33 * len(titles) + 0.6),
    )
    for i, (images, title) in enumerate(zip(panels, titles)):
        for j, (x, k) in enumerate(zip(images, classes)):
            ax = axes[i, j]
            show_img(ax, x)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(ctx.names[k], fontsize=10)
            if j == 0:
                ax.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=10)
    fig.suptitle(f"{'SMOKE · ' if ctx.cfg.smoke else ''}Seed {seed} · First sample per class", fontsize=11)
    path = ctx.root / f"preview_seed{seed}_{key(signatures)}.png"
    plot_save(fig, path)
    print("Image comparison", path)


def report(ctx: Context, df):
    split = "test" if ctx.cfg.run_test else "val"
    cols = [
        split + "_" + m
        for m in ["macro_f1", "balanced_accuracy", "accuracy", "macro_ovr_auroc", "macro_ap"]
    ]
    if ctx.cfg.dataset == "retinamnist":
        cols.extend([split + "_qwk", split + "_grade_mae"])
    if ctx.cfg.dataset == "octmnist":
        cols.append("val_macro_f1_no_train_overlap")
    if ctx.quota:
        cols.append(split + "_flow_classes_macro_f1")
    cols += [f"{split}_{measure}_{k}" for measure in ("f1", "recall") for k in ctx.labels]
    result_id = key(
        dict(runs=df.run_dir.tolist(), test=ctx.cfg.run_test, flow=ctx.quota, ros=ctx.ros_quota)
    )
    dest = ctx.root / ("report_" + result_id)
    dest.mkdir(exist_ok=True)
    df.to_csv(dest / "comparison.csv", index=False)
    ctx.plan.to_csv(dest / "augmentation_plan.csv", index=False)
    print("SMOKE TEST ONLY · EXCLUDE FROM REPORTED RESULTS" if ctx.cfg.smoke else "Evaluating " + split)
    print(
        df[["method", "seed", "best_step", "n_generated", "n_ros", "n_train"] + cols]
        .round(4)
        .to_string(index=False)
    )
    grouped = df.groupby("method", sort=False)[cols]
    agg = grouped.agg(["mean", "std"]) if len(ctx.cfg.seeds) > 1 else grouped.mean()
    if len(ctx.cfg.seeds) > 1:
        agg.columns = ["_".join(c) for c in agg.columns]
    agg.to_csv(dest / "summary.csv")
    if len(ctx.cfg.methods) > 1:
        pivot = df.pivot(index="seed", columns="method", values=cols[0])
        pairs = [(u, v) for i, u in enumerate(ctx.cfg.methods) for v in ctx.cfg.methods[:i]]
        deltas = pd.DataFrame({u + "_minus_" + v: pivot[u] - pivot[v] for u, v in pairs})
        if not deltas.empty:
            deltas.to_csv(dest / "paired_macro_f1.csv")
            print("Macro-F1 differences by seed\n", deltas.round(4).to_string())
    fig, ax = plt.subplots(figsize=(13, 5.3))
    chart = grouped.mean()[[cols[0]] + [f"{split}_f1_{k}" for k in ctx.labels]].T.copy()
    chart.index = ["Macro-F1"] + ctx.names
    chart.plot.bar(ax=ax, rot=25, width=0.75)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("")
    ax.set_ylabel("F1")
    ax.set_title(
        ctx.spec["title"]
        + " · "
        + ("SMOKE · " if ctx.cfg.smoke else "")
        + split.upper()
        + " · "
        + str(len(ctx.cfg.seeds))
        + " seed"
    )
    ax.legend(ncol=min(6, len(ctx.cfg.methods)), loc="upper center", frameon=False)
    plot_save(fig, dest / "comparison.png")
    print("Report directory", dest)
    return dest
