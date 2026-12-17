"""Combine real, oversampled and generated images while tracking source IDs."""

import numpy as np
import pandas as pd
import torch

from .artifacts import verify_pngs
from .config import BASELINES, METHODS
from .context import Context
from .files import key


def training_pool(ctx: Context, seed, method):
    if method not in METHODS:
        raise ValueError(f"Invalid method {method}")
    # B1 changes only the loss. B2 draws the entire per-class quota from real training images.
    real_only = method in ("E0", "B1")
    sample_counts = (
        np.zeros_like(ctx.extra)
        if real_only
        else ctx.extra.copy()
        if method == "B2"
        else ctx.ros_extra.copy()
    )
    image_counts = np.zeros_like(ctx.extra) if method in BASELINES else ctx.flow_extra.copy()
    expected = np.zeros_like(ctx.extra) if real_only else ctx.extra
    assert np.array_equal(sample_counts + image_counts, expected)
    fake, fy, manifest = None, np.empty(0, dtype=np.int64), None
    if image_counts.sum():
        fake, fy, manifest = verify_pngs(ctx, seed, method)
        if not np.array_equal(np.bincount(fy, minlength=ctx.n_classes), image_counts):
            raise ValueError("Generated image counts do not match the generator plan.")
    chunks, labels = [ctx.images], [ctx.targets]
    ids, ros_rows = [], []
    offset = len(ctx.targets)
    # Notebook 05 uses one RNG for B2 and visits classes in ascending order.
    b2_rng = np.random.default_rng(seed) if method == "B2" else None
    for k in range(ctx.n_classes):
        n = int(sample_counts[k])
        if n:
            rng = b2_rng if b2_rng is not None else np.random.default_rng([seed, 995, k])
            ix = rng.choice(ctx.pool[k], size=n, replace=True)
            assert np.all(ctx.targets[ix] == k)
            ids.extend(ix.tolist())
            ros_rows.extend((offset + j, k, int(ctx.ids[idx])) for j, idx in enumerate(ix))
            chunks.append(ctx.images[ix])
            labels.append(ctx.targets[ix])
            offset += n
        if image_counts[k]:
            pos = np.flatnonzero(fy == k)
            chunks.append(fake[pos])
            labels.append(fy[pos])
            offset += len(pos)
    labels = np.concatenate(labels)
    if not np.array_equal(labels[len(ctx.targets) :], np.repeat(ctx.labels, expected)):
        raise ValueError("Extra labels are out of order relative to the plan.")
    if offset != len(labels) or not np.array_equal(
        np.bincount(labels, minlength=ctx.n_classes), ctx.counts + expected
    ):
        raise ValueError("Incorrect per-class counts in the ResNet dataset.")
    ros = pd.DataFrame(ros_rows, columns=["pool_index", "label", "train_original_id"])
    counts = pd.DataFrame(
        dict(
            class_id=ctx.labels,
            name=ctx.names,
            real=ctx.counts,
            generated=image_counts,
            ros=sample_counts,
            total=ctx.counts + expected,
        )
    )
    counts["mode"] = np.where(
        image_counts > 0, "generate", np.where(sample_counts > 0, "ros", "none")
    )
    ref = key(
        dict(
            version="flow_ros_v1",
            manifest=manifest,
            ros_indices=ids,
            generated=image_counts.tolist(),
            ros=sample_counts.tolist(),
        )
    )
    return (torch.cat(chunks) if len(chunks) > 1 else ctx.images), labels, ref, ros, counts


def export_train(ctx: Context, seed, method):
    images, labels, ref, ros, counts = training_pool(ctx, seed, method)
    original_id = np.full(len(labels), -1, dtype=np.int64)
    original_id[: len(ctx.targets)] = ctx.ids
    source = np.full(len(labels), "generated", dtype="U9")
    source[: len(ctx.targets)] = "real"
    if len(ros):
        pos = ros.pool_index.to_numpy(np.int64)
        original_id[pos] = ros.train_original_id.to_numpy(np.int64)
        source[pos] = "ros"
    assert (source == "generated").sum() == counts.generated.sum()
    assert np.all((original_id == -1) == (source == "generated"))
    name = f"{ctx.cfg.dataset}_64_train_{method}_seed{seed}_{key([key(ctx.data), ref])}.npz"
    path = ctx.root / "exports" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = dict(
        dataset=np.array(ctx.cfg.dataset),
        train_images=(images[:, 0] if ctx.channels == 1 else images.permute(0, 2, 3, 1))
        .contiguous()
        .cpu()
        .numpy(),
        train_labels=labels.astype(np.uint8)[:, None],
        train_source=source,
        train_original_id=original_id,
        class_names=np.array(ctx.class_names),
        class_codes=np.array(ctx.names),
        source_npz_sha256=np.array(ctx.data["npz_sha256"]),
        method=np.array(method),
        seed=np.array(seed),
        smoke=np.array(ctx.cfg.smoke),
        class_mode=counts["mode"].to_numpy(dtype=str),
        val_original_id=ctx.val[2],
    )
    with tmp.open("wb") as f:
        np.savez_compressed(f, **payload)
    with np.load(tmp, allow_pickle=False) as saved:
        assert all(np.array_equal(saved[k], v) for k, v in payload.items())
    tmp.replace(path)
    print("Training archive", path, "·", len(labels), "images")
    return path
