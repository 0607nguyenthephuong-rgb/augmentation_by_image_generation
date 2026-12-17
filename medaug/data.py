"""Read official NPZ files, verify the manifest and compute normalization statistics from real training images only."""

import base64
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import LATENT_SHAPE, SPECS, Config
from .context import Context
from .download import download_npz
from .files import key, sha, write_json
from .images import image_hash
from .planning import plan_for, resolve_alphas


def locate(cfg: Config):
    ds = cfg.dataset
    root = cfg.data_root
    filename = f"{ds}_64.npz"

    def manifest(p):
        return (
            p.parent.parent if p.parent.name == "raw_data" else p.parent
        ) / "artifacts/split_manifest.csv"

    if root.is_file() and root.name != filename:
        raise ValueError(f"--data-root must point to {filename} or its parent directory.")
    choices = [root] if root.is_file() and root.name == filename else sorted(root.rglob(filename))
    choices = [p for p in choices if manifest(p).is_file()] or choices
    if len(choices) > 1:
        raise ValueError(f"Multiple files found for {filename}. Specify a more precise --data-root. {choices}")
    p = choices[0] if choices else root / "raw_data" / filename
    man = manifest(p) if manifest(p).is_file() else None
    if cfg.require_shared and man is None:
        raise FileNotFoundError(f"{ds} is missing the shared split manifest")
    if not p.exists():
        if not cfg.allow_download:
            raise FileNotFoundError(f"Missing {filename}. Place the file in {root} or omit --offline.")
        download_npz(p, SPECS[ds]["md5"])
    elif sha(p, "md5") != SPECS[ds]["md5"]:
        raise ValueError(f"Incorrect MD5 checksum for {p}. Use the official 64×64 release.")
    return p, man


@lru_cache(maxsize=1)
def manifest_table(man):
    signature = sha(man)
    checks = man.with_name("data_checks.json")
    if (
        checks.is_file()
        and json.loads(checks.read_text(encoding="utf-8"))["split_manifest_sha256"] != signature
    ):
        raise ValueError("Checksum mismatch for split_manifest.csv")
    columns = ["dataset", "split", "original_id", "label", "is_selected", "image_size"]
    table = pd.read_csv(man, usecols=columns, dtype={"label": "string"}, low_memory=False)
    table = table[table.dataset.isin(SPECS) & table.image_size.eq(64)].copy()
    flags = table.is_selected.astype(str).str.strip().str.lower()
    if not flags.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Check is_selected")
    return table[flags.isin(["true", "1"])], signature


def selected_ids(spec):
    packed = zlib.decompress(base64.b64decode(spec["train_mask"]))
    return np.flatnonzero(
        np.unpackbits(np.frombuffer(packed, np.uint8), count=spec["lengths"]["train"])
    )


def read_split(ctx: Context, split):
    with np.load(ctx.npz, allow_pickle=False) as z:
        y = z[split + "_labels"].reshape(-1)
        x = z[split + "_images"]
    if x.ndim == 3:
        x = x[..., None]
    if (
        len(y) != ctx.spec["lengths"][split]
        or x.dtype != np.uint8
        or x.shape != (len(y), 64, 64, ctx.channels)
        or not np.isin(y, ctx.labels).all()
    ):
        raise ValueError(f"Incorrect shape, data type or labels for {ctx.cfg.dataset} {split}")
    ids = selected_ids(ctx.spec) if split == "train" else np.arange(len(y))
    if ctx.man:
        table, _ = manifest_table(ctx.man)
        r = table[table.dataset.eq(ctx.cfg.dataset) & table.split.eq(split)].sort_values(
            "original_id"
        )
        if not np.array_equal(ids, r.original_id.to_numpy()) or not np.array_equal(
            y[ids], pd.to_numeric(r.label).to_numpy()
        ):
            raise ValueError(f"Manifest IDs or labels do not match {ctx.cfg.dataset} {split}")
    if split == "train":
        assert (
            np.bincount(y[ids].astype(int), minlength=ctx.n_classes).tolist() == ctx.spec["counts"]
        )
    if ctx.cfg.smoke:
        ids = np.concatenate(
            [ids[y[ids] == k][: (12 if split == "train" else 4)] for k in ctx.labels]
        )
    assert np.array_equal(np.unique(y[ids]), ctx.labels)
    return torch.from_numpy(x[ids]).permute(0, 3, 1, 2).contiguous(), y[ids].astype(np.int64), ids


def load_dataset(cfg: Config, device: torch.device) -> Context:
    ctx = Context(cfg, device)
    ds = cfg.dataset
    ctx.spec = SPECS[ds]
    ctx.names, ctx.class_names, ctx.channels = (
        ctx.spec["codes"],
        ctx.spec["labels"],
        ctx.spec["channels"],
    )
    ctx.image_mode = "L" if ctx.channels == 1 else "RGB"
    ctx.n_classes = len(ctx.names)
    ctx.labels = np.arange(ctx.n_classes)
    ctx.class_alphas = resolve_alphas(
        ctx.cfg.alpha, ctx.cfg.alpha_by_class.get(ds, {}), ctx.n_classes
    )
    ctx.cls_aug = "group05" if cfg.protocol == "group05" else ctx.cfg.cls_aug_by_dataset[ds]
    ctx.root = cfg.run_root / ds
    ctx.root.mkdir(parents=True, exist_ok=True)
    ctx.prior = (
        Path(ctx.cfg.resume_root) / ctx.root.relative_to(ctx.cfg.work_root)
        if ctx.cfg.resume_root
        else None
    )
    if ctx.prior is not None and not Path(ctx.cfg.resume_root).is_dir():
        raise FileNotFoundError(f"Check --resume-root {ctx.cfg.resume_root}")
    ctx.npz, ctx.man = locate(cfg)
    print(f"\n=== {ctx.spec['title']} · {ctx.image_mode} · {ctx.n_classes} classes · {ctx.npz} ===")
    ctx.images, ctx.targets, ctx.ids = read_split(ctx, "train")
    ctx.val = read_split(ctx, "val")
    ctx.test = None
    ctx.counts = np.bincount(ctx.targets, minlength=ctx.n_classes)
    ctx.pool = [np.flatnonzero(ctx.targets == k) for k in ctx.labels]
    ctx.plan = plan_for(cfg, ctx.cfg.smoke)
    if ctx.cfg.smoke:
        ctx.plan = ctx.plan.rename(
            columns={"train": "train_full", "target_pool": "target_pool_full"}
        )
        ctx.plan["train"] = ctx.counts
        ctx.plan["augmented"] = ctx.counts + ctx.plan.extra.to_numpy()
    ctx.extra = ctx.plan.extra.to_numpy()
    ctx.flow_extra, ctx.ros_extra = ctx.plan.flow.to_numpy(), ctx.plan.ros.to_numpy()
    ctx.quota = {int(k): int(ctx.flow_extra[k]) for k in ctx.labels if ctx.flow_extra[k]}
    ctx.ros_quota = {int(k): int(ctx.ros_extra[k]) for k in ctx.labels if ctx.ros_extra[k]}
    assert not ctx.quota.keys() & ctx.ros_quota.keys() and np.array_equal(
        ctx.extra, ctx.flow_extra + ctx.ros_extra
    )
    print(
        ctx.plan[
            ["class_id", "name", "train", "mode", "flow", "ros", "augmented", "alpha"]
        ].to_string(index=False)
    )
    if not ctx.quota and ctx.cfg.generators:
        print("No classes require generation. Check POOL_CAP and CLASS_MODE.")
    s1, s2 = (
        torch.zeros(ctx.channels, dtype=torch.float64),
        torch.zeros(ctx.channels, dtype=torch.float64),
    )
    for b in ctx.images.split(128):
        v = b.double() / 255
        s1 += v.sum((0, 2, 3))
        s2 += v.square().sum((0, 2, 3))
    den = len(ctx.targets) * 64 * 64
    mu = s1 / den
    sd = (s2 / den - mu.square()).sqrt()
    assert (sd > 0).all()
    ctx.mean, ctx.std = [v.float().view(1, ctx.channels, 1, 1).to(ctx.device) for v in (mu, sd)]
    ctx.data = dict(
        version="med6_v1",
        dataset=ds,
        channels=ctx.channels,
        latent_shape=LATENT_SHAPE,
        npz_sha256=sha(ctx.npz),
        counts=ctx.counts.tolist(),
        train_ids=key(ctx.ids.tolist()),
        smoke=ctx.cfg.smoke,
    )
    save = ctx.root / ("data_" + key(ctx.data))
    save.mkdir(exist_ok=True)
    write_json(
        save / "data.json",
        dict(
            ctx.data,
            mean=mu.tolist(),
            std=sd.tolist(),
            manifest_sha256=manifest_table(ctx.man)[1] if ctx.man else None,
        ),
    )
    pd.DataFrame(dict(original_id=ctx.ids, label=ctx.targets)).to_csv(
        save / "selected_train_ids.csv", index=False
    )
    pd.DataFrame(dict(original_id=ctx.val[2], label=ctx.val[1])).to_csv(
        save / "selected_val_ids.csv", index=False
    )
    ctx.plan.to_csv(ctx.root / "augmentation_plan.csv", index=False)
    ctx.train_hashes = {image_hash(x) for x in ctx.images}
    ctx.oct_val_clean = None
    if ds == "octmnist":
        # Keep the shared split and flag validation images that match real training images pixel for pixel.
        ctx.oct_val_clean = np.asarray(
            [image_hash(x) not in ctx.train_hashes for x in ctx.val[0]], dtype=bool
        )
        pd.DataFrame(
            dict(original_id=ctx.val[2], label=ctx.val[1], matches_train=~ctx.oct_val_clean)
        ).to_csv(save / "oct_val_overlap.csv", index=False)
        overlap = int((~ctx.oct_val_clean).sum())
        if overlap:
            print(
                f"OCTMNIST warning · {overlap}/{len(ctx.val[1])} validation images are pixel-identical to training images. "
                "Keeping the original split and also reporting val_macro_f1_no_train_overlap."
            )

    return ctx
