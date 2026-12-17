"""Identify generated datasets and validate their manifests before use."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .checkpoints import folder, recover
from .context import Context
from .evaluation import resnet_config
from .files import key, sha
from .generators.registry import backend
from .images import image_hash, read_png


def alpha_signature(ctx: Context):
    # Retain compatibility with older image folders when all generated classes share one threshold.
    active = {k: ctx.class_alphas[k] for k in sorted(ctx.quota)}
    if len(set(active.values())) == 1:
        return next(iter(active.values()))
    return active


def reference_config(ctx: Context, seed):
    ref = key(
        dict(
            version="flow_ros_v1",
            manifest=None,
            ros_indices=[],
            generated=[0] * ctx.n_classes,
            ros=[0] * ctx.n_classes,
        )
    )
    return resnet_config(ctx, seed, "E0", ref)


def generation_dir(ctx: Context, seed, method):
    cfg = dict(
        seed=seed,
        method=method,
        gen=key(backend(method).gen_config(ctx, seed, method)),
        quota=ctx.quota,
        sampling_seed=ctx.cfg.sampling_seed,
        mode=ctx.cfg.filter_mode,
        gen_batch=ctx.cfg.gen_batch,
        budget=ctx.cfg.max_attempts_per_image,
        **backend(method).sampling_config(ctx, method),
    )
    if ctx.cfg.filter_mode != "off":
        cfg.update(
            alpha=alpha_signature(ctx),
            reference=key(reference_config(ctx, seed)),
            metric="unit_e0_mean_l2",
        )
    return folder(ctx, "synthetic_" + method, cfg), cfg


def verify_pngs(ctx: Context, seed, method, expected=None):
    out, cfg = generation_dir(ctx, seed, method)
    file = recover(ctx, out / "synthetic_manifest.csv")
    info = recover(ctx, out / "complete.json")
    if not file.exists() or not info.exists():
        raise FileNotFoundError(
            f"No complete image set found for {method}. Run --phase all or --phase generate."
        )
    meta = json.loads(info.read_text(encoding="utf-8"))
    if meta["config"] != key(cfg) or meta["manifest_sha256"] != sha(file):
        raise ValueError("Configuration or manifest hash mismatch.")
    if expected is not None and meta["weights"] != expected:
        raise ValueError("The weights have changed. Choose a new --output directory to keep the results separate.")
    df = pd.read_csv(file)
    if df.label.value_counts().to_dict() != ctx.quota or not df.generator.eq(method).all():
        raise ValueError("Incorrect quota or generation method.")
    if not df.dataset.eq(ctx.cfg.dataset).all() or not df.seed.eq(seed).all():
        raise ValueError("Dataset or seed mismatch.")
    if ctx.cfg.filter_mode != "off":
        a = np.array([ctx.class_alphas[int(k)] for k in df.label])
        if not np.allclose(df.alpha, a):
            raise ValueError("Alpha mismatch.")
        if (
            ctx.cfg.filter_mode == "strict"
            and not df.passed.astype(str).str.lower().eq("true").all()
        ):
            raise ValueError("An image failed the alpha criterion in strict mode.")
    xs, seen = [], set()
    for r in df.itertuples(index=False):
        rel = Path(r.filepath)
        if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".png":
            raise ValueError("Invalid PNG path")
        path = recover(ctx, out / rel)
        if not path.exists() or sha(path) != r.sha256:
            raise ValueError(f"Missing image or hash mismatch for {path}")
        with Image.open(path) as im:
            x = read_png(ctx, im).contiguous()
        hx = image_hash(x)
        if hx in ctx.train_hashes or hx in seen:
            raise ValueError("This image is pixel-identical to a training image or another generated image.")
        seen.add(hx)
        xs.append(x)
    return torch.stack(xs), df.label.to_numpy(np.int64), sha(file)
