"""Read extracted Kaggle results without executing external code."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from .images import read_png


def index_outputs(root):
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(base)
    found = {}
    for folder, dirs, files in os.walk(base):
        dirs[:] = [
            d
            for d in dirs
            if d not in {"images", "synthetic_images", "gallery", ".venv", "raw_data"}
        ]
        for name in (
            "synthetic_manifest.csv",
            "cddpm_synthetic_manifest.csv",
            "best_resnet18.pt",
            "final_reacgan_v5.pt",
            "final_reacgan_v3.pt",
        ):
            if name not in files:
                continue
            p = Path(folder) / name
            if p.is_symlink() or not p.resolve().is_relative_to(base):
                raise ValueError(p)
            found.setdefault(name, []).append(p)
    return found


def lookup(index, ds, seed):
    paths = {}
    for filename, items in index.items():
        for p in sorted(items):
            run = p.parent.parent.name if p.parent.name == "checkpoints" else p.parent.name
            if not run.lower().startswith(
                (ds + "_", "cddpm_" + ds + "_")
            ) or not run.lower().endswith(f"seed{seed}"):
                continue
            if filename == "cddpm_synthetic_manifest.csv":
                tag = "G4"
            elif filename == "synthetic_manifest.csv":
                if p.parent.parent.name == "cdcgan_runs" and run.startswith(ds + "_cdcgan_train_"):
                    tag = "CDCGAN"
                elif p.parent.parent.name == "acgan_runs":
                    tag = "G3_v1"
                elif p.parent.parent.name in ("acgan_v5_runs", "reacgan_v3_slerp_div_runs"):
                    tag = "G3_v5"
                else:
                    continue
            elif filename == "best_resnet18.pt":
                cond = run[len(ds) + 1 : -(len(str(seed)) + 5)]
                if cond == "G3_v3_slerp_div":
                    cond = "G3_v5"
                if cond not in ("B0", "B1", "B2", "G3_v5", "G4"):
                    continue
                tag = "clf_" + cond
            else:
                tag = "gen"
            if tag in paths:
                if "v3" in str(p):
                    continue
                if "v3" not in str(paths[tag]):
                    raise ValueError(f"Multiple results for {tag}. Specify a more precise --legacy-root.")
            paths[tag] = p
    return paths


def read_legacy(ctx, seed, path):
    table = pd.read_csv(path)
    if table.label.value_counts().to_dict() != ctx.quota:
        raise ValueError(f"Quota mismatch while loading {path}. Check --protocol group05.")
    for col, value in [
        ("model_seed", seed),
        ("seed", seed),
        ("dataset", ctx.cfg.dataset),
        (
            "split_manifest_sha256",
            "6deae6d63148fbd7290fafbaf8bbca3d4d223eff5da764ead84d38e308ccc943",
        ),
    ]:
        if col in table and not table[col].eq(value).all():
            raise ValueError(f"Incorrect {col} in {path}.")
    root = path.parent.resolve()

    def read_one(raw):
        rel = Path(str(raw).replace(chr(92), "/"))
        for prefix in ("synthetic_images", "images"):
            if prefix in rel.parts:
                rel = Path(*rel.parts[rel.parts.index(prefix) :])
                break
        target = (root / rel).resolve()
        if not target.is_relative_to(root) or target.suffix.lower() != ".png":
            raise ValueError(target)
        with Image.open(target) as image:
            return read_png(ctx, image)

    with ThreadPoolExecutor(max_workers=8) as pool:
        images = list(pool.map(read_one, table.filepath))
    return torch.stack(images), table.label.to_numpy(dtype="int64")
