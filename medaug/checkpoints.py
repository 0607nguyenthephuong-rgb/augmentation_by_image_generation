"""Manage checkpoints by seed, configuration and data version."""

import shutil

import torch

from .context import Context
from .files import key, write_json


def folder(ctx: Context, stage, sig):
    p = ctx.root / f"seed_{sig['seed']}" / (stage + "_" + key(sig))
    p.mkdir(exist_ok=True, parents=True)
    write_json(p / "config.json", sig)
    return p


def recover(ctx: Context, path):
    if not path.is_file() and ctx.prior is not None:
        src = ctx.prior / path.relative_to(ctx.root)
        if src.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".copying")
            shutil.copyfile(src, tmp)
            tmp.replace(path)
    return path


def save_pt(path, obj):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def read_pt(path, sig):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["signature"] != key(sig):
        raise ValueError(f"Checkpoint configuration mismatch for {path}")
    return obj


def cpu_dict(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
