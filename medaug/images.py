"""Convert tensors, measure image edges and export visual comparisons."""

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import torch

from .context import Context


def image_hash(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def as_array(img):
    a = img.detach().cpu()
    return a[0].numpy() if a.shape[0] == 1 else a.permute(1, 2, 0).contiguous().numpy()


def read_png(ctx: Context, im):
    if im.size != (64, 64) or im.mode != ctx.image_mode:
        raise ValueError("Invalid PNG format")
    arr = np.array(im)
    return torch.from_numpy(arr.reshape(64, 64, ctx.channels)).permute(2, 0, 1).contiguous()


def show_img(ax, img):
    ax.imshow(
        as_array(img),
        interpolation="nearest",
        **({"cmap": "gray", "vmin": 0, "vmax": 255} if img.shape[0] == 1 else {}),
    )


def gradient_xy(x):
    return torch.cat([torch.diff(x, dim=i).flatten(1) for i in (2, 3)], dim=1)


def plot_save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")

    plt.close(fig)


def grid(rows, captions, path, title):
    cols = min(len(r) for r in rows)
    fig, ax = plt.subplots(
        len(rows), cols, squeeze=False, figsize=(1.45 * cols + 1, 1.55 * len(rows))
    )
    fig.suptitle(title, fontsize=12)
    for i, (imgs, cap) in enumerate(zip(rows, captions)):
        for j in range(cols):
            a = ax[i, j]
            show_img(a, imgs[j])
            a.set_xticks([])
            a.set_yticks([])
            if j == 0:
                a.set_ylabel(cap, rotation=0, ha="right", va="center")
    plot_save(fig, path)


def unit(ctx: Context, x):
    return x.to(ctx.device, dtype=torch.float32) / 127.5 - 1


def pixels(a):
    if not torch.isfinite(a).all():
        raise FloatingPointError("Non-finite image values")
    return ((a.clamp(-1, 1) + 1) * 127.5).round().byte().cpu()
