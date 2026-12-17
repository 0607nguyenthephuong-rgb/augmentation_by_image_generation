"""ResNet-18 for 64×64 images and evaluation metrics."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torchvision.models import resnet18

from .context import Context
from .files import key


def normalize(ctx: Context, x):
    return (x.to(ctx.device, dtype=torch.float32) / 255 - ctx.mean) / ctx.std


NO_FLIP = {"organamnist", "organcmnist", "organsmnist", "pneumoniamnist"}


def group_transform(ctx, x, rng):
    from torchvision.transforms.functional import pil_to_tensor, rotate, to_pil_image

    batch = []
    for img in x:
        if ctx.cfg.dataset not in NO_FLIP:
            if rng.random() < 0.5:
                img = img.flip(2)
            if rng.random() < 0.5:
                img = img.flip(1)
        batch.append(pil_to_tensor(rotate(to_pil_image(img), float(rng.uniform(-15, 15)))))
    return normalize(ctx, torch.stack(batch))


def augment(ctx: Context, x, rng):
    if ctx.cls_aug == "group05":
        return group_transform(ctx, x, rng)
    n = len(x)
    if ctx.cls_aug == "none":
        return normalize(ctx, x)
    if ctx.cls_aug == "d4":
        x = x.to(ctx.device)
        masks = (
            torch.from_numpy(rng.integers(0, 2, size=(3, n, 1, 1, 1), dtype=np.uint8))
            .to(ctx.device)
            .bool()
        )
        x = torch.where(masks[0], x.transpose(-2, -1), x)
        x = torch.where(masks[1], x.flip(-2), x)
        x = torch.where(masks[2], x.flip(-1), x)
        return normalize(ctx, x)
    x = x.to(ctx.device, dtype=torch.float32) / 255
    t = np.deg2rad(rng.uniform(-7, 7, n))
    a = np.zeros((n, 2, 3), np.float32)
    a[:, 0, 0], a[:, 0, 1] = np.cos(t), -np.sin(t)
    a[:, 1, 0], a[:, 1, 1] = np.sin(t), np.cos(t)
    grid = F.affine_grid(torch.from_numpy(a).to(ctx.device), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return (x - ctx.mean) / ctx.std


def classifier(ctx: Context):
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(ctx.channels, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, ctx.n_classes)
    return model.to(ctx.device)


@torch.no_grad()
def evaluate(ctx: Context, net, data, out=None, split="val"):
    net.eval()
    x, y, ids = data
    p = torch.cat(
        [net(normalize(ctx, b)).softmax(1).cpu() for b in x.split(ctx.cfg.eval_batch)]
    ).numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError("Non-finite predictions.")
    pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=ctx.labels, zero_division=0)
    metrics = dict(
        macro_f1=float(f1.mean()),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        accuracy=float(accuracy_score(y, pred)),
    )
    metrics.update({f"f1_{k}": float(f1[k]) for k in ctx.labels})
    metrics.update({f"recall_{k}": float(rc[k]) for k in ctx.labels})
    if out is not None:
        if ctx.cfg.dataset == "retinamnist":
            metrics["qwk"] = float(
                cohen_kappa_score(y, pred, labels=ctx.labels, weights="quadratic")
            )
            metrics["grade_mae"] = float(np.abs(y.astype(float) - pred).mean())
        if ctx.cfg.dataset == "octmnist" and split == "val":
            keep = ctx.oct_val_clean
            assert len(keep) == len(y) and np.array_equal(ids, ctx.val[2]) and keep.any()
            metrics["n_no_train_overlap"] = int(keep.sum())
            metrics["macro_f1_no_train_overlap"] = float(
                precision_recall_fscore_support(
                    y[keep], pred[keep], labels=ctx.labels, average="macro", zero_division=0
                )[2]
            )
        aucs = [roc_auc_score(y == k, p[:, k]) for k in ctx.labels]
        aps = [average_precision_score(y == k, p[:, k]) for k in ctx.labels]
        metrics["macro_ovr_auroc"] = float(np.mean(aucs))
        metrics["macro_ap"] = float(np.mean(aps))
        if ctx.quota:
            metrics["flow_classes_macro_f1"] = float(f1[list(ctx.quota)].mean())
        pd.DataFrame(
            dict(
                class_id=ctx.labels,
                name=ctx.names,
                class_name=ctx.class_names,
                precision=pr,
                recall=rc,
                f1=f1,
                support=sup,
                auroc_ovr=aucs,
                average_precision=aps,
            )
        ).to_csv(out / f"{split}_per_class.csv", index=False)
        pd.DataFrame(
            confusion_matrix(y, pred, labels=ctx.labels), index=ctx.names, columns=ctx.names
        ).to_csv(out / f"{split}_confusion.csv", index_label="true/pred")
        # Each row describes one off-diagonal pair of true and predicted classes.
        cm = confusion_matrix(y, pred, labels=ctx.labels)
        errors = [
            dict(
                source=ctx.names[i],
                predicted_as=ctx.names[j],
                support=int(sup[i]),
                count=int(cm[i, j]),
                fraction=float(cm[i, j] / max(1, sup[i])),
            )
            for i in range(ctx.n_classes)
            for j in range(ctx.n_classes)
            if i != j
        ]
        pd.DataFrame(errors).sort_values(["fraction", "count"], ascending=False).to_csv(
            out / f"{split}_confusion_pairs.csv", index=False
        )
        table = pd.DataFrame(dict(original_id=ids, y_true=y, y_pred=pred))
        table[[f"p_{i}" for i in range(ctx.n_classes)]] = p
        table.to_csv(out / f"{split}_predictions.csv", index=False)
    return metrics


def resnet_config(ctx: Context, seed, method, ref):
    sig = dict(
        data=key(ctx.data),
        seed=seed,
        method=method,
        added_data=ref,
        stream=3,
        steps=ctx.cfg.resnet_steps,
        interval=ctx.cfg.cls_eval_every,
        lr=ctx.cfg.cls_lr,
        batch=ctx.cfg.cls_batch,
        architecture="med6_resnet18_v1",
        cls_aug=ctx.cls_aug,
        max_grad_norm=None,
    )
    if method == "B1":
        # Count only selected real training images before adding any samples.
        counts = np.bincount(ctx.targets, minlength=ctx.n_classes)
        weights = len(ctx.targets) / (ctx.n_classes * np.maximum(counts, 1))
        sig.update(loss="weighted_cross_entropy", class_weights=weights.tolist())
    return sig
