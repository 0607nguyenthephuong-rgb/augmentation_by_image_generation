"""
Cached PyTorch inference engine for live ReACGAN v5 generation,
optional Zero-Label-Noise margin filtering, ResNet-18 classification, and Grad-CAM.
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from core.models import ReACGANv5Generator, build_resnet18_64, fix_spectral_norm_ema
from core.gradcam import compute_gradcam
from core.data_loader import CKPT_DIR

DEVICE = torch.device("cpu")


def _safe_load(path: Path) -> Dict:
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


@lru_cache(maxsize=16)
def load_generator(dataset_flag: str, model_id: str = "g3_v5") -> Tuple[ReACGANv5Generator, Dict]:
    ckpt_path = CKPT_DIR / dataset_flag / f"generator_{model_id}.pt"
    ckpt = _safe_load(ckpt_path)
    cfg = ckpt["config"]
    gen = ReACGANv5Generator(
        z_dim=int(cfg.get("z_dim", 100)),
        n_classes=int(cfg.get("n_classes")),
        n_channels=int(cfg.get("n_channels")),
        embed_dim=int(cfg.get("embed_dim", 64)),
        ngf=int(cfg.get("ngf", 64)),
    ).to(DEVICE)
    gen.load_state_dict(ckpt["G_state_dict"], strict=True)
    fix_spectral_norm_ema(gen, n_iters=30)
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen, cfg


@lru_cache(maxsize=32)
def load_classifier(dataset_flag: str, condition: str) -> Tuple[torch.nn.Module, Dict]:
    ckpt_path = CKPT_DIR / dataset_flag / f"clf_{condition}.pt"
    ckpt = _safe_load(ckpt_path)
    n_channels = int(ckpt["n_channels"])
    n_classes = int(ckpt["n_classes"])
    clf = build_resnet18_64(n_channels, n_classes).to(DEVICE)
    clf.load_state_dict(ckpt["model_state_dict"], strict=True)
    clf.eval()
    meta = {
        "dataset": ckpt.get("dataset", dataset_flag),
        "condition": ckpt.get("condition", condition),
        "n_channels": n_channels,
        "n_classes": n_classes,
        "mean": tuple(float(m) for m in ckpt["mean"]),
        "std": tuple(float(s) for s in ckpt["std"]),
        "test_macro_f1": float(ckpt.get("test_macro_f1", float("nan"))),
        "val_macro_f1": float(ckpt.get("val_macro_f1", float("nan"))),
        "best_step": int(ckpt.get("best_step", 0)),
    }
    return clf, meta


def preprocess_pil_for_clf(
    pil_img: Image.Image,
    n_channels: int,
    mean: Tuple[float, ...],
    std: Tuple[float, ...],
) -> Tuple[torch.Tensor, Image.Image]:
    """Convert arbitrary uploaded image to standardized 64x64 tensor [1, C, 64, 64] + clean 64x64 PIL."""
    mode = "L" if n_channels == 1 else "RGB"
    img = pil_img.convert(mode)
    if img.size != (64, 64):
        img = img.resize((64, 64), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, C, 64, 64]
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, n_channels, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, n_channels, 1, 1)
    return (t - mean_t) / std_t, img


@torch.no_grad()
def generate_live_images(
    dataset_flag: str,
    class_id: int,
    n_images: int = 8,
    seed: int = 42,
    truncation: float = 0.85,
    apply_margin_filter: bool = True,
    min_margin: float = 0.05,
    filter_condition: Optional[str] = "G3_v5",
) -> Tuple[List[Image.Image], Dict]:
    """
    Generate novel 64x64 synthetic medical images on-demand with ReACGAN v5.
    Optionally applies Zero-Label-Noise margin filtering using a trained classifier.
    """
    gen, cfg = load_generator(dataset_flag, "g3_v5")
    z_dim = int(cfg["z_dim"])
    n_channels = int(cfg["n_channels"])

    use_filter = apply_margin_filter and filter_condition is not None and (
        CKPT_DIR / dataset_flag / f"clf_{filter_condition}.pt"
    ).exists()

    pool_n = n_images * 4 if use_filter else n_images
    rng = torch.Generator(device=DEVICE).manual_seed(int(seed))
    z = torch.randn(pool_n, z_dim, generator=rng, device=DEVICE) * float(truncation)
    y = torch.full((pool_n,), int(class_id), dtype=torch.long, device=DEVICE)

    x_m11 = gen(z, y).clamp(-1.0, 1.0)
    x_01 = (x_m11 + 1.0) * 0.5  # [pool_n, C, 64, 64]

    stats = {
        "pool_size": pool_n,
        "filtered": use_filter,
        "pass_count": pool_n,
        "mean_target_prob": None,
        "margins": [],
    }

    chosen_idx = list(range(n_images))
    if use_filter:
        clf, meta = load_classifier(dataset_flag, filter_condition)
        mean_t = torch.tensor(meta["mean"], dtype=torch.float32).view(1, n_channels, 1, 1)
        std_t = torch.tensor(meta["std"], dtype=torch.float32).view(1, n_channels, 1, 1)
        x_norm = (x_01 - mean_t) / std_t
        # Extract both logits and penultimate ResNet features for Farthest-Point Diversity
        h = clf.relu(clf.bn1(clf.conv1(x_norm)))
        h = clf.maxpool(h)
        h = clf.layer4(clf.layer3(clf.layer2(clf.layer1(h))))
        feats = F.normalize(torch.flatten(clf.avgpool(h), 1), dim=1)
        logits = clf.fc(torch.flatten(clf.avgpool(h), 1))
        probs = torch.softmax(logits, dim=1)
        p_tgt = probs[:, class_id]
        other_probs = probs.clone()
        other_probs[:, class_id] = -1.0
        p_rival = other_probs.max(dim=1).values
        margins = (p_tgt - p_rival).cpu().numpy()
        p_tgt_np = p_tgt.cpu().numpy()

        passing = [i for i in range(pool_n) if margins[i] > min_margin]
        stats["pass_count"] = len(passing)
        candidates = passing if len(passing) >= n_images else np.argsort(margins)[::-1][: max(n_images, min(pool_n, n_images * 2))].tolist()

        # Farthest-Point Diversity Selection inside semantic feature space (prevents repetitive poses!)
        chosen_idx = [max(candidates, key=lambda i: float(margins[i]))]
        min_d = 1.0 - (feats @ feats[chosen_idx[0]])
        used = {chosen_idx[0]}
        while len(chosen_idx) < n_images:
            rem = [i for i in candidates if i not in used]
            if not rem:
                break
            nxt = max(rem, key=lambda i: float(min_d[i].item()))
            chosen_idx.append(nxt)
            used.add(nxt)
            min_d = torch.minimum(min_d, 1.0 - (feats @ feats[nxt]))

        stats["mean_target_prob"] = float(np.mean(p_tgt_np[chosen_idx]))
        stats["margins"] = [round(float(margins[i]), 3) for i in chosen_idx]

    pil_list: List[Image.Image] = []
    for i in chosen_idx:
        arr = (x_01[i].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        if n_channels == 1:
            arr = arr[..., 0]
        pil_list.append(Image.fromarray(arr))
    return pil_list, stats


def classify_with_gradcam(
    dataset_flag: str,
    condition: str,
    pil_img: Image.Image,
    target_class: Optional[int] = None,
    display_size: int = 256,
    alpha: float = 0.45,
) -> Dict:
    """Run ResNet-18 inference + Grad-CAM explanation on a PIL image."""
    clf, meta = load_classifier(dataset_flag, condition)
    x_norm, clean_64 = preprocess_pil_for_clf(pil_img, meta["n_channels"], meta["mean"], meta["std"])
    overlay_pil, heatmap_pil, explained_cls, probs = compute_gradcam(
        clf, x_norm, clean_64, target_class=target_class, display_size=display_size, alpha=alpha
    )
    pred_cls = int(np.argmax(probs))
    return {
        "condition": condition,
        "pred_class": pred_cls,
        "confidence": float(probs[pred_cls]),
        "probs": probs,
        "explained_class": explained_cls,
        "clean_64": clean_64,
        "overlay_pil": overlay_pil,
        "heatmap_pil": heatmap_pil,
        "meta": meta,
    }


@torch.no_grad()
def classify_batch_fast(dataset_flag: str, condition: str, pil_images: List[Image.Image]) -> List[Dict]:
    """Fast batched classification without Grad-CAM for multi-image uploads."""
    clf, meta = load_classifier(dataset_flag, condition)
    tensors = [preprocess_pil_for_clf(im, meta["n_channels"], meta["mean"], meta["std"])[0] for im in pil_images]
    xb = torch.cat(tensors, dim=0)
    probs = torch.softmax(clf(xb), dim=1).cpu().numpy()
    out = []
    for p in probs:
        pred = int(np.argmax(p))
        out.append({"pred_class": pred, "confidence": float(p[pred]), "probs": p})
    return out
