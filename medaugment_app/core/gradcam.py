"""
Pure PyTorch + Matplotlib Grad-CAM implementation for ResNet-18 (64x64).
Zero OpenCV dependency; supports both 1-channel grayscale and 3-channel RGB images.
"""

from typing import Optional, Tuple
import numpy as np
from PIL import Image
import matplotlib
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    base_pil: Image.Image,
    target_class: Optional[int] = None,
    display_size: int = 256,
    alpha: float = 0.45,
) -> Tuple[Image.Image, Image.Image, int, np.ndarray]:
    """
    Compute Grad-CAM from model.layer4[-1] and return:
        (overlay_pil, heatmap_pil, explained_class_idx, probs_numpy)
    """
    model.eval()
    activations = []
    gradients = []

    target_layer = model.layer4[-1]

    def fwd_hook(_module, _inp, output):
        activations.append(output.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        x = input_tensor.clone().detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        cls_idx = int(np.argmax(probs)) if target_class is None else int(target_class)
        score = logits[0, cls_idx]
        score.backward()

        act = activations[0][0]   # [C, H, W] (8x8 for 64x64 ResNet-18 without maxpool)
        grad = gradients[0][0]    # [C, H, W]
        weights = grad.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
        cam = F.relu((weights * act).sum(dim=0, keepdim=True).unsqueeze(0))  # [1, 1, H, W]
        cam = F.interpolate(cam, size=(display_size, display_size), mode="bicubic", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        cam_np = np.clip(cam_np, 0.0, None)
        if cam_np.max() > 1e-8:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
    finally:
        h_fwd.remove()
        h_bwd.remove()

    cmap = matplotlib.colormaps["turbo"]
    heat_rgb = (cmap(cam_np)[..., :3] * 255.0).astype(np.uint8)
    heatmap_pil = Image.fromarray(heat_rgb)

    base_rgb = base_pil.convert("RGB").resize((display_size, display_size), Image.Resampling.BICUBIC)
    base_np = np.asarray(base_rgb, dtype=np.float32)
    overlay_np = np.clip((1.0 - alpha) * base_np + alpha * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    overlay_pil = Image.fromarray(overlay_np)

    return overlay_pil, heatmap_pil, cls_idx, probs
