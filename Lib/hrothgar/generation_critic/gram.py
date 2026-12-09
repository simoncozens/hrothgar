"""VGG Gram texture divergence: masked early-layer Gram-matrix distance.

DINOv2's multicrop self-distillation makes its features explicitly
scale-invariant and semantically oriented — the wrong tool for separating
fine stroke/texture detail.  VGG, by contrast, is a scale-sensitive ImageNet
classifier, and the **Gram matrices** of its early layers are the classic
texture descriptor (Gatys et al. 2015): ``conv1_2`` / ``conv2_2`` / ``conv3_3``
have small, increasing receptive fields (~5px / ~14px / ~40px) that pick out
stem weight, sharp-vs-rounded corners, and hairline-vs-slab serif respectively.

Each Gram is computed over **ink pixels only** (after whitening): the blank
background contributes nothing, so only the glyph's own texture enters the
matrix.  Gram matrices are *not* translation- or scale-invariant — a thicker
stem dilutes the edge activations with zero interior responses, which is
exactly the scale signal we want.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG19_Weights, vgg19

from .critic import _WHITEN_THRESHOLD, to_dino_batch

_INK_THRESHOLD = 0.5

#: layer name -> conv module index in ``vgg19.features`` (we capture the
#: post-ReLU output: conv1_2 = idx 2, conv2_2 = idx 7, conv3_3 = idx 14).
_LAYERS = {"conv1_2": 2, "conv2_2": 7, "conv3_3": 14}

VGG_INPUT = 224


class _VGGLayers(nn.Module):
    """Frozen VGG19 features, truncated after conv3_3, returning early ReLU maps."""

    def __init__(self, layers: tuple[str, ...] = tuple(_LAYERS)):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg = vgg[:15].eval()  # through conv3_3 (idx 14)
        self.layers = tuple(layers)
        self._outputs: dict[str, torch.Tensor] = {}
        for name in self.layers:
            self.vgg[_LAYERS[name]].register_forward_hook(self._hook(name))

    def _hook(self, name: str):
        def hook(module, inp, out):
            self._outputs[name] = F.relu(out)  # post-ReLU conv output

        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self._outputs = {}
        self.vgg(x)
        return {name: self._outputs[name] for name in self.layers}


def load_model(
    device: str | torch.device | None = None,
    layers: tuple[str, ...] = tuple(_LAYERS),
) -> _VGGLayers:
    """Load the frozen early-VGG feature extractor onto ``device``."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return _VGGLayers(layers).to(device)


def _ink_mask(images: torch.Tensor, size: int = VGG_INPUT) -> torch.Tensor:
    """``(N, size, size)`` bool ink mask (whitened, then thresholded)."""
    if not torch.is_tensor(images):
        images = torch.from_numpy(np.asarray(images, dtype=np.float32))
    if images.ndim == 4:
        images = images[:, 0] if images.shape[1] == 1 else images.mean(dim=1)
    g = torch.where(
        images >= _WHITEN_THRESHOLD, torch.ones_like(images), images
    )
    g = F.interpolate(
        g[:, None], size=(size, size), mode="bilinear", align_corners=False
    )[:, 0]
    return g < _INK_THRESHOLD


def _downsample_mask(mask: torch.Tensor, out_shape) -> torch.Tensor:
    """``(N, H, W)`` ink mask -> ``(N, oh, ow)`` (any ink in the cell)."""
    return (
        F.adaptive_max_pool2d(mask.float()[:, None], out_shape).squeeze(1) > 0.5
    )


def ink_features(model: _VGGLayers, images) -> dict[str, torch.Tensor]:
    """Per-layer ink feature vectors for a batch of ``[0, 1]`` ink=0 images.

    Returns ``{layer: (n_ink, C)}`` — the concatenated post-ReLU feature vectors
    at the ink locations, mask-matched to each layer's resolution.
    """
    if not torch.is_tensor(images):
        images = torch.from_numpy(np.asarray(images, dtype=np.float32))
    images = images.to(next(model.parameters()).device)
    x = to_dino_batch(images, VGG_INPUT)  # shared ImageNet preprocessing
    feats = model(x)
    mask = _ink_mask(images, VGG_INPUT)
    out: dict[str, torch.Tensor] = {}
    for name, f in feats.items():
        m = _downsample_mask(mask, f.shape[-2:])  # (N, H, W)
        out[name] = f.permute(0, 2, 3, 1)[m]  # (n_ink, C)
    return out


def gram(feats: torch.Tensor) -> torch.Tensor | None:
    """Mean outer product of ink feature vectors: ``(C, C)``, else None if empty."""
    if feats.numel() == 0:
        return None
    feats = feats.float()
    return (feats.T @ feats) / feats.shape[0]


def gram_distance(g_q: torch.Tensor, g_t: torch.Tensor, metric: str = "fro") -> float:
    """Distance between two Gram matrices ``(C, C)``.

    ``fro``     Frobenius norm of the difference (scale-sensitive, dominated by
                the high-energy diagonal).
    ``cosine``  cosine distance between the flattened Grams.
    ``corr``    1 - Pearson correlation between the flattened Grams (centred,
                so it captures the *pattern* of channel co-occurrence rather
                than overall energy).
    """
    if metric == "fro":
        return float(torch.norm(g_q - g_t, p="fro"))
    q = g_q.flatten().float()
    t = g_t.flatten().float()
    if metric == "cosine":
        q = q / q.norm().clamp_min(1e-12)
        t = t / t.norm().clamp_min(1e-12)
        return float(1.0 - (q @ t))
    if metric == "corr":
        q = q - q.mean()
        t = t - t.mean()
        denom = (q.norm() * t.norm()).clamp_min(1e-12)
        return float(1.0 - (q @ t) / denom)
    raise ValueError(f"unknown gram distance metric: {metric}")


def gram_distances(query_feats: dict, target_feats: dict) -> dict[str, float]:
    """Per-layer Frobenius Gram distances between two ink-feature dicts."""
    out: dict[str, float] = {}
    for name in query_feats:
        gq = gram(query_feats[name])
        gt = gram(target_feats[name])
        out[name] = (
            float(torch.norm(gq - gt, p="fro"))
            if gq is not None and gt is not None
            else float("nan")
        )
    return out
