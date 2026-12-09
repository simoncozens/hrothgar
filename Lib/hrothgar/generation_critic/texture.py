"""Ink-patch texture divergence: DINOv2 patch-token KID / mean-cosine.

This is the third critic, and it answers a *different* question from the CLS
content critic (``critic.py``) or the Hausdorff skeleton critic
(``skeleton.py``): does this glyph's *local* texture — stroke weight, stroke
contrast, terminal style, edge quality — fit the texture of the other glyphs in
its font?

DINOv2 is a ViT.  A ``size``-square input is split into a ``grid × grid`` array
of ``patch_size × patch_size`` pixel regions (14×14 for the base model, i.e. a
16×16 grid at 224px), each linearly projected to a token and refined through
self-attention.  The model's ``last_hidden_state[:, 1:]`` are therefore
**spatially anchored** descriptors: token ``(i, j)`` describes the 14×14px
region at grid position ``(i, j)``, with global context folded in.  They are
*not* translation-invariant feature maps in the CNN sense — shift the glyph and
the content behind each grid position changes, so a translated glyph yields
different tokens at the same positions.  Consequently the 10–40 ink tokens of a
single glyph are the whole query distribution; we cannot mint more by
translating one image (each translation is a *different* set of regions, not the
same region resampled).

For texture matching we keep only the tokens whose region contains ink
(discarding the blank background, after whitening), pool the glyph's ink tokens
into a query distribution and the font's other glyphs' ink tokens into a target
distribution, and measure how far apart they are.  Two statistics:

* **mean-cosine** (primary) — mean over query patches of their best cosine to a
  target patch.  Degrades gracefully at small N, which is the single-glyph
  regime.
* **KID** (secondary) — MMD² with a polynomial kernel.  High variance at the
  10–40-patch scale of one glyph; treat as corroborating, not decisive.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model

from .critic import _WHITEN_THRESHOLD, to_dino_batch

_INK_THRESHOLD = 0.5

#: DINOv2 base patch side (pixels).  The token grid is ``size // patch_size``
#: on a side (16×16 = 256 tokens at ``size=224``).
PATCH_SIZE = 14


def patch_grid(size: int, patch_size: int = PATCH_SIZE) -> int:
    """Patch-token count along one side of the square DINO input."""
    return size // patch_size


def _whitened_gray(images: torch.Tensor) -> torch.Tensor:
    """Reduce ``[0, 1]`` images to ``(N, H, W)`` whitened grayscale.

    Matches the whitening ``to_dino_batch`` applies (snap near-white to white)
    so the ink mask indexes the *same* pixels the tokens were computed from.
    """
    if images.ndim == 3:
        pass
    elif images.shape[1] == 1:
        images = images[:, 0]
    elif images.shape[1] == 3:
        images = images.mean(dim=1)
    else:
        raise ValueError(f"expected (N,H,W), (N,1,H,W) or (N,3,H,W), got {images.shape}")
    return torch.where(
        images >= _WHITEN_THRESHOLD, torch.ones_like(images), images
    )


def ink_patch_mask(
    images,
    *,
    size: int = 224,
    patch_size: int = PATCH_SIZE,
    ink_threshold: float = _INK_THRESHOLD,
) -> torch.Tensor:
    """``(N, num_patches)`` bool mask: True where a patch's region contains ink.

    Computed at the DINO input resolution (``size``) *after* whitening, so the
    mask indexes exactly the tokens ``to_dino_batch`` produces (CLS excluded,
    row-major patch order).
    """
    if not torch.is_tensor(images):
        images = torch.from_numpy(np.asarray(images, dtype=np.float32))
    g = _whitened_gray(images.float())  # (N, H, W)
    g = F.interpolate(
        g[:, None], size=(size, size), mode="bilinear", align_corners=False
    )[:, 0]
    grid = patch_grid(size, patch_size)
    n = g.shape[0]
    # (N, grid_y, patch_y, grid_x, patch_x) -> any ink per (grid_y, grid_x).
    ink = (g.view(n, grid, patch_size, grid, patch_size) < ink_threshold).any(
        dim=(2, 4)
    )
    return ink.reshape(n, grid * grid)


class _DinoPatch(nn.Module):
    """Frozen DINOv2 whose forward returns the model output.

    Pass ``output_hidden_states=True`` to also get ``hidden_states`` (a tuple of
    ``num_layers + 1`` tensors, each ``(N, 1 + P, d)`` — index 0 is the patch
    embedding, 1..L are the transformer blocks).
    """

    def __init__(self, model_name: str):
        super().__init__()
        self.model = Dinov2Model.from_pretrained(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor, *, output_hidden_states: bool = False):
        return self.model(
            pixel_values=pixel_values, output_hidden_states=output_hidden_states
        )


def load_model(
    model_name: str = "facebook/dinov2-base",
    device: str | torch.device | None = None,
) -> _DinoPatch:
    """Load the frozen patch-token model onto ``device`` (cuda if available)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return _DinoPatch(model_name).to(device)


def extract_ink_patches(
    model,
    images,
    *,
    size: int = 224,
    patch_size: int = PATCH_SIZE,
    ink_threshold: float = _INK_THRESHOLD,
    layer: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ink patch tokens for a batch of ``[0, 1]`` ink=0 images.

    Returns ``(tokens, mask)`` where ``tokens`` is ``(N, num_patches, d)`` and
    ``mask`` is ``(N, num_patches)`` bool (True = ink patch).  ``layer=None``
    uses the final hidden state; an int uses ``hidden_states[layer]`` instead
    (index 0 = patch embeddings, 1..L = transformer blocks).
    """
    if not torch.is_tensor(images):
        images = torch.from_numpy(np.asarray(images, dtype=np.float32))
    images = images.to(next(model.parameters()).device)
    out = model(
        to_dino_batch(images, size), output_hidden_states=(layer is not None)
    )
    if layer is None:
        tokens = out.last_hidden_state[:, 1:]  # (N, P, d)
    else:
        tokens = out.hidden_states[layer][:, 1:]
    mask = ink_patch_mask(
        images, size=size, patch_size=patch_size, ink_threshold=ink_threshold
    ).to(tokens.device)
    return tokens, mask


def gather_ink(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pool the ink-patch tokens across a batch into ``(M, d)``.

    ``tokens`` is ``(N, P, d)`` and ``mask`` is ``(N, P)``; ``M`` is the total
    number of ink patches.
    """
    return tokens[mask]


def _l2n(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def mean_cosine(query: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Mean best-cosine between two sets of patch tokens.

    ``query`` ``(Q, d)`` and ``target`` ``(T, d)``.  Returns
    ``query_to_target`` (mean over query patches of their best target cosine),
    ``target_to_query`` (the reverse) and ``symmetric`` (their mean).  For "does
    this glyph fit the font", ``query_to_target`` is the meaningful direction:
    every piece of the glyph's ink is explained by *some* patch in the font.
    """
    q = _l2n(query.float())
    t = _l2n(target.float())
    sims = q @ t.T  # (Q, T)
    q2t = float(sims.max(dim=1).values.mean())
    t2q = float(sims.max(dim=0).values.mean())
    return {
        "query_to_target": q2t,
        "target_to_query": t2q,
        "symmetric": (q2t + t2q) / 2.0,
    }


def kid(
    real: torch.Tensor,
    fake: torch.Tensor,
    *,
    subsets: int = 200,
    subset_size: int | None = None,
) -> tuple[float, float]:
    """KID (mean ± std) between two *raw* patch-token distributions.

    ``real`` is the target distribution (the font), ``fake`` the query (one
    glyph).  Features are passed raw — matching the prior ``glyph_kid.py`` KID —
    since KID's polynomial kernel is norm-sensitive and we want it independent
    of the cosine path.  ``subset_size`` is floored to the smaller distribution,
    so a single-glyph query of ~20 patches stays a valid (if noisy) input.
    """
    from torchmetrics.image.kid import KernelInceptionDistance

    real = torch.as_tensor(real, dtype=torch.float32)
    fake = torch.as_tensor(fake, dtype=torch.float32)
    if len(real) == 0 or len(fake) == 0:
        return float("nan"), float("nan")
    cap = min(len(real), len(fake))
    if subset_size is None:
        subset_size = min(cap, 100)
    subset_size = min(subset_size, cap)
    metric = KernelInceptionDistance(
        feature=nn.Identity(), subsets=subsets, subset_size=subset_size
    )
    metric.update(real, real=True)
    metric.update(fake, real=False)
    mean, std = metric.compute()
    return float(mean), float(std)
