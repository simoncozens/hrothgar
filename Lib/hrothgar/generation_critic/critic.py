"""The generation critic: load a per-font GT bank and score generated glyphs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model

_INK_THRESHOLD = 0.5

#: Pixels at or above this level are snapped to exactly white (1.0) before
#: DINO.  The early diffusion model emits a grey haze (background ~0.87-0.99
#: instead of 1.0), and DINO's global CLS feature reads that haze as a texture
#: difference from the clean-white GT bank.  Ink is < 0.5, so this threshold
#: sits safely above the ink and below any recognisable background.
_WHITEN_THRESHOLD = 0.8

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_THRESHOLDS_FILENAME = "thresholds.json"


def _whiten(images: torch.Tensor) -> torch.Tensor:
    """Snap near-white pixels to exactly white, leaving ink untouched."""
    return torch.where(
        images >= _WHITEN_THRESHOLD, torch.ones_like(images), images
    )


def to_dino_batch(images: torch.Tensor, size: int) -> torch.Tensor:
    """``[0, 1]`` ink=0 images -> normalised ``(N, 3, size, size)`` tensor.

    Accepts ``(N, H, W)`` grayscale, ``(N, 1, H, W)``, or already 3-channel
    ``(N, 3, H, W)``.  Whitens the near-white background (see
    :data:`_WHITEN_THRESHOLD`), bilinear-resizes to ``size`` and applies ImageNet
    normalisation, matching how the banks were extracted.
    """
    if images.ndim == 3:
        images = images[:, None]
    images = _whiten(images)
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    images = F.interpolate(
        images.float(), size=(size, size), mode="bilinear", align_corners=False
    )
    mean = torch.tensor(_IMAGENET_MEAN, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std


class _DinoCLS(nn.Module):
    """Frozen DINOv2 whose forward returns the CLS token, ``(N, d)``."""

    def __init__(self, model_name: str):
        super().__init__()
        self.model = Dinov2Model.from_pretrained(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).last_hidden_state[:, 0]


class GenerationCritic:
    """Score generated glyphs against per-font-framed GT banks.

    ``score`` returns, per image, the two raw divergence scores plus the
    thresholded ``content_error`` / ``skeleton_error`` flags.  Thresholds come
    from the ``thresholds.json`` sidecar written by
    :func:`generation_critic.fit_thresholds` (or are passed in explicitly).
    """

    def __init__(
        self,
        bank_dir: str | Path,
        *,
        model_name: str = "facebook/dinov2-base",
        size: int = 224,
        device: str | torch.device | None = None,
        content_threshold: float | None = None,
        skeleton_threshold: float | None = None,
    ) -> None:
        self.bank_dir = Path(bank_dir)
        self.size = size
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_name = model_name
        self._model = _DinoCLS(model_name).to(self.device)

        self._load_bank()
        self.content_threshold: float | None = None
        self.skeleton_threshold: float | None = None
        self.far: float | None = None
        self._load_thresholds(content_threshold, skeleton_threshold)

    # -- loading -------------------------------------------------------------

    def _load_bank(self) -> None:
        fp = self.bank_dir / "bank.npz"
        if not fp.exists():
            raise FileNotFoundError(
                f"No bank at {fp}; run generation_critic.build_banks first."
            )
        z = np.load(fp)
        codepoints = z["codepoints"].astype(np.int64)
        features = torch.from_numpy(z["features"]).to(self.device)
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.bank_codepoints = sorted({int(c) for c in codepoints})
        self._bank_by_cp: dict[int, torch.Tensor] = {}
        for cp in self.bank_codepoints:
            self._bank_by_cp[cp] = features[codepoints == cp]
        self._cp_to_idx = {cp: i for i, cp in enumerate(self.bank_codepoints)}

    def _load_thresholds(
        self, content_threshold: float | None, skeleton_threshold: float | None
    ) -> None:
        sidecar = self.bank_dir / _THRESHOLDS_FILENAME
        if sidecar.exists():
            data = json.loads(sidecar.read_text())
            self.content_threshold = float(data["content_threshold"])
            self.skeleton_threshold = float(data["skeleton_threshold"])
            self.far = float(data.get("far", 0.05))
        if content_threshold is not None:
            self.content_threshold = float(content_threshold)
        if skeleton_threshold is not None:
            self.skeleton_threshold = float(skeleton_threshold)

    @property
    def has_thresholds(self) -> bool:
        return self.content_threshold is not None and self.skeleton_threshold is not None

    # -- scoring -------------------------------------------------------------

    @torch.no_grad()
    def score(
        self, images: torch.Tensor, codepoints
    ) -> dict[str, torch.Tensor]:
        """Score a batch of generated glyphs.

        ``images`` is ``(N, H, W)`` / ``(N, 1, H, W)`` / ``(N, 3, H, W)`` in
        ``[0, 1]`` ink=0; ``codepoints`` is a length-``N`` sequence of ints (the
        codepoint each image *claims* to be).  Returns per-image ``margin`` and
        ``claimed_dist`` raw scores, plus ``content_error`` / ``skeleton_error``
        bool flags when thresholds are loaded.
        """
        images = images.to(self.device)
        if torch.is_tensor(codepoints):
            codepoints = [int(c) for c in codepoints.cpu().tolist()]
        else:
            codepoints = [int(c) for c in codepoints]

        feats = self._model(to_dino_batch(images, self.size))
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        # Best cosine of each query against every codepoint's bank.
        best_cos = {}
        for cp in self.bank_codepoints:
            best_cos[cp] = (feats @ self._bank_by_cp[cp].T).max(dim=1).values  # (N,)

        # (N, n_cp) matrix of best cosine per query per codepoint.
        B = torch.stack([best_cos[cp] for cp in self.bank_codepoints], dim=1)
        claimed_idx = torch.tensor(
            [self._cp_to_idx[cp] for cp in codepoints], device=self.device
        )
        # Diagonal: query i scored against its *claimed* codepoint's bank only.
        claimed_cos = B[torch.arange(len(codepoints), device=self.device), claimed_idx]  # (N,)
        B_masked = B.masked_fill(
            F.one_hot(claimed_idx, len(self.bank_codepoints)).bool(), -1.0
        )
        best_other_cos = B_masked.max(dim=1).values  # (N,)

        claimed_dist = 1.0 - claimed_cos
        margin = claimed_dist - (1.0 - best_other_cos)

        out: dict[str, torch.Tensor] = {
            "margin": margin.cpu(),
            "claimed_dist": claimed_dist.cpu(),
        }
        if self.has_thresholds:
            out["content_error"] = (margin > self.content_threshold).cpu()
            out["skeleton_error"] = (claimed_dist > self.skeleton_threshold).cpu()
        return out

    def error_rates(self, images: torch.Tensor, codepoints) -> dict[str, float]:
        """Overall content-error and skeleton-error rates over a batch."""
        out = self.score(images, codepoints)
        if not self.has_thresholds:
            raise RuntimeError("No thresholds loaded; fit them first.")
        return {
            "content_error_rate": float(out["content_error"].float().mean()),
            "skeleton_error_rate": float(out["skeleton_error"].float().mean()),
        }
