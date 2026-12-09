"""Style-conformance critic: DINO patch-token mean-cosine vs the font's GT.

The third critic, answering "does this glyph *texturally* belong in this font?"
(stroke weight, contrast, terminal style) rather than "is it the right letter?"
(content) or "is the skeleton valid?" (skeleton).

For a generated glyph we take the DINO patch tokens of its ink (whitened first,
background discarded), pool them into a query distribution, and measure the
mean-cosine distance to the **font's** pooled ink-patch-token distribution — the
``style_bank.npz`` built by :func:`generation_critic.build_style_banks`.  The
bank holds a subsample of each text-arm Regular font's own GT glyph patches, so
a well-generated glyph lands near its font's texture while a wrong-style glyph
diverges.

DINO's patch tokens are used at an **intermediate layer** (``STYLE_LAYER``, the
4-8 band) where local texture is represented rather than global letter identity
(see the robustness probe in ``scripts/diffusion/``).  The metric is *relative*
(meant to compare training runs), so the threshold is a plain constant.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .texture import extract_ink_patches, load_model, mean_cosine

#: Patch-token layer the style critic reads (intermediate = local texture).
STYLE_LAYER = 8

#: Style-error threshold (mean-cosine divergence).  A relative metric: it is a
#: fixed constant until it can be re-fit on human-reviewed generated glyphs in
#: the new framing.  Set above the same-font GT floor (median ~0.21, p90 ~0.26
#: at ``STYLE_PATCHES_PER_FONT``-patches/font) so good glyphs pass and only
#: clearly-wrong-style glyphs fire.
STYLE_THRESHOLD = 0.30

_THRESHOLDS_FILENAME = "thresholds.json"


class StyleCritic:
    """Score generated glyphs against per-font GT patch-token banks.

    ``score`` returns, per image, the style divergence ``1 - mean-cosine(query
    patches -> font patches)``; ``error`` thresholds it into a bool flag.
    """

    def __init__(
        self,
        bank_dir: str | Path,
        *,
        layer: int = STYLE_LAYER,
        size: int = 224,
        device: str | torch.device | None = None,
        threshold: float | None = None,
    ) -> None:
        self.bank_dir = Path(bank_dir)
        self.layer = layer
        self.size = size
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._model = load_model(device=self.device)
        self._load_bank()
        self.threshold = (
            float(threshold) if threshold is not None else self._load_threshold()
        )

    def _load_bank(self) -> None:
        fp = self.bank_dir / "style_bank.npz"
        if not fp.exists():
            raise FileNotFoundError(
                f"No style bank at {fp}; run generation_critic.build_style_banks first."
            )
        z = np.load(fp)
        self.paths = [str(p) for p in z["paths"]]
        self.offsets = z["offsets"].astype(np.int64)
        feats = torch.from_numpy(z["features"]).to(self.device)
        self.features = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.path_to_idx = {p: i for i, p in enumerate(self.paths)}

    def _load_threshold(self) -> float:
        sidecar = self.bank_dir / _THRESHOLDS_FILENAME
        if sidecar.exists():
            data = json.loads(sidecar.read_text())
            if "style_threshold" in data:
                return float(data["style_threshold"])
        return STYLE_THRESHOLD

    @torch.no_grad()
    def score(self, images: torch.Tensor, font_paths) -> torch.Tensor:
        """Per-glyph style divergence against each font's bank.

        ``images`` is ``(N, H, W)`` / ``(N, 1, H, W)`` / ``(N, 3, H, W)`` in
        ``[0, 1]`` ink=0; ``font_paths`` is a length-``N`` sequence of repo-
        relative font paths (matching the style bank's ``paths``).  Returns
        ``(N,)`` divergence, ``NaN`` for fonts absent from the bank.
        """
        images = images.to(self.device)
        tokens, mask = extract_ink_patches(
            self._model, images, size=self.size, layer=self.layer
        )
        out = torch.full((images.shape[0],), float("nan"), device=self.device)
        for i, path in enumerate(font_paths):
            idx = self.path_to_idx.get(path)
            if idx is None:
                continue
            target = self.features[self.offsets[idx] : self.offsets[idx + 1]]
            query = tokens[i][mask[i]]
            if query.shape[0] == 0 or target.shape[0] == 0:
                continue
            out[i] = 1.0 - mean_cosine(query, target)["query_to_target"]
        return out

    def error(self, images: torch.Tensor, font_paths) -> torch.Tensor:
        """Bool per glyph: ``True`` where the style divergence exceeds the threshold."""
        return self.score(images, font_paths) > self.threshold
