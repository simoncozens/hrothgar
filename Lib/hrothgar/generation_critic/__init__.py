"""Generation critic: per-font-framed DINOv2 glyph-quality metrics.

Three metrics, all meant to compare training runs (relative, small false-positive
rate accepted, thresholds are plain constants):

* ``content_error`` — "does this glyph read as the *wrong* letter?"  Scored by
  the cross-codepoint nearest-neighbour margin of the DINO CLS token against the
  per-codepoint GT bank.
* ``skeleton_error`` — "is the structure valid?"  Scored by raw Hausdorff
  distance to the claimed codepoint's own GT glyph.
* ``style_error`` — "does this glyph *texturally* belong in this font?"  Scored
  by the DINO intermediate-layer ink-patch-token mean-cosine against the
  font's own GT patch-token bank.

Banks are built from the ground-truth glyphs of non-display fonts, each framed
by :func:`hrothgar.render.frame_for_codepoints` so the same letter occupies
comparable pixels in every font — the same framing
:mod:`hrothgar.diffusion.dataset_fontid` uses for its GT glyphs.
"""

from .bank import build_banks, build_style_banks
from .calibration import fit_thresholds, write_thresholds
from .critic import GenerationCritic
from .skeleton import (
    SKELETON_HAUSDORFF_THRESHOLD,
    hausdorff_distance,
    skeleton_error,
)
from .style import STYLE_THRESHOLD, StyleCritic

__all__ = [
    "GenerationCritic",
    "StyleCritic",
    "build_banks",
    "build_style_banks",
    "fit_thresholds",
    "write_thresholds",
    "SKELETON_HAUSDORFF_THRESHOLD",
    "STYLE_THRESHOLD",
    "hausdorff_distance",
    "skeleton_error",
]
