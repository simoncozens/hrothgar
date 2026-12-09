"""Generation critic: per-font-framed DINOv2 glyph-quality metrics.

Two metrics, both calibrated against human-reviewed acceptable glyphs:

* ``content_error`` — ``wrong-content`` ∪ ``ambiguous``, scored by the
  cross-codepoint nearest-neighbour margin: how much closer a *different*
  codepoint's GT bank is than the claimed one's.  "Does this glyph read as the
  wrong letter?"
* ``skeleton_error`` — ``bad-skeleton``, scored by distance to the claimed
  codepoint's own GT bank.  "Is this glyph far from any real instance of this
  letter?"

Banks are built from the ground-truth glyphs of non-display fonts, each framed
by :func:`hrothgar.render.frame_for_codepoints` so the same letter occupies
comparable pixels in every font — the same framing
:mod:`hrothgar.diffusion.dataset_fontid` uses for its GT glyphs.  The metrics
are *relative* (meant to compare training runs), so a small false-positive rate
is accepted and the two thresholds are plain constants loaded from a sidecar.
"""

from .bank import build_banks
from .calibration import fit_thresholds, write_thresholds
from .critic import GenerationCritic
from .skeleton import (
    SKELETON_HAUSDORFF_THRESHOLD,
    hausdorff_distance,
    skeleton_error,
)

__all__ = [
    "GenerationCritic",
    "build_banks",
    "fit_thresholds",
    "write_thresholds",
    "SKELETON_HAUSDORFF_THRESHOLD",
    "hausdorff_distance",
    "skeleton_error",
]
