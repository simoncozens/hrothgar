"""Pointwise skeleton divergence: raw Hausdorff distance to ground truth.

Unlike the DINO bank critic (which is GT-free and answers "which letter does
this resemble?"), skeleton *structure* is measured against the specific GT
glyph.  Raw (un-normalised) Hausdorff is used deliberately: it swallows small
scale differences (a glyph a few % too large still keeps its ink near the GT's)
but flags gross structural errors (a missing/extra stroke puts ink far from any
GT ink).  ``bbox_iou`` covers size/layout separately.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

_INK_THRESHOLD = 0.5

#: Skeleton-error threshold (px at image_size=128): above this, the glyph is
#: treated as structurally unsound.
SKELETON_HAUSDORFF_THRESHOLD = 12.0


def _mask(arr) -> np.ndarray:
    """Ink mask of a ``(H, W)`` [0,1] ink=0 glyph (torch tensor or ndarray)."""
    if torch.is_tensor(arr):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr) < _INK_THRESHOLD


def hausdorff_distance(gen, gt) -> float:
    """Raw Hausdorff distance (px) between two ``(H, W)`` [0,1] ink=0 glyphs.

    Returns NaN when either side is blank.
    """
    gi = _mask(gen)
    ti = _mask(gt)
    if not gi.any() or not ti.any():
        return float("nan")
    dg = distance_transform_edt(~gi)
    dt = distance_transform_edt(~ti)
    to_gt = dt[gi]  # each gen ink px -> nearest GT ink px
    to_gen = dg[ti]  # each GT ink px -> nearest gen ink px
    return float(max(to_gt.max(), to_gen.max()))


def skeleton_error(
    gen, gt, *, threshold: float = SKELETON_HAUSDORFF_THRESHOLD
) -> bool:
    """True when the glyph is structurally unsound (Hausdorff > threshold)."""
    return bool(hausdorff_distance(gen, gt) > threshold)
