"""Fit the critic's content/skeleton thresholds from labelled generated glyphs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .critic import GenerationCritic, _THRESHOLDS_FILENAME


def fit_thresholds(
    bank_dir: str | Path,
    images,
    codepoints,
    labels,
    *,
    far: float = 0.05,
    device: str | None = None,
) -> dict[str, float]:
    """Fit ``content_threshold`` / ``skeleton_threshold`` at a target false-accept.

    ``images`` / ``codepoints`` / ``labels`` are parallel arrays of the
    *labelled generated* glyphs in the per-font frame (the same frame the bank
    and the validation step use).  ``labels`` should be ``"acceptable"`` for the
    human-reviewed negative class (and anything else is ignored for the fit).
    The thresholds are the ``(1 - far)`` quantiles of the two scores over the
    acceptable glyphs.
    """
    critic = GenerationCritic(bank_dir, device=device)
    out = critic.score(images, codepoints)
    margin = out["margin"].numpy()
    claimed_dist = out["claimed_dist"].numpy()
    labels = np.asarray(labels)
    acc = labels == "acceptable"
    if not acc.any():
        raise ValueError("No 'acceptable' glyphs supplied; cannot fit thresholds.")
    return {
        "content_threshold": float(np.quantile(margin[acc], 1.0 - far)),
        "skeleton_threshold": float(np.quantile(claimed_dist[acc], 1.0 - far)),
        "far": far,
    }


def write_thresholds(
    bank_dir: str | Path,
    *,
    content_threshold: float,
    skeleton_threshold: float,
    far: float = 0.05,
    style_threshold: float | None = None,
) -> Path:
    """Write the ``thresholds.json`` sidecar the critics load at construction."""
    path = Path(bank_dir) / _THRESHOLDS_FILENAME
    data: dict = {
        "content_threshold": content_threshold,
        "skeleton_threshold": skeleton_threshold,
        "far": far,
    }
    if style_threshold is not None:
        data["style_threshold"] = style_threshold
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path
