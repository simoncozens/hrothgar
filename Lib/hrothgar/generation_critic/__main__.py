"""Build the generation-critic bank and write its thresholds.

Usage::

    python -m hrothgar.generation_critic --repo /path/to/fonts \\
        --cache-dir models/generation_critic

The bank is built over the training character set (``LATIN_KERNEL`` by default)
using the ``text_only`` instance strategy, then the carried-over thresholds are
written as ``thresholds.json``.  The thresholds are the 5%-FAR calibration from
``scripts/diffusion/glyph_kid.py --stage garbage`` (global tight frame); they are
meant as *fixed* relative-metric constants and can be re-fit later if the
skeleton metric misbehaves (see :func:`generation_critic.fit_thresholds`).
"""

from __future__ import annotations

import argparse
import os

from .bank import build_banks
from .calibration import write_thresholds

# Carried-over calibration at 5% FAR (global tight frame; see glyph_kid.py).
CONTENT_THRESHOLD = 0.014
SKELETON_THRESHOLD = 0.123
FAR = 0.05


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--repo",
        type=str,
        default=os.environ.get("GOOGLE_FONTS_REPO", "/home/simon/others-repos/fonts"),
    )
    p.add_argument("--cache-dir", type=str, default="models/generation_critic")
    p.add_argument(
        "--character-set",
        type=str,
        default="LATIN_KERNEL",
        help="Name of a character set in hrothgar.dataset (default LATIN_KERNEL)",
    )
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--max-fonts", type=int, default=None)
    args = p.parse_args()

    import hrothgar.dataset as ds

    character_set = getattr(ds, args.character_set, None)
    if character_set is None:
        raise SystemExit(f"unknown character set: {args.character_set}")

    cache_dir = build_banks(
        args.repo,
        character_set=character_set,
        cache_dir=args.cache_dir,
        size=args.size,
        batch_size=args.batch_size,
        device=args.device,
        max_fonts=args.max_fonts,
    )
    write_thresholds(
        cache_dir,
        content_threshold=CONTENT_THRESHOLD,
        skeleton_threshold=SKELETON_THRESHOLD,
        far=FAR,
    )
    print(
        f"thresholds -> {cache_dir / 'thresholds.json'} "
        f"(content {CONTENT_THRESHOLD}, skeleton {SKELETON_THRESHOLD}, far {FAR})"
    )


if __name__ == "__main__":
    main()
