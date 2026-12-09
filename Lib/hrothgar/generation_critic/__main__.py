"""Build the generation-critic banks (CLS content + patch-token style) and
write their thresholds.

Usage::

    python -m hrothgar.generation_critic --repo /path/to/fonts \\
        --cache-dir models/generation_critic

Both banks are built over the training character set (``LATIN_KERNEL`` by
default) using the ``text_only`` instance strategy.  The content/skeleton
thresholds are carried over from the 5%-FAR calibration in
``scripts/diffusion/glyph_kid.py``; the style threshold is a provisional
constant (see :mod:`hrothgar.generation_critic.style`).
"""

from __future__ import annotations

import argparse
import os

from .bank import build_banks, build_style_banks
from .calibration import write_thresholds
from .style import STYLE_THRESHOLD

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
    p.add_argument(
        "--skip-style-bank",
        action="store_true",
        help="build only the content (CLS) bank, not the patch-token style bank",
    )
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
    if not args.skip_style_bank:
        build_style_banks(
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
        style_threshold=STYLE_THRESHOLD,
        far=FAR,
    )
    print(
        f"thresholds -> {cache_dir / 'thresholds.json'} "
        f"(content {CONTENT_THRESHOLD}, skeleton {SKELETON_THRESHOLD}, "
        f"style {STYLE_THRESHOLD}, far {FAR})"
    )


if __name__ == "__main__":
    main()
