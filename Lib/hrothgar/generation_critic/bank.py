"""Build the per-font-framed GT feature bank the critic scores against.

Instance selection reuses :mod:`hrothgar.diffusion.dataset_fontid`'s machinery:
the ``text_only`` strategy (sans/serif only, dropping script/handwriting), the
Regular-instance resolution (``_regular_instance``), and the usable-font filter
(all-caps / small-caps / blank fonts are dropped via fontquant).  Each selected
font is framed by :func:`frame_for_codepoints` over its available codepoints,
exactly as ``dataset_fontid`` frames its GT — so the same letter occupies
comparable pixels across fonts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tqdm

from hrothgar.dataset import _has_non_empty_outline, _hb_font_for_face, _regular_instance
from hrothgar.diffusion.dataset_fontid import (
    RupeeFontSampler,
    _filter_usable_units,
    resolve_instance_strategy,
)
from hrothgar.fontquant import load_default_or_none
from hrothgar.googlefonts import GoogleFonts, StandaloneFont
from hrothgar.render import frame_for_codepoints, render

from .critic import _DinoCLS, to_dino_batch
from .texture import extract_ink_patches, gather_ink, load_model

_INK_THRESHOLD = 0.5

#: The instance-selection strategy the bank is built with.  ``text_only`` keeps
#: sans/serif (the "text arm") and drops script/handwriting/display/mono/other.
BANK_STRATEGY = "text_only"

#: How many ink patch tokens to keep per font in the style bank (a subsample of
#: the font's full texture distribution, enough for max-matching mean-cosine).
#: 512 keeps the bank ~1.3 GB; more lowers the same-font floor and would need a
#: lower style threshold.
STYLE_PATCHES_PER_FONT = 512


def _available_codepoints(font, character_set) -> list[int]:
    """Codepoints in ``character_set`` this font draws with a real outline."""
    hb_font = _hb_font_for_face(font.hb_face)
    out = []
    for cp in sorted(set(font.codepoints) & set(character_set)):
        gid = hb_font.get_nominal_glyph(cp)
        extents = hb_font.get_glyph_extents(gid)
        if _has_non_empty_outline(extents):
            out.append(cp)
    return out


def _bank_instances(repo: Path, character_set) -> list[tuple[StandaloneFont, list[float] | None]]:
    """Regular instances of the text-only units, deduplicated by path."""
    gf = GoogleFonts(str(repo))
    sampler = RupeeFontSampler()
    units = sampler.build_units(gf, needed_codepoints=set(character_set))
    strategy = resolve_instance_strategy(BANK_STRATEGY)
    units = [u for u in units if strategy.predicate(u)]

    font_metadata = load_default_or_none()
    if font_metadata is not None:
        units = _filter_usable_units(units, font_metadata)

    out: list[tuple[StandaloneFont, list[float] | None]] = []
    seen: set[str] = set()
    for unit in units:
        inst = _regular_instance(unit)
        if inst is None or inst.path in seen:
            continue
        seen.add(inst.path)
        out.append((StandaloneFont(repo / inst.path), inst.axis_position))
    return out


def build_banks(
    repo: str | Path,
    *,
    character_set,
    cache_dir: str | Path,
    size: int = 224,
    model_name: str = "facebook/dinov2-base",
    device: str | torch.device | None = None,
    batch_size: int = 64,
    max_fonts: int | None = None,
) -> Path:
    """Extract per-font-framed GT DINO CLS features and cache them to disk.

    Writes ``bank.npz`` (``codepoints`` + L2-normalised ``features``) and
    ``meta.json`` into ``cache_dir``.
    """
    repo = Path(repo)
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    model = _DinoCLS(model_name).to(device)
    instances = _bank_instances(repo, character_set)
    if max_fonts is not None:
        instances = instances[:max_fonts]

    cps = sorted({int(cp) for cp in character_set})
    all_codepoints: list[int] = []
    all_features: list[np.ndarray] = []

    for font, axis_position in tqdm.tqdm(instances, desc="build bank"):
        available = _available_codepoints(font, cps)
        if not available:
            continue
        frame = frame_for_codepoints(font, available)

        imgs: list[np.ndarray] = []
        present: list[int] = []
        for cp in available:
            img = render(
                font,
                codepoint=cp,
                size=256,
                axis_position=axis_position,
                frame=frame,
            )[0].numpy()
            if not (img < _INK_THRESHOLD).any():
                continue  # blank glyph: nothing to compare
            imgs.append(img)
            present.append(cp)
        if not imgs:
            continue

        feats: list[np.ndarray] = []
        for i in range(0, len(imgs), batch_size):
            batch = torch.from_numpy(np.stack(imgs[i : i + batch_size])).to(device)
            feats.append(model(to_dino_batch(batch, size)).cpu().numpy())
        features = np.concatenate(feats)
        features = features / (np.linalg.norm(features, axis=-1, keepdims=True) + 1e-12)

        all_codepoints.extend(present)
        all_features.append(features)

    if not all_features:
        raise SystemExit("No glyphs extracted; check the checkout and character set.")

    features = np.concatenate(all_features).astype(np.float32)
    np.savez(
        cache_dir / "bank.npz",
        codepoints=np.asarray(all_codepoints, dtype=np.int32),
        features=features,
    )
    meta = {
        "model": model_name,
        "size": size,
        "framing": "per_font_frame_for_codepoints",
        "strategy": BANK_STRATEGY,
        "character_set": cps,
        "n_fonts": len(instances),
        "n_glyphs": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"\n=== generation-critic bank ===\n"
        f"  strategy {meta['strategy']}\n"
        f"  fonts {meta['n_fonts']}\n"
        f"  glyphs {meta['n_glyphs']}\n"
        f"  codepoints {len(cps)}\n"
        f"  cache -> {cache_dir}"
    )
    return cache_dir


def _style_bank_instances(repo: Path, character_set):
    """Regular text-only instances as ``(repo-relative path, font, axis_position)``.

    The path is the same ``ofl/...`` form the training maker records in its
    instance sidecar, so a validation glyph can be matched to its font's bank.
    """
    gf = GoogleFonts(str(repo))
    sampler = RupeeFontSampler()
    units = sampler.build_units(gf, needed_codepoints=set(character_set))
    strategy = resolve_instance_strategy(BANK_STRATEGY)
    units = [u for u in units if strategy.predicate(u)]

    font_metadata = load_default_or_none()
    if font_metadata is not None:
        units = _filter_usable_units(units, font_metadata)

    out: list[tuple[str, StandaloneFont, list[float] | None]] = []
    seen: set[str] = set()
    for unit in units:
        inst = _regular_instance(unit)
        if inst is None or inst.path in seen:
            continue
        seen.add(inst.path)
        out.append((inst.path, StandaloneFont(repo / inst.path), inst.axis_position))
    return out


def build_style_banks(
    repo: str | Path,
    *,
    character_set,
    cache_dir: str | Path,
    layer: int = 8,
    size: int = 224,
    device: str | torch.device | None = None,
    batch_size: int = 64,
    max_fonts: int | None = None,
    patches_per_font: int = STYLE_PATCHES_PER_FONT,
) -> Path:
    """Build the per-font DINO patch-token style bank and cache it to disk.

    For each text-arm Regular font, renders its available glyphs into its
    per-font frame, extracts the ink patch tokens at ``layer``, subsamples to
    ``patches_per_font`` and L2-normalises them.  Writes ``style_bank.npz``
    (``paths``, ``offsets``, ``features``) and ``meta_style.json``.
    """
    repo = Path(repo)
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(device=device)
    instances = _style_bank_instances(repo, character_set)
    if max_fonts is not None:
        instances = instances[:max_fonts]

    cps = sorted({int(cp) for cp in character_set})
    paths: list[str] = []
    offsets: list[int] = [0]
    feats: list[np.ndarray] = []

    for rel_path, font, axis_position in tqdm.tqdm(instances, desc="build style bank"):
        available = _available_codepoints(font, cps)
        if not available:
            continue
        frame = frame_for_codepoints(font, available)

        imgs = [
            render(
                font,
                codepoint=cp,
                size=256,
                axis_position=axis_position,
                frame=frame,
            )[0]
            for cp in available
        ]
        pools: list[torch.Tensor] = []
        for i in range(0, len(imgs), batch_size):
            tokens, mask = extract_ink_patches(
                model, torch.stack(imgs[i : i + batch_size]), layer=layer, size=size
            )
            pools.append(gather_ink(tokens, mask))
        tokens = torch.cat(pools) if pools else torch.zeros(0, 768)
        if tokens.shape[0] == 0:
            continue
        if tokens.shape[0] > patches_per_font:
            idx = torch.linspace(0, tokens.shape[0] - 1, patches_per_font).long()
            tokens = tokens[idx]
        tokens = tokens / tokens.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        paths.append(rel_path)
        offsets.append(offsets[-1] + tokens.shape[0])
        feats.append(tokens.cpu().numpy().astype(np.float32))

    if not feats:
        raise SystemExit("No glyphs extracted for the style bank; check the checkout.")

    np.savez(
        cache_dir / "style_bank.npz",
        paths=np.asarray(paths),
        offsets=np.asarray(offsets, dtype=np.int64),
        features=np.concatenate(feats),
    )
    meta = {
        "layer": layer,
        "size": size,
        "framing": "per_font_frame_for_codepoints",
        "strategy": BANK_STRATEGY,
        "patches_per_font": patches_per_font,
        "n_fonts": len(paths),
        "n_patches": int(offsets[-1]),
        "feature_dim": int(feats[0].shape[1]),
    }
    (cache_dir / "meta_style.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"\n=== style bank ===\n"
        f"  layer {meta['layer']}\n"
        f"  fonts {meta['n_fonts']}\n"
        f"  patches {meta['n_patches']}\n"
        f"  cache -> {cache_dir / 'style_bank.npz'}"
    )
    return cache_dir
