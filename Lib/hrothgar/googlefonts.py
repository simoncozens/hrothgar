from __future__ import annotations

import itertools
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from gftools.util.google_fonts import Metadata

ALL_CATEGORIES = ["Serif", "Sans", "Handwriting", "Script", "Monospace", "Display"]
# Too weird
BANNED_FONTS = ["alienblock", "barrio", "barriecito", "betania", "bethellen", "bitcount", "pixel", "adobeblank"]

class Font:
    """A font, whether standalone or from the Google Fonts repository. This is an abstract base class that defines the interface for fonts, and provides some common functionality. The concrete implementations are GoogleFont and StandaloneFont."""

    hb_face: hb.Face
    path: Path

    @cached_property
    def codepoints(self) -> set[int]:
        """Unicode codepoints present in this font."""
        return set(self.hb_face.unicodes)

    def has_codepoint(self, char: int) -> bool:
        """Returns whether this font has a glyph for the given character."""
        return char in self.codepoints

    def description(self) -> str:
        """Empty description — no metadata available for standalone fonts."""
        return ""

    def tags(self) -> dict[str, float]:
        """Empty tags — no metadata available for standalone fonts."""
        return {}

    def classification(self) -> str:
        """Coarse style classification used for bucketed training metrics."""
        return "UNKNOWN"

    def sample_axis_positions(self, splits: int = 5) -> list[list[float]]:
        """Sample axis positions for this font. If the font has no variable axes, returns a list of lists, with each internal list being the user-space location on the axes ordered by their order in the fvar table."""
        if "fvar" not in self.hb_face.table_tags:
            return [[]]
        # Slow path
        ttfont = TTFont(self.path)
        axes = {
            ix: np.linspace(axis.minValue, axis.maxValue, splits).tolist()
            for ix, axis in enumerate(ttfont["fvar"].axes[0:5])
            # Use first five axes to stop things like Amstelvar dominating the dataset
        }
        # Take Cartesian product, convert each set of coordinates to list in order
        tags = axes.keys()
        instances = itertools.product(*axes.values())
        instances = [[instance[ix] for ix in tags] for instance in instances]
        return [[]] + instances

    def random_axis_position(self) -> list[float]:
        """Return a random axis position for this font. If the font has no variable axes, returns an empty list."""
        if "fvar" not in self.hb_face.table_tags:
            return []
        ttfont = TTFont(self.path)
        axes = [
            np.random.uniform(axis.minValue, axis.maxValue)
            for axis in ttfont["fvar"].axes
        ]
        return axes

    def vertical_metrics(self) -> dict[str, float]:
        """Return the vertical metrics for this font."""
        hbfont = hb.Font(self.hb_face)
        extents = hbfont.get_font_extents("ltr")
        return {
            "ascender": extents.ascender,
            "descender": extents.descender,
            "x_height": hbfont.get_metric_position(hb.OTMetricsTag.X_HEIGHT) or 0,
            "cap_height": hbfont.get_metric_position(hb.OTMetricsTag.CAP_HEIGHT) or 0,
            "baseline": 0,
        }

    def advance_width(self, gid) -> float:
        """Return the advance width for a given glyph ID."""
        hbfont = hb.Font(self.hb_face)
        return hbfont.get_glyph_h_advance(gid)

    def is_color(self) -> bool:
        return "COLR" in self.hb_face.table_tags


def load_family_tags(repo_path) -> dict[str, dict[str, float]]:
    """Parse ``tags/all/families.csv`` into ``{family: {tag: centile}}``.

    Shared by :meth:`GoogleFonts._init_tags` and the content-error audit, which
    needs the ``/Special use/*`` tags without loading every font.
    """
    import csv

    tag_csv = Path(repo_path) / "tags" / "all" / "families.csv"
    tags: dict[str, dict[str, float]] = {}
    with tag_csv.open() as f:
        for family, _variation, tag, value in csv.reader(f):
            tags.setdefault(family, {})[tag] = float(value)
    return tags


def regular_font(fonts: list) -> object:
    """Pick one family's *regular* instance.

    A family's ``-Regular`` file when there is one, else the first upright, else
    whatever is there (an italic-only family).
    """
    for font in fonts:
        if "regular" in font.path.name.lower():
            return font
    upright = [font for font in fonts if "italic" not in font.path.name.lower()]
    if upright:
        return sorted(upright, key=lambda font: str(font.path))[0]
    return fonts[0]


class GoogleFonts:
    """A class for interacting with the Google Fonts repository.
    It loads all the fonts and their metadata, and provides methods for accessing them.
    This is the bottom of the data collection stack - it does not make any assumptions about
    character set, test/train split, etc. It just provides access to the raw data.
    The higher level classes will build on top of this to provide more specific functionality.
    """

    tags = {}
    families_by_name = {}

    def __init__(
        self,
        repo: str | Path,
        having: set[int] | None = None,
        max_fonts: int | None = None,
    ):
        """Load fonts from ``repo`` (``ofl/*/*.ttf``), newest first by path.

        ``max_fonts`` stops loading after that many fonts pass the ``having``
        and skip filters — used by canary mode so a small dataset doesn't pay
        the full cost of scanning thousands of fonts.
        """
        self.repo_path = Path(repo)
        # Load tags *before* scanning fonts, so ``should_skip`` can consult the
        # /Special use/{Symbols,Barcode,Redaction} tags (``font.tags()`` is
        # empty otherwise, and those fonts would leak through).
        self._init_tags()
        self.fonts = []
        for font_path in sorted(self.repo_path.glob("ofl/*/*.ttf")):
            try:
                font = GoogleFont(font_path, self)
                GoogleFonts.families_by_name[font.family] = font
            except Exception as _e:
                # print(f"Error loading font {font_path}: {e}")
                continue
            if self.should_skip(font):
                continue
            if having is not None:
                if any(not font.has_codepoint(cp) for cp in having):
                    continue
            self.fonts.append(font)
            if max_fonts is not None and len(self.fonts) >= max_fonts:
                break

    def _init_tags(self):
        for family, family_tags in load_family_tags(self.repo_path).items():
            self.tags.setdefault(family, {}).update(family_tags)

    def should_skip(self, font: GoogleFont) -> bool:
        if font.path.parts[-2].startswith("noto"):
            return True
        # Ban all small-caps / guideline fonts, they mess everything up.
        # Match "guide" case-insensitively: the family is spelled "Guides",
        # "Guideline" or "GuideLine" depending on the source, and the older
        # exact "Guides" check let e.g. Betania Patmos Guide Line (a diagram
        # font) through.
        if "SC" in str(font.path) or "guide" in str(font.path).lower():
            return True
        if (
            font.tags().get("/Special use/Symbols", 0)
            or font.tags().get("/Special use/Barcode", 0)
            or font.tags().get("/Special use/Redaction", 0)
        ):
            return True
        # Some fonts are just Too Weird
        for banned in BANNED_FONTS:
            if banned in str(font.path).lower():
                return True
        # Ban color fonts
        if "Color" in str(font.path) or font.is_color():
            return True
        # Skip fonts without the Latin lowercase 'a'.  These are non-Latin
        # families with no Latin companion (Lohit Tamil/Bengali/Devanagari,
        # Khmer, Ponnala, Myanmar Sans Pro, …): their Latin slots are notdef/
        # fallback and render as blank glyphs, which pollutes any Latin-glyph
        # model's population.  (Adobe Blank *has* the 'a' codepoint but renders
        # blank, so it stays in BANNED_FONTS above.)
        if not font.has_codepoint(ord("a")):
            return True
        return False


def families_to_fonts(repo) -> dict[str, object]:
    """Map each lowercase family name in a checkout to its regular instance."""
    by_family: dict[str, list] = {}
    for font in GoogleFonts(repo).fonts:
        by_family.setdefault(font.family.lower(), []).append(font)
    return {family: regular_font(fonts) for family, fonts in by_family.items()}


class GoogleFont(Font):
    """A single font in the Google Fonts repository."""

    def __init__(self, path: str | Path, gf: GoogleFonts | None = None):
        self.path = Path(path)
        self.metadata_pb = self.path.parent / "METADATA.pb"
        # May raise exception, caller should catch
        self.metadata = Metadata(self.metadata_pb)
        self.family = self.metadata.name
        self.hb_face = hb.Face(hb.Blob.from_file_path(self.path))
        self.gf = gf

    def tags(self) -> dict[str, float]:
        """Returns the tags for this font, as a dictionary of tag name to value. The values are centiles from 0 to 100."""
        return self.gf.tags.get(self.family, {}) if self.gf else {}

    def description(self) -> str:
        """Returns the description of this font, as a string. This is taken from the article if it exists, otherwise from the description, otherwise it's empty."""
        if (self.path.parent / "article" / "ARTICLE.en_us.html").exists():
            with (self.path.parent / "article" / "ARTICLE.en_us.html").open() as f:
                return dehtml(f.read())
        if (self.path.parent / "DESCRIPTION.en_us.html").exists():
            with (self.path.parent / "DESCRIPTION.en_us.html").open() as f:
                return dehtml(f.read())
        return ""

    def description_with_tags(self) -> str:
        """Returns the description of this font, including the tags. This is the same as description(), but with the tags appended to the end."""
        desc = self.description()

        def stringify_tag(tag, value):
            if tag.startswith("/Expressive/"):
                tag_name = tag[len("/Expressive/") :]
                return f"{centile_to_text(value)} {tag_name.lower()}"
            elif tag.startswith("/Sans/"):
                tag_name = tag[len("/Sans/") :]
                return f"a {centile_to_text(value)} {tag_name} sans-serif font"
            elif tag.startswith("/Serif/"):
                tag_name = tag[len("/Serif/") :]
                return f"a {centile_to_text(value)} {tag_name} serif font"
            return f" {centile_to_text(value)} {tag}"

        tag_descriptions = ", ".join(
            stringify_tag(tag, value)
            for tag, value in self.tags().items()
            if not tag.startswith("/Quality/")
        )
        if tag_descriptions:
            desc += " It is considered "
            desc += tag_descriptions
        return desc

    def category(self) -> str:
        """Returns a broad category description."""
        cat = "Display"
        for tag, value in self.tags().items():
            for maybe_tag in ALL_CATEGORIES:
                if maybe_tag in tag and value > 0:
                    cat = maybe_tag
        return cat

    def display_score(self) -> float:
        """Compute the display-ness score for this font (0-100).

        Returns a numeric score indicating how display-like the font is,
        based on its tag composition. Higher values indicate more display-oriented
        characteristics (ornaments, effects, distinctive styling).
        """
        # if self.metadata.category == "DISPLAY":
        #     return 100.0
        return compute_display_score(self.tags())

    def description_with_tags_and_display(self) -> str:
        """Returns the description with tags and explicit display conditioning.

        This version prepends a natural language description of the font's
        display characteristics before the other tags. Useful for conditioning
        the model to understand display vs. text fonts.
        """
        display = self.display_score()
        display_descriptor = f"This is a {centile_to_text(int(display))} display font. "
        return display_descriptor + self.description_with_tags()

    def reference_font(self, hint=None) -> Self | None:
        """Returns a reference font for this font, based on its stroke tags. This is used to provide a baseline for comparison when describing the font."""
        if (
            self.metadata.stroke == "SANS_SERIF"
            or self.metadata.category == "SANS_SERIF"
            or hint == "noto-sans"
        ):
            return GoogleFonts.families_by_name.get("Noto Sans")
        elif (
            self.metadata.stroke == "SERIF"
            or self.metadata.category == "SERIF"
            or hint == "noto-serif"
        ):
            return GoogleFonts.families_by_name.get("Noto Serif")
        elif hint == "adobe-blank":
            # Debugging
            return GoogleFonts.families_by_name.get("Adobe Blank")
        else:
            return GoogleFonts.families_by_name.get("Noto Sans")

    def classification(self) -> str:
        c = self.metadata.classifications or self.metadata.category
        if isinstance(c, str):
            return c
        if c is None:
            return "UNKNOWN"
        return "/".join(c)



class StandaloneFont(Font):
    """A font loaded from a local file path without Google Fonts repository structure.

    This is used for NFA (Novel Font Adaptation) when adapting to fonts that are
    not part of the Google Fonts repository, or when the repo is unavailable.

    It exposes the same interface as ``GoogleFont`` (``codepoints``,
    ``reference_font``, ``has_codepoint``, ``hb_face``) so it can be used
    as a drop-in replacement in dataset collation code.
    """

    def __init__(
        self,
        path: str | Path,
        reference: StandaloneFont | GoogleFont | None = None,
    ) -> None:
        self.path = Path(path)
        self.hb_face = hb.Face(hb.Blob.from_file_path(str(self.path)))
        self.family = self.path.stem
        self._reference = reference

    def reference_font(self) -> StandaloneFont | GoogleFont | None:
        """Return the reference (content) font, or None if not set."""
        return self._reference


def find_google_font_by_basename(
    dataset_path: str | Path,
    font_path: str | Path,
) -> GoogleFont:
    """Find exactly one ``GoogleFont`` by matching font filename basename.

    Args:
        google_fonts: Loaded Google Fonts repository object.
        font_path: Font path whose basename will be matched.

    Returns:
        The uniquely matched ``GoogleFont``.

    Raises:
        ValueError: If no matches are found or multiple matches exist.
    """
    google_fonts = GoogleFonts(dataset_path)
    basename = Path(font_path).name
    matches = [font for font in google_fonts.fonts if font.path.name == basename]
    if not matches:
        raise ValueError(
            f"Could not find a Google Font whose basename matches {basename}."
        )
    if len(matches) > 1:
        families = sorted({font.family for font in matches})
        raise ValueError(
            "Multiple Google Fonts match basename "
            f"{basename}: {families}. Please provide a uniquely identifying file."
        )
    return matches[0]


def centile_to_text(score: int) -> str:
    if score < 20:
        return "not at all"
    elif score < 40:
        return "not very"
    elif score < 60:
        return "quite"
    elif score < 80:
        return "somewhat"
    else:
        return "very"


#: Tag weights behind :func:`compute_display_score`.  The backbone is
#: /Theme/* (a text face has no theme tag at all) plus the *lively*
#: /Expressive/* tags; the neutral emotions live in the negative table below.
#:
#: These are also reused *as a metric* by the blend game's candidate sampler
#: (``scripts/similarity/build_proposal_rounds.py``), which turns them into a
#: weighted tag cosine.  That is deliberate: the game exists to test whether
#: "vibe" can carry a ranking, so its candidates must come from a fixed,
#: hand-tuned notion of which tags carry display identity — not from the
#: learned display combiner that the game is meant to validate.
DISPLAY_TAGS_POSITIVE: dict[str, float] = {
    # Theme tags.
    "/Theme/Art Deco": 1.6,
    "/Theme/Art Nouveau": 1.6,
    "/Theme/Blackletter": 2.0,
    "/Theme/Blobby": 2.0,
    "/Theme/Brush": 1.2,
    "/Theme/Distressed": 1.4,
    "/Theme/Inline": 2.0,
    "/Theme/Medieval": 1.6,
    "/Theme/Pixel": 2.0,
    "/Theme/Shaded": 1.6,
    "/Theme/Stencil": 2.0,
    "/Theme/Techno": 1.6,
    "/Theme/Tuscan": 1.8,
    "/Theme/Wacky": 2.0,
    "/Theme/Woodtype": 1.8,
    # Lively expressive tags.
    "/Expressive/Active": 1.0,
    "/Expressive/Artistic": 1.2,
    "/Expressive/Awkward": 2.0,
    "/Expressive/Childlike": 2.0,
    "/Expressive/Cute": 1.5,
    "/Expressive/Excited": 1.0,
    "/Expressive/Fancy": 1.2,
    "/Expressive/Futuristic": 1.4,
    "/Expressive/Happy": 1.0,
    "/Expressive/Innovative": 2.0,
    "/Expressive/Loud": 1.5,
    "/Expressive/Playful": 1.5,
    "/Expressive/Rugged": 1.3,
    "/Expressive/Vintage": 1.4,
    # Informality.
    "/Script/Informal": 1.2,
    "/Script/Handwritten": 1.2,
}

#: Tags indicating text/body-oriented fonts (they reduce the display score).
DISPLAY_TAGS_NEGATIVE: dict[str, float] = {
    "/Purpose/Easy Reading": -2.2,
    "/Purpose/Learn To Write": -0.8,
    "/Expressive/Calm": -0.9,
    "/Expressive/Competent": -1.2,
    "/Expressive/Sincere": -0.9,
    "/Expressive/Business": -1.7,
    "/Sans/Humanist": -1.0,
    "/Sans/Grotesque": -0.6,
    "/Sans/Geometric": -0.6,
    "/Sans/Superellipse": -0.3,
    "/Serif/Old Style Garalde": -1.0,
    "/Serif/Transitional": -0.9,
    "/Serif/Humanist Venetian": -1.1,
    "/Serif/Modern": -0.7,
    "/Serif/Scotch": -0.7,
    "/Script/Formal": -0.3,
    "/Slab/Humanist": -0.2,
    "/Slab/Clarendon": -0.2,
    "/Slab/Geometric": -0.8,
}


def compute_display_score(tags: dict[str, float]) -> float:
    """Derive a display-ness score (0-100) from a font's tag composition.

    Display fonts are characterized by distinctive visual features like ornaments,
    effects, and non-standard construction. This function identifies tags that
    correlate with display typography and combines them into a single signal.

    Args:
        tags: Dictionary of tag names to centile values (0-100).

    Returns:
        A composite display score in the range [0, 100].
    """
    display_positive = DISPLAY_TAGS_POSITIVE
    display_negative = DISPLAY_TAGS_NEGATIVE

    # Compute direct weighted scores
    positive_score = 0.0
    positive_count = 0
    for tag, weight in display_positive.items():
        if tag in tags:
            positive_score += (tags[tag] / 100.0) * weight
            positive_count += 1

    negative_score = 0.0
    negative_count = 0
    for tag, weight in display_negative.items():
        if tag in tags:
            negative_score += (tags[tag] / 100.0) * weight
            negative_count += 1

    # Compute average contribution per present tag
    # This avoids penalizing fonts that simply don't have many tags
    positive_avg = positive_score / positive_count if positive_count > 0 else 0.0
    negative_avg = abs(negative_score) / negative_count if negative_count > 0 else 0.0

    # Combine: positive pushes toward 100, negative pushes toward 0
    # If no tags: score = 50 (neutral)
    display_score = 50.0 + 50.0 * (positive_avg - negative_avg)

    return max(0.0, min(100.0, display_score))


def dehtml(html: str) -> str:
    # This is a very naive implementation, but it should be good enough for our purposes.
    # It just removes all tags and replaces multiple whitespace with a single space.
    text = ""
    in_tag = False
    for c in html:
        if c == "<":
            in_tag = True
        elif c == ">":
            in_tag = False
        elif not in_tag:
            text += c
    return " ".join(text.split())
