"""Tests for the on-curve skeleton extraction + Gaussian-blob channel."""

from pathlib import Path

import numpy as np
import pytest
import uharfbuzz as hb

from hrothgar.pens import OnCurveCollectorPen
from hrothgar.render import (
    NORMALIZED,
    Frame,
    UNIFORM_FRAME,
    render,
    render_on_curve_channel,
)


def _font(name: str = "roboto"):
    from hrothgar.googlefonts import Font

    paths = {
        "roboto": "tests/dummy_repo/ofl/roboto/Roboto[wdth,wght].ttf",
        "abeezee": "tests/dummy_repo/ofl/abeezee/ABeeZee-Regular.ttf",
    }
    font = Font()
    font.path = Path(paths[name])
    font.hb_face = hb.Face(hb.Blob.from_file_path(str(font.path)))
    return font


def _on_curve_pixels(font, gid: int, size: int, frame) -> list[tuple[int, int]]:
    """Map every on-curve point of ``gid`` to a pixel in a ``size``-square render."""
    pen = OnCurveCollectorPen()
    hb.Font(font.hb_face).draw_glyph_with_pen(gid, pen)
    upem = font.hb_face.upem or 1000
    return [
        (round(px), round(py))
        for x, y in pen.points
        for px, py in [frame.units_to_pixels(size, x, y, upem=upem)]
    ]


def _is_on_boundary(img: np.ndarray, px: int, py: int, radius: int = 2) -> bool:
    """True if the pixel neighbourhood around ``(px, py)`` has both ink and paper.

    An on-curve point sits *on* the outline, so a small window around it must
    contain some ink and some white — unlike an off-curve control point (which
    sits away from the outline, in ink or paper on one side only).
    """
    h, w = img.shape
    x0 = max(0, px - radius)
    x1 = min(w, px + radius + 1)
    y0 = max(0, py - radius)
    y1 = min(h, py + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    window = img[y0:y1, x0:x1]
    return bool((window < 0.5).any() and (window >= 0.5).any())


def test_on_curve_collector_collects_on_curve_points() -> None:
    font = _font("abeezee")  # TrueType (quadratic)
    gid = hb.Font(font.hb_face).get_nominal_glyph(ord("o"))
    pen = OnCurveCollectorPen()
    hb.Font(font.hb_face).draw_glyph_with_pen(gid, pen)

    upem = font.hb_face.upem or 1000
    assert len(pen.points) >= 8  # 'o' has an outer contour + a counter
    for x, y in pen.points:  # points are in design units, inside a sane em box
        assert -0.5 * upem <= x <= 1.5 * upem
        assert -0.5 * upem <= y <= 1.5 * upem


def test_on_curve_collector_handles_all_segment_types() -> None:
    # Direct unit test of the pen protocol (the dummy repo is TrueType-only, so
    # this is the only place the cubic ``curveTo`` path gets exercised).
    pen = OnCurveCollectorPen()
    pen.moveTo((0, 0))
    pen.lineTo((10, 0))  # line endpoint is on-curve
    pen.qCurveTo((15, 10), (20, 0))  # quadratic: last point on-curve
    pen.curveTo((25, 10), (30, 10), (35, 0))  # cubic: last point on-curve
    pen.closePath()
    assert pen.points == [
        (0.0, 0.0),
        (10.0, 0.0),
        (20.0, 0.0),
        (35.0, 0.0),
    ]


def test_on_curve_points_land_on_the_ink_boundary() -> None:
    # Every collected point must sit on the outline (both ink and paper nearby).
    # This simultaneously verifies the pen skips off-curve control points, which
    # sit away from the outline.  Quadratic (ABeeZee) and variable (Roboto) fonts.
    for name in ("abeezee", "roboto"):
        font = _font(name)
        for ch in "oOg$":
            gid = hb.Font(font.hb_face).get_nominal_glyph(ord(ch))
            image, _ = render(font, gid=gid, size=128)
            img = image.numpy()
            pixels = _on_curve_pixels(font, gid, 128, UNIFORM_FRAME)
            on_boundary = sum(
                1 for px, py in pixels if _is_on_boundary(img, px, py)
            )
            assert on_boundary >= 0.7 * len(pixels), (
                f"{name}/{ch}: {on_boundary}/{len(pixels)} on boundary"
            )


def test_on_curve_channel_peaks_align_with_ink() -> None:
    font = _font("roboto")
    gid = hb.Font(font.hb_face).get_nominal_glyph(ord("o"))
    image, _ = render(font, gid=gid, size=128)
    channel = render_on_curve_channel(font, gid=gid, size=128).numpy()

    # The blob channel is non-zero exactly near the on-curve skeleton: its
    # support should sit inside the ink's bbox (plus a small margin), not drift
    # into empty paper.
    ink = image.numpy() < 0.5
    rows = np.any(ink, axis=1)
    cols = np.any(ink, axis=0)
    r0, r1 = rows.nonzero()[0][[0, -1]]
    c0, c1 = cols.nonzero()[0][[0, -1]]
    blob_rows = np.any(channel > 0.01, axis=1)
    blob_cols = np.any(channel > 0.01, axis=0)
    br0, br1 = blob_rows.nonzero()[0][[0, -1]]
    bc0, bc1 = blob_cols.nonzero()[0][[0, -1]]
    assert br0 >= r0 - 3 and br1 <= r1 + 3
    assert bc0 >= c0 - 3 and bc1 <= c1 + 3


def test_on_curve_channel_blank_glyph_is_empty() -> None:
    font = _font("roboto")
    gid = hb.Font(font.hb_face).get_nominal_glyph(ord(" "))
    channel = render_on_curve_channel(font, gid=gid, size=64)
    assert channel.shape == (64, 64)
    assert float(channel.max()) == 0.0


def test_on_curve_channel_codepoint_and_gid_agree() -> None:
    font = _font("roboto")
    gid = hb.Font(font.hb_face).get_nominal_glyph(ord("o"))
    by_gid = render_on_curve_channel(font, gid=gid, size=64)
    by_cp = render_on_curve_channel(font, codepoint=ord("o"), size=64)
    assert np.allclose(by_gid.numpy(), by_cp.numpy())


def test_on_curve_channel_requires_a_frame() -> None:
    font = _font("roboto")
    gid = hb.Font(font.hb_face).get_nominal_glyph(ord("o"))
    with pytest.raises(TypeError):
        render_on_curve_channel(font, gid=gid, size=64, frame=NORMALIZED)


def test_on_curve_channel_requires_exactly_one_of_gid_or_codepoint() -> None:
    font = _font("roboto")
    with pytest.raises(ValueError):
        render_on_curve_channel(font, size=64)
    with pytest.raises(ValueError):
        render_on_curve_channel(font, gid=1, codepoint=ord("o"), size=64)


def test_on_curve_channel_respects_a_tighter_frame() -> None:
    font = _font("roboto")
    gid = hb.Font(font.hb_face).get_nominal_glyph(ord("o"))
    tight = Frame(-0.05, 0.65, -0.25, 0.55)
    render(font, gid=gid, size=128, frame=tight)
    channel = render_on_curve_channel(font, gid=gid, size=128, frame=tight)
    assert float(channel.max()) > 0.5


def test_on_curve_channel_variable_axis_changes_output() -> None:
    font = _font("roboto")
    gid = hb.Font(font.hb_face).get_nominal_glyph(ord("o"))
    light = render_on_curve_channel(
        font, gid=gid, size=128, axis_position=(100.0, 100.0)
    )
    heavy = render_on_curve_channel(
        font, gid=gid, size=128, axis_position=(900.0, 100.0)
    )
    assert not np.allclose(light.numpy(), heavy.numpy())
