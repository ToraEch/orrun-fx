# SPDX-License-Identifier: GPL-3.0-or-later
"""Design-system checks: contrast, spacing grid and type scale."""

import re

import pytest

from orrunfx.app.theme import CONTRAST_PAIRS, SPACING, TOKENS, TYPE_SCALE, stylesheet


def _lum(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))

    def f(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


@pytest.mark.parametrize("fg,bg,minimum", CONTRAST_PAIRS)
def test_wcag_contrast(fg, bg, minimum):
    ratio = contrast(TOKENS[fg], TOKENS[bg])
    assert ratio >= minimum, f"{fg} on {bg}: {ratio:.2f}:1, needs {minimum}:1"


def test_selected_text_contrast():
    # toggled buttons, selected menu items and the primary button: white on selection blue
    assert contrast(TOKENS["text.hi"], TOKENS["accent"]) >= 4.5


def test_text_levels_stay_distinct_from_background_in_order():
    bg = TOKENS["bg.panel"]
    assert contrast(TOKENS["text"], bg) > contrast(TOKENS["text.dim"], bg) > contrast(TOKENS["text.faint"], bg)


def test_spacing_tokens_on_4px_grid():
    for k, v in TOKENS.items():
        if k.startswith("space."):
            assert v in SPACING and v % 4 == 0


def test_font_sizes_only_from_type_scale():
    sizes = {int(s) for s in re.findall(r"font-size: (\d+)px", stylesheet())}
    assert sizes <= set(TYPE_SCALE), sizes - set(TYPE_SCALE)
