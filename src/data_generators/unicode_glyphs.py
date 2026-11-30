"""Unicode subscript and superscript glyphs of the ``unicode`` markup fields.

Unicode has a subscript or superscript form for the digits and for some Latin
letters only.  Where a letter has none, the markup uses the closest available
glyph instead of dropping the sub/superscript.  These fallbacks are a
deliberate design choice of the published data and must stay stable:

  subscript b -> U+1D66 (Greek subscript small letter beta)
  subscript c -> U+A700 (modifier letter Chinese tone yin ping)
  subscript d -> U+2094 (Latin subscript small letter schwa)
  subscript w -> U+1D69 (Greek subscript small letter phi)

A character without an entry (for example ``g``, ``y`` or ``z`` as a
subscript) is kept as the plain letter.  Hall-symbol markup, the
space-group symbol markup and the point-group class labels all render through
these two tables; ``README.md`` lists them for readers of the data.
"""

from __future__ import annotations

SUBSCRIPT_GLYPHS: dict[str, str] = {
    "0": "₀",
    "1": "₁",
    "2": "₂",
    "3": "₃",
    "4": "₄",
    "5": "₅",
    "6": "₆",
    "7": "₇",
    "8": "₈",
    "9": "₉",
    "+": "₊",
    "-": "₋",
    "=": "₌",
    "(": "₍",
    ")": "₎",
    "a": "ₐ",
    "b": "ᵦ",
    "c": "꜀",
    "d": "ₔ",
    "e": "ₑ",
    "h": "ₕ",
    "i": "ᵢ",
    "j": "ⱼ",
    "k": "ₖ",
    "l": "ₗ",
    "m": "ₘ",
    "n": "ₙ",
    "o": "ₒ",
    "p": "ₚ",
    "r": "ᵣ",
    "s": "ₛ",
    "t": "ₜ",
    "u": "ᵤ",
    "v": "ᵥ",
    "w": "ᵩ",
    "x": "ₓ",
}

SUPERSCRIPT_GLYPHS: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "=": "⁼",
    "(": "⁽",
    ")": "⁾",
    "a": "ᵃ",
    "b": "ᵇ",
    "c": "ᶜ",
    "i": "ⁱ",
    "n": "ⁿ",
    "x": "ˣ",
    "y": "ʸ",
    "z": "ᶻ",
}


def to_subscript(text: str) -> str:
    """Render ``text`` with subscript glyphs; characters without a glyph are kept."""
    return "".join(SUBSCRIPT_GLYPHS.get(ch, ch) for ch in text)


def to_superscript(text: str) -> str:
    """Render ``text`` with superscript glyphs; characters without a glyph are kept."""
    return "".join(SUPERSCRIPT_GLYPHS.get(ch, ch) for ch in text)
