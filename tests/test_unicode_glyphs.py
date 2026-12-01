"""The glyph tables of the Unicode markup, including the deliberate fallback glyphs."""

from __future__ import annotations

import unicodedata

from data_generators import (
    generate_basics_hall,
    generate_point_group_basics,
    unicode_glyphs,
)


def test_fallback_glyphs_are_pinned():
    # Subscript letters that Unicode lacks are replaced by fixed substitutes.
    # They are part of the published data format; do not "correct" them.
    assert unicode_glyphs.SUBSCRIPT_GLYPHS['b'] == '\u1d66'
    assert unicode_glyphs.SUBSCRIPT_GLYPHS['c'] == '\ua700'
    assert unicode_glyphs.SUBSCRIPT_GLYPHS['d'] == '\u2094'
    assert unicode_glyphs.SUBSCRIPT_GLYPHS['w'] == '\u1d69'
    assert 'g' not in unicode_glyphs.SUBSCRIPT_GLYPHS
    assert unicode_glyphs.to_subscript('2abcdw') == '\u2082\u2090\u1d66\ua700\u2094\u1d69'
    assert unicode_glyphs.to_subscript('g') == 'g'
    assert unicode_glyphs.to_superscript('xyz12') == '\u02e3\u02b8\u1dbb\u00b9\u00b2'


def test_genuine_subscript_letters_are_used_where_unicode_has_them():
    for letter, glyph in unicode_glyphs.SUBSCRIPT_GLYPHS.items():
        if letter in 'bcdw' or not letter.isalpha():
            continue
        assert unicodedata.name(glyph) == f'LATIN SUBSCRIPT SMALL LETTER {letter.upper()}', letter
    for digit in '0123456789':
        assert unicodedata.digit(unicode_glyphs.SUBSCRIPT_GLYPHS[digit]) == int(digit)
        assert unicodedata.digit(unicode_glyphs.SUPERSCRIPT_GLYPHS[digit]) == int(digit)


def test_all_generators_share_the_table():
    assert generate_basics_hall._to_subscript is unicode_glyphs.to_subscript
    assert generate_basics_hall._to_superscript is unicode_glyphs.to_superscript
    assert generate_point_group_basics._sub('hvd') == '\u2095\u1d65\u2094'
    for symbol in ('D2d', 'D3d', 'Td'):
        pg_unicode = generate_point_group_basics._SCHOENFLIES_UNICODE[symbol]
        sg_unicode = generate_basics_hall.latex_to_unicode(generate_basics_hall.schoenflies_to_latex(symbol))
        assert pg_unicode == sg_unicode
        assert '\u2094' in pg_unicode
        assert '\u1d48' not in pg_unicode
