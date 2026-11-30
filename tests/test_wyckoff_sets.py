"""Wyckoff sets are orbits of Wyckoff positions under the full Euclidean normalizer."""

from fractions import Fraction

from cctbx import sgtbx

from data_generators.euclidean_normalizer import discrete_normalizer_translations
from data_generators.generate_basics_hall import (
    _WP_GEN,
    _apply_exact,
    _rt_mx_exact,
    _wp_find_wyckoff,
    wyckoff_sets_for_sg,
)


def _sets(symbol):
    return wyckoff_sets_for_sg(sgtbx.space_group_info(symbol=symbol))


def _set_of(sets, letter):
    return next(group for group in sets if letter in group)


def test_normalizer_sets_preserve_multiplicity_and_identity():
    for symbol in ('I 4bw 2bw', '-P 4a 2b', 'P 3* 2', '-P 4bc 2bc 3'):
        sgi = sgtbx.space_group_info(symbol='Hall: ' + symbol)
        wt = sgi.wyckoff_table()
        multiplicities = {}
        for i in range(wt.size()):
            wp = wt.position(i)
            label = wp.letter().replace('@', 'α')
            multiplicities[label] = wp.multiplicity()
            point = _apply_exact(*_rt_mx_exact(wp.special_op()), _WP_GEN)
            assert _wp_find_wyckoff(wt, sgi.group(), point) == label
        sets = wyckoff_sets_for_sg(sgi)
        assert sorted(letter for group in sets for letter in group) == sorted(multiplicities)
        for group in sets:
            assert len({multiplicities[letter] for letter in group}) == 1


def test_sets_include_normalizer_translations():
    """Sets that only exist because of permissible origin shifts (ITA normalizer tables)."""
    # P-1: the eight inversion centres are related by the half-cell shifts.
    assert _sets('P -1') == [['i'], ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']]
    # Pm-3m: the only non-trivial normalizer element is the shift (1/2,1/2,1/2).
    assert _sets('P m -3 m') == [
        ['n'],
        ['m'],
        ['k', 'l'],
        ['i', 'j'],
        ['h'],
        ['g'],
        ['e', 'f'],
        ['c', 'd'],
        ['a', 'b'],
    ]
    # P2 (unique axis b): the four twofold axes are related by shifts along a and c.
    assert _sets('P 1 2 1') == [['e'], ['a', 'b', 'c', 'd']]
    assert _sets('P 1') == [['a']]
    # Pnma: the two inversion-centre positions are related by (0,0,1/2).
    assert _sets('P n m a') == [['d'], ['c'], ['a', 'b']]


def test_sets_include_additional_generators():
    """Sets that need the non-translational normalizer generators as well."""
    # P4mm: normalizer P4/mmm with a' = (a-b)/2: a-b by the (1/2,1/2,0) shift, d-e and f-g... by the 45 degree
    # rotation.  Only the pairing of 1a/1b and the singleton 2c are asserted from ITA knowledge.
    sets = _sets('P 4 m m')
    assert _set_of(sets, 'a') == ['a', 'b']
    assert _set_of(sets, 'c') == ['c']
    # Fd-3m: 8a/8b and 16c/16d are exchanged by the shift (1/2,1/2,1/2).
    sets = _sets('F d -3 m :2')
    assert _set_of(sets, 'a') == ['a', 'b']
    assert _set_of(sets, 'c') == ['c', 'd']


def test_sets_agree_with_explicit_translation_orbits():
    """A coarser, independent check: positions related by a single origin shift share a set."""
    for symbol in ('P -1', 'P 1 21/c 1', 'P m m m', 'I 41/a m d :2', 'P 63/m m c', 'F m -3 m'):
        sgi = sgtbx.space_group_info(symbol=symbol)
        group = sgi.group()
        wt = sgi.wyckoff_table()
        sets = wyckoff_sets_for_sg(sgi)
        shifts = discrete_normalizer_translations(group)
        assert shifts, symbol
        for i in range(wt.size()):
            wp = wt.position(i)
            letter = wp.letter().replace('@', 'α')
            point = _apply_exact(*_rt_mx_exact(wp.special_op()), _WP_GEN)
            for shift in shifts:
                moved = [a + Fraction(b) for a, b in zip(point, shift)]
                assert _wp_find_wyckoff(wt, group, moved) in _set_of(sets, letter)
