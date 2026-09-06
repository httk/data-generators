"""Normalizer-induced Wyckoff permutations must preserve orbit invariants."""

from cctbx import sgtbx

from data_generators.generate_basics_hall import (
    _WP_GEN,
    _wp_find_wyckoff,
    wyckoff_sets_for_sg,
)


def test_normalizer_sets_preserve_multiplicity_and_identity():
    for symbol in ('I 4bw 2bw', '-P 4a 2b', 'P 3* 2', '-P 4bc 2bc 3'):
        sgi = sgtbx.space_group_info(symbol='Hall: ' + symbol)
        wt = sgi.wyckoff_table()
        multiplicities = {}
        for i in range(wt.size()):
            wp = wt.position(i)
            label = wp.letter().replace('@', 'α')
            multiplicities[label] = wp.multiplicity()
            point = tuple(v % 1 for v in wp.special_op() * _WP_GEN)
            assert _wp_find_wyckoff(wt, sgi.group(), point) == label
        for group in wyckoff_sets_for_sg(sgi):
            assert len({multiplicities[letter] for letter in group}) == 1
