"""Embedded subgroup identity includes its lattice and affine origin."""

from collections import Counter
from fractions import Fraction

from cctbx import sgtbx

from data_generators.generate_isomorphic_subgroups_std import (
    _canonical_normalizer_key,
    _embedded_subgroup_key,
    _valid_transforms_for_group,
)
from data_generators.integer_lattice import rational_lattice_basis


def test_p1_subgroups_through_index_four():
    result = _valid_transforms_for_group(sgtbx.space_group_info(number=1), 4)
    # Number of sublattices of Z^3: sum_{abc=n} b*c^2.
    assert Counter(item['index'] for item in result['items']) == {1: 1, 2: 7, 3: 13, 4: 35}


def test_lattice_basis_and_origin_are_part_of_subgroup_identity():
    group = sgtbx.space_group_info(number=2).group()
    P = [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    rebased = [[2, 2, 0], [0, 1, 0], [0, 0, 1]]
    zero = [Fraction(0)] * 3
    key = _embedded_subgroup_key(group, P, zero)
    assert _embedded_subgroup_key(group, rebased, zero) == key
    assert _embedded_subgroup_key(group, P, [Fraction(1, 2), 0, 0]) != key
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    normalizer = [(identity, zero), (identity, [Fraction(1, 2), 0, 0])]
    assert _canonical_normalizer_key(group, P, zero, normalizer) == _canonical_normalizer_key(
        group, P, [Fraction(1, 2), 0, 0], normalizer
    )


def test_rational_lattice_basis_is_canonical():
    basis = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (Fraction(1, 2), Fraction(1, 2), 0)]
    expected = rational_lattice_basis(basis)
    assert rational_lattice_basis(list(reversed(basis))) == expected
    assert rational_lattice_basis(basis + [(Fraction(3, 2), Fraction(5, 2), 1)]) == expected
