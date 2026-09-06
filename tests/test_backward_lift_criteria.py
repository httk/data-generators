"""Wrapped-coordinate and saturation checks for generated lift criteria."""

from fractions import Fraction as F
from itertools import product

import pytest

from data_generators.backward_lift_criteria import (
    build_role_images_for_parent,
    derive_constraints_from_split_images,
)


def constraints(direction, offset=(0, 0, 0), subgroup='x,y,z'):
    pieces = [['a', subgroup, [[F(v), F(0), F(0), F(d)] for v, d in zip(direction, offset)]]]
    roles = build_role_images_for_parent('x,0,0', pieces, {'a': {'first_orbit': subgroup}})
    return derive_constraints_from_split_images(1, roles)


def accepts(rows, point):
    return all(
        (sum(F(v) * x for v, x in zip(row['coeffs'][0][0], point)) - F(row['target'][0])) % 1 == 0 for row in rows
    )


def test_wrapped_images_and_integer_representative_changes():
    offset = (F(1, 7), F(2, 5), F(-1, 11))
    rows = constraints((2, 1, 1), offset)
    assert all(F(v).denominator == 1 for row in rows for coeff in row['coeffs'] for v in coeff[0])
    for u in (F(811, 997), F(-193, 997), F(13, 7)):
        point = tuple((a * u + d) % 1 for a, d in zip((2, 1, 1), offset))
        for shifts in product((-2, 0, 3), repeat=3):
            assert accepts(rows, tuple(x + n for x, n in zip(point, shifts)))


def test_saturation_rejects_spurious_torsion_from_rational_nullspace():
    rows = constraints((2, 1, 1))
    expected = {tuple(F(a * k, 4) % 1 for a in (2, 1, 1)) for k in range(4)}
    for point in product((F(0), F(1, 4), F(1, 2), F(3, 4)), repeat=3):
        assert accepts(rows, point) == (point in expected), point
    # Clearing the two rational RREF rows independently misses this exclusion.
    spurious = (F(0), F(1, 2), F(0))
    assert (-spurious[0] + 2 * spurious[1]) % 1 == 0
    assert (-spurious[0] + 2 * spurious[2]) % 1 == 0
    assert not accepts(rows, spurious)


def test_intrinsic_subgroup_equations_are_removed_after_integral_elimination():
    rows = constraints((2, 0, 1), subgroup='x,0,z')
    assert len(rows) == 1
    assert rows[0]['coeffs'] == [[[F(1), F(0), F(-2)]]]
    assert accepts(rows, (F(625, 997), F(0), F(811, 997)))


def test_inconsistent_representative_branch_is_rejected():
    with pytest.raises(ValueError, match='subgroup representative'):
        constraints((2, 0, 1), subgroup='x,1/2,z')


def test_constraints_couple_distinct_occurrences():
    pieces = [["a", "x,y,z", [[F(1, 2), 0, 0, shift], [0, 1, 0, 0], [0, 0, 1, 0]]] for shift in (F(0), F(1, 2))]
    roles = build_role_images_for_parent('x,y,z', pieces, {'a': {'first_orbit': 'x,y,z'}})
    rows = derive_constraints_from_split_images(3, roles)
    assert len(rows) == 3
    points = [(F(1, 7), F(2, 7), F(3, 7)), (F(9, 14), F(2, 7), F(3, 7))]

    def satisfied():
        return all(
            (
                sum(
                    F(v) * points[ref[1]][axis]
                    for ref, coeff in zip(row['roles'], row['coeffs'])
                    for axis, v in enumerate(coeff[0])
                )
                - F(row['target'][0])
            )
            % 1
            == 0
            for row in rows
        )

    assert satisfied()
    points[1] = (F(9, 14), F(3, 7), F(3, 7))
    assert not satisfied()
