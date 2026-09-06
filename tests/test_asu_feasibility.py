"""Independent cctbx boundary checks and exact disjunctive feasibility."""

from fractions import Fraction
from itertools import product

from cctbx import sgtbx

from data_generators.asu import cctbx_recursive_asu_data
from data_generators.asu_branch_feasibility import (
    _feasible,
    coord_in_direct_space_asu,
    first_orbit_can_hit_asu,
)


def test_membership_matches_cctbx_on_boundaries():
    points = list(product([Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)], repeat=3))
    for number in range(1, 231):
        sgi = sgtbx.space_group_info(number=number)
        asu = sgi.direct_space_asu()
        serialized = cctbx_recursive_asu_data(sgi)
        for point in points:
            expected = bool(asu.is_inside(tuple(float(v) for v in point)))
            assert coord_in_direct_space_asu(point, serialized, tol=0) == expected, (number, point)


def cut(normal, const: int | Fraction = 0, inclusive=True, condition=None):
    return dict(kind='cut', normal=list(normal), const=str(const), inclusive=inclusive, condition=condition)


def test_later_cut_can_select_second_boundary_alternative():
    condition = dict(
        kind='expr', op='|', lhs=cut([-1, 0, 0], Fraction(1, 4), False), rhs=cut([1, 0, 0], Fraction(-3, 4), False)
    )
    data = {
        'shape_only_cuts': [],
        'cuts': [
            cut([0, 1, 0], condition=condition),
            cut([0, -1, 0]),
            cut([1, 0, 0], Fraction(-7, 8), False),
            cut([-1, 0, 0], 1),
        ],
    }
    assert first_orbit_can_hit_asu('x,0,0', data)
    assert not first_orbit_can_hit_asu('1/2,0,0', data)


def test_strict_feasibility_does_not_admit_zero_width_region():
    assert not _feasible([((Fraction(1),), Fraction(0), True)], 1)
    assert _feasible([((Fraction(1),), Fraction(1, 10**15), True)], 1)
    assert not _feasible([((), Fraction(0), True)], 0)
    assert _feasible([((), Fraction(0), False)], 0)


def test_branch_parameter_range_covers_a_full_period():
    # Region y in (1/2, 1), x in [0, 1), z in [0, 1/2). For ``2x,x,z`` the leading form is
    # 2x, so the parameter must range over [0, 2] before the branch repeats.
    data = {
        'shape_only_cuts': [],
        'cuts': [
            cut([1, 0, 0]),
            cut([-1, 0, 0], 1, False),
            cut([0, 1, 0], Fraction(-1, 2), False),
            cut([0, -1, 0], 1, False),
            cut([0, 0, 1]),
            cut([0, 0, -1], Fraction(1, 2), False),
        ],
    }
    assert first_orbit_can_hit_asu('x,2x,z', data)
    assert first_orbit_can_hit_asu('2x,x,z', data)
    assert first_orbit_can_hit_asu('2x,x,0', data)
    assert not first_orbit_can_hit_asu('2x,x,1/2', data)
    assert not first_orbit_can_hit_asu('0,1/4,0', data)
