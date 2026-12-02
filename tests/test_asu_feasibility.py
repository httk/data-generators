"""Independent cctbx boundary checks and exact disjunctive feasibility."""

import math
from fractions import Fraction
from itertools import product

from cctbx import sgtbx

from boost_adaptbx.boost import rational

from data_generators.asu import cctbx_recursive_asu_data
from data_generators.asu_branch_feasibility import (
    _asu_axis_bounds,
    _feasible,
    coord_in_direct_space_asu,
    first_orbit_can_hit_asu,
    first_orbit_index_hitting_asu,
)


def _all_settings():
    for symbol in sgtbx.space_group_symbol_iterator():
        yield symbol.universal_hermann_mauguin(), sgtbx.space_group_info(group=sgtbx.space_group(symbol))


def _leaves_unit_cube(bounds):
    return any(lo < 0 or hi > 1 for lo, hi in bounds)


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
    # Region y in (1/2, 1), x in [0, 1), z in [0, 1/2). For ``2x,x,z`` the first coordinate
    # runs over [0, 2] while x covers one period, and both halves have to be examined.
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


def test_axis_bounds_match_cctbx_vertices_in_every_setting():
    outside = 0
    for name, sgi in _all_settings():
        bounds = _asu_axis_bounds(cctbx_recursive_asu_data(sgi))
        vertices = list(sgi.direct_space_asu().shape_vertices())
        for axis, (lo, hi) in enumerate(bounds):
            assert lo == min(Fraction(v[axis].numerator(), v[axis].denominator()) for v in vertices), (name, axis)
            assert hi == max(Fraction(v[axis].numerator(), v[axis].denominator()) for v in vertices), (name, axis)
        outside += _leaves_unit_cube(bounds)
    # A large share of the ASUs is not confined to the unit cell.
    assert outside > 200


def test_membership_matches_cctbx_outside_the_unit_cube_in_every_setting():
    """All 530 settings, exact rational points over each ASU's own bounding box plus a margin."""
    checked = 0
    for name, sgi in _all_settings():
        serialized = cctbx_recursive_asu_data(sgi)
        bounds = _asu_axis_bounds(serialized)
        if not _leaves_unit_cube(bounds):
            continue
        asu = sgi.direct_space_asu()
        axes = [[Fraction(k, 4) for k in range(math.floor(lo * 4) - 1, math.ceil(hi * 4) + 2)] for lo, hi in bounds]
        for point in product(*axes):
            # Float evaluation in cctbx misjudges boundary points of the rhombohedral-axes ASUs.
            expected = bool(asu.is_inside(tuple(rational.int(v.numerator, v.denominator) for v in point)))
            assert coord_in_direct_space_asu(point, serialized, tol=0) == expected, (name, point)
            checked += 1
    assert checked > 30000


def test_lattice_shift_range_follows_the_asu_extent():
    # ASU 3/2 <= x <= 2 inside the unit square in y, z: the plane x = 0 reaches it only
    # through the lattice shift by 2, which a range built from the branch alone misses.
    data = {
        'shape_only_cuts': [],
        'cuts': [
            cut([1, 0, 0], Fraction(-3, 2)),
            cut([-1, 0, 0], 2),
            cut([0, 1, 0]),
            cut([0, -1, 0], 1),
            cut([0, 0, 1]),
            cut([0, 0, -1], 1),
        ],
    }
    assert _asu_axis_bounds(data)[0] == (Fraction(3, 2), Fraction(2))
    assert first_orbit_can_hit_asu('0,y,z', data)
    assert first_orbit_can_hit_asu('1/2,y,z', data)
    assert first_orbit_can_hit_asu('x,0,0', data)
    assert not first_orbit_can_hit_asu('1/4,y,z', data)
    # The same for an ASU below the unit cell.
    data['cuts'][0] = cut([1, 0, 0], 3)
    data['cuts'][1] = cut([-1, 0, 0], Fraction(-5, 2))
    assert first_orbit_can_hit_asu('0,y,z', data)
    assert first_orbit_can_hit_asu('1/4,y,z', data)
    assert not first_orbit_can_hit_asu('3/4,y,z', data)


def test_every_wyckoff_orbit_reaches_asus_outside_the_unit_cube():
    """Non-reference settings included: some orbit branch of every Wyckoff position meets the ASU."""
    positions = 0
    for name, sgi in _all_settings():
        serialized = cctbx_recursive_asu_data(sgi)
        if not _leaves_unit_cube(_asu_axis_bounds(serialized)):
            continue
        table = sgi.wyckoff_table()
        for index in range(table.size()):
            special = table.position(index).special_op()
            branches = list(dict.fromkeys(op.multiply(special).as_xyz() for op in sgi.group()))
            assert first_orbit_index_hitting_asu(branches, serialized) is not None, (
                name,
                table.position(index).letter(),
            )
            positions += 1
    assert positions > 1000


def test_body_centred_cubic_48i_requires_a_generic_point():
    info = sgtbx.space_group_info(number=229)
    asu = cctbx_recursive_asu_data(info)
    assert not first_orbit_can_hit_asu('1/4,y,1/2-y', asu)
    assert first_orbit_can_hit_asu('1/2-y,1/4,y', asu)
    assert info.direct_space_asu().is_inside((3 / 8, 1 / 4, 1 / 8))


def test_branch_lying_wholly_on_a_face_follows_the_boundary_rule_of_that_face():
    # 0 <= x <= 1/2 (both faces included), 0 <= y < 1/2 (upper face excluded), 0 <= z <= 1/2.
    data = {
        'shape_only_cuts': [],
        'cuts': [
            cut([1, 0, 0]),
            cut([-1, 0, 0], Fraction(1, 2)),
            cut([0, 1, 0]),
            cut([0, -1, 0], Fraction(1, 2), inclusive=False),
            cut([0, 0, 1]),
            cut([0, 0, -1], Fraction(1, 2)),
        ],
    }
    # Wholly inside an included face: generic within that face.
    assert first_orbit_can_hit_asu('0,y,z', data)
    assert first_orbit_can_hit_asu('x,0,0', data)
    assert first_orbit_can_hit_asu('0,0,0', data)
    assert first_orbit_can_hit_asu('1/2,y,1/2', data)
    # Wholly inside an excluded face.
    assert not first_orbit_can_hit_asu('x,1/2,z', data)
    assert not first_orbit_can_hit_asu('0,1/2,0', data)
    # Meeting the box in single points only: x = -y >= 0 and y >= 0 leave y = 0 (and lattice translates of it).
    assert not first_orbit_can_hit_asu('-y,y,0', data)
    assert first_orbit_can_hit_asu('y,y,0', data)
    # The mmm ASU has only included faces; axes and planes of Pmmm lie wholly on them.
    info = sgtbx.space_group_info(number=47)
    asu = cctbx_recursive_asu_data(info)
    for branch in ('0,0,0', 'x,0,0', '1/2,y,1/2', 'x,y,0', 'x,1/2,z'):
        assert first_orbit_can_hit_asu(branch, asu), branch


def test_coordinates_depending_on_two_variables_are_not_a_third_parameter():
    # Every lattice translate of the plane x,y,-x-y has an integer coordinate sum.  In the
    # Fm-3m ASU the sum lies in [0, 3/4], so only the origin is on the plane: no open set.
    info = sgtbx.space_group_info(number=225)
    asu = cctbx_recursive_asu_data(info)
    assert all(
        0 <= sum(vertex) <= Fraction(3, 4)
        for vertex in (
            [Fraction(v.numerator(), v.denominator()) for v in vtx] for vtx in info.direct_space_asu().shape_vertices()
        )
    )
    assert not first_orbit_can_hit_asu('x,y,-x-y', asu)
    # The same plane does meet a box around the origin in an open set.
    box = {
        'shape_only_cuts': [],
        'cuts': [
            cut([1, 0, 0], Fraction(1, 2)),
            cut([-1, 0, 0], Fraction(1, 2)),
            cut([0, 1, 0], Fraction(1, 2)),
            cut([0, -1, 0], Fraction(1, 2)),
            cut([0, 0, 1], Fraction(1, 2)),
            cut([0, 0, -1], Fraction(1, 2)),
        ],
    }
    assert first_orbit_can_hit_asu('x,y,-x-y', box)
    # A line given with a redundant second variable behaves like the same line in one variable.
    assert first_orbit_can_hit_asu('x+y,x+y,0', box)
    for line, same_line in (('x+y,x+y,0', 'x,x,0'), ('1/4,x+y,1/2-x-y', '1/4,y,1/2-y')):
        for number in (47, 225, 229):
            data = cctbx_recursive_asu_data(sgtbx.space_group_info(number=number))
            assert first_orbit_can_hit_asu(line, data) == first_orbit_can_hit_asu(same_line, data), (line, number)


def test_dependent_coordinates_need_only_the_independent_degrees_of_freedom():
    import pytest

    from data_generators.asu_branch_feasibility import (
        build_first_orbit_parameterization,
        build_full_coord_from_wyckoff,
        coord_hits_direct_space_asu_mod_lattice,
    )

    assert len(build_first_orbit_parameterization('x,y,-x-y')['forms']) == 2
    assert build_full_coord_from_wyckoff('x,y,-x-y', ['1/5', '1/3']).tolist() == pytest.approx([1 / 5, 1 / 3, 7 / 15])
    assert build_full_coord_from_wyckoff('x+1/4,y,-x-y+1/2', ['1/2', '1/8']).tolist() == pytest.approx(
        [1 / 2, 1 / 8, 1 / 8]
    )
    with pytest.raises(ValueError, match='Expected 2 dof values'):
        build_full_coord_from_wyckoff('x,y,-x-y', ['1/5', '1/3', '1/7'])
    # Proportional forms keep their single parameter, including non-unit leading coefficients.
    assert build_full_coord_from_wyckoff('x,2x,1/4', ['3/8']).tolist() == pytest.approx([3 / 8, 3 / 4, 1 / 4])
    assert build_full_coord_from_wyckoff('2x,x,1/4', ['3/4']).tolist() == pytest.approx([1 / 2, 3 / 4, 1 / 4])
    assert build_full_coord_from_wyckoff('-2x,-x,0', ['3/5']).tolist() == pytest.approx(
        build_full_coord_from_wyckoff('-2x,-x,0', ['8/5']).tolist()
    )

    shifted_asu = {
        'shape_only_cuts': [],
        'cuts': [
            cut([1, 0, 0], Fraction(-3, 2)),
            cut([-1, 0, 0], 2),
            cut([0, 1, 0]),
            cut([0, -1, 0], 1),
            cut([0, 0, 1]),
            cut([0, 0, -1], 1),
        ],
    }
    pt_hit = build_full_coord_from_wyckoff('x,0,0', ['3/4'])
    pt_miss = build_full_coord_from_wyckoff('x,0,0', ['1/4'])
    assert coord_hits_direct_space_asu_mod_lattice(pt_hit, shifted_asu, tol=0)
    assert not coord_hits_direct_space_asu_mod_lattice(pt_miss, shifted_asu, tol=0)
