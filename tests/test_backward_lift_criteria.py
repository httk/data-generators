"""Wrapped-coordinate and saturation checks for generated lift criteria."""

from fractions import Fraction as F
from itertools import product

import pytest

from data_generators.backward_lift_criteria import (
    branch_representatives,
    build_role_images_for_parent,
    criteria_row_holds,
    derive_constraints_from_split_images,
    find_lift_assignment,
    is_on_branch,
    splitting_roles,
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


# ---------------------------------------------------------------------------
# Consumer contract: branch representatives and role assignment
# ---------------------------------------------------------------------------

_I = [[F(1), F(0), F(0)], [F(0), F(1), F(0)], [F(0), F(0), F(1)]]
_MZ = [[F(1), F(0), F(0)], [F(0), F(1), F(0)], [F(0), F(0), F(-1)]]
_ZERO = [F(0), F(0), F(0)]
# A group with a mirror perpendicular to z: the orbit of 0,0,z is {z, -z}, both on the branch 0,0,z.
_MIRROR_OPS = [(_I, _ZERO), (_MZ, _ZERO)]


def test_is_on_branch_modulo_integer_translations():
    assert is_on_branch((F(3, 7), F(3, 7) + F(1, 2), F(1, 5)), 'x,x+1/2,z')
    assert is_on_branch((F(3, 7) + 2, F(3, 7) - F(1, 2), F(1, 5) - 3), 'x,x+1/2,z')
    assert not is_on_branch((F(3, 7), F(3, 7), F(1, 5)), 'x,x+1/2,z')
    # 2x,x,z repeats only after x -> x + 1, so (0, 1/2, z) is on the branch via x = 1/2 and a shift.
    assert is_on_branch((F(0), F(1, 2), F(1, 3)), '2x,x,z')
    assert not is_on_branch((F(1, 2), F(1, 2), F(1, 3)), '2x,x,z')
    assert is_on_branch((F(1, 4), F(3, 4), F(1, 4)), '1/4,3/4,1/4')
    assert not is_on_branch((F(1, 4), F(1, 4), F(1, 4)), '1/4,3/4,1/4')


def test_branch_representatives_collect_every_orbit_point_on_the_branch():
    reps = branch_representatives((F(0), F(0), F(1, 10)), '0,0,z', _MIRROR_OPS)
    assert reps == [(F(0), F(0), F(1, 10)), (F(0), F(0), F(9, 10))]
    # Off-branch images are dropped: -x,-y,z moves x,0,0 to -x,0,0 (on) but y,x,z would not be.
    swap = [[F(0), F(1), F(0)], [F(1), F(0), F(0)], [F(0), F(0), F(1)]]
    reps = branch_representatives((F(1, 7), F(0), F(0)), 'x,0,0', [(_I, _ZERO), (swap, _ZERO)])
    assert reps == [(F(1, 7), F(0), F(0))]


def _i4mmm_e_rows():
    """I4/mmm -> P4/mmm, parent e (0,0,z) -> g (0,0,z) + h (1/2,1/2,z): z_g - z_h = 1/2 (mod 1)."""
    pieces = [
        ['g', '0,0,z', [[F(1), 0, 0, 0], [0, F(1), 0, 0], [0, 0, F(1), 0]]],
        ['h', '1/2,1/2,z', [[F(1), 0, 0, F(1, 2)], [0, F(1), 0, F(1, 2)], [0, 0, F(1), F(1, 2)]]],
    ]
    wyckoff = {'g': {'first_orbit': '0,0,z'}, 'h': {'first_orbit': '1/2,1/2,z'}}
    roles = build_role_images_for_parent('0,0,z', pieces, wyckoff)
    return derive_constraints_from_split_images(1, roles), splitting_roles(pieces)


def test_rows_on_one_arbitrary_representative_reject_a_true_lift():
    rows, roles = _i4mmm_e_rows()
    assert roles == [('g', 0), ('h', 0)]
    z = F(1, 10)
    g_orbit = branch_representatives((F(0), F(0), z), '0,0,z', _MIRROR_OPS)
    h_orbit = branch_representatives((F(1, 2), F(1, 2), z + F(1, 2)), '1/2,1/2,z', _MIRROR_OPS)
    assert len(g_orbit) == len(h_orbit) == 2
    verdicts = {
        (g, h): all(criteria_row_holds(row, {('g', 0): g, ('h', 0): h}) for row in rows)
        for g in g_orbit
        for h in h_orbit
    }
    # The same two orbits: half of the representative combinations fail the row ...
    assert sorted(verdicts.values()) == [False, False, True, True]
    # ... and the documented procedure, which tries them all, accepts.
    found = find_lift_assignment(rows, roles, {'g': [g_orbit], 'h': [h_orbit]})
    assert found is not None
    assert all(criteria_row_holds(row, {role: point for role, (_orbit, point) in found.items()}) for row in rows)


def test_procedure_rejects_orbits_that_are_not_a_lift():
    rows, roles = _i4mmm_e_rows()
    g_orbit = branch_representatives((F(0), F(0), F(1, 10)), '0,0,z', _MIRROR_OPS)
    wrong = branch_representatives((F(1, 2), F(1, 2), F(1, 10)), '1/2,1/2,z', _MIRROR_OPS)
    assert find_lift_assignment(rows, roles, {'g': [g_orbit], 'h': [wrong]}) is None
    # Wrong number of orbits for a letter is never a lift.
    assert find_lift_assignment(rows, roles, {'g': [g_orbit, g_orbit], 'h': [wrong]}) is None
    assert find_lift_assignment(rows, roles, {'g': [g_orbit]}) is None


def test_same_letter_roles_are_matched_in_any_order():
    pieces = [["a", "x,y,z", [[F(1, 2), 0, 0, shift], [0, 1, 0, 0], [0, 0, 1, 0]]] for shift in (F(0), F(1, 2))]
    roles_images = build_role_images_for_parent('x,y,z', pieces, {'a': {'first_orbit': 'x,y,z'}})
    rows = derive_constraints_from_split_images(3, roles_images)
    roles = splitting_roles(pieces)
    assert roles == [('a', 0), ('a', 1)]
    first = [(F(1, 7), F(2, 7), F(3, 7))]
    second = [(F(9, 14), F(2, 7), F(3, 7))]
    for orbits in ([first, second], [second, first]):
        found = find_lift_assignment(rows, roles, {'a': orbits})
        assert found is not None
        assert {orbit_index for orbit_index, _point in found.values()} == {0, 1}
    assert find_lift_assignment(rows, roles, {'a': [first, [(F(9, 14), F(3, 7), F(3, 7))]]}) is None


def test_empty_row_list_accepts_any_orbits_with_the_right_letters():
    assert find_lift_assignment([], [('a', 0)], {'a': [[(F(1, 3), F(1, 5), F(1, 7))]]}) is not None
    assert find_lift_assignment([], [('a', 0)], {'b': [[(F(1, 3), F(1, 5), F(1, 7))]]}) is None


def test_row_naming_an_unknown_role_is_an_error():
    rows, _roles = _i4mmm_e_rows()
    with pytest.raises(ValueError, match='absent from the splitting'):
        find_lift_assignment(rows, [('g', 0)], {'g': [[(F(0), F(0), F(1, 10))]]})
