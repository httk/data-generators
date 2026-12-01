"""Wrapped-coordinate and saturation checks for generated lift criteria."""

from fractions import Fraction as F
from itertools import product

import pytest

from data_generators.backward_lift_criteria import (
    branch_representatives,
    build_parametric_orbit,
    build_role_images_for_parent,
    criteria_row_holds,
    derive_constraints_from_split_images,
    find_lift_assignment,
    generate_backward_criteria_for_transform,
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


def test_a_coordinate_depending_on_two_parameters_is_not_a_third_parameter():
    # x,y,-x-y is a plane: two parameters, and the third coordinate is their combination.
    orbit = build_parametric_orbit('x,y,-x-y')
    assert orbit.n_params == 2
    assert orbit.matrix == [[F(1), F(0)], [F(0), F(1)], [F(-1), F(-1)]]
    assert orbit.offset == [F(0), F(0), F(0)]
    shifted = build_parametric_orbit('x+1/4,y,-x-y+1/2')
    assert shifted.n_params == 2
    assert shifted.offset == [F(0), F(0), F(3, 4)]
    # Proportional forms are parameterized as before.
    assert build_parametric_orbit('x,2x,z').matrix == [[F(1), F(0)], [F(2), F(0)], [F(0), F(1)]]
    assert build_parametric_orbit('x,-x+1/2,z').offset == [F(0), F(1, 2), F(0)]

    assert is_on_branch((F(1, 5), F(1, 3), F(-8, 15)), 'x,y,-x-y')
    assert is_on_branch((F(1, 5), F(1, 3), F(7, 15)), 'x,y,-x-y')
    assert not is_on_branch((F(0), F(0), F(1, 2)), 'x,y,-x-y')

    # Identity split onto a general child: the coordinate sum is the lift criterion.
    identity = [['1', '0', '0', '0'], ['0', '1', '0', '0'], ['0', '0', '1', '0']]
    criteria = generate_backward_criteria_for_transform(
        {'wyckoff': {'p': {'first_orbit': 'x,y,-x-y'}}},
        {'wyckoff': {'c': {'first_orbit': 'x,y,z'}}},
        {'wyckoff_splitting': {'p': [['c', 'x,y,z', identity]]}},
    )
    assert criteria == {'p': [{'roles': [['c', 0]], 'coeffs': [[[F(1), F(1), F(1)]]], 'target': [F(0)]}]}


def test_an_image_off_the_child_branch_is_rejected_before_the_rows_are_reduced():
    # Fixed parent at the origin, child branch x,x,0, split shifted by (0,1/2,0): the image
    # (0,1/2,0) is not on the branch.  The contradiction is in y - x, a combination of the
    # kernel rows, and the reduced criteria (x = 0) would accept the origin.
    shifted = [['1', '0', '0', '0'], ['0', '1', '0', '1/2'], ['0', '0', '1', '0']]
    with pytest.raises(ValueError, match='subgroup representative'):
        generate_backward_criteria_for_transform(
            {'wyckoff': {'p': {'first_orbit': '0,0,0'}}},
            {'wyckoff': {'c': {'first_orbit': 'x,x,0'}}},
            {'wyckoff_splitting': {'p': [['c', 'x,x,0', shifted]]}},
        )
    # An image direction that leaves the branch is rejected as well ...
    identity = [['1', '0', '0', '0'], ['0', '1', '0', '0'], ['0', '0', '1', '0']]
    with pytest.raises(ValueError, match='subgroup representative'):
        generate_backward_criteria_for_transform(
            {'wyckoff': {'p': {'first_orbit': 'x,0,0'}}},
            {'wyckoff': {'c': {'first_orbit': 'x,x,0'}}},
            {'wyckoff_splitting': {'p': [['c', 'x,x,0', identity]]}},
        )
    # ... while an image on a lattice translate of the branch is accepted.
    translated = [['1', '0', '0', '0'], ['0', '1', '0', '1'], ['0', '0', '1', '-2']]
    criteria = generate_backward_criteria_for_transform(
        {'wyckoff': {'p': {'first_orbit': '0,0,0'}}},
        {'wyckoff': {'c': {'first_orbit': 'x,x,0'}}},
        {'wyckoff_splitting': {'p': [['c', 'x,x,0', translated]]}},
    )
    assert criteria == {'p': [{'roles': [['c', 0]], 'coeffs': [[[F(1), F(0), F(0)]]], 'target': [F(0)]}]}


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


# ---------------------------------------------------------------------------
# Minimal basis: the rows are a basis of the annihilator modulo the intrinsic
# equations of the child branches, in a canonical form.
# ---------------------------------------------------------------------------


def _row_set(rows):
    return {
        (
            tuple((label, int(i)) for label, i in row['roles']),
            tuple(tuple(F(v) for v in coeff[0]) for coeff in row['coeffs']),
            F(row['target'][0]),
        )
        for row in rows
    }


def _rational_rank(vectors):
    rows = [[F(v) for v in vector] for vector in vectors]
    rank = 0
    for col in range(len(rows[0]) if rows else 0):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i][col]:
                factor = rows[i][col] / rows[rank][col]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def _lattices(role_images, rows):
    """(full annihilator basis, intrinsic vectors, stored rows) as vectors over all role coordinates."""
    from data_generators.integer_lattice import integer_kernel

    ncols = 3 * len(role_images)
    stacked = [row for role in role_images for row in role.image_3d.matrix]
    annihilator = integer_kernel([list(col) for col in zip(*stacked)] if stacked[0] else [], ncols=ncols)
    intrinsic = []
    position = {}
    for n, role in enumerate(role_images):
        position[role.role_ref] = 3 * n
        matrix = role.subgroup_orbit.matrix
        columns = [list(col) for col in zip(*matrix)] if matrix[0] else []
        for vector in integer_kernel(columns, ncols=3):
            full = [0] * ncols
            full[3 * n : 3 * n + 3] = vector
            intrinsic.append(full)
    stored = []
    for row in rows:
        full = [F(0)] * ncols
        for (label, index), coeff in zip(row['roles'], row['coeffs']):
            start = position[(label, int(index))]
            full[start : start + 3] = [F(v) for v in coeff[0]]
        stored.append(full)
    return annihilator, intrinsic, stored


def _assert_minimal_basis(role_images, rows):
    annihilator, intrinsic, stored = _lattices(role_images, rows)
    rank_all = _rational_rank(annihilator) if annihilator else 0
    rank_intrinsic = _rational_rank(intrinsic) if intrinsic else 0
    # As many rows as the annihilator has dimensions beyond the child-branch equations ...
    assert len(rows) == rank_all - rank_intrinsic
    # ... and they are independent modulo those equations.
    assert (_rational_rank(stored + intrinsic) if (stored or intrinsic) else 0) == rank_all
    # Every annihilator vector is an integer combination of rows and intrinsic
    # vectors: adding it to the generators does not enlarge the lattice.
    generators = [[int(v) for v in vector] for vector in stored + intrinsic]
    for vector in annihilator:
        assert _lattice_index(generators, generators + [list(vector)]) == 1


def _lattice_index(inner, outer):
    """Index of the lattice spanned by ``inner`` in the one spanned by ``outer`` (same rank)."""

    def echelon_pivots(vectors):
        # Pivots of the integer row echelon form; their product is the
        # covolume of the lattice in the coordinates of its pivot columns.
        rows = [list(v) for v in vectors if any(v)]
        pivots = []
        col = 0
        ncols = len(rows[0]) if rows else 0
        while rows and col < ncols:
            live = [r for r in rows if r[col]]
            while len(live) > 1:
                live.sort(key=lambda r: abs(r[col]))
                smallest = live[0]
                for r in live[1:]:
                    q = r[col] // smallest[col]
                    for k in range(ncols):
                        r[k] -= q * smallest[k]
                live = [r for r in rows if r[col]]
            if live:
                pivots.append((col, abs(live[0][col])))
                rows.remove(live[0])
            rows = [r for r in rows if any(r)]
            col += 1
        return pivots

    a, b = echelon_pivots(inner), echelon_pivots(outer)
    assert [col for col, _ in a] == [col for col, _ in b]
    num = 1
    den = 1
    for (_c, x), (_c2, y) in zip(a, b):
        num *= x
        den *= y
    assert num % den == 0
    return num // den


def test_rows_omit_constraints_implied_by_the_child_representative():
    # P4_2/mnm > P-42_1m (P = I, p = (0, 1/2, 1/4)): 8j (x,x,z) splits into two
    # 4e (x,x+1/2,z) orbits.  The child branch already fixes y = x + 1/2 for
    # each role, so only two conditions couple the roles.
    pieces = [
        ['e', 'x,x+1/2,z', [[-1, 0, 0, 0], [0, -1, 0, F(1, 2)], [0, 0, 1, F(-1, 4)]]],
        ['e', 'x,x+1/2,z', [[0, -1, 0, 0], [-1, 0, 0, F(1, 2)], [0, 0, -1, F(-1, 4)]]],
    ]
    roles = build_role_images_for_parent('x,x,z', pieces, {'e': {'first_orbit': 'x,x+1/2,z'}})
    rows = derive_constraints_from_split_images(2, roles)
    assert _row_set(rows) == {
        ((('e', 0), ('e', 1)), ((1, 0, 0), (-1, 0, 0)), F(0)),
        ((('e', 0), ('e', 1)), ((0, 0, 1), (0, 0, 1)), F(1, 2)),
    }
    _assert_minimal_basis(roles, rows)


def test_rows_are_a_minimal_basis_with_non_unit_decoders():
    # P6_422 > P6_222 (P = diag(1, 1, 2)): 3i (x,2x,0) splits into 6i and 6j.
    # 2 (i.x - j.y) = 2 i.x - j.x on the 6j representative, so one row suffices.
    pieces = [
        ['i', 'x,2x,0', [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, F(1, 2), 0]]],
        ['j', '-2x,-x,1/6', [[0, -1, 0, 0], [1, -1, 0, 0], [0, 0, F(1, 2), F(1, 6)]]],
    ]
    wyckoff = {'i': {'first_orbit': 'x,2x,0'}, 'j': {'first_orbit': '-2x,-x,1/6'}}
    roles = build_role_images_for_parent('x,2x,0', pieces, wyckoff)
    rows = derive_constraints_from_split_images(1, roles)
    assert len(rows) == 1
    _assert_minimal_basis(roles, rows)
    x = F(3, 17)
    points = {('i', 0): (-x, -2 * x, F(0)), ('j', 0): (-2 * x, -x, F(1, 6))}
    assert all(criteria_row_holds(row, points) for row in rows)


def test_minimal_basis_for_general_and_special_children():
    # A general parent point going to three general child points (index-3
    # enlargement along c): six coupling conditions, no intrinsic ones.
    third = F(1, 3)
    pieces = [['a', 'x,y,z', [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, third, F(k, 3)]]] for k in range(3)]
    roles = build_role_images_for_parent('x,y,z', pieces, {'a': {'first_orbit': 'x,y,z'}})
    rows = derive_constraints_from_split_images(3, roles)
    assert len(rows) == 6
    _assert_minimal_basis(roles, rows)
    # A parent without free parameters going to a child with one: the child
    # parameter is pinned by exactly one row.
    pieces = [['c', '0,0,z', [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, F(1, 4)]]]]
    roles = build_role_images_for_parent('0,0,0', pieces, {'c': {'first_orbit': '0,0,z'}})
    rows = derive_constraints_from_split_images(0, roles)
    assert _row_set(rows) == {((('c', 0),), ((0, 0, 1),), F(1, 4))}
    _assert_minimal_basis(roles, rows)
    # A child position without freedom needs no row at all.
    pieces = [['b', '0,0,1/2', [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, F(1, 2)]]]]
    roles = build_role_images_for_parent('0,0,0', pieces, {'b': {'first_orbit': '0,0,1/2'}})
    assert derive_constraints_from_split_images(0, roles) == []


def test_published_row_order_is_the_serialization_sort_not_pivot_order():
    # A fixed parent point going to a general child point: the Hermite pivots are x, y, z,
    # the published rows are sorted by their coefficients and read z, y, x.
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, F(1, 2)]]
    roles = build_role_images_for_parent('0,0,0', [['a', 'x,y,z', identity]], {'a': {'first_orbit': 'x,y,z'}})
    rows = derive_constraints_from_split_images(0, roles)
    assert [row['coeffs'][0][0] for row in rows] == [[F(0), F(0), F(1)], [F(0), F(1), F(0)], [F(1), F(0), F(0)]]
    assert [row['target'][0] for row in rows] == [F(1, 2), F(0), F(0)]
    # Sign rule: the first non-zero coefficient of every row is positive, also where the
    # split inverts the coordinate; targets lie in [0, 1).
    inverted = [[-1, 0, 0, F(1, 4)], [0, 1, 0, 0], [0, 0, 1, 0]]
    roles = build_role_images_for_parent('x,0,0', [['a', 'x,y,z', inverted]], {'a': {'first_orbit': 'x,y,z'}})
    rows = derive_constraints_from_split_images(1, roles)
    for row in rows:
        first = next(value for coeff in row['coeffs'] for value in coeff[0] if value)
        assert first > 0 and 0 <= row['target'][0] < 1
    assert rows == sorted(rows, key=lambda row: (row['roles'], [v for c in row['coeffs'] for v in c[0]], row['target']))


def test_rows_are_deterministic_and_in_canonical_form():
    pieces = [
        ['e', 'x,x+1/2,z', [[-1, 0, 0, 0], [0, -1, 0, F(1, 2)], [0, 0, 1, F(-1, 4)]]],
        ['e', 'x,x+1/2,z', [[0, -1, 0, 0], [-1, 0, 0, F(1, 2)], [0, 0, -1, F(-1, 4)]]],
    ]
    wyckoff = {'e': {'first_orbit': 'x,x+1/2,z'}}
    first = derive_constraints_from_split_images(2, build_role_images_for_parent('x,x,z', pieces, wyckoff))
    second = derive_constraints_from_split_images(2, build_role_images_for_parent('x,x,z', pieces, wyckoff))
    assert first == second
    for row in first:
        flat = [F(v) for coeff in row['coeffs'] for v in coeff[0]]
        assert next(v for v in flat if v) > 0
        assert 0 <= F(row['target'][0]) < 1
        # Supported on the decoding coordinates of 4e (x and z), never on y.
        assert all(F(coeff[0][1]) == 0 for coeff in row['coeffs'])


# ---------------------------------------------------------------------------
# Join key of criteria records and Bärnighausen records
# ---------------------------------------------------------------------------


def test_join_key_needs_the_conjugacy_class():
    from data_generators.generate_backward_lift_criteria_std import record_join_key

    assert record_join_key(62, '14', {'index': 2, 'conjugacy_class': 2}) == (62, 14, 2, 2)
    for record in ({'index': 2}, {'index': 2, 'conjugacy_class': None}, {'index': 2, 'conjugacy_class': 0}):
        with pytest.raises(ValueError, match=r'62 -> 14 \(index 2\) has no valid conjugacy_class'):
            record_join_key(62, 14, record)
    with pytest.raises(ValueError, match='no valid conjugacy_class'):
        record_join_key(62, 14, {'index': 2, 'conjugacy_class': True})


def test_generator_rejects_unlabelled_and_repeated_records(monkeypatch):
    from data_generators import generate_backward_lift_criteria_std as generator

    identity = {'matrix': [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']], 'vector': ['0', '0', '0']}
    basics = {
        '-p_1': {'it_number': 2, 'wyckoff': {}},
        'p_1': {'it_number': 1, 'wyckoff': {}},
    }
    monkeypatch.setattr(generator, '_STD_TO_HALL', {'1': 'p_1', '2': '-p_1'})
    monkeypatch.setattr(generator, '_SYMMETRY_BASICS', basics)

    def run(records):
        monkeypatch.setattr(generator, '_BARNIGHAUSEN_STD', {'2': {'1': records}})
        return generator._process_from_it((2, [1], 1))

    def record(**fields):
        return {'index': 2, 'affine_transformation': identity, 'wyckoff_splitting': {}, **fields}

    _from_it, row, _count = run([record(conjugacy_class=1), record(conjugacy_class=2)])
    assert [(item['index'], item['conjugacy_class']) for item in row['1']] == [(2, 1), (2, 2)]
    with pytest.raises(ValueError, match=r'2 -> 1 \(index 2\) has no valid conjugacy_class'):
        run([record()])
    with pytest.raises(ValueError, match=r'2 -> 1 repeat the key \(index 2, conjugacy_class 1\)'):
        run([record(conjugacy_class=1), record(conjugacy_class=1)])
