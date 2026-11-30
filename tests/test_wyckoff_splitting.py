"""Geometric splitting checks independent of witness selection and counting."""

from fractions import Fraction as F
from itertools import product

from cctbx import sgtbx

import pytest

from data_generators import baernighausen as bh
from data_generators import baernighausen_hall as hall


def apply(matrix, vector, x):
    return tuple(sum(F(v) * x[j] for j, v in enumerate(row)) + F(vector[i]) for i, row in enumerate(matrix))


def orbit(x, group):
    points = set()
    for op in group:
        r = [[F(v, op.r().den()) for v in op.r().num()[i : i + 3]] for i in (0, 3, 6)]
        t = [F(v, op.t().den()) for v in op.t().num()]
        points.add(tuple(v % 1 for v in apply(r, t, x)))
    return points


def point_on_branch(expression):
    # Parse published coordinate expressions, not the splitting implementation.
    from data_generators.backward_lift_criteria import build_parametric_orbit

    rep = build_parametric_orbit(expression)
    return apply(rep.matrix, rep.offset, (F(137, 997), F(251, 991), F(389, 983)))


@pytest.mark.parametrize(('g', 'h', 'diagonal'), [(2, 2, (1, 2, 2)), (12, 2, (1, 1, 1)), (98, 1, (1, 1, 1))])
def test_split_orbits_are_disjoint_complete_and_correctly_labelled(g, h, diagonal):
    parent = sgtbx.space_group_info(number=g)
    child = sgtbx.space_group_info(number=h)
    matrix = [[int(i == j) * diagonal[i] for j in range(3)] for i in range(3)]
    splits = bh._wyckoff_splitting(parent, parent.group(), child, child.group(), matrix, [0, 0, 0])
    metadata = bh._splitting_wyckoff_data(parent.type().hall_symbol())
    wt = child.wyckoff_table()
    uc = child.any_compatible_unit_cell(volume=1000000)
    for letter, pieces in splits.items():
        x = point_on_branch(metadata[letter]['first_orbit'])
        expected = {
            tuple((v[i] + n[i]) / diagonal[i] % 1 for i in range(3))
            for v in orbit(x, parent.group())
            for n in product(*(range(k) for k in diagonal))
        }
        actual = set()
        for label, expression, affine in pieces:
            y = apply([r[:3] for r in affine], [r[3] for r in affine], x)
            expanded = orbit(y, child.group())
            assert actual.isdisjoint(expanded), (g, h, letter)
            actual.update(expanded)
            ss = sgtbx.site_symmetry(uc, child.group(), tuple(map(float, y)))
            assert wt.mapping(ss).position().letter().replace('@', 'α') == label, (g, h, letter, label)
        assert actual == expected, (g, h, letter)


def test_rational_basis_lattice_images_do_not_use_determinant_as_order():
    assert set(bh._g_lattice_images_in_h_cell([[F(1, 2), 0, 0], [0, 2, 0], [0, 0, 1]])) == {
        (F(0), F(0), F(0)),
        (F(0), F(1, 2), F(0)),
    }


@pytest.mark.parametrize(('g_hall', 'h_hall'), [('r_3', 'p_3*'), ('-p_4bc_2bc_3', 'p_4n_2_3_-1n')])
def test_hall_transport_uses_actual_cell_orbits(monkeypatch, g_hall, h_hall):
    # Isolate exact geometric transport from the expensive subgroup search.
    monkeypatch.setattr(
        hall,
        'baernighausen_step',
        lambda *_: [
            dict(
                index=1,
                subgroup_type='k',
                k_subtype=None,
                pmat=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                pvec=[0, 0, 0],
                wyckoff_splitting={},
            )
        ],
    )
    row = hall.baernighausen_step_hall(g_hall, h_hall)[0]
    child = sgtbx.space_group_info(symbol='Hall: ' + h_hall.replace('_', ' '))
    parent = sgtbx.space_group_info(symbol='Hall: ' + g_hall.replace('_', ' '))
    gdata = bh._splitting_wyckoff_data(parent.type().hall_symbol())
    hdata = bh._splitting_wyckoff_data(child.type().hall_symbol())
    wt = child.wyckoff_table()
    uc = child.any_compatible_unit_cell(volume=1000000)

    def cctbx_letter(point):
        ss = sgtbx.site_symmetry(uc, child.group(), tuple(map(float, point)))
        return wt.mapping(ss).position().letter()

    # cctbx transports letters to non-reference settings with its own change
    # of basis, which need not be the published convention.  Identify each
    # published position by where its representative lies instead.
    published = {cctbx_letter(point_on_branch(wp['first_orbit'])): label for label, wp in hdata.items()}
    assert len(published) == len(hdata)
    for letter, pieces in row['wyckoff_splitting'].items():
        assert len(pieces) == 1
        label, expr, affine = pieces[0]
        assert expr == hdata[label]['first_orbit']
        x = point_on_branch(gdata[letter]['first_orbit'])
        y = apply([r[:3] for r in affine], [r[3] for r in affine], x)
        assert published[cctbx_letter(y)] == label
        assert len(orbit(y, child.group())) == hdata[label]['multiplicity']
