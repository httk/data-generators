"""Explicit subgroup construction, classification and embedding transforms."""

from fractions import Fraction as F

import pytest

from data_generators import baernighausen as bh
from data_generators import generate_baernighausen_std as generator
from data_generators import subgroup_embedding as se
from data_generators.generate_maximal_subgroup_relations import (
    maximal_subgroup_relation_details,
)

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _relations(number):
    return {(r['it_number'], r['index'], r['subgroup_type']) for r in maximal_subgroup_relation_details(number)}


def test_screw_axis_supercells_are_not_dropped():
    # cctbx cannot type these enlarged cells as constructed (their origin is
    # off its search grid).  They used to vanish from the relation table.
    assert {(151, 7, 'k'), (153, 5, 'k'), (153, 2, 'k'), (151, 4, 'k'), (152, 3, 'k')} <= _relations(151)
    assert {(178, 7, 'k'), (179, 5, 'k')} <= _relations(178)
    assert {(182, 5, 'k'), (182, 7, 'k')} <= _relations(182)
    assert {(180, 7, 'k'), (181, 5, 'k')} <= _relations(180)


def test_exact_matching_agrees_with_cctbx_and_covers_its_failures():
    parent = se.ParentGroup.from_it_number(151)
    fallbacks = 0
    for subgroup in parent.maximal_subgroups():
        columns, table = se._in_own_basis(subgroup)
        fast = se._cctbx_type_number(table)
        exact = se._classify_by_matching(columns, table)
        if fast is None:
            fallbacks += 1
        else:
            assert fast == exact
        assert se.classify_subgroup(subgroup) == exact
    assert fallbacks > 0


def test_enantiomorphic_partners_are_distinguished():
    # Tripling c turns P4_1 into P4_3; a fivefold c keeps P4_1.
    relations = _relations(76)
    assert (78, 3, 'k') in relations
    assert (76, 5, 'k') in relations
    assert (76, 3, 'k') not in relations
    assert (78, 5, 'k') not in relations


@pytest.mark.parametrize('number', [2, 14, 62, 146, 152, 216])
def test_embedding_transform_reproduces_each_maximal_subgroup(number):
    parent = se.ParentGroup.from_it_number(number)
    for subgroup in parent.maximal_subgroups():
        assert se.is_subgroup(parent.as_subgroup, subgroup)
        it_number, matrix, origin = se.embedding_transform(subgroup)
        assert se._det(matrix) > 0
        assert se.subgroup_from_transform(it_number, matrix, origin) == subgroup
        index = se.subgroup_index(parent.as_subgroup, subgroup)
        # |det P| times the ratio of conventional-cell orders is the index
        ratio = F(parent.group.order_z(), se.sgtbx.space_group_info(number=it_number).group().order_z())
        assert abs(se._det(matrix)) * ratio == index


def test_subgroup_identity_is_exact():
    parent = se.ParentGroup.from_it_number(2)
    group = parent.as_subgroup
    assert se.conjugate_subgroup(group, IDENTITY, (1, 0, 0)) == group
    # P-1 with inversion centre moved to 1/4,0,0 is a different group ...
    moved = se.conjugate_subgroup(group, IDENTITY, (F(1, 4), 0, 0))
    assert moved != group
    # ... while a shift by half a lattice vector maps P-1 onto itself.
    assert se.conjugate_subgroup(group, IDENTITY, (F(1, 2), 0, 0)) == group
    assert not se.is_subgroup(group, moved)


def test_solve_congruences():
    assert se._solve_congruences([(2, 0, 0)], [F(1, 2)]) == (F(1, 4), 0, 0)
    assert se._solve_congruences([(0, 0, 0)], [F(1, 2)]) is None
    assert se._solve_congruences([(2, 0, 0), (4, 0, 0)], [F(1, 2), F(1, 2)]) is None
    solution = se._solve_congruences([(2, 1, 0), (0, 3, 0), (4, 5, 0)], [F(1, 3), F(1, 2), F(7, 6)])
    assert solution is not None
    for row, target in zip([(2, 1, 0), (0, 3, 0), (4, 5, 0)], [F(1, 3), F(1, 2), F(7, 6)]):
        assert (sum(a * b for a, b in zip(row, solution)) - target).denominator == 1


def test_pnma_has_two_classes_of_p21c_subgroups():
    parent = se.ParentGroup.from_it_number(62)
    subgroups = [s for s in parent.translationengleiche_subgroups() if se.classify_subgroup(s) == 14]
    assert len(subgroups) == 2
    generators = parent.conjugation_generators()
    assert se.conjugation_orbits(subgroups, generators) == [0, 1]


def _embedded(to_sg, records):
    return [
        se.subgroup_from_transform(to_sg, [[F(v) for v in row] for row in r['pmat']], [F(v) for v in r['pvec']])
        for r in records
    ]


def test_baernighausen_step_lists_every_conjugacy_class():
    records = bh.baernighausen_step(62, 14, indices=[2])
    assert records == [r for r in bh.baernighausen_step(62, 14) if r['index'] == 2]
    assert [r['conjugacy_class'] for r in records] == [1, 2]
    assert [r['n_conjugate_subgroups'] for r in records] == [1, 1]
    assert all('n_equivalent_subgroups' not in r for r in records)
    embedded = _embedded(14, records)
    assert embedded[0] != embedded[1]
    parent = se.ParentGroup.from_it_number(62)
    assert all(se.is_subgroup(parent.as_subgroup, subgroup) for subgroup in embedded)
    # The first class is the representative tabulated in the International Tables.
    assert records[0]['pmat'] == [['0', '1', '0'], ['-1', '0', '1'], ['0', '0', '1']]
    # Both splittings are complete: every parent position is accounted for.
    assert all(set(r['wyckoff_splitting']) == {'a', 'b', 'c', 'd'} for r in records)


@pytest.mark.parametrize(
    'from_sg,to_sg,index,sizes',
    [
        # Pmm2, Pm2m and P2mm are not conjugate under Pmmm; only an axis
        # permutation in the affine normalizer relates them.
        (47, 25, 2, [1, 1, 1]),
        # Two Pmma subgroups of Cmmm that differ by an exchange of a and b.
        (65, 51, 2, None),
    ],
)
def test_classes_are_conjugacy_classes_under_the_supergroup(from_sg, to_sg, index, sizes):
    records = bh.baernighausen_step(from_sg, to_sg, indices=[index])
    parent = se.ParentGroup.from_it_number(from_sg)
    generators = parent.conjugation_generators()
    of_type = [
        subgroup
        for subgroup in parent.maximal_subgroups()
        if se.subgroup_index(parent.as_subgroup, subgroup) == index and se.classify_subgroup(subgroup) == to_sg
    ]
    labels = se.conjugation_orbits(of_type, generators)
    assert [r['conjugacy_class'] for r in records] == list(range(1, len(set(labels)) + 1))
    assert len(records) > 1
    if sizes is not None:
        assert [r['n_conjugate_subgroups'] for r in records] == sizes
    # One record per class: the embedded subgroups lie in pairwise different classes,
    # and the class sizes add up to the number of subgroups.
    embedded = _embedded(to_sg, records)
    label_of = dict(zip(of_type, labels))
    assert len({label_of[subgroup] for subgroup in embedded}) == len(records)
    assert sum(r['n_conjugate_subgroups'] for r in records) == len(of_type)
    for record, subgroup in zip(records, embedded):
        assert record['n_conjugate_subgroups'] == labels.count(label_of[subgroup])


def test_relation_table_counts_the_conjugacy_classes():
    by_key = {(r['it_number'], r['index']): r for r in maximal_subgroup_relation_details(62)}
    assert by_key[(14, 2)]['n_subgroup_conjugacy_classes'] == 2
    by_key = {(r['it_number'], r['index']): r for r in maximal_subgroup_relation_details(47)}
    assert by_key[(25, 2)]['n_subgroup_conjugacy_classes'] == 3
    for from_sg, relations in ((62, None), (47, None)):
        for relation in maximal_subgroup_relation_details(from_sg):
            records = bh.baernighausen_step(from_sg, relation['it_number'], indices=[relation['index']])
            assert len(records) == relation['n_subgroup_conjugacy_classes'], (from_sg, relation)


def test_editorial_choices_are_explicit_and_order_independent():
    assert bh._IT_EDITORIAL_CHOICE_RANKS == {}
    assert len(bh._IT_EDITORIAL_HINTS) > 500
    for (from_sg, to_sg, index), (matrix, origin) in bh._IT_EDITORIAL_HINTS.items():
        assert bh._det3(matrix) > 0, (from_sg, to_sg, index)
        assert len(origin) == 3


def test_missing_maximal_relation_is_an_error(monkeypatch):
    relation = {'it_number': 1, 'index': 2, 'n_subgroup_conjugacy_classes': 1}
    work = generator._ordered_pair_work({'2': [relation]}, set())
    monkeypatch.setattr(generator, 'baernighausen_step', lambda *_, **__: [{'index': 4, 'conjugacy_class': 1}])
    with pytest.raises(RuntimeError, match='SG2→SG1 at index 2'):
        generator._process_from_it(work[0])
