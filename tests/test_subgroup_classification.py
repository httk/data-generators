"""Subgroup metadata and inclusion concern the infinite translation group."""

from fractions import Fraction as F

from cctbx import sgtbx

import pytest

from data_generators import baernighausen as bh
from data_generators import generate_baernighausen_std as generator

IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_translation_and_point_group_losses():
    assert bh._subgroup_classification(2, 1, 1, 1, IDENTITY) == ('t', None)
    assert bh._subgroup_classification(2, 1, 1, 1, [[2, 0, 0], [0, 1, 0], [0, 0, 1]]) == (None, None)
    assert bh._subgroup_classification(2, 2, 2, 1, IDENTITY) == ('k', 'loss_of_centering_translation')
    assert bh._subgroup_classification(2, 2, 1, 1, IDENTITY) == (None, None)
    # A non-integral P of unit determinant (e.g. hexagonal -> rhombohedral cell) does not keep the cell.
    non_integral_det1 = [[F(2, 3), F(-1, 3), F(-1, 3)], [F(1, 3), F(1, 3), F(-2, 3)], [F(1), F(1), F(1)]]
    assert bh._subgroup_classification(3, 3, 3, 1, non_integral_det1) == ('k', 'enlarged_unit_cell')


def test_hall_k_subtype_uses_the_hall_cell_centring():
    import data_generators.baernighausen_hall as bnh

    old = bnh._SG_DATA
    bnh._SG_DATA = {
        'r_3': {'it_number': 146},
        'p_3*': {'it_number': 146},
        'p_3': {'it_number': 143},
    }
    try:
        (hex_rec,) = bnh.baernighausen_step_hall('r_3', 'p_3', indices={3})
        (rhomb_rec,) = bnh.baernighausen_step_hall('p_3*', 'p_3', indices={3})
        assert (hex_rec['subgroup_type'], hex_rec['k_subtype']) == ('k', 'loss_of_centering_translation')
        assert (rhomb_rec['subgroup_type'], rhomb_rec['k_subtype']) == ('k', 'enlarged_unit_cell')
    finally:
        bnh._SG_DATA = old


def test_exact_subgroup_check_does_not_round_origins_or_ignore_lattice():
    for number in (1, 2):
        group = sgtbx.space_group_info(number=number).group()
        g = bh._precompute_g_ops(group)
        h = bh._precompute_h_ops(group)
        assert bh._check_subgroup_exact(g, h, IDENTITY, [F(1, 1000), 0, 0]) == (number == 1)
        assert not bh._check_subgroup_exact(g, h, [[F(1, 2), 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0])


def test_hint_index_is_certified(monkeypatch):
    monkeypatch.setattr(bh, '_IT_EDITORIAL_CHOICE_RANKS', {})
    monkeypatch.setattr(bh, '_IT_EDITORIAL_HINTS', {(1, 1, 2): (IDENTITY, [0, 0, 0])})
    with pytest.raises(RuntimeError, match='failed subgroup verification'):
        bh.baernighausen_step(1, 1)


def test_maximal_relation_filter_retains_index(monkeypatch):
    relation = {'it_number': 1, 'index': 2, 'n_subgroup_conjugacy_classes': 1}
    work = generator._ordered_pair_work({'2': [relation]}, set())
    records = [{'index': 2, 'conjugacy_class': 1}, {'index': 4, 'conjugacy_class': 1}]
    monkeypatch.setattr(generator, 'baernighausen_step', lambda *_, **__: records)
    assert generator._process_from_it(work[0]) == (2, {'1': [{'index': 2, 'conjugacy_class': 1}]})


def test_k_subtype_follows_the_conventional_cell_volume_ratio():
    from data_generators import generate_maximal_subgroup_relations as relations

    loss, enlarged = 'loss_of_centering_translation', 'enlarged_unit_cell'
    # I4/mmm -> P4/mmm, index 2: the centring is lost, the cell is kept.
    assert relations._k_subtype(139, 123, 2) == loss
    # Fm-3m -> Pm-3m, index 4.
    assert relations._k_subtype(225, 221, 4) == loss
    # P4/mmm -> P4/mmm, index 2: same centring, doubled cell.
    assert relations._k_subtype(123, 123, 2) == enlarged
    # Fewer centring translations in the subgroup do not decide the question:
    # an index larger than the centring ratio means the cell grows as well.
    assert relations._k_subtype(139, 123, 4) == enlarged
    assert relations._k_subtype(225, 139, 4) == enlarged
    # The published relations of Cmmm and Pmmm.
    cmmm = {(r['it_number'], r['index']): r['k_subtype'] for r in relations.maximal_subgroup_relation_details(65)}
    assert cmmm[(47, 2)] == loss
    assert cmmm[(65, 2)] == enlarged
    pmmm = {(r['it_number'], r['index']): r['k_subtype'] for r in relations.maximal_subgroup_relation_details(47)}
    assert pmmm[(47, 2)] == enlarged and pmmm[(25, 2)] is None
