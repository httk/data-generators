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
    work = generator._ordered_pair_work({'2': [{'it_number': 1, 'index': 2}]}, set())
    monkeypatch.setattr(generator, 'baernighausen_step', lambda *_, **__: [{'index': 2}, {'index': 4}])
    assert generator._process_from_it(work[0]) == (2, {'1': [{'index': 2}]})
