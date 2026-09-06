"""Metric compatibility tests the entire tensor family in the correct basis."""

from fractions import Fraction

from cctbx import sgtbx

import numpy as np

from data_generators.generate_affine_normalizer_cosets import (
    _compatible_crystal_systems,
)


def test_monoclinic_cross_term():
    assert 'monoclinic' not in _compatible_crystal_systems(np.diag([-1, 1, 1]))
    assert 'monoclinic' in _compatible_crystal_systems(np.diag([-1, 1, -1]))


def test_actual_space_group_rotations_preserve_their_setting_metric():
    for symbol in sgtbx.space_group_symbol_iterator():
        info = sgtbx.space_group_info(symbol='Hall: ' + symbol.hall())
        change = info.change_of_basis_op_to_reference_setting().c().r()
        to_reference = tuple(tuple(Fraction(change.num()[3 * i + j], change.den()) for j in range(3)) for i in range(3))
        for op in info.group():
            assert op.r().den() == 1
            rotation = np.array(op.r().num()).reshape(3, 3)
            assert info.group().crystal_system().lower() in _compatible_crystal_systems(rotation, to_reference)
