"""Centring quotients retain the inversion half of a centrosymmetric group."""

from cctbx import sgtbx

from data_generators.generate_basics_hall import (
    _extract_symops_representative,
    extract_sg_properties,
)


def test_representatives_for_every_setting():
    for symbol in sgtbx.space_group_symbol_iterator():
        info = sgtbx.space_group_info(symbol='Hall: ' + symbol.hall())
        group = info.group()
        representatives = _extract_symops_representative(group)
        rotations = {tuple(tuple(row) for row in op['affine_transformation']['matrix']) for op in representatives}
        assert len(rotations) == len(representatives) == group.order_z() // group.n_ltr()
    assert extract_sg_properties(sgtbx.space_group_info(number=2))['n_pointgroup_symops'] == 2


def test_symops_representative_is_a_copy_of_symops_mod_centering():
    for number in (2, 5, 15, 69, 139, 167, 225, 230):
        properties = extract_sg_properties(sgtbx.space_group_info(number=number))
        assert properties['symops_representative'] == properties['symops_mod_centering'], number
        assert len(properties['symops_mod_centering']) == properties['n_pointgroup_symops'], number
        assert (
            len(properties['symops_mod_centering']) * len(properties['centering_translations'])
            == len(properties['symops'])
            == properties['n_symops']
        ), number
