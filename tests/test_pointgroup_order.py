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
