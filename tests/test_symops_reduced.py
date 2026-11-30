"""Published operations use the representative with translations in [0, 1)."""

from fractions import Fraction

from cctbx import sgtbx

from data_generators.generate_basics_hall import (
    _extract_symops,
    _extract_symops_generators,
    _extract_symops_representative,
    _symop_set_key,
)
from data_generators.generate_transformations_hm_entry import (
    _euclidean_normalizer_payload,
)


def _affine(record):
    affine = record["affine_transformation"]
    matrix = tuple(tuple(int(value) for value in row) for row in affine["matrix"])
    return matrix, tuple(Fraction(value) for value in affine["vector"])


def _cctbx_affine(op):
    rotation = tuple(tuple(int(op.r().num()[3 * i + j]) for j in range(3)) for i in range(3))
    return rotation, tuple(Fraction(int(value), int(op.t().den())) for value in op.t().num())


def _assert_record_is_self_consistent(record, label):
    """xyz, matrix/vector and the screw/glide annotations describe one representative."""
    matrix, vector = _affine(record)
    assert all(0 <= component < 1 for component in vector), (label, record["affine_transformation"]["xyz"])
    op = sgtbx.rt_mx(record["affine_transformation"]["xyz"])
    assert _cctbx_affine(op) == (matrix, vector), label
    info = sgtbx.translation_part_info(op)
    assert record["screw_glide"] == [part.strip() for part in str(info.intrinsic_part()).split(",")], label
    assert record["origin_shift"] == [part.strip() for part in str(info.origin_shift()).split(",")], label


def test_space_group_operations_are_reduced_modulo_one_in_every_setting():
    n_settings_with_unreduced_cctbx_ops = 0
    for symbol in sgtbx.space_group_symbol_iterator():
        group = sgtbx.space_group(symbol)
        label = symbol.hall()
        expected = {(r, tuple(component % 1 for component in t)) for r, t in map(_cctbx_affine, group)}
        if any(not 0 <= component < 1 for op in group for component in _cctbx_affine(op)[1]):
            n_settings_with_unreduced_cctbx_ops += 1
        symops = _extract_symops(group)
        assert {_affine(record) for record in symops} == expected, label
        assert len(symops) == len(expected) == group.order_z(), label
        assert [r["affine_transformation"]["xyz"] for r in symops] == sorted(
            r["affine_transformation"]["xyz"] for r in symops
        ), label
        for record in symops:
            _assert_record_is_self_consistent(record, label)
        full = {r["affine_transformation"]["xyz"] for r in symops}
        for derived in (_extract_symops_representative(group), _extract_symops_generators(group)):
            for record in derived:
                assert record["affine_transformation"]["xyz"] in full, label
    # The reduction is not vacuous: cctbx lists unreduced representatives in many settings.
    assert n_settings_with_unreduced_cctbx_ops > 200


def test_reduction_does_not_change_the_operation_set_key():
    for hall in (" B -2xab", "-I 2xb", " P 4n 2 3 -1n"):
        group = sgtbx.space_group(hall)
        unreduced = [
            {"affine_transformation": {"matrix": [list(map(str, row)) for row in r], "vector": [str(v) for v in t]}}
            for r, t in map(_cctbx_affine, group)
        ]
        assert _symop_set_key(_extract_symops(group)) == _symop_set_key(unreduced), hall


def test_euclidean_normalizer_operations_are_reduced_modulo_one():
    for hall in (" P 1", "-P 1", "-I 2xb", " I 4bw", " P 2ac 2ab 3", "-P 4 2 3"):
        info = sgtbx.space_group_info(group=sgtbx.space_group(hall))
        payload = _euclidean_normalizer_payload(info)
        for key in ("symops", "symops_mod_centering"):
            for record in payload[key]:
                _assert_record_is_self_consistent(record, (hall, key))
        assert len({_affine(record) for record in payload["symops"]}) == payload["n_symops"], hall
