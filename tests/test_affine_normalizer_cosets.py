from fractions import Fraction

from cctbx import sgtbx  # noqa: F401 - initialize native libraries before numpy

import numpy as np
import pytest

from data_generators.generate_affine_normalizer_cosets import (
    _DATA_DIR,
    _SIGNED_PERMS,
    _conjugation_check,
    _find_all_normalizer_elements,
    _frac_matmul,
    _frac_mod1,
    _fraction_matrix_inverse,
    _ops_by_rotation,
    _point_group_set,
    _pure_translation_kernel,
    _select_coset_representatives,
    _sg_ops_from_cctbx,
)
from data_generators.json_io import load_symmetry_basics


def test_frac_mod1_wraps_negative_integers_to_zero() -> None:
    assert _frac_mod1(Fraction(-2)) == 0
    assert _frac_mod1(Fraction(-1)) == 0
    assert _frac_mod1(Fraction(-3, 2)) == Fraction(1, 2)


def test_fraction_matrix_inverse_handles_nonsymmetric_matrix() -> None:
    matrix = tuple(tuple(Fraction(value) for value in row) for row in ((1, 0, 1), (1, 1, 0), (0, 1, 1)))
    inverse = _fraction_matrix_inverse(matrix)
    identity = _frac_matmul(matrix, inverse)
    assert identity == tuple(tuple(Fraction(int(row == column)) for column in range(3)) for row in range(3))


def test_p2_kernel_does_not_sample_continuous_translation_axis() -> None:
    """The free axis of P2 contributes no artificial denominator cosets."""
    identity = np.eye(3, dtype=int)
    twofold = np.diag([-1, 1, -1]).astype(int)
    zero = np.array([Fraction(0)] * 3)
    ops = [(identity, zero), (twofold, zero)]

    kernel = _pure_translation_kernel(ops, _ops_by_rotation(ops))

    # x and z have 1/2 torsion; y is continuous and must be represented once.
    assert len(kernel) == 4
    assert {translation[1] for translation in kernel} == {Fraction(0)}


@pytest.mark.parametrize(
    ("it_number", "expected_elements", "expected_cosets"),
    ((198, 96, 7), (199, 96, 3), (206, 96, 1)),
)
def test_signed_permutation_translation_solutions_include_quarter_gauge(
    it_number: int, expected_elements: int, expected_cosets: int
) -> None:
    """Cubic normalizer equations can introduce quarter translations."""
    basics = load_symmetry_basics(_DATA_DIR / "symmetry_basics.json.gz")
    hall_key = next(key for key, entry in basics.items() if entry.get("it_number") == it_number)
    ops = _sg_ops_from_cctbx(hall_key)
    point_group = _point_group_set(ops)
    by_rotation = _ops_by_rotation(ops)

    elements = _find_all_normalizer_elements(ops, point_group, by_rotation, _SIGNED_PERMS)
    representatives = _select_coset_representatives(elements, ops, by_rotation)

    assert len(elements) == expected_elements
    assert len(representatives) == expected_cosets
    quarter = np.array([Fraction(1, 4)] * 3)
    assert any(
        any(value.denominator == 4 for value in translation)
        and _conjugation_check(rotation, translation, ops, by_rotation)
        for rotation, translation in elements
    )
    assert any(_conjugation_check(rotation, quarter, ops, by_rotation) for rotation in _SIGNED_PERMS)
