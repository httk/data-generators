from fractions import Fraction

from cctbx import sgtbx  # noqa: F401 - initialize native libraries before numpy

import numpy as np
import pytest

from data_generators.generate_affine_normalizer_cosets import (
    _DATA_DIR,
    _SIGNED_PERMS,
    _compute_cosets_for_hall,
    _conjugation_check,
    _coset_key_function,
    _find_all_normalizer_elements,
    _frac_matmul,
    _frac_mod1,
    _fraction_matrix_inverse,
    _ops_by_rotation,
    _point_group_set,
    _pure_translation_kernel,
    _select_coset_representatives,
    _sg_ops_from_cctbx,
    _transport_cosets_to_hall,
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


def _listed(row, key="affine_normalizer_cosets"):
    return [record["affine_transformation"] for record in row[key]]


def _as_ops(row, key="affine_normalizer_cosets"):
    ops = []
    for record in _listed(row, key):
        rotation = np.array([[int(value) for value in line] for line in record["matrix"]], dtype=int)
        translation = np.array([Fraction(value) for value in record["vector"]])
        ops.append((rotation, translation))
    return ops


def test_coset_key_ignores_continuous_and_lattice_translations() -> None:
    ops = _sg_ops_from_cctbx("P_2yb")
    key = _coset_key_function(ops, _ops_by_rotation(ops))
    identity = np.eye(3, dtype=int)
    zero = (Fraction(0), Fraction(0), Fraction(0))
    # b is the continuous direction of P 1 21 1; a/2 is a genuine normalizer translation.
    assert key(identity, (Fraction(0), Fraction(3, 7), Fraction(0))) == key(identity, zero)
    assert key(identity, (Fraction(1), Fraction(0), Fraction(2))) == key(identity, zero)
    assert key(identity, (Fraction(1, 2), Fraction(0), Fraction(0))) != key(identity, zero)


def test_screw_axis_along_polar_direction_adds_no_cosets() -> None:
    """P 1 21 1 must list what P 1 2 1 lists: the pure twofold is the screw times a shift along b."""
    p2 = _compute_cosets_for_hall("P_2y", {})
    p21 = _compute_cosets_for_hall("P_2yb", {})
    assert p2["n_cosets"] == p21["n_cosets"] == 31
    assert p2["n_orthogonal_cosets"] == p21["n_orthogonal_cosets"] == 31
    assert len(p21["affine_normalizer_cosets"]) == p21["n_cosets"]
    assert "-x,y,-z" not in {record["xyz"] for record in _listed(p21)}
    assert {tuple(record["compatible_systems"]) for record in p21["affine_normalizer_cosets"]} == {
        tuple(record["compatible_systems"]) for record in p2["affine_normalizer_cosets"]
    }


def test_p41_lists_three_cosets() -> None:
    row = _compute_cosets_for_hall("P_4w", {})
    assert row["n_cosets"] == row["n_orthogonal_cosets"] == 3
    # None of the pure point operations of 4 may appear: each is a screw operation times a shift along c.
    assert not {"-x,-y,z", "-y,x,z", "y,-x,z"} & {record["xyz"] for record in _listed(row)}


def test_listed_cosets_are_inequivalent_modulo_group_and_continuous_shifts() -> None:
    for hall in ("P_2yb", "P_4w", "P_31", "I_4bw"):
        ops = _sg_ops_from_cctbx(hall)
        by_rotation = _ops_by_rotation(ops)
        key = _coset_key_function(ops, by_rotation)
        row = _compute_cosets_for_hall(hall, {})
        seen = {key(rotation, translation) for rotation, translation in ops}
        for rotation, translation in _as_ops(row):
            assert _conjugation_check(rotation, translation, ops, by_rotation)
            coset = {
                key(rotation @ group_rotation, [a + b for a, b in zip(rotation @ group_translation, translation)])
                for group_rotation, group_translation in ops
            }
            assert not coset & seen
            seen |= coset


def test_non_reference_setting_lists_conjugates_of_reference_cosets() -> None:
    """P 1 21/n 1 must have the 15 cosets of P 1 21/c 1, including linear parts with entries of 2."""
    reference = _compute_cosets_for_hall("-P_2ybc", {})
    transported = _transport_cosets_to_hall(reference, "-P_2yn", {})
    assert reference["n_cosets"] == transported["n_cosets"] == 15
    assert transported["hall_entry"] == "-P_2yn"
    ops = _sg_ops_from_cctbx("-P_2yn")
    by_rotation = _ops_by_rotation(ops)
    key = _coset_key_function(ops, by_rotation)
    seen = {key(rotation, translation) for rotation, translation in ops}
    for rotation, translation in _as_ops(transported):
        assert _conjugation_check(rotation, translation, ops, by_rotation)
        coset = {
            key(rotation @ group_rotation, [a + b for a, b in zip(rotation @ group_translation, translation)])
            for group_rotation, group_translation in ops
        }
        assert not coset & seen
        seen |= coset
    assert any(abs(int(value)) == 2 for record in _listed(transported) for line in record["matrix"] for value in line)
    assert sorted(tuple(record["compatible_systems"]) for record in transported["affine_normalizer_cosets"]) == sorted(
        tuple(record["compatible_systems"]) for record in reference["affine_normalizer_cosets"]
    )
    # A fresh search bounded to entries {-1, 0, 1} in the P 1 21/n 1 basis finds fewer cosets.
    assert _compute_cosets_for_hall("-P_2yn", {})["n_cosets"] < 15


def test_transport_uses_the_published_setting_transform() -> None:
    """I 41/a m d origin choice 1: the published transform is the ITA origin shift, not cctbx's operator."""
    from data_generators.generate_affine_normalizer_cosets import (
        _reference_change_of_basis,
    )
    from data_generators.setting_conventions import conventional_setting_transform

    hall, reference_hall = "I_4bw_2bw_-1bw", "-I_4bd_2"
    matrix, vector = _reference_change_of_basis(hall, reference_hall)
    published = conventional_setting_transform(hall)
    assert published.convention == "ita_origin_shift"
    # x_setting = P x_reference + p  <=>  x_reference = P^-1 x_setting - P^-1 p.
    assert matrix == tuple(tuple(Fraction(int(i == j)) for j in range(3)) for i in range(3))
    assert tuple(value % 1 for value in vector) == tuple((-value) % 1 for value in published.vector)
    cctbx_shift = (
        sgtbx.space_group_info(symbol="Hall: I 4bw 2bw -1bw").change_of_basis_op_to_reference_setting().c().t()
    )
    assert tuple(Fraction(int(n), int(cctbx_shift.den())) % 1 for n in cctbx_shift.num()) != tuple(
        value % 1 for value in vector
    )
    reference = _compute_cosets_for_hall(reference_hall, {})
    transported = _transport_cosets_to_hall(reference, hall, {})
    ops = _sg_ops_from_cctbx(hall)
    by_rotation = _ops_by_rotation(ops)
    assert len(transported["affine_normalizer_cosets"]) == len(reference["affine_normalizer_cosets"])
    for rotation, translation in _as_ops(transported):
        assert _conjugation_check(rotation, translation, ops, by_rotation)
    with pytest.raises(ValueError):
        _reference_change_of_basis(hall, hall)


def test_transport_to_reference_setting_is_identity() -> None:
    reference = _compute_cosets_for_hall("-P_2ybc", {})
    assert _transport_cosets_to_hall(reference, "-P_2ybc", {})["affine_normalizer_cosets"] == (
        reference["affine_normalizer_cosets"]
    )


def test_settings_of_one_type_have_equal_coset_counts() -> None:
    reference = _compute_cosets_for_hall("I_2_-2a", {})  # I m a 2, IT 46
    counts = {
        _transport_cosets_to_hall(reference, hall, {})["n_cosets"]
        for hall in ("I_2_-2a", "I_-2c_2", "I_-2a_-2a", "I_2_-2b", "I_-2c_-2c", "I_-2b_2")
    }
    assert counts == {reference["n_cosets"]}


def test_metric_family_isometries_stay_within_the_entry_bound() -> None:
    """No unimodular matrix with an entry of magnitude 2 preserves a reference metric family.

    Together with the fact that such isometries form finite groups of signed
    permutations or hexagonal-holohedry matrices, this is why the entry bound
    of the search removes nothing from the metric-filtered table.
    """
    from data_generators.generate_affine_normalizer_cosets import (
        _build_bounded_unimodular_matrices,
        _compatible_crystal_systems,
    )

    grid = np.array(np.meshgrid(*[np.arange(-2, 3)] * 9, indexing="ij"), dtype=np.int8).reshape(9, -1).T
    grid = grid[np.abs(grid).max(axis=1) == 2].astype(np.int64).reshape(-1, 3, 3)
    grid = grid[np.abs(np.round(np.linalg.det(grid))) == 1]
    cubic = np.einsum("nki,nkj->nij", grid, grid)
    assert not (cubic == np.eye(3, dtype=np.int64)).all(axis=(1, 2)).any()
    hexagonal_metric = np.array([[2, -1, 0], [-1, 2, 0], [0, 0, 0]], dtype=np.int64)
    axial = np.zeros((3, 3), dtype=np.int64)
    axial[2, 2] = 1
    preserved = np.ones(len(grid), dtype=bool)
    for metric in (hexagonal_metric, axial):
        preserved &= (np.einsum("nki,kl,nlj->nij", grid, metric, grid) == metric).all(axis=(1, 2))
    assert not preserved.any()
    # Within the bound, the compatible matrices are exactly 48 signed permutations plus the hexagonal holohedry.
    compatible = [R for R in _build_bounded_unimodular_matrices(1) if _compatible_crystal_systems(R)]
    assert len(compatible) == 64
