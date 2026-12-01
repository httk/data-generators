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
    _coset_members,
    _find_all_normalizer_elements,
    _frac_matmul,
    _frac_mod1,
    _fraction_matrix_inverse,
    _metric_witnesses,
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
    assert p2["n_distinct_cosets"] == p21["n_distinct_cosets"] == 31
    assert p2["n_distinct_orthogonal_cosets"] == p21["n_distinct_orthogonal_cosets"] == 31
    assert len(p21["affine_normalizer_cosets"]) == p21["n_cosets"]
    assert "-x,y,-z" not in {record["xyz"] for record in _listed(p21)}
    assert {tuple(record["compatible_systems"]) for record in p21["affine_normalizer_cosets"]} == {
        tuple(record["compatible_systems"]) for record in p2["affine_normalizer_cosets"]
    }


def test_p41_lists_three_cosets() -> None:
    row = _compute_cosets_for_hall("P_4w", {})
    assert row["n_distinct_cosets"] == row["n_distinct_orthogonal_cosets"] == 3
    assert {record["coset_id"] for record in row["affine_normalizer_cosets"]} == {0, 1, 2}
    # None of the pure point operations of 4 may appear: each is a screw operation times a shift along c.
    assert not {"-x,-y,z", "-y,x,z", "y,-x,z"} & {record["xyz"] for record in _listed(row)}


def _coset_keys(key, rotation, translation, ops):
    return frozenset(
        key(rotation @ group_rotation, [a + b for a, b in zip(rotation @ group_translation, translation)])
        for group_rotation, group_translation in ops
    )


def _assert_coset_ids_identify_cosets(row, hall, list_key="affine_normalizer_cosets") -> dict:
    """Records normalize G, lie outside G*T_cont, and share a coset_id exactly when they are equivalent."""
    ops = _sg_ops_from_cctbx(hall)
    by_rotation = _ops_by_rotation(ops)
    key = _coset_key_function(ops, by_rotation)
    trivial = {key(rotation, translation) for rotation, translation in ops}
    by_id: dict = {}
    for record, (rotation, translation) in zip(row[list_key], _as_ops(row, list_key)):
        assert _conjugation_check(rotation, translation, ops, by_rotation)
        coset = _coset_keys(key, rotation, translation, ops)
        assert not coset & trivial
        assert by_id.setdefault(record["coset_id"], coset) == coset
    cosets = list(by_id.values())
    assert len(set(cosets)) == len(cosets)
    return by_id


def test_coset_ids_identify_cosets_modulo_group_and_continuous_shifts() -> None:
    for hall in ("P_2yb", "P_4w", "P_31", "I_4bw", "P_4", "P_3"):
        row = _compute_cosets_for_hall(hall, {})
        full = _assert_coset_ids_identify_cosets(row, hall)
        orthogonal = _assert_coset_ids_identify_cosets(row, hall, "orthogonal_affine_normalizer_cosets")
        assert len(full) == row["n_distinct_cosets"]
        assert len(orthogonal) == row["n_distinct_orthogonal_cosets"]
        assert row["n_cosets"] == len(row["affine_normalizer_cosets"])
        assert row["n_orthogonal_cosets"] == len(row["orthogonal_affine_normalizer_cosets"])
        # The two lists use the same identifier for the same coset, and both are ordered by it.
        assert all(full[coset_id] == coset for coset_id, coset in orthogonal.items())
        for list_key in ("affine_normalizer_cosets", "orthogonal_affine_normalizer_cosets"):
            ids = [record["coset_id"] for record in row[list_key]]
            assert ids == sorted(ids)
        assert sorted(full) == list(range(row["n_distinct_cosets"]))


_GRAM = {
    "cubic": [np.eye(3, dtype=int)],
    "tetragonal": [np.diag([1, 1, 0]), np.diag([0, 0, 1])],
    "hexagonal": [np.array([[2, -1, 0], [-1, 2, 0], [0, 0, 0]]), np.diag([0, 0, 1])],
}


def _preserves(record, family) -> bool:
    matrix = np.array([[int(value) for value in line] for line in record["affine_transformation"]["matrix"]])
    return all(np.array_equal(matrix.T @ gram @ matrix, gram) for gram in _GRAM[family])


def test_p3_lists_a_cubic_witness_for_every_coset_in_both_lists() -> None:
    """The translation x+1/3,y+2/3,z shares its coset with a threefold; the signed permutation must be listed."""
    row = _compute_cosets_for_hall("P_3", {})
    assert row["n_distinct_cosets"] == row["n_distinct_orthogonal_cosets"] == 23
    for list_key in ("affine_normalizer_cosets", "orthogonal_affine_normalizer_cosets"):
        cubic = {record["coset_id"] for record in row[list_key] if "cubic" in record["compatible_systems"]}
        assert cubic == set(range(23))
        for record in row[list_key]:
            assert _preserves(record, "cubic") == ("cubic" in record["compatible_systems"])
            assert _preserves(record, "hexagonal") == ("hexagonal" in record["compatible_systems"])
    assert "x+1/3,y+2/3,z" in {record["xyz"] for record in _listed(row)}


def test_every_advertised_family_is_preserved_by_the_stored_matrix() -> None:
    """P 4: tetragonal and hexagonal need different representatives of four cosets; no label may be borrowed."""
    row = _compute_cosets_for_hall("P_4", {})
    assert row["n_distinct_cosets"] == 7
    assert row["n_cosets"] > row["n_distinct_cosets"]
    # The identifier is the ordinal of the coset, repeated by its witnesses; it is not a list position.
    assert [record["coset_id"] for record in row["affine_normalizer_cosets"]] == [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 6]
    ops = _sg_ops_from_cctbx("P_4")
    point_group = [rotation for rotation, _translation in ops]
    by_id: dict = {}
    for record in row["affine_normalizer_cosets"]:
        for family in _GRAM:
            assert _preserves(record, family) == (family in record["compatible_systems"])
        by_id.setdefault(record["coset_id"], []).append(record)
    for witnesses in by_id.values():
        matrix = np.array([[int(value) for value in line] for line in witnesses[0]["affine_transformation"]["matrix"]])
        for family, grams in _GRAM.items():
            reachable = any(
                all(np.array_equal((matrix @ w).T @ gram @ (matrix @ w), gram) for gram in grams) for w in point_group
            )
            assert reachable == any(family in witness["compatible_systems"] for witness in witnesses)
        # is_orthogonal is a property of the coset.
        assert len({witness["affine_transformation"]["is_orthogonal"] for witness in witnesses}) == 1
        # A further witness is listed only for a family that no earlier witness advertises.
        seen: set = set()
        for witness in witnesses:
            assert set(witness["compatible_systems"]) - seen
            seen |= set(witness["compatible_systems"])


def test_witness_selection_prefers_the_searched_element_and_covers_every_family() -> None:
    identity = np.eye(3, dtype=int)
    fourfold = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    zero = np.array([Fraction(0)] * 3)
    ops = [(np.linalg.matrix_power(fourfold, power), zero) for power in range(4)]
    allowed = {tuple(int(v) for v in rotation.ravel()) for rotation in _SIGNED_PERMS}

    # Coset of the mirror x,y,-z of P 4: it also contains the inversion, which preserves all seven families.
    mirror = np.diag([1, 1, -1])
    members = _coset_members(mirror, zero, ops)
    assert len(members) == 4 and np.array_equal(members[0][0], mirror)
    (witness,) = _metric_witnesses(members, allowed)
    assert np.array_equal(witness[0], -identity) and len(witness[2]) == 7

    # Coset of the diagonal mirror -y,-x,z: it and y,x,z preserve the same four families (the searched
    # element wins the tie); the orthorhombic family needs the axial mirror, a second witness.
    diagonal = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]])
    first, second = _metric_witnesses(_coset_members(diagonal, zero, ops), allowed)
    assert np.array_equal(first[0], diagonal)
    assert set(first[2]) == {"tetragonal", "trigonal", "hexagonal", "cubic"}
    assert set(second[2]) == {"monoclinic", "orthorhombic", "tetragonal", "cubic"}
    assert np.array_equal(second[0], np.diag([1, -1, 1]))

    # A member outside the searched candidate set is not eligible.
    assert _metric_witnesses(members, {tuple(int(v) for v in identity.ravel())}) == []


def test_non_reference_setting_lists_conjugates_of_reference_cosets() -> None:
    """P 1 21/n 1 must have the 15 cosets of P 1 21/c 1, including linear parts with entries of 2."""
    reference = _compute_cosets_for_hall("-P_2ybc", {})
    transported = _transport_cosets_to_hall(reference, "-P_2yn", {})
    assert reference["n_distinct_cosets"] == transported["n_distinct_cosets"] == 15
    assert reference["n_cosets"] == transported["n_cosets"]
    assert transported["hall_entry"] == "-P_2yn"
    assert len(_assert_coset_ids_identify_cosets(transported, "-P_2yn")) == 15
    assert any(abs(int(value)) == 2 for record in _listed(transported) for line in record["matrix"] for value in line)
    # Record i of the setting is the conjugate of record i of the reference setting.
    assert [
        (record["coset_id"], record["compatible_systems"]) for record in transported["affine_normalizer_cosets"]
    ] == [(record["coset_id"], record["compatible_systems"]) for record in reference["affine_normalizer_cosets"]]
    # A fresh search bounded to entries {-1, 0, 1} in the P 1 21/n 1 basis finds fewer cosets.
    assert _compute_cosets_for_hall("-P_2yn", {})["n_distinct_cosets"] < 15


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
