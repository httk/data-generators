"""Composed normalizer sections against the canonical cosets and known normalizers."""

from fractions import Fraction

from cctbx import sgtbx

import pytest

from data_generators import generate_affine_normalizer_cosets as canonical
from data_generators.euclidean_normalizer import euclidean_normalizer_group
from data_generators.generate_transformations_hm_entry import (
    _euclidean_normalizer_payload,
    _extract_for_hall,
)
from data_generators.same_space_group_affine_images_std import (
    _build_affine_images_for_ita,
)


def _translations(payload):
    return {tuple(Fraction(v) for v in vector) for vector in payload["normalizer_translations"]}


@pytest.mark.parametrize("hall", ["-P_1", "P_2yb", "-P_2ybc", "P_4w"])
def test_composed_sections_copy_the_canonical_cosets(hall):
    row = canonical._compute_cosets_for_hall(hall, {})
    euclidean, orthogonal, affine, _ = _extract_for_hall(hall, row)
    for payload, key in [(orthogonal, "orthogonal_affine_normalizer_cosets"), (affine, "affine_normalizer_cosets")]:
        assert [{k: v for k, v in op.items() if k != "operation_kind"} for op in payload["symops"]] == row[key]
        # n_symops counts the list; the pre-filter number is reported under an explicit name.
        assert payload["n_symops"] == len(row[key])
        n_distinct = row["n_distinct_cosets" if key == "affine_normalizer_cosets" else "n_distinct_orthogonal_cosets"]
        assert payload["n_distinct_cosets"] == n_distinct == len({op["coset_id"] for op in payload["symops"]})
        before = row["candidate_sets"][key]["n_coset_representatives_before_metric_filter"]
        assert payload["n_coset_representatives_before_metric_filter"] == before
        assert payload["n_coset_representatives"] == before
        assert before >= payload["n_distinct_cosets"]
    # The Euclidean section is G plus exactly the is_orthogonal cosets of the canonical table
    # (cosets, not records: a coset can be listed with several metric witnesses).
    orthogonal_cosets = {
        op["coset_id"] for op in row["affine_normalizer_cosets"] if op["affine_transformation"]["is_orthogonal"]
    }
    assert euclidean["index_in_normalizer"] == len(orthogonal_cosets) + 1


def test_euclidean_section_of_p_minus_1_has_all_half_shifts():
    payload = _euclidean_normalizer_payload(sgtbx.space_group_info("P -1"))
    assert payload["index_in_normalizer"] == 8
    assert payload["n_symops"] == 16
    assert payload["n_space_group_centering_translations"] == 1
    half = (Fraction(0), Fraction(1, 2))
    assert _translations(payload) == {(a, b, c) for a in half for b in half for c in half}


def test_euclidean_section_of_p21_c_is_not_the_group_itself():
    payload = _euclidean_normalizer_payload(sgtbx.space_group_info("P 1 21/c 1"))
    assert payload["index_in_normalizer"] == 8
    assert payload["n_symops"] == 32


def test_euclidean_section_of_pm3m_contains_body_centre_shift():
    payload = _euclidean_normalizer_payload(sgtbx.space_group_info("P m -3 m"))
    assert payload["index_in_normalizer"] == 2
    assert _translations(payload) == {(Fraction(0),) * 3, (Fraction(1, 2),) * 3}
    assert payload["n_symops"] == 96
    assert len(payload["symops_mod_centering"]) == 96


def test_euclidean_section_is_reduced_modulo_continuous_translations():
    """I 41: centring 1/2,1/2,1/2 plus the continuous c shift must not create 1/2,1/2,0 or 0,0,1/2."""
    payload = _euclidean_normalizer_payload(sgtbx.space_group_info("I 41"))
    assert payload["index_in_normalizer"] == 4
    assert _translations(payload) == {(Fraction(0),) * 3, (Fraction(1, 2),) * 3}
    assert payload["n_centering_translations"] == payload["n_space_group_centering_translations"] == 2
    assert payload["n_symops"] == 32
    assert len(payload["symops_mod_centering"]) == 16


def test_euclidean_section_counts_are_consistent():
    for symbol in ["P 21 3", "F d -3 m :2", "C 1 2/m 1", "R 3 :H", "P 61"]:
        info = sgtbx.space_group_info(symbol)
        payload = _euclidean_normalizer_payload(info)
        centring = info.group().n_ltr()
        assert payload["n_symops"] == len(payload["symops"])
        assert payload["n_symops"] == payload["index_in_normalizer"] * info.group().order_z()
        assert payload["n_symops"] == payload["n_centering_translations"] * payload["n_linear_parts"]
        assert len(payload["symops_mod_centering"]) * centring == payload["n_symops"]
        assert len({op["affine_transformation"]["xyz"] for op in payload["symops"]}) == payload["n_symops"]


def _images(symbol, items=()):
    info = sgtbx.space_group_info(symbol)
    euclidean = _euclidean_normalizer_payload(info)
    centring = [[str(Fraction(n, tr.den()) % 1) for n in tr.num()] for tr in info.group().ltr()]
    built = _build_affine_images_for_ita(1, "hall", {"hall": euclidean}, {"1": {"items": list(items)}}, centring)
    return euclidean, built["affine_images"]


def test_affine_images_include_normalizer_translations():
    _, images = _images("P m -3 m")
    vectors = {
        tuple(image["affine_transformation"]["vector"])
        for image in images
        if image["affine_transformation"]["matrix"] == [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]
    }
    assert vectors == {("0", "0", "0"), ("1/2", "1/2", "1/2")}


def test_affine_images_are_reduced_modulo_centring_translations():
    """F m -3 m: images differing by a face-centring translation are one image."""
    euclidean, images = _images("F m -3 m")
    assert euclidean["n_symops"] == 384
    # 384 normalizer operations, 4 centring translations of G: 96 distinct images.
    assert len(images) == 96
    keys = {
        (
            tuple(tuple(row) for row in image["affine_transformation"]["matrix"]),
            tuple(image["affine_transformation"]["vector"]),
        )
        for image in images
    }
    assert len(keys) == 96


def test_euclidean_fft_grid_factors_use_the_full_normalizer(monkeypatch):
    import data_generators.generate_basics_hall as basics

    for number in (2, 80, 143, 198, 221):
        sgi = sgtbx.space_group_info(number=number)
        gridding = sgtbx.structure_seminvariants(sgi.group()).gridding()
        expected = list(euclidean_normalizer_group(sgi).refine_gridding(gridding))
        assert basics.extract_sg_properties(sgi)['cctbx_fft_grid_factors']['euclidean'] == expected
        # The normalizer translations are the seminvariant shifts, whose gridding is applied
        # separately, so the point generators alone give the same factors: comparing values
        # cannot tell which group the caller used.
        point_generators_only = sgi.type().expand_addl_generators_of_euclidean_normalizer(True, True)
        assert list(point_generators_only.refine_gridding(gridding)) == expected

    # So check the caller itself: the published factors must be what the group returned by the
    # normalizer helper computes, and the helper must be asked for the group of this setting.
    class _MarkedGroup:
        def __init__(self, group):
            self._group = group

        def __getattr__(self, name):
            return getattr(self._group, name)

        def __iter__(self):
            return iter(self._group)

        def refine_gridding(self, gridding):
            return (101, 103, 107)

    requested = []

    def _marked_helper(info):
        requested.append(str(info))
        return _MarkedGroup(euclidean_normalizer_group(info))

    monkeypatch.setattr(basics, 'euclidean_normalizer_group', _marked_helper)
    sgi = sgtbx.space_group_info(number=221)
    factors = basics.extract_sg_properties(sgi)['cctbx_fft_grid_factors']
    assert factors['euclidean'] == [101, 103, 107]
    assert str(sgi) in requested
    assert factors['space_group'] != [101, 103, 107]
