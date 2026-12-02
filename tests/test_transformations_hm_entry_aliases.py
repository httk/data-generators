"""Alias H-M rows transport transforms and Wyckoff splittings through their own setting."""

from fractions import Fraction

import pytest

from data_generators import baernighausen_hall as _bnh_mod
from data_generators.affine_transformation import (
    normalize_affine_tree,
    target_transform_groups,
)
from data_generators.baernighausen import baernighausen_step
from data_generators.baernighausen_hall import baernighausen_step_hall
from data_generators.generate_isomorphic_subgroups_hall import transport_items
from data_generators.generate_transformations_hm_entry import (
    _convert_fractions,
    alias_setting_code,
    transport_alias_hm_entry_row,
)

ENTRY = {
    "hm_entry": "C c c a:1",
    "hm_entry_aliases": ["C c c b:1"],
    "setting_it_nc": "68:1",
    "setting_it_nc_aliases": ["68:1ba-c"],
}

SG68_ALIAS_PAIRS = (
    ("c_2_2_-1ac", "C c c a:1", "C c c b:1", "1ba-c"),
    ("a_2_2_-1ab", "A b a a:1", "A c a a:1", "1-cba"),
    ("b_2_2_-1ab", "B b c b:1", "B b a b:1", "1a-cb"),
)


def _splitting_multiset(record: dict) -> dict[str, list[str]]:
    return {
        group["parent"]: sorted(split["letter"] for split in group["splits"]) for group in record["wyckoff_splitting"]
    }


def test_the_primary_label_returns_none_and_an_unknown_alias_fails():
    assert alias_setting_code(ENTRY, "C c c a:1") is None
    assert alias_setting_code(ENTRY, "C c c b:1") == "1ba-c"
    with pytest.raises(KeyError):
        alias_setting_code(ENTRY, "C c c e:1")
    with pytest.raises(ValueError):
        alias_setting_code({**ENTRY, "setting_it_nc_aliases": []}, "C c c b:1")


@pytest.mark.parametrize(("hall_key", "_primary_hm", "alias_hm", "alias_code"), SG68_ALIAS_PAIRS)
def test_alias_row_matches_direct_transport_from_standard_setting(hall_key, _primary_hm, alias_hm, alias_code):
    old_sg_data = _bnh_mod._SG_DATA
    _bnh_mod._SG_DATA = {
        hall_key: {"it_number": 68},
        "-c_2yc": {"it_number": 15},
        "-p_2a_2ac": {"it_number": 54},
    }
    try:
        # Index-1 and index-3 standard isomorphic subgroups of SG 68 (C c c e:2).
        std_iso = [
            (
                1,
                [
                    [Fraction(1), Fraction(0), Fraction(0)],
                    [Fraction(0), Fraction(1), Fraction(0)],
                    [Fraction(0), Fraction(0), Fraction(1)],
                ],
                [Fraction(0), Fraction(0), Fraction(0)],
                False,
            ),
            (
                3,
                [
                    [Fraction(3), Fraction(0), Fraction(0)],
                    [Fraction(0), Fraction(1), Fraction(0)],
                    [Fraction(0), Fraction(0), Fraction(1)],
                ],
                [Fraction(0), Fraction(0), Fraction(0)],
                True,
            ),
        ]
        primary_iso = normalize_affine_tree(transport_items(hall_key, std_iso))
        primary_bh = target_transform_groups(
            {
                target_hk: _convert_fractions(baernighausen_step_hall(hall_key, target_hk, indices={2}))
                for target_hk in ("-c_2yc", "-p_2a_2ac")
            },
            "target_hall_entry",
        )
        primary_row = {
            "hm_entry": alias_hm,
            "hall_entry": hall_key,
            "isomorphic_subgroups": primary_iso,
            "baernighausen": primary_bh,
        }

        alias_row = transport_alias_hm_entry_row(primary_row, hall_key, alias_code)

        direct_iso = normalize_affine_tree(transport_items(hall_key, std_iso, setting_code=alias_code))
        direct_bh = target_transform_groups(
            {
                target_hk: _convert_fractions(
                    baernighausen_step_hall(hall_key, target_hk, indices={2}, from_setting_code=alias_code)
                )
                for target_hk in ("-c_2yc", "-p_2a_2ac")
            },
            "target_hall_entry",
        )
        assert alias_row["isomorphic_subgroups"] == direct_iso
        assert alias_row["baernighausen"] == direct_bh

        # Standard SG 68 -> SG 15 has two conjugacy classes at index 2 with distinct Wyckoff splittings;
        # true alias transport changes P and preserves each conjugacy class's standard splitting multiset.
        std_15 = normalize_affine_tree(_convert_fractions(baernighausen_step(68, 15, indices=frozenset({2}))))
        alias_15 = next(g["transforms"] for g in alias_row["baernighausen"] if g["target_hall_entry"] == "-c_2yc")
        prim_15 = next(g["transforms"] for g in primary_row["baernighausen"] if g["target_hall_entry"] == "-c_2yc")
        assert len(alias_15) == len(std_15) == 2
        assert alias_15[0]["affine_transformation"]["matrix"] != prim_15[0]["affine_transformation"]["matrix"]
        for alias_rec, std_rec in zip(alias_15, std_15):
            assert alias_rec["conjugacy_class"] == std_rec["conjugacy_class"]
            assert _splitting_multiset(alias_rec) == _splitting_multiset(std_rec)

        # Input row is not mutated.
        assert primary_row["baernighausen"] == primary_bh
    finally:
        _bnh_mod._SG_DATA = old_sg_data
