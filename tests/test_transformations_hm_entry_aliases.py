"""The rows of alias H-M labels carry the Wyckoff letters of their own label."""

# cctbx must be imported before numpy; the generator module imports both.
# ruff: noqa: I001
from cctbx import sgtbx  # noqa: F401

import pytest

from data_generators.generate_transformations_hm_entry import (
    alias_letter_map,
    relabel_alias_wyckoff_letters,
)

ENTRY = {
    "hm_entry": "C c c a:1",
    "setting_alias_wyckoff_letters": [
        {
            "hm_entry": "C c c b:1",
            "letters": [
                {"letter": "a", "alias_letter": "a"},
                {"letter": "c", "alias_letter": "d"},
                {"letter": "d", "alias_letter": "c"},
            ],
        }
    ],
}


def _split(letter, xyz):
    return {"letter": letter, "xyz": xyz, "affine": []}


def _row():
    return {
        "hm_entry": "C c c b:1",
        "isomorphic_subgroups": {
            "items": [
                {
                    "index": 3,
                    "wyckoff_splitting": [
                        {
                            "parent": "a",
                            "splits": [_split("a", "0,0,0"), _split("c", "1/3,0,0"), _split("d", "2/3,0,0")],
                        },
                        {"parent": "c", "splits": [_split("c", "1"), _split("c", "2"), _split("d", "3")]},
                        {"parent": "d", "splits": [_split("d", "4")]},
                    ],
                }
            ]
        },
        "baernighausen": [
            {
                "target_hall_entry": "p_1",
                "transforms": [
                    {
                        "index": 2,
                        "wyckoff_splitting": [
                            {"parent": "c", "splits": [_split("c", "5"), _split("d", "6")]},
                            {"parent": "d", "splits": [_split("a", "7")]},
                        ],
                    }
                ],
            }
        ],
    }


def test_the_primary_label_keeps_its_letters_and_an_unknown_alias_fails():
    assert alias_letter_map(ENTRY, "C c c a:1") is None
    assert alias_letter_map(ENTRY, "C c c b:1") == {"a": "a", "c": "d", "d": "c"}
    with pytest.raises(KeyError):
        alias_letter_map(ENTRY, "C c c e:1")


def test_isomorphic_subgroups_relabel_parent_and_child_letters():
    row = relabel_alias_wyckoff_letters(_row(), alias_letter_map(ENTRY, "C c c b:1"))
    splitting = row["isomorphic_subgroups"]["items"][0]["wyckoff_splitting"]
    assert [record["parent"] for record in splitting] == ["a", "c", "d"]
    as_pairs = {
        record["parent"]: [(split["letter"], split["xyz"]) for split in record["splits"]] for record in splitting
    }
    assert as_pairs == {
        "a": [("a", "0,0,0"), ("c", "2/3,0,0"), ("d", "1/3,0,0")],
        "c": [("c", "4")],
        "d": [("c", "3"), ("d", "1"), ("d", "2")],
    }


def test_baernighausen_relabels_only_the_parent_letters():
    row = relabel_alias_wyckoff_letters(_row(), alias_letter_map(ENTRY, "C c c b:1"))
    splitting = row["baernighausen"][0]["transforms"][0]["wyckoff_splitting"]
    assert [(record["parent"], [split["letter"] for split in record["splits"]]) for record in splitting] == [
        ("c", ["a"]),
        ("d", ["c", "d"]),
    ]
    # The input row is not modified.
    assert _row()["baernighausen"][0]["transforms"][0]["wyckoff_splitting"][0]["parent"] == "c"
