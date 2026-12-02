"""symmetry_basics_hm_entry: one space-group record per H-M entry label, derived from symmetry_basics."""

import json

from cctbx import sgtbx

import pytest

from conftest import load_generated
from data_generators.generate_basics_hall import (
    _wyckoff_map_to_list,
    wyckoff_for_hall,
    wyckoff_sets_for_sg,
)
from data_generators.generate_symmetry_basics_hm_entry import (
    build_collections,
    label_records,
)
from data_generators.setting_conventions import wyckoff_letter_map

LABEL_FIELDS = {
    "setting_it_nc",
    "it_coordinate_system_code",
    "setting_plaintext",
    "hm_entry",
    "hm_entry_markup",
    "hm_short_old",
    "hm_short_old_markup",
    "hm_full_old",
    "hm_full_old_markup",
    "hm_extended_old",
    "hm_extended_old_markup",
    "wyckoff",
    "wyckoff_sets",
    "setting_alias_wyckoff_letters",
}


@pytest.fixture(scope="module")
def basics():
    return load_generated("data/symmetry_basics.json.gz")


@pytest.fixture(scope="module")
def collections(basics):
    return build_collections(basics)


def _json(value):
    return json.loads(json.dumps(value))


def test_one_record_per_label_and_the_indices(basics, collections):
    records = collections["spacegroups_per_hm_entry"]
    hall_records = basics["data"]["spacegroups"]
    labels = {label for record in hall_records for label in [record["hm_entry"], *record.get("hm_entry_aliases", [])]}
    assert len(records) == 530
    assert {record["hm_entry"] for record in records} == labels
    by_hm_entry = collections["index_hm_entry_to_spacegroups_per_hm_entry"]
    by_nc = collections["index_setting_it_nc_to_spacegroups_per_hm_entry"]
    assert sorted(by_hm_entry.values()) == sorted(by_nc.values()) == list(range(530))
    assert all(records[position]["hm_entry"] == key for key, position in by_hm_entry.items())
    assert all(records[position]["setting_it_nc"] == key for key, position in by_nc.items())
    # A Hall entry points to the record of its primary label, the label of the Hall record.
    by_hall = collections["index_hall_entry_to_spacegroups_per_hm_entry"]
    assert {records[by_hall[record["hall_entry"]]]["hm_entry"] for record in hall_records} == {
        record["hm_entry"] for record in hall_records
    }
    for name in ("index_it_number_to_std_spacegroups", "index_it_number_to_spglib_default_spacegroups"):
        moved = collections[f"{name}_per_hm_entry"]
        assert {key: records[position]["hall_entry"] for key, position in moved.items()} == {
            key: hall_records[position]["hall_entry"] for key, position in basics["indicies"][name].items()
        }
    assert collections["pointgroups"] == basics["data"]["pointgroups"]


HALL_ONLY_FIELDS = {
    "hm_entry_aliases",
    "setting_it_nc_aliases",
    *(f"hm_{kind}_old_aliases{suffix}" for kind in ("short", "full", "extended") for suffix in ("", "_markup")),
}


def test_primary_records_are_the_hall_records_without_the_label_alias_lists(basics, collections):
    records = collections["spacegroups_per_hm_entry"]
    by_hall = collections["index_hall_entry_to_spacegroups_per_hm_entry"]
    for hall_record in basics["data"]["spacegroups"]:
        primary = records[by_hall[hall_record["hall_entry"]]]
        assert primary == {k: v for k, v in hall_record.items() if k not in HALL_ONLY_FIELDS}
        if "hm_short_old" in primary:
            assert primary["hm_short_old"] == primary["hm_entry"].split(":", 1)[0].strip()


def test_alias_records_have_the_setting_fields_and_wyckoff_data_of_their_label(basics, collections):
    records = collections["spacegroups_per_hm_entry"]
    by_hall = collections["index_hall_entry_to_spacegroups_per_hm_entry"]
    aliases = [record for record in records if records[by_hall[record["hall_entry"]]] is not record]
    assert sorted(record["setting_it_nc"] for record in aliases) == ["68:1-cba", "68:1a-cb", "68:1ba-c"]
    for record in aliases:
        primary = records[by_hall[record["hall_entry"]]]
        differing = {key for key in primary if primary[key] != record[key]}
        assert differing <= LABEL_FIELDS
        assert {"setting_it_nc", "hm_entry", "wyckoff", "setting_alias_wyckoff_letters"} <= differing
        assert set(record) == set(primary)
        code = record["setting_it_nc"].split(":", 1)[1]
        hall = record["hall_entry"]
        sgi = sgtbx.space_group_info(symbol=f"Hall: {hall.replace('_', ' ')}")
        # The relabelled Wyckoff data are those generate_basics_hall computes for the label.
        assert primary["wyckoff"] == _json(_wyckoff_map_to_list(wyckoff_for_hall(hall, sgi)))
        assert record["wyckoff"] == _json(_wyckoff_map_to_list(wyckoff_for_hall(hall, sgi, code)))
        assert record["wyckoff_sets"] == wyckoff_sets_for_sg(sgi, letter_map=wyckoff_letter_map(hall, code))
        assert record["it_coordinate_system_code"] == code
        assert record["setting_plaintext"] == f"origin choice 1, {code[1:]}"
        assert record["hm_entry"] in primary_aliases(basics, hall)
        old_short = record["hm_entry"].split(":", 1)[0].strip()
        assert record["hm_short_old"] == old_short
        assert record["hm_extended_old"].splitlines()[0].strip() == old_short
        hall_record = next(item for item in basics["data"]["spacegroups"] if item["hall_entry"] == hall)
        for kind in ("short", "full", "extended"):
            for suffix in ("", "_markup"):
                assert [record[f"hm_{kind}_old{suffix}"]] == hall_record[f"hm_{kind}_old_aliases{suffix}"]
        (back,) = record["setting_alias_wyckoff_letters"]
        assert (back["setting_it_nc"], back["hm_entry"]) == (primary["setting_it_nc"], primary["hm_entry"])
        forward = {
            pair["letter"]: pair["alias_letter"] for pair in primary["setting_alias_wyckoff_letters"][0]["letters"]
        }
        assert {pair["alias_letter"]: pair["letter"] for pair in back["letters"]} == forward


def primary_aliases(basics, hall):
    (record,) = [record for record in basics["data"]["spacegroups"] if record["hall_entry"] == hall]
    return record.get("hm_entry_aliases", [])


def _shared_hall_record():
    """A minimal Hall record of C c c a:1 / C c c b:1 with the old symbols of both labels."""
    record = {
        "hall_entry": "c_2_2_-1ac",
        "it_number": 68,
        "crystal_system": "orthorhombic",
        "setting_it_nc": "68:1",
        "hm_entry": "C c c a:1",
        "hm_entry_aliases": ["C c c b:1"],
        "setting_it_nc_aliases": ["68:1ba-c"],
        "setting_alias_wyckoff_letters": [
            {
                "setting_it_nc": "68:1ba-c",
                "hm_entry": "C c c b:1",
                "transform_convention": "ita_origin_shift_and_axis_permutation",
                "letters": [
                    {"letter": "d", "alias_letter": "c"},
                    {"letter": "c", "alias_letter": "d"},
                    {"letter": "a", "alias_letter": "a"},
                ],
            }
        ],
        "wyckoff": [{"letter": "d"}, {"letter": "c"}, {"letter": "a"}],
    }
    for kind, own, other in (
        ("short", "C c c a", "C c c b"),
        ("full", "C 2/c 2/c 2/a", "C 2/c 2/c 2/b"),
        ("extended", "C c c a\n n n b", "C c c b\n n n a"),
    ):
        record[f"hm_{kind}_old"] = own
        record[f"hm_{kind}_old_markup"] = {"unicode": own}
        record[f"hm_{kind}_old_aliases"] = [other]
        record[f"hm_{kind}_old_aliases_markup"] = [{"unicode": other}]
    return record


def test_each_label_record_has_its_own_old_symbols():
    primary, alias = label_records(_shared_hall_record())
    assert (primary["hm_short_old"], alias["hm_short_old"]) == ("C c c a", "C c c b")
    assert (primary["hm_full_old"], alias["hm_full_old"]) == ("C 2/c 2/c 2/a", "C 2/c 2/c 2/b")
    assert alias["hm_extended_old"] == "C c c b\n n n a"
    assert alias["hm_extended_old_markup"] == {"unicode": "C c c b\n n n a"}
    for record in (primary, alias):
        assert not [key for key in record if "_old_aliases" in key or key.endswith("_entry_aliases")]


@pytest.mark.parametrize("field", ["hm_full_old_aliases", "hm_extended_old_aliases_markup"])
def test_a_shared_hall_record_without_the_alias_old_symbols_fails(field):
    record = _shared_hall_record()
    del record[field]
    with pytest.raises(ValueError):
        label_records(record)
