"""Generate the H-M-entry-keyed copy of ``symmetry_basics``.

``symmetry_basics`` has one space-group record per Hall setting (527).  This
dataset has one record per Hermann-Mauguin entry label of ITB A1.4.2.7 (530),
so that it can be indexed by ``hm_entry`` like ``transformations_hm_entry``.
It is derived from ``symmetry_basics`` and holds the same point-group records.

Three space group 68 Hall settings (origin choice 1) carry two labels.  Their
symmetry operations, and with them almost every field, are the same under
both labels; the record of the primary label (the label of the Hall record)
is the Hall record, and the record of the other label differs in the fields
that depend on the label:

- ``setting_it_nc``, ``it_coordinate_system_code``, ``setting_plaintext``,
  ``hm_entry`` and ``hm_entry_markup``;
- the Wyckoff letters, in ``wyckoff`` (which is put back in letter order) and
  ``wyckoff_sets``, taken from ``setting_alias_wyckoff_letters`` of the Hall
  record;
- ``setting_alias_wyckoff_letters`` itself, which in every record of this
  dataset lists the other labels of the record's Hall setting with the
  letters of the record (``letter``) and under the other label
  (``alias_letter``).

- the pre-e-glide symbols ``hm_short_old``, ``hm_full_old`` and
  ``hm_extended_old`` (and their ``_markup``), which are the label's own: the
  Hall record lists the alias label's in ``hm_*_old_aliases``.

``hm_entry_aliases``, ``setting_it_nc_aliases`` and the ``hm_*_old_aliases``
lists are dropped: every label has a record of its own.  The current
space-group symbols (short, full, extended) are those of the Hall setting and
are the same for both labels.

Output shape::

    {
      "data": {
        "spacegroups_per_hm_entry": [ { "hm_entry": ..., "hall_entry": ..., ... } ],
        "pointgroups": [ ... ]
      },
      "indicies": {
        "index_hm_entry_to_spacegroups_per_hm_entry": { ... },
        "index_setting_it_nc_to_spacegroups_per_hm_entry": { ... },
        "index_hall_entry_to_spacegroups_per_hm_entry": { ... },
        "index_it_number_to_std_spacegroups_per_hm_entry": { ... },
        "index_it_number_to_spglib_default_spacegroups_per_hm_entry": { ... }
      }
    }

``index_hall_entry_to_spacegroups_per_hm_entry`` points to the record of the
primary label, whose Wyckoff letters are those of the Hall record; data keyed
by Hall entry (for example the targets of Bärnighausen transforms) uses them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data_generators.generate_basics_hall import (
    _hm_entry_markup,
    _it_coordinate_system_code,
    _n_c_to_setting_plaintext,
)
from data_generators.json_io import (
    load_json_document,
    resolve_output_path,
    write_jsonld_collections,
)
from data_generators.setting_conventions import (
    conventional_setting_transform,
    wyckoff_letter_sort_key,
)

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"

_OLD_SYMBOL_KINDS = ("short", "full", "extended")
# The old symbol of a record's own label, and the list of the alias labels' old symbols on a Hall record.
_OLD_SYMBOL_FIELDS = tuple(f"hm_{kind}_old{suffix}" for kind in _OLD_SYMBOL_KINDS for suffix in ("", "_markup"))
_HALL_ONLY_FIELDS = (
    "hm_entry_aliases",
    "setting_it_nc_aliases",
    *(field.replace("_old", "_old_aliases", 1) for field in _OLD_SYMBOL_FIELDS),
)


def _setting_code(setting_it_nc: str) -> str:
    return setting_it_nc.split(":", 1)[1]


def _relabel_wyckoff(wyckoff: list[dict], letter_map: dict[str, str]) -> list[dict]:
    relabelled = [{**position, "letter": letter_map[position["letter"]]} for position in wyckoff]
    return sorted(relabelled, key=lambda position: wyckoff_letter_sort_key(position["letter"]), reverse=True)


def _relabel_wyckoff_sets(wyckoff_sets: list[list[str]], letter_map: dict[str, str]) -> list[list[str]]:
    # The order of generate_basics_hall.wyckoff_sets_for_sg: letters ascending
    # within a set, sets by their last letter descending.
    sets = [sorted((letter_map[letter] for letter in group), key=wyckoff_letter_sort_key) for group in wyckoff_sets]
    return sorted(sets, key=lambda group: wyckoff_letter_sort_key(group[-1]), reverse=True)


def label_records(record: dict) -> list[dict]:
    """Return the records of every H-M label of the Hall-setting ``record``, primary label first."""
    primary = {key: value for key, value in record.items() if key not in _HALL_ONLY_FIELDS}
    aliases = record.get("setting_alias_wyckoff_letters") or []
    if [alias["hm_entry"] for alias in aliases] != list(record.get("hm_entry_aliases") or []):
        raise ValueError(f"{record['hall_entry']}: setting_alias_wyckoff_letters do not match hm_entry_aliases")
    if [alias["setting_it_nc"] for alias in aliases] != list(record.get("setting_it_nc_aliases") or []):
        raise ValueError(f"{record['hall_entry']}: setting_alias_wyckoff_letters do not match setting_it_nc_aliases")
    if not aliases:
        return [primary]
    if len(aliases) != 1:
        raise ValueError(f"{record['hall_entry']}: more than two labels are not supported")
    (alias,) = aliases
    for field in _OLD_SYMBOL_FIELDS:
        alias_field = field.replace("_old", "_old_aliases", 1)
        if (field in record) != (alias_field in record) or (
            alias_field in record and (not isinstance(record[alias_field], list) or len(record[alias_field]) != 1)
        ):
            raise ValueError(
                f"{record['hall_entry']}: {alias_field} does not give the old symbol of {alias['hm_entry']!r}"
            )

    crystal_system = str(record["crystal_system"]).strip().lower()
    full_stack = 3 <= int(record["it_number"]) <= 74
    letter_map = {pair["letter"]: pair["alias_letter"] for pair in alias["letters"]}
    if sorted(letter_map) != sorted(position["letter"] for position in record["wyckoff"]):
        raise ValueError(f"{record['hall_entry']}: alias letters do not cover the Wyckoff positions")
    if sorted(letter_map.values()) != sorted(letter_map):
        raise ValueError(f"{record['hall_entry']}: alias letters are not a relabelling of the positions")
    primary_convention = conventional_setting_transform(
        record["hall_entry"], _setting_code(record["setting_it_nc"])
    ).convention
    back_to_primary = sorted(
        ({"letter": alias_letter, "alias_letter": letter} for letter, alias_letter in letter_map.items()),
        key=lambda pair: wyckoff_letter_sort_key(pair["letter"]),
        reverse=True,
    )

    other = {}
    for key, value in primary.items():
        if key == "setting_it_nc":
            value = alias["setting_it_nc"]
        elif key == "it_coordinate_system_code":
            value = _it_coordinate_system_code(alias["setting_it_nc"], crystal_system)
        elif key == "setting_plaintext":
            value = _n_c_to_setting_plaintext(alias["setting_it_nc"], crystal_system)
        elif key == "hm_entry":
            value = alias["hm_entry"]
        elif key == "hm_entry_markup":
            value = _hm_entry_markup(alias["hm_entry"], stack_fractions=full_stack)
        elif key in _OLD_SYMBOL_FIELDS:
            (value,) = record[key.replace("_old", "_old_aliases", 1)]
        elif key == "wyckoff":
            value = _relabel_wyckoff(value, letter_map)
        elif key == "wyckoff_sets":
            value = _relabel_wyckoff_sets(value, letter_map)
        elif key == "setting_alias_wyckoff_letters":
            value = [
                {
                    "setting_it_nc": record["setting_it_nc"],
                    "hm_entry": record["hm_entry"],
                    "transform_convention": primary_convention,
                    "letters": back_to_primary,
                }
            ]
        other[key] = value
    return [primary, other]


def build_collections(document: dict) -> dict:
    """Return the collections and indices of the dataset from the ``symmetry_basics`` document."""
    data = document["data"]
    indicies = document["indicies"]
    hall_records = data["spacegroups"]

    records: list[dict] = []
    primary_position: dict[str, int] = {}
    for hall_record in hall_records:
        primary_position[hall_record["hall_entry"]] = len(records)
        records.extend(label_records(hall_record))
    if len(records) != 530:
        raise RuntimeError(f"Expected 530 H-M entry records, got {len(records)}")

    def unique_index(field: str) -> dict[str, int]:
        index: dict[str, int] = {}
        for position, record in enumerate(records):
            key = str(record[field])
            if index.setdefault(key, position) != position:
                raise RuntimeError(f"{field} {key!r} names two records")
        return index

    def via_hall_entry(name: str) -> dict[str, int]:
        # An index of symmetry_basics that points to Hall records points here to
        # the record of the same Hall entry's primary label.
        return {key: primary_position[hall_records[position]["hall_entry"]] for key, position in indicies[name].items()}

    return {
        "spacegroups_per_hm_entry": records,
        "pointgroups": data["pointgroups"],
        "index_hm_entry_to_spacegroups_per_hm_entry": unique_index("hm_entry"),
        "index_setting_it_nc_to_spacegroups_per_hm_entry": unique_index("setting_it_nc"),
        "index_hall_entry_to_spacegroups_per_hm_entry": dict(primary_position),
        "index_it_number_to_std_spacegroups_per_hm_entry": via_hall_entry("index_it_number_to_std_spacegroups"),
        "index_it_number_to_spglib_default_spacegroups_per_hm_entry": via_hall_entry(
            "index_it_number_to_spglib_default_spacegroups"
        ),
    }


def _parse_args():
    parser = argparse.ArgumentParser(description="Generate symmetry_basics with one space-group record per H-M entry.")
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=f"Output path (default: {_DATA_DIR / 'symmetry_basics_hm_entry.json.gz'}, or .json with --pretty)",
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser.parse_args()


def main():
    args = _parse_args()
    print(f"Loading {args.symmetry_basics} ...", flush=True)
    collections = build_collections(load_json_document(args.symmetry_basics))
    out_path = resolve_output_path(args.output, str(_DATA_DIR / "symmetry_basics_hm_entry"), args.pretty)
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_collections(out_path, collections, pretty=args.pretty, ensure_ascii=False)
    print(f"Wrote {len(collections['spacegroups_per_hm_entry'])} H-M entry records", flush=True)


if __name__ == "__main__":
    main()
