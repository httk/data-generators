"""Build Hall-setting transforms to the IT reference Hall setting.

This module builds a Hall-keyed table with one exact change-of-basis transform per
stored Hall entry:

    {
      "<from_hall_entry>": {
        "it_number": <int>,
        "to_hall_entry": "<reference_hall_entry>",
        "index": 1,
        "transform_convention": "<identity|ita_axis_permutation|ita_origin_shift|...|cctbx>",
        "affine_transformation": {
          "matrix": [["<frac>", ...], ...],
          "vector": ["<frac>", ...]
        }
      }
    }

The matrix/shift convention matches the Bärnighausen generators:

    x_from_hall = P * x_to_ref_hall + p

The transform is the *conventional* setting transformation defined in
``setting_conventions``: the identity for the reference setting, the pure axis
permutation for orthorhombic axis settings, the ITA origin shift for origin
choice 1, and cctbx's change-of-basis operator otherwise.  The published
Wyckoff letters of ``symmetry_basics`` are transported through the same
transformation, so the letter of a position does not change when it is mapped
to the reference setting with the transform published here.  The rule that
was applied is recorded in ``transform_convention``.
"""

from __future__ import annotations

from fractions import Fraction

from data_generators.affine_transformation import wrap_basis_transform
from data_generators.setting_conventions import conventional_setting_transform


def _convert(obj):
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {key: _convert(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_convert(value) for value in obj]
    return obj


def _transform_record(from_hall_key: str, to_hall_key: str, setting_code: str | None = None) -> dict:
    transform = conventional_setting_transform(from_hall_key, setting_code)
    return {
        "hall_entry": from_hall_key,
        "it_number": transform.it_number,
        "to_hall_entry": to_hall_key,
        "index": 1,
        "transform_convention": transform.convention,
        "matrix": [list(row) for row in transform.matrix],
        "vector": list(transform.vector),
    }


def build_hall_to_it_std_transform(symmetry_basics: dict, std_to_hall: dict) -> dict:
    """Build the Hall-entry keyed transform table to the ITA reference Hall setting."""
    output = {}
    for from_hall_key, payload in symmetry_basics.items():
        it_number = int(payload["it_number"])
        to_hall_key = std_to_hall[str(it_number)]
        record = _transform_record(from_hall_key, to_hall_key)
        if record["it_number"] != it_number:
            raise ValueError(f"IT number mismatch for {from_hall_key!r}: {record['it_number']} vs {it_number}")
        if (from_hall_key == to_hall_key) != (record["transform_convention"] == "identity"):
            raise ValueError(f"Reference-setting flag and transform convention disagree for {from_hall_key!r}")
        output[from_hall_key] = _convert(wrap_basis_transform(record))
    return output


def _alias_setting_records(symmetry_basics: dict, std_to_hall: dict):
    for hall_key, payload in symmetry_basics.items():
        alias_codes = [str(v) for v in payload.get("setting_it_nc_aliases", [])]
        if not alias_codes:
            continue
        alias_hm_entries = [str(v) for v in payload.get("hm_entry_aliases", [])]
        if len(alias_codes) != len(alias_hm_entries):
            raise ValueError(f"Alias labels of {hall_key!r} do not pair up: {alias_codes!r} vs {alias_hm_entries!r}")
        to_hall_key = std_to_hall[str(int(payload["it_number"]))]
        for alias_n_c, alias_hm_entry in zip(alias_codes, alias_hm_entries):
            record = _transform_record(hall_key, to_hall_key, alias_n_c.split(":", 1)[1])
            yield alias_n_c, alias_hm_entry, _convert(wrap_basis_transform(record))


def build_alias_setting_transforms(symmetry_basics: dict, std_to_hall: dict) -> dict:
    """Alias labels and their conventional transforms, grouped by the Hall entry they share."""
    output: dict[str, list] = {}
    for setting_code, hm_entry, record in _alias_setting_records(symmetry_basics, std_to_hall):
        output.setdefault(record["hall_entry"], []).append(
            {
                "setting_it_nc": setting_code,
                "hm_entry": hm_entry,
                "transform_convention": record["transform_convention"],
                "affine_transformation": record["affine_transformation"],
            }
        )
    return output


def build_hm_entry_to_it_std_transform(symmetry_basics: dict, std_to_hall: dict) -> dict:
    """Full setting transform for each H-M label, including the three SG 68 aliases."""
    primary = build_hall_to_it_std_transform(symmetry_basics, std_to_hall)
    output = {symmetry_basics[hall]["hm_entry"]: record for hall, record in primary.items()}
    for _, hm_entry, record in _alias_setting_records(symmetry_basics, std_to_hall):
        output[hm_entry] = record
    return output
