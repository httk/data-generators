#!/usr/bin/env python3
"""Generate the canonical Hall-setting to IT-standard setting transforms."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_generators.hall_to_it_std_transform import (
    build_alias_setting_transforms,
    build_hall_to_it_std_transform,
)
from data_generators.json_io import (
    load_symmetry_basics,
    resolve_output_path,
    std_to_hall_from_symmetry_basics,
    write_jsonld_collections,
)

_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _ROOT / "data"


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path (default: " f"{_DATA_DIR / 'spacegroup_setting_transforms.json.gz'}, or .json with --pretty)"
        ),
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser.parse_args()


def main():
    args = _parse_args()
    print(f"Loading {args.symmetry_basics} ...", flush=True)
    symmetry_basics = load_symmetry_basics(args.symmetry_basics)
    std_to_hall = std_to_hall_from_symmetry_basics(symmetry_basics)
    print(f"Computing setting transforms for {len(symmetry_basics)} Hall entries ...", flush=True)
    transforms = build_hall_to_it_std_transform(symmetry_basics, std_to_hall)

    alias_transforms = build_alias_setting_transforms(symmetry_basics, std_to_hall)

    rows = []
    for hall_entry, spacegroup in symmetry_basics.items():
        transform = transforms[hall_entry]
        row = {
            "hall_entry": hall_entry,
            "hm_entry": spacegroup["hm_entry"],
            "it_number": transform["it_number"],
            "to_hall_entry": transform["to_hall_entry"],
            "index": transform["index"],
            "transform_convention": transform["transform_convention"],
            "affine_transformation": transform["affine_transformation"],
        }
        if hall_entry in alias_transforms:
            # Same operations under a second ITA setting label, with that
            # label's own conventional transform (see setting_conventions).
            row["aliases"] = alias_transforms[hall_entry]
        rows.append(row)

    out_path = resolve_output_path(
        args.output,
        str(_DATA_DIR / "spacegroup_setting_transforms"),
        args.pretty,
    )
    index_hall = {row["hall_entry"]: index for index, row in enumerate(rows)}
    # Alias H-M entries resolve to the row of the Hall setting they share.
    index_hm: dict[str, int] = {}
    for index, row in enumerate(rows):
        for hm_entry in [row["hm_entry"], *[alias["hm_entry"] for alias in row.get("aliases", [])]]:
            if index_hm.setdefault(hm_entry, index) != index:
                raise RuntimeError(f"Conflicting setting-transform index for hm_entry {hm_entry!r}")
    write_jsonld_collections(
        out_path,
        {
            "spacegroup_setting_transforms": rows,
            "index_hall_entry_to_spacegroup_setting_transforms": index_hall,
            "index_hm_entry_to_spacegroup_setting_transforms": index_hm,
        },
        pretty=args.pretty,
        ensure_ascii=False,
        dataset_types={"spacegroup_setting_transforms": "spacegroup_setting_transforms"},
    )
    print(f"Wrote {out_path} ({len(rows)} Hall entries)", flush=True)


if __name__ == "__main__":
    main()
