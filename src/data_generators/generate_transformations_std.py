"""Generate aggregated standard-setting transformation data.

Output: transformations_std.json(.gz)

Output shape:

    {
      "data": {
        "transformations_per_it_number": [
          {
            "it_number": 1,
            "baernighausen": [ ... ],
            "backward_lift_criteria": [ ... ],
            "isomorphic_subgroups": { ... },
            "same_space_group_affine_images_std": { ... },
            "continuous_normalizer": { ... },
            "orthogonal_affine_normalizer": { ... },
            "affine_normalizer": { ... }
          }
        ]
      },
      "indicies": {
        "index_it_number_to_transformations_per_it_number": { ... }
      }
    }
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data_generators.affine_transformation import (
    normalize_affine_tree,
    target_transform_groups,
)
from data_generators.json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    std_to_hall_from_symmetry_basics,
    write_jsonld_collections,
)
from data_generators.same_space_group_affine_images_std import (
    build_same_space_group_affine_images_std,
)


def _transformations_by_hall(transformations_hm_entry: dict) -> dict:
    per_hm_entry = transformations_hm_entry.get("transformations_per_hm_entry")
    if isinstance(per_hm_entry, dict):
        out: dict[str, dict] = {}
        for row in per_hm_entry.values():
            if isinstance(row, dict) and "hall_entry" in row:
                out.setdefault(str(row["hall_entry"]), row)
        return out

    required = {
        "euclidean_normalizer",
        "hall_to_it_std_transform",
        "orthogonal_affine_normalizer",
        "affine_normalizer",
        "continuous_normalizer",
        "isomorphic_subgroups",
        "baernighausen",
    }
    if not required.issubset(transformations_hm_entry):
        raise KeyError("transformations_hm_entry.json.gz has no transformations_per_hm_entry")
    hall_keys = set()
    for section in required:
        hall_keys.update(transformations_hm_entry[section])
    return {
        hall: {section: transformations_hm_entry[section].get(hall, {}) for section in required}
        for hall in sorted(hall_keys)
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description=("Aggregate standard-setting transformation datasets into " "transformations_std.json.gz.")
    )
    parser.add_argument(
        "--baernighausen-std",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/baernighausen_std.json.gz",
        help="Path to baernighausen_std.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--backward-lift-criteria-std",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/backward_lift_criteria_std.json.gz",
        help=("Path to backward_lift_criteria_std.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--isomorphic-subgroups-std",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/isomorphic_subgroups_std.json.gz",
        help=("Path to isomorphic_subgroups_std.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--continuous-euclidean-normalizer-std",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/continuous_euclidean_normalizer_std.json.gz",
        help=("Path to continuous_euclidean_normalizer_std.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--transformations-hm-entry",
        dest="transformations_hm_entry",
        type=Path,
        default=Path("transformations_hm_entry.json.gz"),
        help="Path to transformations_hm_entry.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=Path("symmetry_basics.json.gz"),
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("Output path (default: transformations_std.json.gz, " "or .json with --pretty)"),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def _ordered_ita_keys(keys):
    return sorted(keys, key=lambda k: int(k))


def main():
    args = _parse_args()

    print(f"Loading {args.baernighausen_std} ...", flush=True)
    baernighausen_std = load_json(args.baernighausen_std)
    print(f"Loading {args.backward_lift_criteria_std} ...", flush=True)
    backward_lift_std = load_json(args.backward_lift_criteria_std)
    print(f"Loading {args.isomorphic_subgroups_std} ...", flush=True)
    isomorphic_subgroups_std = load_json(args.isomorphic_subgroups_std)
    print(f"Loading {args.continuous_euclidean_normalizer_std} ...", flush=True)
    continuous_std = load_json(args.continuous_euclidean_normalizer_std)
    print(f"Loading {args.transformations_hm_entry} ...", flush=True)
    transformations_hm_entry = load_json(args.transformations_hm_entry)
    print(f"Loading {args.symmetry_basics} ...", flush=True)
    symmetry_basics = load_symmetry_basics(args.symmetry_basics)
    std_to_hall = std_to_hall_from_symmetry_basics(symmetry_basics)

    per_hall = _transformations_by_hall(transformations_hm_entry)
    hall_orthogonal_affine = {hall: payload["orthogonal_affine_normalizer"] for hall, payload in per_hall.items()}
    hall_affine = {hall: payload["affine_normalizer"] for hall, payload in per_hall.items()}
    same_space_group_affine_images_std = build_same_space_group_affine_images_std(
        transformations_hm_entry,
        isomorphic_subgroups_std,
        std_to_hall,
    )

    all_it = set()
    all_it.update(str(k) for k in baernighausen_std)
    all_it.update(str(k) for k in backward_lift_std)
    all_it.update(str(k) for k in isomorphic_subgroups_std)
    all_it.update(str(k) for k in continuous_std)
    all_it.update(str(k) for k in std_to_hall)

    ordered_itas = _ordered_ita_keys(all_it)

    transformations_per_it_number = []
    missing_hall = []
    for ita in ordered_itas:
        hall = std_to_hall.get(ita)
        if hall is None or hall not in hall_orthogonal_affine or hall not in hall_affine:
            orthogonal_affine = {}
            affine = {}
            missing_hall.append((ita, hall))
        else:
            orthogonal_affine = hall_orthogonal_affine[hall]
            affine = hall_affine[hall]
        transformations_per_it_number.append(
            {
                "it_number": int(ita),
                "baernighausen": target_transform_groups(
                    baernighausen_std.get(ita, {}),
                    "target_it_number",
                ),
                "backward_lift_criteria": target_transform_groups(
                    backward_lift_std.get(ita, {}),
                    "target_it_number",
                ),
                "isomorphic_subgroups": normalize_affine_tree(isomorphic_subgroups_std.get(ita, {})),
                "same_space_group_affine_images_std": normalize_affine_tree(
                    same_space_group_affine_images_std.get(ita, {})
                ),
                "continuous_normalizer": continuous_std.get(ita, {}),
                "orthogonal_affine_normalizer": orthogonal_affine,
                "affine_normalizer": affine,
            }
        )

    if missing_hall:
        print(
            f"Warning: missing affine_normalizer mapping for {len(missing_hall)} ITA entries",
            flush=True,
        )

    out_path = resolve_output_path(args.output, "transformations_std", args.pretty)
    print(f"Writing {out_path} ...", flush=True)
    index_it_number_to_transformations_per_it_number = {
        str(row["it_number"]): index for index, row in enumerate(transformations_per_it_number)
    }
    write_jsonld_collections(
        out_path,
        {
            "transformations_per_it_number": transformations_per_it_number,
            "index_it_number_to_transformations_per_it_number": (index_it_number_to_transformations_per_it_number),
        },
        pretty=args.pretty,
        ensure_ascii=False,
        description=(
            "IT-number keyed standard-setting transformation records. This is a composed dataset derived from the "
            "canonical standard-setting concern datasets, normalizer projections, and same-space-group "
            "affine-image relationships."
        ),
    )
    print(f"Wrote {out_path} ({len(ordered_itas)} IT entries)", flush=True)


if __name__ == "__main__":
    main()
