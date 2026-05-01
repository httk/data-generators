#!/usr/bin/env python3
"""Generate aggregated standard-setting transformation data.

Output: transformations_std.json(.gz)

Top-level collections (all keyed by IT number as string):
- baernighausen
- backward_lift_criteria
- isomorphic_subgroups
- same_space_group_affine_images_std
- continuous_normalizer
- orthogonal_affine_normalizer
- affine_normalizer
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
sys.path.insert(0, str(_ROOT))

from generators.same_space_group_affine_images_std import (
    build_same_space_group_affine_images_std,
)
from json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    std_to_hall_from_symmetry_basics,
    write_jsonld_collections,
)


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate standard-setting transformation datasets into "
            "transformations_std.json.gz."
        )
    )
    parser.add_argument(
        "--baernighausen-std",
        type=Path,
        default=Path("baernighausen_std.json.gz"),
        help="Path to baernighausen_std.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--backward-lift-criteria-std",
        type=Path,
        default=Path("backward_lift_criteria_std.json.gz"),
        help=(
            "Path to backward_lift_criteria_std.json.gz "
            "(falls back to .json if present)"
        ),
    )
    parser.add_argument(
        "--isomorphic-subgroups-std",
        type=Path,
        default=Path("isomorphic_subgroups_std.json.gz"),
        help=(
            "Path to isomorphic_subgroups_std.json.gz "
            "(falls back to .json if present)"
        ),
    )
    parser.add_argument(
        "--continuous-euclidean-normalizer-std",
        type=Path,
        default=Path("continuous_euclidean_normalizer_std.json.gz"),
        help=(
            "Path to continuous_euclidean_normalizer_std.json.gz "
            "(falls back to .json if present)"
        ),
    )
    parser.add_argument(
        "--transformations-hall",
        type=Path,
        default=Path("transformations_hall.json.gz"),
        help="Path to transformations_hall.json.gz (falls back to .json if present)",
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
        help=(
            "Output path (default: transformations_std.json.gz, "
            "or .json with --pretty)"
        ),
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
    print(f"Loading {args.transformations_hall} ...", flush=True)
    transformations_hall = load_json(args.transformations_hall)
    print(f"Loading {args.symmetry_basics} ...", flush=True)
    symmetry_basics = load_symmetry_basics(args.symmetry_basics)
    std_to_hall = std_to_hall_from_symmetry_basics(symmetry_basics)

    hall_orthogonal_affine = transformations_hall["orthogonal_affine_normalizer"]
    hall_affine = transformations_hall["affine_normalizer"]
    same_space_group_affine_images_std = build_same_space_group_affine_images_std(
        transformations_hall,
        isomorphic_subgroups_std,
        std_to_hall,
    )

    all_it = set()
    all_it.update(str(k) for k in baernighausen_std.keys())
    all_it.update(str(k) for k in backward_lift_std.keys())
    all_it.update(str(k) for k in isomorphic_subgroups_std.keys())
    all_it.update(str(k) for k in continuous_std.keys())
    all_it.update(str(k) for k in std_to_hall.keys())

    ordered_itas = _ordered_ita_keys(all_it)

    out_baernighausen = {ita: baernighausen_std.get(ita, {}) for ita in ordered_itas}
    out_backward = {ita: backward_lift_std.get(ita, {}) for ita in ordered_itas}
    out_isomorphic_subgroups = {
        ita: isomorphic_subgroups_std.get(ita, {}) for ita in ordered_itas
    }
    out_continuous = {ita: continuous_std.get(ita, {}) for ita in ordered_itas}

    out_orthogonal_affine = {}
    out_affine = {}
    missing_hall = []
    for ita in ordered_itas:
        hall = std_to_hall.get(ita)
        if (
            hall is None
            or hall not in hall_orthogonal_affine
            or hall not in hall_affine
        ):
            out_orthogonal_affine[ita] = {}
            out_affine[ita] = {}
            missing_hall.append((ita, hall))
        else:
            out_orthogonal_affine[ita] = hall_orthogonal_affine[hall]
            out_affine[ita] = hall_affine[hall]

    if missing_hall:
        print(
            f"Warning: missing affine_normalizer mapping for {len(missing_hall)} ITA entries",
            flush=True,
        )

    out_path = resolve_output_path(args.output, "transformations_std", args.pretty)
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_collections(
        out_path,
        {
            "baernighausen": out_baernighausen,
            "backward_lift_criteria": out_backward,
            "isomorphic_subgroups": out_isomorphic_subgroups,
            "same_space_group_affine_images_std": same_space_group_affine_images_std,
            "continuous_normalizer": out_continuous,
            "orthogonal_affine_normalizer": out_orthogonal_affine,
            "affine_normalizer": out_affine,
        },
        pretty=args.pretty,
        ensure_ascii=False,
    )
    print(f"Wrote {out_path} ({len(ordered_itas)} IT entries)", flush=True)


if __name__ == "__main__":
    main()
