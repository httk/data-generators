#!/usr/bin/env python3
"""Generate standard-setting continuous Euclidean normalizer data.

Projects Hall-keyed continuous normalizer entries to IT standard settings via
the reference-setting index in symmetry_basics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data_generators.json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    std_to_hall_from_symmetry_basics,
    write_jsonld_entries,
)


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Project Hall-keyed continuous Euclidean normalizers to "
            "standard ITA settings."
        )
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
            "Output path (default: continuous_euclidean_normalizer_std.json.gz, "
            "or .json with --pretty)"
        ),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    print(f"Loading {args.transformations_hall} ...", flush=True)
    hall_data = load_json(args.transformations_hall)
    print(f"Loading {args.symmetry_basics} ...", flush=True)
    symmetry_basics = load_symmetry_basics(args.symmetry_basics)
    std_to_hall = std_to_hall_from_symmetry_basics(symmetry_basics)

    per_hall = hall_data.get("transformations_per_hall")
    if isinstance(per_hall, dict):
        hall_cont = {
            hall: payload["continuous_normalizer"]
            for hall, payload in per_hall.items()
        }
    else:
        hall_cont = hall_data["continuous_normalizer"]
    out = {}
    for ita in sorted((str(k) for k in std_to_hall.keys()), key=lambda k: int(k)):
        hall = std_to_hall[ita]
        out[ita] = hall_cont[hall]

    out_path = resolve_output_path(
        args.output, "continuous_euclidean_normalizer_std", args.pretty
    )
    write_jsonld_entries(out_path, out, pretty=args.pretty, ensure_ascii=False)
    print(f"Wrote {out_path} ({len(out)} ITA entries)")


if __name__ == "__main__":
    raise SystemExit(main())
