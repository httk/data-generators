#!/usr/bin/env python3
"""Generate standard-setting continuous Euclidean normalizer data.

Projects the canonical Hall-keyed continuous normalizer entries
(``build-data/continuous_euclidean_normalizer_hall.json.gz``) to IT standard
settings via the reference-setting index in symmetry_basics.  The composed
``transformations_hm_entry`` file is not an input.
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

_BUILD_DATA_DIR = Path(__file__).resolve().parents[2] / "build-data"


def _parse_args():
    parser = argparse.ArgumentParser(
        description=("Project H-M-entry-keyed continuous Euclidean normalizers to " "standard ITA settings.")
    )
    parser.add_argument(
        "--continuous-euclidean-normalizer-hall",
        dest="continuous_hall",
        type=Path,
        default=_BUILD_DATA_DIR / "continuous_euclidean_normalizer_hall.json.gz",
        help="Path to continuous_euclidean_normalizer_hall.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--transformations-hm-entry",
        dest="transformations_hm_entry",
        type=Path,
        default=None,
        help="Deprecated and ignored: the composed file is no longer an input of this canonical dataset.",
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
            "Output path (default: build-data/continuous_euclidean_normalizer_std.json.gz, " "or .json with --pretty)"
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
    if args.transformations_hm_entry is not None:
        print("Note: --transformations-hm-entry is deprecated and ignored.", flush=True)
    print(f"Loading {args.continuous_hall} ...", flush=True)
    hall_data = load_json(args.continuous_hall)
    print(f"Loading {args.symmetry_basics} ...", flush=True)
    symmetry_basics = load_symmetry_basics(args.symmetry_basics)
    std_to_hall = std_to_hall_from_symmetry_basics(symmetry_basics)

    hall_cont = {str(hall): payload["continuous_euclidean_normalizer"] for hall, payload in hall_data.items()}
    out = {}
    for ita in sorted((str(k) for k in std_to_hall.keys()), key=lambda k: int(k)):
        hall = std_to_hall[ita]
        out[ita] = hall_cont[hall]

    out_path = resolve_output_path(
        args.output,
        str(_BUILD_DATA_DIR / "continuous_euclidean_normalizer_std"),
        args.pretty,
    )
    write_jsonld_entries(
        out_path,
        out,
        pretty=args.pretty,
        ensure_ascii=False,
        dataset_type="transformations",
    )
    print(f"Wrote {out_path} ({len(out)} ITA entries)")


if __name__ == "__main__":
    raise SystemExit(main())
