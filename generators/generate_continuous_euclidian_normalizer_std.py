#!/usr/bin/env python3
"""Generate standard-setting continuous Euclidian normalizer data.

Projects Hall-keyed continuous normalizer entries to ITA standard settings via
std_to_hall mapping.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from json_io import load_json, resolve_output_path, write_jsonld_entries


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Project Hall-keyed continuous Euclidian normalizers to "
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
        "--std-to-hall",
        type=Path,
        default=Path("std_to_hall_entry.json.gz"),
        help="Path to std_to_hall_entry.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path (default: continuous_euclidian_normalizer_std.json.gz, "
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
    print(f"Loading {args.std_to_hall} ...", flush=True)
    std_to_hall = load_json(args.std_to_hall)

    hall_cont = hall_data["continuous_normalizer"]
    out = {}
    for ita in sorted((str(k) for k in std_to_hall.keys()), key=lambda k: int(k)):
        hall = std_to_hall[ita]
        out[ita] = hall_cont[hall]

    out_path = resolve_output_path(
        args.output, "continuous_euclidian_normalizer_std", args.pretty
    )
    write_jsonld_entries(out_path, out, pretty=args.pretty, ensure_ascii=False)
    print(f"Wrote {out_path} ({len(out)} ITA entries)")


if __name__ == "__main__":
    raise SystemExit(main())
