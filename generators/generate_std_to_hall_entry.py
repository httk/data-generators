#!/usr/bin/env python3
"""Generate a JSON map from standard ITA number to reference Hall entry.

Input:
  symmetry_basics.json (Hall-entry keyed database)

Output:
  {
    "1": "p_1",
    "2": "-p_1",
    ...
    "230": "-i_4bd_2c_3"
  }
"""

from __future__ import annotations

import argparse
from pathlib import Path

from json_io import load_symmetry_basics, resolve_output_path, write_jsonld_entries


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate standard ITA number -> reference Hall entry mapping."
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
        help="Output path (default: std_to_hall_entry.json.gz, or .json with --pretty)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    data = load_symmetry_basics(args.symmetry_basics)

    mapping = {}
    for hall_key, payload in data.items():
        if not payload.get("is_reference_setting"):
            continue
        ita = str(int(payload["it_number"]))
        prev = mapping.get(ita)
        if prev is not None and prev != hall_key:
            raise RuntimeError(
                f"Multiple reference settings for ITA {ita}: {prev!r}, {hall_key!r}"
            )
        mapping[ita] = hall_key

    missing = [str(i) for i in range(1, 231) if str(i) not in mapping]
    if missing:
        raise RuntimeError(
            "Missing reference settings for ITA numbers: "
            + ", ".join(missing[:20])
            + (" ..." if len(missing) > 20 else "")
        )

    ordered = {str(i): mapping[str(i)] for i in range(1, 231)}

    out_path = resolve_output_path(args.output, "std_to_hall_entry", args.pretty)
    write_jsonld_entries(out_path, ordered, pretty=args.pretty, ensure_ascii=False)

    print(f"Wrote {out_path} ({len(ordered)} ITA->Hall mappings)")


if __name__ == "__main__":
    main()
