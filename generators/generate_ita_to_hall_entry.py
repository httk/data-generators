#!/usr/bin/env python3
"""Generate a JSON map from ITA number to reference Hall entry.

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
import json
from pathlib import Path


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate ITA number -> reference Hall entry mapping."
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=Path("symmetry_basics.json"),
        help="Path to symmetry_basics.json (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ita_to_hall_entry.json"),
        help="Output JSON path (default: %(default)s)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    with args.symmetry_basics.open(encoding="utf-8") as f:
        data = json.load(f)

    mapping = {}
    for hall_key, payload in data.items():
        if not payload.get("is_reference_setting"):
            continue
        ita = str(int(payload["ita_number"]))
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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        if args.pretty:
            json.dump(ordered, f, ensure_ascii=False, indent=2)
        else:
            json.dump(ordered, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")

    print(f"Wrote {args.output} ({len(ordered)} ITA->Hall mappings)")


if __name__ == "__main__":
    main()

