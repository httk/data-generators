#!/usr/bin/env python3
"""Generate chosen Bärnighausen steps in ITA standard settings.

This script is the standard-setting analogue of ``generate_barnighausen_hall.py``:
it expands maximal subgroup ITA-number relations and stores the chosen
representative transform list returned by ``barnighausen_step(from_ita, to_ita)``.

Unlike ``generate_barnighausen_std_all.py``, this writes only the normal output
(one chosen representative per successful searched index), not the full exact
candidate corpus.

Unlike the Hall-keyed generator, this ITA-keyed output is not filtered by a
finer setting identifier. If the maximal-subgroup relation is from an ITA
number to itself, the result is still stored here.

Output format
-------------
{
  "<from_ita>": {
    "<to_ita>": [
      {
        "index": <int>,
        "P": [["<frac>", ...], ...],
        "p": ["<frac>", ...],
        "wyckoff_splitting": {
          "<G-letter>": [
            ["<H-letter>", "<first_orbit_xyz>", [["<frac>", ...], ...]]
          ]
        }
      }
    ]
  }
}

All Fraction values are serialized as exact strings.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction
from pathlib import Path


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
_DATA_DIR = _ROOT / "data"

sys.path.insert(0, str(_ROOT))

from generators.barnighausen import barnighausen_step
from json_io import load_json, resolve_output_path, write_jsonld_entries


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate chosen Bärnighausen subgroup transforms in ITA standard "
            "settings for maximal subgroup ITA pairs."
        )
    )
    parser.add_argument(
        "--relations",
        type=Path,
        default=_DATA_DIR / "maximal_subgroup_relations.json.gz",
        help=(
            "Path to maximal_subgroup_relations.json.gz "
            "(falls back to .json if present)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for chosen standard-setting results "
            f"(default: {_DATA_DIR / 'barnighausen_std.json.gz'}, or .json with --pretty)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--from-ita",
        action="append",
        type=int,
        default=[],
        help="Optional supergroup ITA number filter (repeatable)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def _convert(obj):
    """Recursively convert objects to JSON-safe exact-value form."""
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert(v) for v in obj]
    return obj


def _normalize_transform_rows(rows):
    normalized = []
    for row in rows:
        row = dict(row)
        row["P"] = row.pop("transformation_matrix")
        row["p"] = row.pop("origin_shift")
        normalized.append(row)
    return normalized


def _process_from_ita(work_item):
    """Compute all stored rows for one from_ita bucket."""
    from_ita, to_itas = work_item
    row = {}
    for to_ita in to_itas:
        results = barnighausen_step(from_ita, to_ita)
        if results:
            row[str(to_ita)] = _convert(_normalize_transform_rows(results))
    return from_ita, row


def _ordered_pair_work(relations, from_filter):
    """Build sorted work list: (from_ita, [to_itas...])."""
    work = []
    for from_key in sorted(relations, key=int):
        from_ita = int(from_key)
        if from_filter and from_ita not in from_filter:
            continue
        to_itas = sorted(int(v) for v in relations[from_key])
        if to_itas:
            work.append((from_ita, to_itas))
    return work


def main():
    args = _parse_args()

    print(f"Loading {args.relations} ...", flush=True)
    relations = load_json(args.relations)

    from_filter = set(args.from_ita)
    work = _ordered_pair_work(relations, from_filter)
    total = len(work)
    workers = max(1, int(args.workers))

    print(
        f"Computing chosen standard-setting transforms for {total} "
        f"from_ita buckets using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    output = {}

    if workers == 1:
        iterator = map(_process_from_ita, work)
        pool = None
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap_unordered(_process_from_ita, work)

    try:
        for done, (from_ita, row) in enumerate(iterator, 1):
            if row:
                output[str(from_ita)] = row
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  processed {done}/{total} from_ita={from_ita} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    payload = {k: output[k] for k in sorted(output, key=int)}

    out_path = resolve_output_path(
        args.output, str(_DATA_DIR / "barnighausen_std"), args.pretty
    )
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_entries(out_path, payload, pretty=args.pretty, ensure_ascii=False)

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
