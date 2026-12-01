#!/usr/bin/env python3
"""Generate chosen Bärnighausen steps in ITA standard settings.

This script is the standard-setting analogue of ``generate_baernighausen_hall.py``:
it expands maximal subgroup IT-number relations and stores the transform list
returned by ``baernighausen_step(from_it, to_it)``.

For every maximal relation ``(from_it, to_it, index)`` the output holds one
record per conjugacy class of maximal subgroups under the supergroup (see
``baernighausen.md``).  The first record of an index (``conjugacy_class`` 1)
is the representative chosen to follow the International Tables; further
classes follow in ascending ``conjugacy_class``.  A relation for which no record can be produced is an
error, never a silent omission.

Unlike ``generate_baernighausen_std_all.py``, this writes only the normal output,
not the full exact candidate corpus of the representative search.

Unlike the Hall-keyed generator, this ITA-keyed output is not filtered by a
finer setting identifier. If the maximal-subgroup relation is from an ITA
number to itself, the result is still stored here.

Output format
-------------
{
  "<from_it>": {
    "<to_it>": [
      {
        "index": <int>,
        "subgroup_type": "t" | "k",
        "k_subtype": null | "loss_of_centering_translation" | "enlarged_unit_cell",
        "conjugacy_class": <int, 1-based within (from_it, to_it, index)>,
        "n_conjugate_subgroups": <int, number of subgroups in that conjugacy class under G>,
        "affine_transformation": {
          "matrix": [["<frac>", ...], ...],
          "vector": ["<frac>", ...]
        },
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
import multiprocessing as mp
import os
import time
from fractions import Fraction
from pathlib import Path

from data_generators.affine_transformation import normalize_affine_tree
from data_generators.baernighausen import (
    baernighausen_step,
    expected_class_counts,
    require_class_ordinals,
)
from data_generators.json_io import load_json, resolve_output_path, write_jsonld_entries

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate chosen Bärnighausen subgroup transforms in ITA standard "
            "settings for maximal subgroup IT pairs."
        )
    )
    parser.add_argument(
        "--relations",
        type=Path,
        default=_DATA_DIR / "maximal_subgroup_relations.json.gz",
        help=("Path to maximal_subgroup_relations.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for chosen standard-setting results "
            f"(default: {_ROOT / 'build-data/baernighausen_std.json.gz'}, or .json with --pretty)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--from-it",
        action="append",
        type=int,
        default=[],
        help="Optional supergroup IT number filter (repeatable)",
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


def _process_from_it(work_item):
    """Compute all stored rows for one from_it bucket."""
    from_it, to_class_counts = work_item
    row = {}
    for to_it, class_counts in to_class_counts.items():
        # Only the indices of the maximal-subgroup relations are computed.
        indices = frozenset(class_counts)
        results = [r for r in baernighausen_step(from_it, to_it, indices=indices) if r["index"] in indices]
        # Every (from_it, to_it, index) here is a maximal-subgroup relation with a
        # stated number of conjugacy classes; a missing index or class would
        # otherwise drop records from the dataset without notice.
        require_class_ordinals(f"SG{from_it}→SG{to_it}", class_counts, results)
        row[str(to_it)] = normalize_affine_tree(_convert(results))
    return from_it, row


def _ordered_pair_work(relations, from_filter):
    """Build sorted work buckets retaining the indices and class counts of the maximal relations."""
    counts = expected_class_counts(relations)
    work = []
    for from_it in sorted({pair[0] for pair in counts}):
        if from_filter and from_it not in from_filter:
            continue
        to_class_counts = {
            to_it: dict(sorted(counts[(g, to_it)].items())) for g, to_it in sorted(counts) if g == from_it
        }
        work.append((from_it, to_class_counts))
    return work


def main():
    args = _parse_args()

    print(f"Loading {args.relations} ...", flush=True)
    relations = load_json(args.relations)

    from_filter = set(args.from_it)
    work = _ordered_pair_work(relations, from_filter)
    total = len(work)
    workers = max(1, int(args.workers))

    print(
        f"Computing chosen standard-setting transforms for {total} " f"from_it buckets using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    output = {}

    if workers == 1:
        iterator = map(_process_from_it, work)
        pool = None
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap_unordered(_process_from_it, work)

    try:
        for done, (from_it, row) in enumerate(iterator, 1):
            if row:
                output[str(from_it)] = row
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  processed {done}/{total} from_it={from_it} " f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    payload = {k: output[k] for k in sorted(output, key=int)}

    out_path = resolve_output_path(
        args.output, str(Path(__file__).resolve().parents[2] / "build-data/baernighausen_std"), args.pretty
    )
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_entries(
        out_path,
        payload,
        pretty=args.pretty,
        ensure_ascii=False,
        dataset_type="transformations",
    )

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
