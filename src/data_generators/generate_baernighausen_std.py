#!/usr/bin/env python3
"""Generate chosen Bärnighausen steps in ITA standard settings.

This script is the standard-setting analogue of ``generate_baernighausen_hall.py``:
it expands maximal subgroup IT-number relations and stores the transform list
returned by ``baernighausen_step(from_it, to_it)``.

For every maximal relation ``(from_it, to_it, index)`` the output holds one
record per class of maximal subgroups (see ``baernighausen.md``).  The first
record of an index (``conjugacy_class`` 1) is the representative chosen to
follow the International Tables; further classes follow in ascending
``conjugacy_class``.  A relation for which no record can be produced is an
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
        "n_conjugate_subgroups": <int, subgroups conjugate under G to the listed one>,
        "n_equivalent_subgroups": <int, subgroups in the whole class>,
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
    affine_normalizer_generators_from_cosets,
    baernighausen_step,
    set_affine_normalizer_generators,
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
        "--affine-normalizer-cosets",
        type=Path,
        default=_DATA_DIR / "affine_normalizer_cosets.json.gz",
        help=(
            "Path to affine_normalizer_cosets.json.gz; its coset representatives define "
            "which maximal subgroups are listed as separate classes"
        ),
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
    from_it, to_indices = work_item
    row = {}
    for to_it, indices in to_indices.items():
        # Only the indices of the maximal-subgroup relations are computed.
        results = [r for r in baernighausen_step(from_it, to_it, indices=frozenset(indices)) if r["index"] in indices]
        missing = sorted(set(indices) - {r["index"] for r in results})
        if missing:
            # Every (from_it, to_it, index) here is a maximal-subgroup relation;
            # an empty result would silently drop it from the dataset.
            raise RuntimeError(f"No Bärnighausen transform for SG{from_it}→SG{to_it} at index {missing}")
        row[str(to_it)] = normalize_affine_tree(_convert(results))
    return from_it, row


def _ordered_pair_work(relations, from_filter):
    """Build sorted work buckets retaining the maximal relation indices."""
    work = []
    for from_key in sorted(relations, key=int):
        from_it = int(from_key)
        if from_filter and from_it not in from_filter:
            continue
        to_indices = {}
        for relation in relations[from_key]:
            to_indices.setdefault(int(relation["it_number"]), set()).add(int(relation["index"]))
        if to_indices:
            work.append((from_it, dict(sorted(to_indices.items()))))
    return work


def main():
    args = _parse_args()

    print(f"Loading {args.relations} ...", flush=True)
    relations = load_json(args.relations)

    print(f"Loading {args.affine_normalizer_cosets} ...", flush=True)
    normalizer_generators = affine_normalizer_generators_from_cosets(load_json(args.affine_normalizer_cosets))
    set_affine_normalizer_generators(normalizer_generators)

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
        pool = mp.Pool(
            processes=workers,
            initializer=set_affine_normalizer_generators,
            initargs=(normalizer_generators,),
        )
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
