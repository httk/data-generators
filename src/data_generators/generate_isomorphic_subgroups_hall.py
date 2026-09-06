#!/usr/bin/env python3
"""Generate isomorphic subgroup transforms for each Hall setting.

For every Hall symbol in ``symmetry_basics.json``, this script searches
transformation matrices ``P`` with ``det(P) = 1..max_index`` (default 9) such
that the transformed group is a isomorphic subgroup of the same Hall setting,
i.e. there exists at least one origin shift ``p`` for which the subgroup check
succeeds.

Embedded groups are deduplicated using their full translation lattices and
operation cosets under the finite Euclidean normalizer. Only the first valid
origin in the tested grid is retained for each linear candidate; this is a
bounded embedding table, not an enumeration of all origin conjugacy classes.

The output is written as exact strings (integers/Fractions) to preserve
lossless round-tripping, with the shape:

    {
      "<hall_key>": {
        "items": [
          {
            "index": <int>,
            "affine_transformation": {
              "matrix": [[...], [...], [...]],
              "vector": [...]
            },
            "wyckoff_splitting": {...}
          },
          ...
        ]
      },
      ...
    }
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

from cctbx import sgtbx

from data_generators.generate_isomorphic_subgroups_std import (
    _valid_transforms_for_group,
)
from data_generators.json_io import (
    load_symmetry_basics,
    resolve_output_path,
    write_jsonld_entries,
)

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"


# Worker globals
_G_MAX_INDEX = 9


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate isomorphic subgroup transforms per Hall symbol up to a "
            "maximum index, deduplicated under normalizer equivalence."
        )
    )
    parser.add_argument(
        "--spacegroup-data",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help=("Path to symmetry_basics.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for generated isomorphic subgroup data "
            f"(default: {_ROOT / 'build-data/isomorphic_subgroups_hall.json.gz'}, or .json with --pretty)"
        ),
    )
    parser.add_argument(
        "--max-index",
        type=int,
        default=9,
        help="Maximum determinant/index to search (default: 9)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--hall-key",
        action="append",
        default=[],
        help=("Optional Hall key to process (repeatable). " "If omitted, all Hall keys are processed."),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def _worker_init(max_index: int):
    global _G_MAX_INDEX
    _G_MAX_INDEX = max_index


def _valid_transforms_for_hall(hall_key):
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    return _valid_transforms_for_group(sgi, _G_MAX_INDEX)


def _worker_one(hall_key):
    return hall_key, _valid_transforms_for_hall(hall_key)


def main():
    args = _parse_args()
    global _G_MAX_INDEX

    if args.max_index < 1:
        raise ValueError("--max-index must be >= 1")
    _G_MAX_INDEX = int(args.max_index)

    print(f"Loading {args.spacegroup_data} ...", flush=True)
    sg_data = load_symmetry_basics(args.spacegroup_data)

    if args.hall_key:
        missing = [hk for hk in args.hall_key if hk not in sg_data]
        if missing:
            raise KeyError(f"Unknown hall key(s): {missing}")
        hall_keys = list(args.hall_key)
    else:
        hall_keys = list(sg_data.keys())

    workers = max(1, int(args.workers))
    total = len(hall_keys)

    print(
        f"Computing isomorphic subgroup transforms for {total} Hall settings "
        f"(max index {args.max_index}) using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    result_map = {}

    if workers == 1:
        iterator = map(_worker_one, hall_keys)
        pool = None
    else:
        pool = mp.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(args.max_index,),
        )
        iterator = pool.imap_unordered(_worker_one, hall_keys)

    try:
        for done, (hall_key, payload) in enumerate(iterator, 1):
            result_map[hall_key] = payload
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  [{done:3d}/{total}] {hall_key:<28s} " f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    output = {hk: result_map[hk] for hk in hall_keys}

    out_path = resolve_output_path(
        args.output, str(Path(__file__).resolve().parents[2] / "build-data/isomorphic_subgroups_hall"), args.pretty
    )
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_entries(
        out_path,
        output,
        pretty=args.pretty,
        ensure_ascii=False,
        dataset_type="transformations",
    )

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
