#!/usr/bin/env python3
"""Generate backward-lift criteria for chosen standard-setting transforms.

Input tables
------------
- ``baernighausen_std.json.gz`` for the exact chosen subgroup->supergroup
  transforms and split affine maps.
- ``symmetry_basics.json.gz`` for exact ``first_orbit`` metadata in the
  reference settings and the reference Hall key of each IT number.

Output format
-------------
{
  "<from_it>": {
    "<to_it>": [
      {
        "index": <int>,
        "conjugacy_class": <int>,
        "affine_transformation": {
          "matrix": [["<frac>", ...], ...],
          "vector": ["<frac>", ...]
        },
        "criteria": {
          "<parent_wyckoff>": [
            {
              "roles": [["<sub_label>", <role_id>], ...],
              "coeffs": [[["<frac>", "<frac>", "<frac>"]], ...],
              "target": ["<frac>"]
            },
            ...
          ]
        }
      },
      ...
    ]
  }
}

All Fraction values are serialized as exact strings.

There is one criteria record per ``baernighausen_std`` record, in the same
order within each ``(from_it, to_it)`` list.  Several records share
``(from_it, to_it, index)`` when the relation has several conjugacy classes of
maximal subgroups, so that triple does not identify a record: the join key
between the two tables is ``(from_it, to_it, index, conjugacy_class)``.  Every
source record must carry its ``conjugacy_class`` ordinal; it is copied to the
criteria record, and a source record without it, or two source records with
the same key, are errors.

How a consumer must evaluate the rows is specified in the module docstring of
``data_generators.backward_lift_criteria`` ("Consumer contract").
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

from data_generators.affine_transformation import (
    affine_matrix,
    affine_vector,
    wrap_basis_transform,
)
from data_generators.backward_lift_criteria import (
    convert_for_json,
    generate_backward_criteria_for_transform,
    resolve_reference_hall,
)
from data_generators.json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    std_to_hall_from_symmetry_basics,
    write_jsonld_entries,
)

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"


_BARNIGHAUSEN_STD = None
_STD_TO_HALL = None
_SYMMETRY_BASICS = None


def _parse_args():
    parser = argparse.ArgumentParser(
        description=("Generate backward-lift criteria for chosen Bärnighausen " "standard-setting transforms.")
    )
    parser.add_argument(
        "--baernighausen-std",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/baernighausen_std.json.gz",
        help=("Path to baernighausen_std.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help=("Path to symmetry_basics.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for backward-lift criteria "
            f"(default: {_ROOT / 'build-data/backward_lift_criteria_std.json.gz'}, or .json with --pretty)"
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
        dest="from_it",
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


def _init_worker(baernighausen_std, std_to_hall, symmetry_basics):
    global _BARNIGHAUSEN_STD, _STD_TO_HALL, _SYMMETRY_BASICS
    _BARNIGHAUSEN_STD = baernighausen_std
    _STD_TO_HALL = std_to_hall
    _SYMMETRY_BASICS = symmetry_basics


def _ordered_pair_work(baernighausen_std, from_filter):
    work = []
    for from_key in sorted(baernighausen_std, key=int):
        from_it = int(from_key)
        if from_filter and from_it not in from_filter:
            continue
        to_its = sorted(int(value) for value in baernighausen_std[from_key])
        if to_its:
            work.append((from_it, to_its, len(to_its)))
    return work


def record_join_key(from_it, to_it, transform) -> tuple[int, int, int, int]:
    """``(from_it, to_it, index, conjugacy_class)`` of one Bärnighausen record.

    This is the key on which criteria records and Bärnighausen records are
    joined.  A record without a positive integer ``conjugacy_class`` cannot be
    joined and is rejected, naming the relation.
    """
    index = int(transform["index"])
    ordinal = transform.get("conjugacy_class")
    if not isinstance(ordinal, int) or isinstance(ordinal, bool) or ordinal < 1:
        raise ValueError(
            f"Bärnighausen record of {from_it} -> {to_it} (index {index}) has no valid conjugacy_class "
            f"(found {ordinal!r}); the criteria cannot be joined to it"
        )
    return int(from_it), int(to_it), index, ordinal


def _process_from_it(work_item):
    if _BARNIGHAUSEN_STD is None or _STD_TO_HALL is None or _SYMMETRY_BASICS is None:
        raise RuntimeError("Backward-lift worker has not been initialized")
    from_it, to_its, pair_count = work_item
    row = {}

    super_hall = resolve_reference_hall(from_it, _STD_TO_HALL, _SYMMETRY_BASICS)
    super_info = _SYMMETRY_BASICS[super_hall]

    for to_it in to_its:
        sub_hall = resolve_reference_hall(to_it, _STD_TO_HALL, _SYMMETRY_BASICS)
        subgroup_info = _SYMMETRY_BASICS[sub_hall]
        transforms = _BARNIGHAUSEN_STD[str(from_it)][str(to_it)]
        generated = []
        seen_keys = set()
        for transform in transforms:
            join_key = record_join_key(from_it, to_it, transform)
            if join_key in seen_keys:
                raise ValueError(
                    f"Bärnighausen records of {from_it} -> {to_it} repeat the key "
                    f"(index {join_key[2]}, conjugacy_class {join_key[3]})"
                )
            seen_keys.add(join_key)
            generated.append(
                wrap_basis_transform(
                    {
                        "index": join_key[2],
                        "conjugacy_class": join_key[3],
                        "matrix": affine_matrix(transform),
                        "vector": affine_vector(transform),
                        "criteria": convert_for_json(
                            generate_backward_criteria_for_transform(
                                supergroup_info=super_info,
                                subgroup_info=subgroup_info,
                                transform_entry=transform,
                            )
                        ),
                    }
                )
            )
        row[str(to_it)] = generated

    return from_it, row, pair_count


def main():
    args = _parse_args()

    print(f"Loading {args.baernighausen_std} ...", flush=True)
    baernighausen_std = load_json(args.baernighausen_std)

    print(f"Loading {args.symmetry_basics} ...", flush=True)
    symmetry_basics = load_symmetry_basics(args.symmetry_basics)
    std_to_hall = std_to_hall_from_symmetry_basics(symmetry_basics)

    from_filter = set(args.from_it)
    work = _ordered_pair_work(baernighausen_std, from_filter)
    total = len(work)
    total_pairs = sum(pair_count for _from_it, _to_its, pair_count in work)
    workers = max(1, int(args.workers))

    print(
        f"Computing backward-lift criteria for {total} from_it buckets "
        f"({total_pairs} subgroup-pair buckets) using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    output = {}

    if workers == 1:
        _init_worker(baernighausen_std, std_to_hall, symmetry_basics)
        iterator = map(_process_from_it, work)
        pool = None
    else:
        pool = mp.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(baernighausen_std, std_to_hall, symmetry_basics),
        )
        iterator = pool.imap_unordered(_process_from_it, work)

    try:
        processed_pairs = 0
        for done, (from_it, row, pair_count) in enumerate(iterator, 1):
            if row:
                output[str(from_it)] = row
            processed_pairs += pair_count
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  processed {done}/{total} from_it={from_it} "
                f"to_pairs={pair_count} total_pairs={processed_pairs}/{total_pairs} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    payload = {key: output[key] for key in sorted(output, key=int)}
    out_path = resolve_output_path(
        args.output, str(Path(__file__).resolve().parents[2] / "build-data/backward_lift_criteria_std"), args.pretty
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
