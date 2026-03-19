#!/usr/bin/env python3
"""Generate parent orbit-member origins of subgroup canonical member 0.

For each chosen transform in ``barnighausen_std.json.gz``, this writes a table
aligned by ``from_ita -> to_ita -> transform_idx``. For each parent Wyckoff
label and split piece, it stores which supergroup orbit-member indices map to
the subgroup canonical representative member (orbit index 0) when the stored
split affine is applied exactly as tabulated.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
_DATA_DIR = _ROOT / "data"

sys.path.insert(0, str(_ROOT))

from generators.backward_lift_criteria import resolve_reference_hall
from generators.canonical_orbit_origins import (
    generate_canonical_orbit_origins_for_transform,
)
from json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    write_jsonld_entries,
)


_BARNIGHAUSEN_STD = None
_ITA_TO_HALL = None
_SYMMETRY_BASICS = None


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate parent orbit-member origin tables for chosen "
            "Bärnighausen standard-setting transforms."
        )
    )
    parser.add_argument(
        "--barnighausen-std",
        type=Path,
        default=_DATA_DIR / "barnighausen_std.json.gz",
        help="Path to barnighausen_std.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--ita-to-hall",
        type=Path,
        default=_DATA_DIR / "ita_to_hall_entry.json.gz",
        help="Path to ita_to_hall_entry.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path "
            f"(default: {_DATA_DIR / 'barnighausen_std_canonical_orbit_origins.json.gz'}, or .json with --pretty)"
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


def _init_worker(barnighausen_std, ita_to_hall, symmetry_basics):
    global _BARNIGHAUSEN_STD, _ITA_TO_HALL, _SYMMETRY_BASICS
    _BARNIGHAUSEN_STD = barnighausen_std
    _ITA_TO_HALL = ita_to_hall
    _SYMMETRY_BASICS = symmetry_basics


def _ordered_pair_work(barnighausen_std, from_filter):
    work = []
    for from_key in sorted(barnighausen_std, key=int):
        from_ita = int(from_key)
        if from_filter and from_ita not in from_filter:
            continue
        to_itas = sorted(int(value) for value in barnighausen_std[from_key])
        if to_itas:
            work.append((from_ita, to_itas))
    return work


def _process_from_ita(work_item):
    from_ita, to_itas = work_item
    row = {}

    super_hall = resolve_reference_hall(from_ita, _ITA_TO_HALL, _SYMMETRY_BASICS)
    super_info = _SYMMETRY_BASICS[super_hall]

    for to_ita in to_itas:
        sub_hall = resolve_reference_hall(to_ita, _ITA_TO_HALL, _SYMMETRY_BASICS)
        subgroup_info = _SYMMETRY_BASICS[sub_hall]
        transforms = _BARNIGHAUSEN_STD[str(from_ita)][str(to_ita)]
        generated = []
        for transform in transforms:
            generated.append(
                {
                    "index": transform["index"],
                    "transformation_matrix": transform["transformation_matrix"],
                    "origin_shift": transform["origin_shift"],
                    "canonical_orbit_origins": generate_canonical_orbit_origins_for_transform(
                        supergroup_info=super_info,
                        subgroup_info=subgroup_info,
                        transform_entry=transform,
                    ),
                }
            )
        row[str(to_ita)] = generated

    return from_ita, row


def main():
    args = _parse_args()

    print(f"Loading {args.barnighausen_std} ...", flush=True)
    barnighausen_std = load_json(args.barnighausen_std)

    print(f"Loading {args.ita_to_hall} ...", flush=True)
    ita_to_hall = load_json(args.ita_to_hall)

    print(f"Loading {args.symmetry_basics} ...", flush=True)
    symmetry_basics = load_symmetry_basics(args.symmetry_basics)

    from_filter = set(args.from_ita)
    work = _ordered_pair_work(barnighausen_std, from_filter)
    total = len(work)
    workers = max(1, int(args.workers))

    print(
        f"Computing canonical orbit origins for {total} from_ita buckets "
        f"using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    output = {}

    if workers == 1:
        _init_worker(barnighausen_std, ita_to_hall, symmetry_basics)
        iterator = map(_process_from_ita, work)
        pool = None
    else:
        pool = mp.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(barnighausen_std, ita_to_hall, symmetry_basics),
        )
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

    payload = {key: output[key] for key in sorted(output, key=int)}
    out_path = resolve_output_path(
        args.output,
        str(_DATA_DIR / "barnighausen_std_canonical_orbit_origins"),
        args.pretty,
    )
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_entries(out_path, payload, pretty=args.pretty, ensure_ascii=False)

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
