#!/usr/bin/env python3
"""Generate piece-local parent->subgroup mapping images for standard transforms."""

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

from generators.backward_lift_criteria import convert_for_json, resolve_reference_hall
from generators.piece_mapping_images import generate_piece_mapping_images_for_transform
from json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    write_jsonld_entries,
)

_BARNIGHAUSEN_STD = None
_CANONICAL_ORBIT_ORIGINS = None
_ITA_TO_HALL = None
_SYMMETRY_BASICS = None


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate piece-local mapping image tables for standard Bärnighausen transforms."
    )
    parser.add_argument("--barnighausen-std", type=Path, default=_DATA_DIR / "barnighausen_std.json.gz")
    parser.add_argument("--canonical-orbit-origins", type=Path, default=_DATA_DIR / "barnighausen_std_canonical_orbit_origins.json.gz")
    parser.add_argument("--ita-to-hall", type=Path, default=_DATA_DIR / "ita_to_hall_entry.json.gz")
    parser.add_argument("--symmetry-basics", type=Path, default=_DATA_DIR / "symmetry_basics.json.gz")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--from-ita", action="append", type=int, default=[])
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def _init_worker(barnighausen_std, canonical_orbit_origins, ita_to_hall, symmetry_basics):
    global _BARNIGHAUSEN_STD, _CANONICAL_ORBIT_ORIGINS, _ITA_TO_HALL, _SYMMETRY_BASICS
    _BARNIGHAUSEN_STD = barnighausen_std
    _CANONICAL_ORBIT_ORIGINS = canonical_orbit_origins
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
        origin_transforms = _CANONICAL_ORBIT_ORIGINS[str(from_ita)][str(to_ita)]
        generated = []
        for transform_idx, transform in enumerate(transforms):
            generated.append(
                {
                    "index": transform["index"],
                    "transformation_matrix": transform["transformation_matrix"],
                    "origin_shift": transform["origin_shift"],
                    "piece_mapping_images": convert_for_json(
                        generate_piece_mapping_images_for_transform(
                            supergroup_info=super_info,
                            subgroup_info=subgroup_info,
                            transform_entry=transform,
                            canonical_orbit_origins=origin_transforms[transform_idx]["canonical_orbit_origins"],
                        )
                    ),
                }
            )
        row[str(to_ita)] = generated
    return from_ita, row


def main():
    args = _parse_args()
    print(f"Loading {args.barnighausen_std} ...", flush=True)
    barnighausen_std = load_json(args.barnighausen_std)
    print(f"Loading {args.canonical_orbit_origins} ...", flush=True)
    canonical_orbit_origins = load_json(args.canonical_orbit_origins)
    print(f"Loading {args.ita_to_hall} ...", flush=True)
    ita_to_hall = load_json(args.ita_to_hall)
    print(f"Loading {args.symmetry_basics} ...", flush=True)
    symmetry_basics = load_symmetry_basics(args.symmetry_basics)

    from_filter = set(args.from_ita)
    work = _ordered_pair_work(barnighausen_std, from_filter)
    total = len(work)
    workers = max(1, int(args.workers))
    print(f"Computing piece mapping images for {total} from_ita buckets using {workers} worker(s) ...", flush=True)
    started = time.time()
    output = {}
    if workers == 1:
        _init_worker(barnighausen_std, canonical_orbit_origins, ita_to_hall, symmetry_basics)
        iterator = map(_process_from_ita, work)
        pool = None
    else:
        pool = mp.Pool(processes=workers, initializer=_init_worker, initargs=(barnighausen_std, canonical_orbit_origins, ita_to_hall, symmetry_basics))
        iterator = pool.imap_unordered(_process_from_ita, work)
    try:
        for done, (from_ita, row) in enumerate(iterator, 1):
            output[str(from_ita)] = row
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(f"  processed {done}/{total} from_ita={from_ita} elapsed={elapsed:.1f}s eta={eta:.1f}s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    payload = {key: output[key] for key in sorted(output, key=int)}
    out_path = resolve_output_path(args.output, str(_DATA_DIR / "barnighausen_std_piece_mapping_images"), args.pretty)
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_entries(out_path, payload, pretty=args.pretty, ensure_ascii=False)
    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
