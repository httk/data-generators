#!/usr/bin/env python3
"""Generate cell commensurator transforms for each Hall setting.

For every Hall symbol in ``symmetry_basics.json``, this script searches
transformation matrices ``P`` with ``det(P) = 1..max_index`` (default 9) such
that the transformed group is a commensurate subgroup of the same Hall setting,
i.e. there exists at least one origin shift ``p`` for which the subgroup check
succeeds.

Equivalent transforms are deduplicated under the rotational part of the
Euclidean normalizer (lattice point-group/normalizer action):

    P ~ N * P

for any normalizer rotation ``N``.

The output is written as exact strings (integers/Fractions) to preserve
lossless round-tripping, with the shape:

    {
      "<hall_key>": {
        "affine_commensurator": [
          {
            "index": <int>,
            "transformation_matrix": [[...], [...], [...]],
            "origin_shift": [...],
            "wyckoff_splitting": {...},
            "P": [[...], [...], [...]],      # legacy alias
            "p": [...],                      # legacy alias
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
import sys
import time
from fractions import Fraction
from pathlib import Path

from cctbx import sgtbx
import numpy as np


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
_DATA_DIR = _ROOT / "data"

sys.path.insert(0, str(_ROOT))

from generators import barnighausen as _bh
from json_io import load_symmetry_basics, resolve_output_path, write_jsonld_entries


# Worker globals
_G_MAX_INDEX = 9


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate cell commensurator transforms per Hall symbol up to a "
            "maximum index, deduplicated under normalizer equivalence."
        )
    )
    parser.add_argument(
        "--spacegroup-data",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help=(
            "Path to symmetry_basics.json.gz "
            "(falls back to .json if present)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for generated cell commensurator data "
            f"(default: {_DATA_DIR / 'cell_commensurator_hall.json.gz'}, or .json with --pretty)"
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
        help=(
            "Optional Hall key to process (repeatable). "
            "If omitted, all Hall keys are processed."
        ),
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


def _flat_key(M):
    return tuple(int(M[i][j]) for i in range(3) for j in range(3))


def _tuple_to_mat(r):
    return [
        [int(r[0]), int(r[1]), int(r[2])],
        [int(r[3]), int(r[4]), int(r[5])],
        [int(r[6]), int(r[7]), int(r[8])],
    ]


def _extract_normalizer_rotations(sgi):
    """Return unique integer unimodular 3x3 rotations from the Euclidean normalizer."""
    eucl_sg = sgi.type().expand_addl_generators_of_euclidean_normalizer(True, True)

    rots = set()
    for op in eucl_sg:
        vals = op.r().as_double()
        rounded = tuple(int(round(x)) for x in vals)
        if any(abs(vals[i] - rounded[i]) > 1e-8 for i in range(9)):
            continue
        R = _tuple_to_mat(rounded)
        det = _bh._det3(R)
        if abs(det) != 1:
            continue
        rots.add(rounded)

    # Always include identity, even if not returned explicitly.
    rots.add((1, 0, 0, 0, 1, 0, 0, 0, 1))
    return [_tuple_to_mat(r) for r in sorted(rots)]


def _canonical_left_normalizer_key(P, normalizer_rots):
    """Canonical key for P under left action by normalizer rotations."""
    best = None
    for N in normalizer_rots:
        NP = _bh._mul3(N, P)
        key = _flat_key(NP)
        if best is None or key < best:
            best = key
    return best


def _as_exact_str(v):
    if isinstance(v, Fraction):
        return str(v)
    return str(int(v))


def _serialize_matrix(P):
    return [[_as_exact_str(P[i][j]) for j in range(3)] for i in range(3)]


def _serialize_shift(p):
    return [_as_exact_str(v) for v in p]


def _convert(obj):
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert(v) for v in obj]
    return obj


def _serialize_transform_entry(sgi, sg, index, P, p):
    matrix = _serialize_matrix(P)
    shift = _serialize_shift(p)
    splitting = _convert(_bh._wyckoff_splitting(sgi, sg, sgi, sg, P, p))
    return {
        "index": index,
        "transformation_matrix": matrix,
        "origin_shift": shift,
        "wyckoff_splitting": splitting,
        # Keep legacy keys for transition compatibility.
        "P": matrix,
        "p": shift,
    }


def _valid_transforms_for_hall(hall_key):
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    sg = sgi.type().group()
    ita = int(sgi.type().number())

    g_ops_set = _bh._precompute_g_ops(sg)
    g_ops_by_rot = _bh._group_g_ops_by_rotation(g_ops_set)
    h_ops_np = _bh._precompute_h_ops(sg)

    cen = _bh._centering_vecs(sg)
    cen_nums = _bh._centering_num_tuples(cen)

    p0 = _bh._origin_shifts_p0()[0]
    p0_n = (0, 0, 0)
    p_nontrivial = _bh._origin_shifts_nontrivial()
    p_nontrivial_pairs = [
        (p, tuple(int(v * _bh._TRANS_DEN) for v in p))
        for p in p_nontrivial
    ]

    normalizer_rots = _extract_normalizer_rotations(sgi)

    items = []

    for index in range(1, _G_MAX_INDEX + 1):
        # Deduplicate by p-independent subgroup behavior first, keeping the
        # best canonical representative in each fast dedup class.
        dedup_best = {}
        for P in _bh._candidate_P_matrices(index):
            P_np = np.array(P, dtype=np.int64)
            if not _bh._lattice_compat_scaled(P_np, 1, cen_nums, cen_nums):
                continue

            P_adj = np.array(_bh._adj3(P), dtype=np.int64)
            ok, dedup_key, prepared_ops = _bh._prepare_candidate_ops_precomputed(
                h_ops_np, P_np, P_adj, index, _bh._TRANS_DEN
            )
            if not ok:
                continue

            score = _bh._candidate_P_score(ita, ita, P)
            prev = dedup_best.get(dedup_key)
            if prev is None or score < prev[0]:
                dedup_best[dedup_key] = (score, P, prepared_ops)

        # Keep only transforms admitting at least one tested origin shift.
        valid = []
        for _score, P, prepared_ops in sorted(dedup_best.values(), key=lambda x: x[0]):
            if _bh._check_prepared_ops_fast(g_ops_by_rot, prepared_ops, p0_n):
                valid.append((P, p0))
                continue

            survivors = _bh._filter_shift_pairs_fast(
                g_ops_by_rot, prepared_ops, p_nontrivial_pairs
            )
            if survivors:
                valid.append((P, survivors[0][0]))

        if not valid:
            continue

        # Deduplicate by normalizer equivalence class P ~ N*P.
        by_norm_class = {}
        for P, p in valid:
            norm_key = _canonical_left_normalizer_key(P, normalizer_rots)
            score = _bh._candidate_choice_score(ita, ita, index, P, p)
            prev = by_norm_class.get(norm_key)
            if prev is None or score < prev[0]:
                by_norm_class[norm_key] = (score, P, p)

        classes = sorted(by_norm_class.values(), key=lambda item: item[0])
        for _score, P, p in classes:
            items.append(_serialize_transform_entry(sgi, sg, index, P, p))

    return {"affine_commensurator": items}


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
        f"Computing commensurator transforms for {total} Hall settings "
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
                f"  [{done:3d}/{total}] {hall_key:<28s} "
                f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    output = {hk: result_map[hk] for hk in hall_keys}

    out_path = resolve_output_path(
        args.output, str(_DATA_DIR / "cell_commensurator_hall"), args.pretty
    )
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_entries(out_path, output, pretty=args.pretty, ensure_ascii=False)

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
