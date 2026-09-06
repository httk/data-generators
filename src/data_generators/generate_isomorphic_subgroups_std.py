#!/usr/bin/env python3
"""Generate isomorphic subgroup transforms for IT std settings.

For each IT space-group number, this script searches transformation matrices
``P`` with ``det(P) = 1..max_index`` (default 9) such that there exists at
least one origin shift ``p`` for which the transformed group is an isomorphic
subgroup of the same standard setting.

Embedded groups are deduplicated using their full translation lattices and
operation cosets under the finite Euclidean normalizer. Only the first valid
origin in the tested grid is retained for each linear candidate; this is a
bounded embedding table, not an enumeration of all origin conjugacy classes.

Output shape
------------
{
  "<ita>": {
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

All values are serialized as exact strings so Fractions round-trip losslessly.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from fractions import Fraction
from pathlib import Path

from cctbx import sgtbx

import numpy as np

from data_generators import baernighausen as _bh
from data_generators.affine_transformation import wrap_basis_transform
from data_generators.integer_lattice import rational_lattice_basis, reduce_mod_lattice
from data_generators.json_io import resolve_output_path, write_jsonld_entries

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"


_G_MAX_INDEX = 9


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate isomorphic subgroup transforms for IT std settings "
            "up to a maximum index, deduplicated under normalizer equivalence."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for generated isomorphic subgroup data "
            f"(default: {_ROOT / 'build-data/isomorphic_subgroups_std.json.gz'}, or .json with --pretty)"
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
        "--from-it",
        action="append",
        type=int,
        default=[],
        help="Optional IT number to process (repeatable). If omitted, 1..230.",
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


def _embedded_subgroup_key(sg, P, p):
    """Identify the embedded group, including its full translation lattice."""
    generators = [tuple(P[i][j] for i in range(3)) for j in range(3)]
    generators.extend(tuple(_bh._mv3(P, t)) for t in _bh._centering_vecs(sg))
    basis = rational_lattice_basis(generators)
    determinant = _bh._det3(P)
    inverse = [[Fraction(v) / determinant for v in row] for row in _bh._adj3(P)]
    operations = set()
    for rotation, translation in _bh._exact_group_ops(sg):
        mapped_rotation = _bh._mul3(_bh._mul3(P, rotation), inverse)
        shifted = _bh._mv3(P, translation)
        rotated_origin = _bh._mv3(mapped_rotation, p)
        mapped_translation = [shifted[i] + p[i] - rotated_origin[i] for i in range(3)]
        operations.add(
            (tuple(v for row in mapped_rotation for v in row), reduce_mod_lattice(mapped_translation, basis))
        )
    return basis, tuple(sorted(operations))


def _canonical_normalizer_key(sg, P, p, normalizer_ops):
    """Canonical subgroup identity under actual affine normalizer operations."""
    return min(
        _embedded_subgroup_key(sg, _bh._mul3(rotation, P), [a + b for a, b in zip(_bh._mv3(rotation, p), translation)])
        for rotation, translation in normalizer_ops
    )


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
    return wrap_basis_transform(
        {
            "index": index,
            "wyckoff_splitting": splitting,
            "matrix": matrix,
            "vector": shift,
        }
    )


def _valid_transforms_for_group(sgi, max_index):
    """Enumerate bounded embeddings, choosing one tested origin per linear candidate."""
    sg = sgi.type().group()
    ita = sgi.type().number()

    g_ops_set = _bh._precompute_g_ops(sg)
    g_ops_by_rot = _bh._group_g_ops_by_rotation(g_ops_set)
    h_ops_np = _bh._precompute_h_ops(sg)

    cen = _bh._centering_vecs(sg)
    cen_nums = _bh._centering_num_tuples(cen)

    p0 = _bh._origin_shifts_p0()[0]
    p0_n = (0, 0, 0)
    p_nontrivial = _bh._origin_shifts_nontrivial()
    p_nontrivial_pairs = [(p, tuple(int(v * _bh._TRANS_DEN) for v in p)) for p in p_nontrivial]

    normalizer_ops = _bh._exact_group_ops(sgi.type().expand_addl_generators_of_euclidean_normalizer(True, True))

    items = []

    for index in range(1, max_index + 1):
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

            dedup_key = _embedded_subgroup_key(sg, P, p0)
            score = _bh._candidate_P_score(ita, ita, P)
            prev = dedup_best.get(dedup_key)
            if prev is None or score < prev[0]:
                dedup_best[dedup_key] = (score, P, prepared_ops)

        valid = []
        for _score, P, prepared_ops in sorted(dedup_best.values(), key=lambda x: x[0]):
            if _bh._check_prepared_ops_fast(g_ops_by_rot, prepared_ops, p0_n):
                valid.append((P, p0))
                continue

            survivors = _bh._filter_shift_pairs_fast(g_ops_by_rot, prepared_ops, p_nontrivial_pairs)
            if survivors:
                valid.append((P, survivors[0][0]))

        if not valid:
            continue

        by_norm_class = {}
        for P, p in valid:
            norm_key = _canonical_normalizer_key(sg, P, p, normalizer_ops)
            score = _bh._candidate_choice_score(ita, ita, index, P, p)
            prev = by_norm_class.get(norm_key)
            if prev is None or score < prev[0]:
                by_norm_class[norm_key] = (score, P, p)

        classes = sorted(by_norm_class.values(), key=lambda item: item[0])
        for _score, P, p in classes:
            items.append(_serialize_transform_entry(sgi, sg, index, P, p))

    return {"items": items}


def _valid_transforms_for_ita(ita):
    return _valid_transforms_for_group(sgtbx.space_group_info(number=ita), _G_MAX_INDEX)


def _worker_one(ita):
    return str(ita), _valid_transforms_for_ita(ita)


def main():
    args = _parse_args()
    global _G_MAX_INDEX

    if args.max_index < 1:
        raise ValueError("--max-index must be >= 1")
    _G_MAX_INDEX = int(args.max_index)

    if args.from_it:
        ita_numbers = sorted(set(args.from_it))
    else:
        ita_numbers = list(range(1, 231))

    invalid = [n for n in ita_numbers if n < 1 or n > 230]
    if invalid:
        raise ValueError(f"IT numbers out of range 1..230: {invalid}")

    workers = max(1, int(args.workers))
    total = len(ita_numbers)

    print(
        f"Computing isomorphic subgroup transforms for {total} IT settings "
        f"(max index {args.max_index}) using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    result_map = {}

    if workers == 1:
        iterator = map(_worker_one, ita_numbers)
        pool = None
    else:
        pool = mp.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(args.max_index,),
        )
        iterator = pool.imap_unordered(_worker_one, ita_numbers)

    try:
        for done, (ita_key, payload) in enumerate(iterator, 1):
            result_map[ita_key] = payload
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  [{done:3d}/{total}] IT {ita_key:>3s} " f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    output = {str(ita): result_map[str(ita)] for ita in ita_numbers}

    out_path = resolve_output_path(
        args.output, str(Path(__file__).resolve().parents[2] / "build-data/isomorphic_subgroups_std"), args.pretty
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
