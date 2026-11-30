#!/usr/bin/env python3
"""Generate isomorphic subgroup transforms for IT std settings.

For each IT space-group number and each index ``1..max_index`` (default 9)
this lists one transformation ``(P, p)`` per class of subgroups of the same
space-group type, where two subgroups are in the same class when they are
conjugate under the Euclidean normalizer of the group.  ``(P, p)`` follows the
project convention ``x_G = P x_H + p``: the listed subgroup is
``(P, p) G (P, p)^-1``.

The table is complete by construction, not by search:

1. every sublattice of the given index that is invariant under the point group
   is enumerated, and on each every klassengleiche subgroup (an isomorphic
   subgroup has the full point group, so it is klassengleich);
2. the subgroups are partitioned into orbits under conjugation by the
   Euclidean normalizer for a generic metric: the operations of the group
   itself *including its lattice translations*, the additional generators
   tabulated by cctbx, and the normalizer translations (permissible origin
   shifts);
3. orbits whose members are of the same space-group type as the group are
   kept (the enantiomorphic partner is a different type and is not listed);
4. each kept orbit gets one representative transformation.

The representative is taken from the bounded candidate pool of the
Bärnighausen engine when the pool reaches the orbit (the best-ranked pool
candidate, which keeps the matrices conventional and stable); otherwise it is
derived from an explicit subgroup of the orbit and ranked with the same score.
Every representative is checked exactly against the enumerated subgroups.

The Euclidean normalizer is the one for a generic metric of the lattice type.
For triclinic, monoclinic and orthorhombic groups, classes that only a
specialised metric (or the affine normalizer) would relate are listed
separately.

Each item carries ``is_maximal``: whether the listed subgroup is a maximal
subgroup of the group, i.e. a proper subgroup with no subgroup strictly in
between.  For a subgroup with the full point group this holds exactly when no
lattice invariant under the point group lies strictly between the two
translation lattices; the flag is computed from that criterion, not from the
index (subgroups of index 4 and 9 occur both maximal and non-maximal, those of
index 6 and 8 are never maximal, those of index 2, 3, 5 and 7 always are).
The index-1 item is the group itself and has ``is_maximal = false``.

Output shape
------------
{
  "<ita>": {
    "items": [
      {
        "index": <int>,
        "is_maximal": <bool>,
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

Items are ordered by index and, within an index, by the ranking score of the
representative.  All values are serialized as exact strings so Fractions
round-trip losslessly.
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
from data_generators import subgroup_embedding as _se
from data_generators.affine_transformation import wrap_basis_transform
from data_generators.euclidean_normalizer import discrete_normalizer_translations
from data_generators.integer_lattice import rational_lattice_basis, reduce_mod_lattice
from data_generators.json_io import resolve_output_path, write_jsonld_entries

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"


_G_MAX_INDEX = 9

# For an orbit the candidate pool does not reach, representatives are derived
# from at most this many of its subgroups (in canonical order), using every
# transformation the embedding routine offers for each, and the best-ranked
# one is kept.
_DERIVED_MEMBER_LIMIT = 12

_IDENTITY3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate isomorphic subgroup transforms for IT std settings up to a maximum index: "
            "one representative per class under the Euclidean normalizer."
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


def euclidean_normalizer_generators(sgi, parent=None):
    """Affine maps generating the generic-metric Euclidean normalizer of ``sgi``.

    The set contains the coset representatives and the lattice basis
    translations of the group itself, the additional normalizer generators
    tabulated by cctbx, and the discrete normalizer translations.  Continuous
    normalizer translations commute with every operation of the group (they
    lie in the common fixed space of the point group) and therefore conjugate
    every subgroup to itself; they are not needed.
    """
    if parent is None:
        parent = _se.ParentGroup(sgi)
    generators = list(parent.conjugation_generators())
    for op in sgi.type().addl_generators_of_euclidean_normalizer(True, True):
        rotation = op.r()
        translation = op.t()
        generators.append(
            (
                tuple(tuple(Fraction(rotation.num()[3 * i + j], rotation.den()) for j in range(3)) for i in range(3)),
                tuple(Fraction(translation.num()[i], translation.den()) for i in range(3)),
            )
        )
    generators.extend((_IDENTITY3, vector) for vector in discrete_normalizer_translations(sgi.group()))
    return generators


def isomorphic_subgroup_classes(sgi, index, *, parent=None, generators=None):
    """All subgroups of ``sgi`` of the given index and of its own type, grouped into normalizer classes.

    Returns ``(classes, class_of)``: ``classes`` is a list of lists of
    :class:`~data_generators.subgroup_embedding.ExplicitSubgroup` (members in
    canonical order, classes ordered by their first member) covering *every*
    klassengleiche subgroup of that index, and ``class_of`` maps each subgroup
    to its position in ``classes``.  Use :func:`class_is_same_type` to select
    the classes of the group's own type.
    """
    if parent is None:
        parent = _se.ParentGroup(sgi)
    if generators is None:
        generators = euclidean_normalizer_generators(sgi, parent)
    subgroups = []
    for sublattice in parent.invariant_sublattices(index):
        subgroups.extend(parent.klassengleiche_subgroups(sublattice))
    subgroups.sort(key=lambda subgroup: subgroup.sort_key())
    labels = _se.conjugation_orbits(subgroups, generators, closed=True)
    classes: list[list] = [[] for _ in range(max(labels, default=-1) + 1)]
    for subgroup, label in zip(subgroups, labels):
        classes[label].append(subgroup)
    class_of = {subgroup: label for subgroup, label in zip(subgroups, labels)}
    return classes, class_of


def class_is_same_type(members, ita):
    """Whether the subgroups of one normalizer class have space-group type ``ita``.

    Conjugate groups have the same type, so one member decides.
    """
    return _se.classify_subgroup(members[0]) == int(ita)


def _integral_matrix(matrix):
    """Return a list-of-lists matrix with ``int`` entries where exact, ``Fraction`` otherwise."""
    return [[int(v) if Fraction(v).denominator == 1 else Fraction(v) for v in row] for row in matrix]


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


def _serialize_transform_entry(sgi, sg, index, P, p, is_maximal):
    matrix = _serialize_matrix(P)
    shift = _serialize_shift(p)
    splitting = _convert(_bh._wyckoff_splitting(sgi, sg, sgi, sg, P, p))
    return wrap_basis_transform(
        {
            "index": index,
            "is_maximal": bool(is_maximal),
            "wyckoff_splitting": splitting,
            "matrix": matrix,
            "vector": shift,
        }
    )


def _pool_transforms(sgi, index):
    """Valid ``(P, p)`` from the bounded candidate pool of the Bärnighausen engine.

    One tested origin is kept per linear candidate.  The pool is not complete;
    it only supplies conventional-looking representatives for the classes it
    happens to reach.
    """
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

    dedup_best = {}
    for P in _bh._candidate_P_matrices(index):
        P_np = np.array(P, dtype=np.int64)
        if not _bh._lattice_compat_scaled(P_np, 1, cen_nums, cen_nums):
            continue

        P_adj = np.array(_bh._adj3(P), dtype=np.int64)
        # The engine's own key only covers the p-independent part; candidates are
        # deduplicated here by the embedded subgroup itself.
        ok, _, prepared_ops = _bh._prepare_candidate_ops_precomputed(h_ops_np, P_np, P_adj, index, _bh._TRANS_DEN)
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
    return valid


def _derived_transforms(members, ita):
    """Transformations for a class the candidate pool does not reach, from explicit subgroups."""
    out = []
    for member in members[:_DERIVED_MEMBER_LIMIT]:
        for matrix, origin in _se.embedding_transforms(member, ita):
            out.append((_integral_matrix(matrix), [Fraction(v) for v in origin]))
    return out


def class_representatives(sgi, index, *, parent=None, generators=None):
    """One ``(P, p)`` per normalizer class of same-type subgroups of the given index.

    Returns a list of ``(score, P, p, n_subgroups, from_pool)`` sorted by score.
    """
    ita = sgi.type().number()
    classes, class_of = isomorphic_subgroup_classes(sgi, index, parent=parent, generators=generators)

    best: dict[int, tuple] = {}
    for P, p in _pool_transforms(sgi, index):
        subgroup = _se.subgroup_from_transform(ita, P, p)
        label = class_of.get(subgroup)
        if label is None:
            raise RuntimeError(f"IT {ita} index {index}: pool transform {P}, {p} is not an enumerated subgroup")
        score = _bh._candidate_choice_score(ita, ita, index, P, p)
        if label not in best or score < best[label][0]:
            best[label] = (score, P, list(p), len(classes[label]), True)

    for label, members in enumerate(classes):
        if label in best or not class_is_same_type(members, ita):
            continue
        for P, p in _derived_transforms(members, ita):
            if class_of.get(_se.subgroup_from_transform(ita, P, p)) != label:
                raise RuntimeError(f"IT {ita} index {index}: derived transform left its subgroup class")
            score = _bh._candidate_choice_score(ita, ita, index, P, p)
            if label not in best or score < best[label][0]:
                best[label] = (score, P, p, len(members), False)

    return sorted(best.values(), key=lambda item: item[0])


def transform_is_maximal(sgi, P, p, *, parent=None):
    """Whether the isomorphic subgroup ``(P, p) G (P, p)^-1`` of ``sgi`` is a maximal subgroup.

    ``sgi`` must be in the standard setting of its type.  The answer comes from
    the translation lattice of the explicit subgroup (see
    :meth:`~data_generators.subgroup_embedding.ParentGroup.klassengleiche_is_maximal`),
    not from the index.
    """
    if parent is None:
        parent = _se.ParentGroup(sgi)
    subgroup = _se.subgroup_from_transform(sgi.type().number(), P, p)
    return parent.klassengleiche_is_maximal(subgroup)


def _valid_transforms_for_group(sgi, max_index):
    """Complete class-representative table for one group in its standard setting."""
    sg = sgi.type().group()
    parent = _se.ParentGroup(sgi)
    generators = euclidean_normalizer_generators(sgi, parent)
    items = []
    for index in range(1, max_index + 1):
        for _score, P, p, _size, _from_pool in class_representatives(sgi, index, parent=parent, generators=generators):
            is_maximal = transform_is_maximal(sgi, P, p, parent=parent)
            items.append(_serialize_transform_entry(sgi, sg, index, P, p, is_maximal))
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
