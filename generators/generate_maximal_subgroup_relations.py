#!/usr/bin/env python3
"""Generate maximal_subgroup_relations.json.

This script computes subgroup relations between ITA space-group numbers in
their standard reference settings and writes only maximal relations:

    ITA number -> sorted list of ITA numbers that are maximal subgroups

The output may include self-relations (G -> G) for isomorphic maximal
subgroups at indices such as 2, 3, 5, 7, or 9.

Computation is done from cctbx group operations plus reference-setting
selection from data/spacegroup_data.json. No validation-data files are used.

Run from data/ (same convention as other generators):

    cd data && python ../generators/generate_maximal_subgroup_relations.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup: allow running from data/ with script in generators/
# ---------------------------------------------------------------------------

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
sys.path.insert(0, str(_ROOT))

# ---------------------------------------------------------------------------
# Imports (numpy must be imported after cctbx: native library init order)
# ---------------------------------------------------------------------------

from cctbx import sgtbx
import numpy as np
import generators.barnighausen as _bh
from cctbx.sgtbx import subgroups as _sg_subgroups


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_DETS = (1, 2, 3, 4, 5, 7, 9)
_ITA_INDEX_SET = frozenset({2, 3, 4, 5, 7, 9})
_PRIME_INDICES = frozenset({2, 3, 5, 7})
_I3_NP = np.eye(3, dtype=np.int64)

_SYSTEM_RANK = {
    "triclinic": 0,
    "monoclinic": 1,
    "orthorhombic": 2,
    "tetragonal": 3,
    "trigonal": 3,
    "hexagonal": 4,
    "cubic": 5,
}

_CENTER_MULT = {
    "P": 1,
    "A": 2,
    "B": 2,
    "C": 2,
    "I": 2,
    "R": 3,
    "F": 4,
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpaceGroupMeta:
    order_z: int
    pg_order: int
    rank: int
    centering_mult: int
    centering_vecs: tuple[tuple[Fraction, Fraction, Fraction], ...]
    g_ops_set: frozenset
    h_ops_np: tuple[tuple[np.ndarray, np.ndarray], ...]


# ---------------------------------------------------------------------------
# Matrix utilities
# ---------------------------------------------------------------------------


def _det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _adj3(m):
    result = [[0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            rows = [r for r in range(3) if r != i]
            cols = [c for c in range(3) if c != j]
            cof = ((-1) ** (i + j)) * (
                m[rows[0]][cols[0]] * m[rows[1]][cols[1]]
                - m[rows[0]][cols[1]] * m[rows[1]][cols[0]]
            )
            result[j][i] = cof
    return result


def _mul3(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _frac_mat(m):
    return [[Fraction(m[i][j]) for j in range(3)] for i in range(3)]


def _mv3(m, v):
    return [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]


def _expr_row(row):
    vars_ = "xyz"
    terms = []
    for c, v in zip(row, vars_):
        if c == 0:
            continue
        if c == 1:
            terms.append(v)
        elif c == -1:
            terms.append(f"-{v}")
        else:
            terms.append(f"{c}*{v}")
    if not terms:
        return "0"
    s = terms[0]
    for t in terms[1:]:
        s += t if t.startswith("-") else "+" + t
    return s


def _p_to_cb_op(p_mat):
    det = _det3(p_mat)
    adj = _adj3(p_mat)
    inv = [[Fraction(adj[i][j], det) for j in range(3)] for i in range(3)]
    return sgtbx.change_of_basis_op(",".join(_expr_row(row) for row in inv))


def _remove_lattice_translations(group, t_den):
    result = sgtbx.space_group(hall_symbol="P1", t_den=t_den)
    for i_inv in range(group.f_inv()):
        for i_smx in range(group.n_smx()):
            result.expand_smx(group(0, i_inv, i_smx))
    result.make_tidy()
    return result


# ---------------------------------------------------------------------------
# Candidate P matrices
# ---------------------------------------------------------------------------


def _candidate_p_matrices(det_values):
    # Reuse the mature candidate enumeration from barnighausen.py:
    # it includes additional crystallographic basis transforms that are not
    # captured by a plain signed-permutation × HNF construction.
    return {n: _bh._candidate_P_matrices(n) for n in det_values}


# ---------------------------------------------------------------------------
# Group-operation helpers
# ---------------------------------------------------------------------------


def _crystal_system(n):
    if n <= 2:
        return "triclinic"
    if n <= 15:
        return "monoclinic"
    if n <= 74:
        return "orthorhombic"
    if n <= 142:
        return "tetragonal"
    if n <= 167:
        return "trigonal"
    if n <= 194:
        return "hexagonal"
    return "cubic"


def _centering_vecs(sg):
    vecs = []
    for op in sg:
        r = list(op.r().as_double())
        is_id = all(abs(r[3 * i + j] - (1 if i == j else 0)) < 1e-10 for i in range(3) for j in range(3))
        if is_id:
            t = list(op.t().as_double())
            vecs.append(tuple(Fraction(round(x * 12), 12) for x in t))
    return tuple(vecs)


def _precompute_g_ops(sg):
    ops = set()
    for op in sg:
        r = tuple(int(round(x)) for x in op.r().as_double())
        t = tuple(int(round(x * 12)) % 12 for x in op.t().as_double())
        ops.add((r, t))
    return frozenset(ops)


def _precompute_h_ops(sg):
    ops = []
    for op in sg:
        r = np.array([round(x) for x in op.r().as_double()], dtype=np.int64).reshape(3, 3)
        t = np.array([round(x * 12) for x in op.t().as_double()], dtype=np.int64)
        ops.append((r, t))
    return tuple(ops)


# ---------------------------------------------------------------------------
# Embedding checks
# ---------------------------------------------------------------------------


def _lattice_compat(p_mat, cen_g, cen_h):
    p_frac = _frac_mat(p_mat)
    cen_g_set = set(cen_g)
    for v_h in cen_h:
        if all(x == 0 for x in v_h):
            continue
        pv = _mv3(p_frac, list(v_h))
        if tuple(x % 1 for x in pv) not in cen_g_set:
            return False
    return True


def _precompute_for_p(h_ops_np, p_mat):
    det = _det3(p_mat)
    if det == 0:
        return None

    p_np = np.array(p_mat, dtype=np.int64)
    p_adj = np.array(_adj3(p_mat), dtype=np.int64)

    n_ops = len(h_ops_np)
    i_minus_r_g = np.empty((n_ops, 3, 3), dtype=np.int64)
    p_t_h = np.empty((n_ops, 3), dtype=np.int64)
    r_keys = []
    seen = set()

    for i, (r_h, t_h_n) in enumerate(h_ops_np):
        r_g_det = p_np @ r_h @ p_adj
        if np.any(r_g_det % det != 0):
            return None
        r_g_n = r_g_det // det
        p_t_h_n = p_np @ t_h_n

        r_key = tuple(r_g_n.flatten().tolist())
        p_t_h_key = tuple(p_t_h_n.tolist())
        inj_key = (r_key, p_t_h_key)
        if inj_key in seen:
            return None
        seen.add(inj_key)

        i_minus_r_g[i] = _I3_NP - r_g_n
        p_t_h[i] = p_t_h_n
        r_keys.append(r_key)

    return (r_keys, i_minus_r_g, p_t_h)


def _check_p0_precomp(g_ops_set, precomp):
    r_keys, _imrg, p_t_h = precomp
    for r_key, t_arr in zip(r_keys, p_t_h):
        if (r_key, tuple((t_arr % 12).tolist())) not in g_ops_set:
            return False
    return True


def _check_precomp(g_ops_set, precomp, p_n):
    r_keys, i_minus_r_g, p_t_h = precomp
    t_g = (i_minus_r_g @ p_n + p_t_h) % 12
    for r_key, t_arr in zip(r_keys, t_g):
        if (r_key, tuple(t_arr.tolist())) not in g_ops_set:
            return False
    return True


# ---------------------------------------------------------------------------
# Origin shifts
# ---------------------------------------------------------------------------


def _origin_shifts_nontrivial_num():
    seen = set()
    shifts = []

    def _add(p):
        if p not in seen:
            seen.add(p)
            shifts.append(p)

    vals = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1, 3), Fraction(2, 3)]
    zero = Fraction(0)

    for v in vals:
        for perm in [(v, zero, zero), (zero, v, zero), (zero, zero, v)]:
            _add(perm)

    twovals = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
    for a in twovals:
        for b in twovals:
            for perm in [(a, b, zero), (a, zero, b), (zero, a, b)]:
                _add(perm)

    for a in twovals:
        for b in twovals:
            for c in twovals:
                _add((a, b, c))

    return tuple(np.array([int(x * 12) for x in p], dtype=np.int64) for p in shifts)


# ---------------------------------------------------------------------------
# Pair pre-filter
# ---------------------------------------------------------------------------


def _possible_subgroup(g_meta: SpaceGroupMeta, h_meta: SpaceGroupMeta):
    if not (
        g_meta.pg_order % h_meta.pg_order == 0
        and h_meta.rank <= g_meta.rank
    ):
        return False
    if h_meta.centering_mult <= g_meta.centering_mult:
        return True
    return (g_meta.pg_order == h_meta.pg_order) or (g_meta.rank > h_meta.rank)


# ---------------------------------------------------------------------------
# Worker globals
# ---------------------------------------------------------------------------

_W_META: dict[int, SpaceGroupMeta] = {}
_W_CANDIDATES: dict[int, list] = {}
_W_DETS: tuple[int, ...] = ()
_W_SHIFTS_NUM = ()
_W_NUMBERS: tuple[int, ...] = ()
_W_NUMBERS_SET: frozenset[int] = frozenset()


def _worker_init(meta, candidates, dets, shifts_num, numbers):
    global _W_META, _W_CANDIDATES, _W_DETS, _W_SHIFTS_NUM, _W_NUMBERS, _W_NUMBERS_SET
    _W_META = meta
    _W_CANDIDATES = candidates
    _W_DETS = dets
    _W_SHIFTS_NUM = shifts_num
    _W_NUMBERS = numbers
    _W_NUMBERS_SET = frozenset(numbers)


def _process_h(h):
    h_meta = _W_META[h]

    precomp_by_det = {}
    for det in _W_DETS:
        valid = []
        for p_mat in _W_CANDIDATES[det]:
            precomp = _precompute_for_p(h_meta.h_ops_np, p_mat)
            if precomp is not None:
                valid.append((p_mat, precomp))
        precomp_by_det[det] = valid

    relations = []
    for g in _W_NUMBERS:
        g_meta = _W_META[g]
        if not _possible_subgroup(g_meta, h_meta):
            continue

        det_to_idx = {}
        for det in _W_DETS:
            numerator = g_meta.order_z * det
            if numerator % h_meta.order_z != 0:
                continue
            idx = numerator // h_meta.order_z
            if idx in _ITA_INDEX_SET:
                det_to_idx[det] = idx

        dets = tuple(det_to_idx)
        if not dets:
            continue

        found_indices = set()
        for det in dets:
            idx = det_to_idx[det]
            for p_mat, precomp in precomp_by_det[det]:
                if not _lattice_compat(p_mat, g_meta.centering_vecs, h_meta.centering_vecs):
                    continue
                if _check_p0_precomp(g_meta.g_ops_set, precomp):
                    found_indices.add(idx)
                    break
                for p_n in _W_SHIFTS_NUM:
                    if _check_precomp(g_meta.g_ops_set, precomp, p_n):
                        found_indices.add(idx)
                        break
                if idx in found_indices:
                    break

        if found_indices:
            relations.append((g, h, tuple(sorted(found_indices))))

    return h, relations


def _closure_indices_for_g(args):
    g, det_values, cb_ops_by_det = args
    numbers_set = _W_NUMBERS_SET

    info_g = sgtbx.space_group_info(number=g)
    g_group = info_g.group()
    order_g = g_group.order_z()

    base_groups = _sg_subgroups.subgroups(info_g).groups_parent_setting()
    base_groups.append(g_group)

    # Deduplicate subgroup settings by Hall symbol to avoid redundant loops.
    uniq = []
    seen = set()
    for subgroup in base_groups:
        try:
            key = sgtbx.space_group_info(group=subgroup).type().hall_symbol()
        except RuntimeError:
            key = str(subgroup)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(subgroup)

    found = {}
    for subgroup in uniq:
        t_den = subgroup.t_den()
        for det in det_values:
            idx_num = order_g * det
            for cb_op in cb_ops_by_det[det]:
                try:
                    transformed = subgroup.change_basis(cb_op)
                except RuntimeError:
                    continue

                variants = [transformed]
                try:
                    variants.append(_remove_lattice_translations(transformed, t_den))
                except RuntimeError:
                    pass

                for variant in variants:
                    try:
                        h = sgtbx.space_group_info(group=variant).type().number()
                    except RuntimeError:
                        continue
                    if h not in numbers_set:
                        continue

                    order_h_setting = variant.order_z()
                    if order_h_setting <= 0:
                        continue
                    if idx_num % order_h_setting != 0:
                        continue
                    idx = idx_num // order_h_setting
                    if idx not in _ITA_INDEX_SET:
                        continue

                    found.setdefault(h, set()).add(idx)

    return g, found


# ---------------------------------------------------------------------------
# Reference-setting validation
# ---------------------------------------------------------------------------


def _validate_reference_settings(spacegroup_data_path: Path):
    with open(spacegroup_data_path, encoding="utf-8") as f:
        data = json.load(f)

    refs = {}
    for payload in data.values():
        if not payload.get("is_reference_setting"):
            continue
        ita = int(payload["ita_number"])
        refs.setdefault(ita, 0)
        refs[ita] += 1

    missing = [n for n in range(1, 231) if refs.get(n, 0) == 0]
    multi = [n for n in range(1, 231) if refs.get(n, 0) > 1]
    if missing or multi:
        raise RuntimeError(
            "spacegroup_data.json does not define exactly one reference setting "
            f"for each ITA number. missing={missing[:10]} multi={multi[:10]}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate maximal_subgroup_relations.json for ITA reference settings."
    )
    parser.add_argument(
        "--spacegroup-data",
        default="spacegroup_data.json",
        type=Path,
        help="Path to spacegroup_data.json (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default="maximal_subgroup_relations.json",
        type=Path,
        help="Output JSON path (default: %(default)s)",
    )
    parser.add_argument(
        "--determinants",
        default=",".join(str(x) for x in _DEFAULT_DETS),
        help="Comma-separated positive determinant values for P search (default: %(default)s)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes (default: CPU count)",
    )
    parser.add_argument(
        "--max-spacegroup",
        type=int,
        default=230,
        help="Debug: restrict computation to ITA numbers 1..N (default: %(default)s)",
    )
    args = parser.parse_args()

    det_values = tuple(sorted({int(x) for x in args.determinants.split(",") if x.strip()}))
    if not det_values or any(d <= 0 for d in det_values):
        raise ValueError("--determinants must be a comma-separated list of positive integers.")

    nmax = max(1, min(230, args.max_spacegroup))
    numbers = tuple(range(1, nmax + 1))

    print(f"Validating reference settings in {args.spacegroup_data} ...", flush=True)
    _validate_reference_settings(args.spacegroup_data)

    print(f"Building candidate P matrices for determinants {det_values} ...", flush=True)
    t0 = time.monotonic()
    candidates = _candidate_p_matrices(det_values)
    for det in det_values:
        print(f"  det={det}: {len(candidates[det])} matrices", flush=True)
    print(f"  done in {time.monotonic() - t0:.2f}s", flush=True)

    print("Precomputing per-space-group metadata ...", flush=True)
    t1 = time.monotonic()
    meta = {}
    for n in numbers:
        info = sgtbx.space_group_info(number=n)
        sg = info.type().group()
        symbol = info.symbol_and_number().split()[0]
        meta[n] = SpaceGroupMeta(
            order_z=sg.order_z(),
            pg_order=sg.build_derived_point_group().order_z(),
            rank=_SYSTEM_RANK[_crystal_system(n)],
            centering_mult=_CENTER_MULT[symbol[0]],
            centering_vecs=_centering_vecs(sg),
            g_ops_set=_precompute_g_ops(sg),
            h_ops_np=_precompute_h_ops(sg),
        )
    print(f"  done in {time.monotonic() - t1:.2f}s", flush=True)

    shifts_num = _origin_shifts_nontrivial_num()
    print(f"Using {len(shifts_num)} non-trivial origin-shift candidates (+ p=0).", flush=True)

    print(f"Searching relations with {args.jobs} workers over {len(numbers)} subgroup targets ...", flush=True)
    t2 = time.monotonic()
    pair_indices = {}
    cb_ops_by_det = {}
    for det in det_values:
        cb_ops = []
        for p_mat in candidates[det]:
            try:
                cb_ops.append(_p_to_cb_op(p_mat))
            except RuntimeError:
                continue
        cb_ops_by_det[det] = tuple(cb_ops)

    def _merge_relations(relations):
        for g, h, idxs in relations:
            key = (g, h)
            prev = pair_indices.get(key)
            if prev is None:
                pair_indices[key] = set(idxs)
            else:
                prev.update(idxs)

    if args.jobs <= 1:
        _worker_init(meta, candidates, det_values, shifts_num, numbers)
        for done, _h in enumerate(numbers, 1):
            _h, relations = _process_h(_h)
            _merge_relations(relations)
            if done % 10 == 0 or done == len(numbers):
                elapsed = time.monotonic() - t2
                print(
                    f"  processed {done:3d}/{len(numbers)} subgroup targets"
                    f"  edges={len(pair_indices)}"
                    f"  elapsed={elapsed:.1f}s",
                    flush=True,
                )
    else:
        try:
            with mp.Pool(
                processes=max(1, args.jobs),
                initializer=_worker_init,
                initargs=(meta, candidates, det_values, shifts_num, numbers),
            ) as pool:
                for done, (_h, relations) in enumerate(pool.imap_unordered(_process_h, numbers, chunksize=1), 1):
                    _merge_relations(relations)
                    if done % 10 == 0 or done == len(numbers):
                        elapsed = time.monotonic() - t2
                        print(
                            f"  processed {done:3d}/{len(numbers)} subgroup targets"
                            f"  edges={len(pair_indices)}"
                            f"  elapsed={elapsed:.1f}s",
                            flush=True,
                        )
        except PermissionError:
            print(
                "  multiprocessing is unavailable in this environment; "
                "falling back to threaded workers.",
                flush=True,
            )
            _worker_init(meta, candidates, det_values, shifts_num, numbers)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
                futures = [executor.submit(_process_h, h) for h in numbers]
                for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    _h, relations = future.result()
                    _merge_relations(relations)
                    if done % 10 == 0 or done == len(numbers):
                        elapsed = time.monotonic() - t2
                        print(
                            f"  processed {done:3d}/{len(numbers)} subgroup targets"
                            f"  edges={len(pair_indices)}"
                            f"  elapsed={elapsed:.1f}s",
                            flush=True,
                        )

    print(f"Relation search done in {time.monotonic() - t2:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Closure supplement:
    # Starting from explicit subgroup closures of each supergroup, apply
    # supercell/basis transforms and record additional ITA-index relations
    # using the transformed subgroup setting order_z.
    #
    # This recovers relations where using only reference-setting order_z(H)
    # overestimates the index (common for centering/screw re-settings).
    # ------------------------------------------------------------------
    print("Applying closure-based supplement ...", flush=True)
    t3 = time.monotonic()
    added_pairs = 0
    added_indices = 0

    def _merge_closure(g, found):
        nonlocal added_pairs, added_indices
        for h, idxs in found.items():
            key = (g, h)
            prev = pair_indices.get(key)
            if prev is None:
                pair_indices[key] = set(idxs)
                added_pairs += 1
                added_indices += len(idxs)
            else:
                before = len(prev)
                prev.update(idxs)
                added_indices += len(prev) - before

    closure_args = [(g, det_values, cb_ops_by_det) for g in numbers]
    if args.jobs <= 1:
        _worker_init(meta, candidates, det_values, shifts_num, numbers)
        for done, cargs in enumerate(closure_args, 1):
            g, found = _closure_indices_for_g(cargs)
            _merge_closure(g, found)
            if done % 10 == 0 or done == len(numbers):
                print(
                    f"  closure [{done:3d}/{len(numbers)}] pairs={len(pair_indices)}",
                    flush=True,
                )
    else:
        _worker_init(meta, candidates, det_values, shifts_num, numbers)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
            futures = [executor.submit(_closure_indices_for_g, cargs) for cargs in closure_args]
            for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                g, found = future.result()
                _merge_closure(g, found)
                if done % 10 == 0 or done == len(numbers):
                    print(
                        f"  closure [{done:3d}/{len(numbers)}] pairs={len(pair_indices)}",
                        flush=True,
                    )

    print(
        f"Closure supplement done in {time.monotonic() - t3:.1f}s"
        f"  (+{added_pairs} pairs, +{added_indices} indices)",
        flush=True,
    )

    print("Computing maximal relations (index-aware filter) ...", flush=True)
    adjacency = {n: set() for n in numbers}
    for g, h in pair_indices:
        adjacency[g].add(h)

    maximal_pairs = set()
    for g, h in pair_indices:
        indices = pair_indices[(g, h)]
        if indices & _PRIME_INDICES:
            maximal_pairs.add((g, h))
            continue
        is_maximal = not any(
            m != g and m != h and h in adjacency[m]
            for m in adjacency[g]
        )
        if is_maximal:
            maximal_pairs.add((g, h))

    maximal = {
        g: sorted(h for h in numbers if (g, h) in maximal_pairs)
        for g in numbers
    }

    total_edges = sum(len(v) for v in maximal.values())
    print(f"Maximal-relation edges: {total_edges}", flush=True)

    print(f"Writing {args.output} ...", flush=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({str(k): maximal[k] for k in numbers}, f, indent=2)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
