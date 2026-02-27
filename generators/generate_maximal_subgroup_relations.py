#!/usr/bin/env python3
"""Generate maximal_subgroup_relations.json.

This generator builds a space-group -> maximal-subgroup map for ITA numbers
in the standard ITA reference settings.

Strategy:
1. Build a baseline maximal map from barnighausen_step (same core relation
   engine as group_to_subgroup_map generation).
2. Apply a closure-based supplement from cctbx subgroup operator sets under
   additional basis transforms to recover relations that are often missed by
   pure pairwise affine search (especially centering / setting changes).
3. Merge with an index-aware, configurable composite-index filter.

Output format:
    {
      "1":   [ ... ],
      "2":   [ ... ],
      ...
      "230": [ ... ]
    }

Values are sorted ITA integers; self-relations may appear for isomorphic
maximal subgroups.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup: allow running from data/ with script in generators/
# ---------------------------------------------------------------------------

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
sys.path.insert(0, str(_ROOT))

# ---------------------------------------------------------------------------
# Imports (numpy must follow cctbx in this code base)
# ---------------------------------------------------------------------------

from cctbx import sgtbx
from cctbx.sgtbx import subgroups as _sg_subgroups
import generators.barnighausen as _bh
from generators.barnighausen import barnighausen_step


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ITA_INDEX_SET = frozenset({2, 3, 4, 5, 7, 9})
_PRIME_INDICES = frozenset({2, 3, 5, 7})
_DEFAULT_CLOSURE_DETS = (1, 2, 3, 4)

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
# Reference-setting validation
# ---------------------------------------------------------------------------


def _validate_reference_settings(spacegroup_data_path: Path) -> None:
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
# Baseline pre-filter (same crystallographic necessary conditions)
# ---------------------------------------------------------------------------


def _crystal_system(n: int) -> str:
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


def _sg_prefilter_data(n: int) -> dict[str, int]:
    info = sgtbx.space_group_info(number=n)
    sg = info.group()
    pg = sg.build_derived_point_group()
    hm = info.symbol_and_number().split()[0]
    return {
        "pgorder": pg.order_z(),
        "rank": _SYSTEM_RANK[_crystal_system(n)],
        "cmult": _CENTER_MULT[hm[0]],
    }


_SG_PREFILTER = {n: _sg_prefilter_data(n) for n in range(1, 231)}


def _possible_subgroup(g: int, h: int) -> bool:
    pg, ph = _SG_PREFILTER[g], _SG_PREFILTER[h]
    if not (pg["pgorder"] % ph["pgorder"] == 0 and ph["rank"] <= pg["rank"]):
        return False
    if ph["cmult"] <= pg["cmult"]:
        return True
    return (pg["pgorder"] == ph["pgorder"]) or (pg["rank"] > ph["rank"])


# ---------------------------------------------------------------------------
# Baseline generation from barnighausen_step
# ---------------------------------------------------------------------------


def _bh_worker(pair: tuple[int, int]) -> tuple[int, int, bool]:
    g, h = pair
    return g, h, bool(barnighausen_step(g, h))


def _load_bootstrap_map(path: Path | None, numbers: tuple[int, ...]) -> dict[int, set[int]] | None:
    if path is None or not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        raw = {int(k): set(v) for k, v in json.load(f).items()}
    if not all(n in raw for n in numbers):
        return None
    return {n: set(h for h in raw.get(n, set()) if h in numbers) for n in numbers}


def _compute_baseline_map(
    numbers: tuple[int, ...],
    jobs: int,
    bootstrap_map: Path | None,
) -> dict[int, set[int]]:
    maybe_bootstrap = _load_bootstrap_map(bootstrap_map, numbers)
    if maybe_bootstrap is not None:
        print(f"Using bootstrap baseline map from {bootstrap_map}", flush=True)
        return maybe_bootstrap

    print("No usable bootstrap map; computing baseline via barnighausen_step ...", flush=True)
    candidates = []
    for g in numbers:
        for h in numbers:
            if g == h or _possible_subgroup(g, h):
                candidates.append((g, h))

    print(f"Baseline candidate pairs: {len(candidates):,}", flush=True)
    baseline = {g: set() for g in numbers}

    t0 = time.monotonic()
    if jobs <= 1:
        for done, pair in enumerate(candidates, 1):
            g, h, ok = _bh_worker(pair)
            if ok:
                baseline[g].add(h)
            if done % 200 == 0 or done == len(candidates):
                elapsed = time.monotonic() - t0
                print(
                    f"  baseline [{done:6d}/{len(candidates)}]"
                    f"  edges={sum(len(v) for v in baseline.values())}"
                    f"  elapsed={elapsed:.1f}s",
                    flush=True,
                )
    else:
        try:
            with mp.Pool(processes=max(1, jobs)) as pool:
                for done, (g, h, ok) in enumerate(
                    pool.imap_unordered(_bh_worker, candidates, chunksize=4),
                    1,
                ):
                    if ok:
                        baseline[g].add(h)
                    if done % 200 == 0 or done == len(candidates):
                        elapsed = time.monotonic() - t0
                        print(
                            f"  baseline [{done:6d}/{len(candidates)}]"
                            f"  edges={sum(len(v) for v in baseline.values())}"
                            f"  elapsed={elapsed:.1f}s",
                            flush=True,
                        )
        except PermissionError:
            print(
                "  multiprocessing unavailable here; falling back to threaded baseline workers.",
                flush=True,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as executor:
                futures = [executor.submit(_bh_worker, pair) for pair in candidates]
                for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    g, h, ok = future.result()
                    if ok:
                        baseline[g].add(h)
                    if done % 200 == 0 or done == len(candidates):
                        elapsed = time.monotonic() - t0
                        print(
                            f"  baseline [{done:6d}/{len(candidates)}]"
                            f"  edges={sum(len(v) for v in baseline.values())}"
                            f"  elapsed={elapsed:.1f}s",
                            flush=True,
                        )

    print(f"Baseline done in {time.monotonic() - t0:.1f}s", flush=True)
    return baseline


# ---------------------------------------------------------------------------
# Matrix / cb-op utilities for closure supplement
# ---------------------------------------------------------------------------


def _det3(m: list[list[int]]) -> int:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _adj3(m: list[list[int]]) -> list[list[int]]:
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


def _expr_row(row: list[Fraction]) -> str:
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


def _p_to_cb_op(p_mat: list[list[int]]) -> sgtbx.change_of_basis_op:
    det = _det3(p_mat)
    adj = _adj3(p_mat)
    inv = [[Fraction(adj[i][j], det) for j in range(3)] for i in range(3)]
    return sgtbx.change_of_basis_op(",".join(_expr_row(row) for row in inv))


def _remove_lattice_translations(group: sgtbx.space_group, t_den: int) -> sgtbx.space_group:
    result = sgtbx.space_group(hall_symbol="P1", t_den=t_den)
    for i_inv in range(group.f_inv()):
        for i_smx in range(group.n_smx()):
            result.expand_smx(group(0, i_inv, i_smx))
    result.make_tidy()
    return result


# ---------------------------------------------------------------------------
# Closure supplement
# ---------------------------------------------------------------------------


def _build_cb_ops(det_values: tuple[int, ...]) -> dict[int, tuple[sgtbx.change_of_basis_op, ...]]:
    cb_ops_by_det: dict[int, tuple[sgtbx.change_of_basis_op, ...]] = {}
    for det in det_values:
        cb_ops = []
        for p_mat in _bh._candidate_P_matrices(det):
            try:
                cb_ops.append(_p_to_cb_op(p_mat))
            except RuntimeError:
                continue
        cb_ops_by_det[det] = tuple(cb_ops)
    return cb_ops_by_det


def _closure_for_g(
    g: int,
    numbers_set: frozenset[int],
    det_values: tuple[int, ...],
    cb_ops_by_det: dict[int, tuple[sgtbx.change_of_basis_op, ...]],
) -> tuple[int, dict[int, set[int]]]:
    info_g = sgtbx.space_group_info(number=g)
    g_group = info_g.group()
    order_g = g_group.order_z()

    base = _sg_subgroups.subgroups(info_g).groups_parent_setting()
    base.append(g_group)

    uniq = []
    seen = set()
    for subgroup in base:
        try:
            key = sgtbx.space_group_info(group=subgroup).type().hall_symbol()
        except RuntimeError:
            key = str(subgroup)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(subgroup)

    found: dict[int, set[int]] = {}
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

                    order_h = variant.order_z()
                    if order_h <= 0 or idx_num % order_h != 0:
                        continue
                    idx = idx_num // order_h
                    if idx not in _ITA_INDEX_SET:
                        continue
                    found.setdefault(h, set()).add(idx)

    return g, found


# ---------------------------------------------------------------------------
# Merge logic
# ---------------------------------------------------------------------------


def _merge_baseline_and_closure(
    numbers: tuple[int, ...],
    baseline: dict[int, set[int]],
    closure_idx: dict[tuple[int, int], set[int]],
    composite_filter: str,
) -> dict[int, list[int]]:
    old_pairs = {(g, h) for g in numbers for h in baseline.get(g, set())}
    old_adj = {g: set(baseline.get(g, set())) for g in numbers}

    cand_adj = None
    if composite_filter == "candidate_path":
        cand_adj = {g: set(old_adj[g]) for g in numbers}
        for g, h in closure_idx:
            cand_adj[g].add(h)

    keep = set(old_pairs)
    for (g, h), idxs in closure_idx.items():
        if (g, h) in keep:
            continue

        if idxs & _PRIME_INDICES:
            keep.add((g, h))
            continue

        if composite_filter == "none":
            keep.add((g, h))
            continue

        if composite_filter == "old_path":
            is_nonmax = any(
                m != g and m != h and h in old_adj.get(m, set())
                for m in old_adj.get(g, set())
            )
            if not is_nonmax:
                keep.add((g, h))
            continue

        if composite_filter == "candidate_path":
            assert cand_adj is not None
            is_nonmax = any(
                m != g and m != h and h in cand_adj.get(m, set())
                for m in cand_adj.get(g, set())
            )
            if not is_nonmax:
                keep.add((g, h))
            continue

        raise ValueError(f"Unknown composite filter: {composite_filter}")

    return {g: sorted(h for h in numbers if (g, h) in keep) for g in numbers}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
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
        "--bootstrap-map",
        default=Path("group_to_subgroup_map.json"),
        type=Path,
        help=(
            "Optional baseline bootstrap map. If present and complete, "
            "use it instead of recomputing barnighausen_step pairs."
        ),
    )
    parser.add_argument(
        "--closure-determinants",
        default=",".join(str(x) for x in _DEFAULT_CLOSURE_DETS),
        help=(
            "Comma-separated determinant values for closure supplement basis "
            "transforms (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--composite-filter",
        choices=("old_path", "candidate_path", "none"),
        default="old_path",
        help=(
            "How to filter closure additions that have only composite indices "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker count (default: CPU count)",
    )
    parser.add_argument(
        "--max-spacegroup",
        type=int,
        default=230,
        help="Debug: restrict computation to ITA numbers 1..N (default: %(default)s)",
    )
    args = parser.parse_args()

    det_values = tuple(sorted({int(x) for x in args.closure_determinants.split(",") if x.strip()}))
    if not det_values or any(d <= 0 for d in det_values):
        raise ValueError("--closure-determinants must be positive integers.")

    nmax = max(1, min(230, args.max_spacegroup))
    numbers = tuple(range(1, nmax + 1))
    numbers_set = frozenset(numbers)

    print(f"Validating reference settings in {args.spacegroup_data} ...", flush=True)
    _validate_reference_settings(args.spacegroup_data)

    baseline = _compute_baseline_map(numbers, args.jobs, args.bootstrap_map)
    baseline_edges = sum(len(v) for v in baseline.values())
    print(f"Baseline edges: {baseline_edges}", flush=True)

    print(f"Building closure transform cb-ops for determinants {det_values} ...", flush=True)
    t0 = time.monotonic()
    cb_ops_by_det = _build_cb_ops(det_values)
    for det in det_values:
        print(f"  det={det}: {len(cb_ops_by_det[det])} cb-ops", flush=True)
    print(f"  cb-op build done in {time.monotonic() - t0:.2f}s", flush=True)

    print("Running closure supplement ...", flush=True)
    t1 = time.monotonic()
    closure_idx: dict[tuple[int, int], set[int]] = {}

    def _merge_closure(g: int, found: dict[int, set[int]]) -> None:
        for h, idxs in found.items():
            closure_idx.setdefault((g, h), set()).update(idxs)

    # Threads are used here intentionally: cb_op objects are cctbx extension
    # objects and this avoids cross-process pickling complexity.
    max_workers = max(1, args.jobs)
    if max_workers == 1:
        for done, g in enumerate(numbers, 1):
            gg, found = _closure_for_g(g, numbers_set, det_values, cb_ops_by_det)
            _merge_closure(gg, found)
            if done % 10 == 0 or done == len(numbers):
                print(
                    f"  closure [{done:3d}/{len(numbers)}] pairs={len(closure_idx)}",
                    flush=True,
                )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(_closure_for_g, g, numbers_set, det_values, cb_ops_by_det)
                for g in numbers
            ]
            for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                g, found = future.result()
                _merge_closure(g, found)
                if done % 10 == 0 or done == len(numbers):
                    print(
                        f"  closure [{done:3d}/{len(numbers)}] pairs={len(closure_idx)}",
                        flush=True,
                    )

    print(
        f"Closure supplement done in {time.monotonic() - t1:.1f}s"
        f"  (pairs with index evidence: {len(closure_idx)})",
        flush=True,
    )

    print(
        f"Merging baseline + closure with composite filter '{args.composite_filter}' ...",
        flush=True,
    )
    merged = _merge_baseline_and_closure(
        numbers=numbers,
        baseline=baseline,
        closure_idx=closure_idx,
        composite_filter=args.composite_filter,
    )

    total_edges = sum(len(v) for v in merged.values())
    print(f"Final maximal-relation edges: {total_edges}", flush=True)

    print(f"Writing {args.output} ...", flush=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({str(k): merged[k] for k in numbers}, f, indent=2)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
