#!/usr/bin/env python3
"""generate_group_to_subgroup_map.py

Generate group_to_subgroup_map.json: for each ITA space group number (1–230),
the sorted list of ITA space group numbers H such that barnighausen_step(G, H)
returns a non-empty result at a maximal-subgroup index ∈ {2, 3, 4, 5, 7, 9}.

Includes:
  - t-subgroups (translationengleiche): H has smaller point group, det(P)=1
  - k-subgroups (klassengleiche): same point group; includes centering-change
    (e.g. P→C, I→P) and isomorphic subgroups (from_sg == to_sg, det(P) > 1)

Maximality filter: a pair (G, H) is kept only if there is no intermediate M
such that both (G, M) and (M, H) are also valid subgroup pairs.  This matches
the ITA definition of a maximal subgroup.

The file is a stable, pre-computed input to generate_barnighausen_hall.py,
letting it skip the expensive pair-filtering step on every regeneration run.

Run from the data/ directory, same convention as the other generators:

    cd data && python ../generators/generate_group_to_subgroup_map.py

Output
------
group_to_subgroup_map.json in the current working directory.

    {
      "1":   [],
      "2":   [1],
      "3":   [1, 2],
      ...
      "230": [...]
    }

All 230 ITA space group numbers appear as keys; values are sorted lists of
maximal subgroup ITA numbers (may include the same number as the key for
isomorphic subgroups).
"""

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

_GEN_DIR = Path(__file__).resolve().parent   # generators/
_ROOT    = _GEN_DIR.parent                   # project root
sys.path.insert(0, str(_ROOT))

# ---------------------------------------------------------------------------
# Module imports (after path setup)
# ---------------------------------------------------------------------------

from cctbx import sgtbx as _sgtbx
from generators.barnighausen import barnighausen_step


# ---------------------------------------------------------------------------
# Crystallographic pre-filter
#
# Three necessary conditions for H to be a subgroup of G.  All three can be
# evaluated from a precomputed per-SG table — no P-matrix enumeration, no
# cctbx group operations per pair.
#
# (1) Point-group order of G is divisible by point-group order of H.
#     (Necessary: the image of pt_H under conjugation by P must be a
#     subgroup of pt_G, so |pt_H| must divide |pt_G|.)
#
# (2) Crystal-system rank of H does not exceed that of G.
#     (Hexagonal 6-fold axes can't embed in tetragonal, cubic 3-fold
#     multi-directions can't embed in hexagonal, etc.)
#     Trigonal and tetragonal share rank 3; residual cases there are
#     caught by condition (1) since trigonal pgorders (3,6,12) share
#     a factor of 3 with no tetragonal pgorder (4,8,16).
#
# (3) Centering multiplicity of H does not exceed that of G.
#     (More centering vectors in H than G forces |H| > |G| in the
#     same-point-group case and is ruled out in the mixed case by (1).)
# ---------------------------------------------------------------------------

def _crystal_system(n):
    if n <= 2:   return "triclinic"
    if n <= 15:  return "monoclinic"
    if n <= 74:  return "orthorhombic"
    if n <= 142: return "tetragonal"
    if n <= 167: return "trigonal"
    if n <= 194: return "hexagonal"
    return "cubic"


_SYSTEM_RANK = {
    "triclinic": 0, "monoclinic": 1, "orthorhombic": 2,
    "tetragonal": 3, "trigonal":   3, "hexagonal":   4, "cubic": 5,
}

_CENTER_MULT = {
    "P": 1, "A": 2, "B": 2, "C": 2, "I": 2, "R": 3, "F": 4,
}


def _sg_prefilter_data(n):
    info = _sgtbx.space_group_info(number=n)
    sg   = info.group()
    pg   = sg.build_derived_point_group()
    hm   = info.symbol_and_number().split()[0]
    return {
        "pgorder": pg.order_z(),
        "rank":    _SYSTEM_RANK[_crystal_system(n)],
        "cmult":   _CENTER_MULT[hm[0]],
    }


# Precomputed for all 230 space groups (runs once at startup, < 1 s).
_SG_PREFILTER = {n: _sg_prefilter_data(n) for n in range(1, 231)}


def _possible_subgroup(g, h):
    """Return True if H could possibly be a subgroup of G.

    Three necessary conditions checked:
    (1) Point-group order: |pt_G| divisible by |pt_H|.
    (2) Crystal-system rank of H ≤ rank of G.
    (3) Centering: for k-subgroups (same pg_order) any centering change is
        allowed; for t-subgroups with rank decrease, centering can increase
        (e.g. cubic P → rhombohedral R, tetragonal P → orthorhombic C);
        for t-subgroups within the same rank, H centering must not exceed G's.
        This covers all 183 ITA entries with ph_cmult > pg_cmult while adding
        the minimum set of false-positive candidates.
    """
    pg, ph = _SG_PREFILTER[g], _SG_PREFILTER[h]
    if not (pg["pgorder"] % ph["pgorder"] == 0 and ph["rank"] <= pg["rank"]):
        return False
    if ph["cmult"] <= pg["cmult"]:
        return True                         # centering non-increasing: always ok
    # ph["cmult"] > pg["cmult"]:
    # Valid for k-subgroups (same pg_order) and for t-subgroups that cross to a
    # lower crystal-system rank (empirically confirmed from ITA reference).
    return (pg["pgorder"] == ph["pgorder"]  # k-subgroup: centering can change
            or pg["rank"] > ph["rank"])     # t-subgroup crossing to lower system


def _det3_frac(P):
    """Determinant of a 3×3 matrix whose entries are Fraction objects."""
    return (
        P[0][0] * (P[1][1] * P[2][2] - P[1][2] * P[2][1])
        - P[0][1] * (P[1][0] * P[2][2] - P[1][2] * P[2][0])
        + P[0][2] * (P[1][0] * P[2][1] - P[1][1] * P[2][0])
    )


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _compute_ita_pair(pair: tuple) -> tuple:
    """Return ((g, h), frozenset_of_indices) for barnighausen_step results.

    The frozenset is empty if no valid embedding exists.
    """
    g, h = pair
    results = barnighausen_step(g, h)
    return (g, h), frozenset(r['index'] for r in results)


def _worker_init():
    print(f"  worker started  pid={os.getpid()}  ppid={os.getppid()}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    out_path    = Path("group_to_subgroup_map.json")
    ita_numbers = list(range(1, 231))
    ncpus       = os.cpu_count() or 1

    # Phase 1a: instant necessary-condition pre-filter for cross-SG pairs.
    # Same-SG (isomorphic) pairs are always candidates and added directly.
    n_cross_total = len(ita_numbers) * (len(ita_numbers) - 1)
    t_1a          = time.monotonic()
    cross_sg = [
        (g, h) for g in ita_numbers for h in ita_numbers
        if g != h and _possible_subgroup(g, h)
    ]
    same_sg  = [(g, g) for g in ita_numbers]   # isomorphic subgroups
    candidates = same_sg + cross_sg
    elapsed_1a = time.monotonic() - t_1a
    print(
        f"Phase 1a: {len(cross_sg):,} cross-SG candidates after necessary-condition pre-filter"
        f"  ({n_cross_total - len(cross_sg):,} of {n_cross_total:,} eliminated in {elapsed_1a:.3f}s)",
        f"\n          + {len(same_sg)} same-SG (isomorphic) pairs",
        f"  → {len(candidates):,} total",
        flush=True,
    )

    # Phase 1b: full barnighausen_step on candidates
    n_cand = len(candidates)
    print(
        f"Phase 1b: barnighausen_step for {n_cand:,} pairs  ({ncpus} workers) ...",
        flush=True,
    )
    t_1b        = time.monotonic()
    valid_pairs: set = set()
    pair_indices: dict = {}   # (g, h) → frozenset of indices found

    with mp.Pool(processes=ncpus, initializer=_worker_init) as pool:
        for done, ((g, h), indices) in enumerate(
            pool.imap_unordered(_compute_ita_pair, candidates, chunksize=4),
            1,
        ):
            if indices:
                valid_pairs.add((g, h))
                pair_indices[(g, h)] = indices
            if done % 100 == 0 or done == n_cand:
                elapsed = time.monotonic() - t_1b
                rate    = done / elapsed if elapsed > 0 else 0
                eta     = (n_cand - done) / rate if rate > 0 else 0
                print(
                    f"  1b [{done:5d}/{n_cand}]  valid={len(valid_pairs)}  ETA {eta:.0f}s",
                    flush=True,
                )

    elapsed_1b = time.monotonic() - t_1b
    n_same_sg  = sum(1 for g, h in valid_pairs if g == h)
    n_cross_sg = len(valid_pairs) - n_same_sg
    print(
        f"Phase 1b done: {len(valid_pairs)} valid pairs"
        f" ({n_cross_sg} cross-SG + {n_same_sg} isomorphic) in {elapsed_1b:.1f}s",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Phase 1b-extra: ITA fallback for pairs unreachable by barnighausen_step.
    #
    # Two categories of valid maximal subgroups cannot be found by the P-matrix
    # search in barnighausen_step:
    #
    #   (a) t-subgroups where G is centered and H is more primitive, e.g. C2→P1
    #       at index=2.  The required transformation has det(P) = cmult_H/cmult_G
    #       which is non-integer (e.g. 0.5).  barnighausen_step only searches
    #       integer determinants.
    #
    #   (b) k-subgroups requiring det(P)=8 (P→F centering change, e.g. P222→F222
    #       at index=2).  The search set is {1,2,3,4,5,7,9}; 8 is absent.
    #
    # For these pairs we fall back to wpsplittings_ita.json, which provides the
    # transformation matrix [P|p].  Each candidate is independently verified
    # using:
    #
    #       index = det(P) × order_z(G) / order_z(H)
    #
    # where order_z = pgorder × cmult (from the precomputed _SG_PREFILTER table).
    # Pairs that pass this check are added to valid_pairs; they are treated as
    # ITA-verified maximal subgroups and bypass the graph-reachability check in
    # Phase 1c.
    # -----------------------------------------------------------------------
    print("Phase 1b-extra: ITA fallback for unreachable pairs ...", flush=True)
    t_1b_extra = time.monotonic()

    _ita_path = _ROOT / "data" / "wpsplittings_ita.json"
    with open(_ita_path, encoding="utf-8") as _f:
        _ita_ref = json.load(_f)

    _COVERED_INDICES = frozenset({2, 3, 4, 5, 7, 9})

    ita_fallback_pairs: set[tuple[int, int]] = set()
    # Accumulate indices per (g, h) — one pair may have multiple ITA entries.
    _ita_extra: dict[tuple[int, int], set[int]] = {}

    for g_str, sg_data in _ita_ref.items():
        g = int(g_str)
        for entry in sg_data["data"].values():
            h   = entry["int_number"]
            idx = entry["index"]
            if idx not in _COVERED_INDICES:
                continue
            if g == h:
                continue   # isomorphic self-subgroups already handled
            if (g, h) in valid_pairs:
                continue   # already found by barnighausen_step

            # Verify: det(P) × order_z(G) / order_z(H) == idx
            mat4  = entry["trans_matrices"][0]["trans_matrix"]
            P_frac = [
                [Fraction(v).limit_denominator(12) for v in mat4[r][:3]]
                for r in range(3)
            ]
            det_P = _det3_frac(P_frac)

            pg    = _SG_PREFILTER[g]
            ph    = _SG_PREFILTER[h]
            oz_G  = pg["pgorder"] * pg["cmult"]
            oz_H  = ph["pgorder"] * ph["cmult"]
            computed = det_P * oz_G / oz_H

            if computed != idx:
                print(
                    f"  WARNING: ITA index mismatch for ({g},{h}): "
                    f"ITA={idx}, computed={computed}; skipping",
                    flush=True,
                )
                continue

            _ita_extra.setdefault((g, h), set()).add(idx)

    for (g, h), indices in _ita_extra.items():
        valid_pairs.add((g, h))
        pair_indices[(g, h)] = frozenset(indices)
        ita_fallback_pairs.add((g, h))

    elapsed_1b_extra = time.monotonic() - t_1b_extra
    print(
        f"Phase 1b-extra done: {len(ita_fallback_pairs)} pairs added from ITA fallback"
        f" in {elapsed_1b_extra:.1f}s",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Phase 1c: index-aware maximality filter.
    #
    # A subgroup pair (G, H) at index n is maximal iff there is no intermediate
    # M such that [G:M] = n1 and [M:H] = n2 with n1 * n2 = n.
    #
    # Key insight: if barnighausen_step returns ANY result at a PRIME index
    # (2, 3, 5, or 7) for (G, H), that relationship is trivially maximal —
    # a prime index cannot be factored into two factors both ≥ 2, so no
    # intermediate M can exist for that index.  Such pairs are ALWAYS kept.
    #
    # For pairs whose only indices are composite (4 = 2×2, 9 = 3×3), the
    # graph-reachability check is applied: keep (G, H) only if no M satisfies
    # G→M and M→H in the valid-pair graph.
    #
    # NOTE: barnighausen_step computes idx = det_P × order_z(G) / order_z(H),
    # which equals the true group-theoretic index [G:H] directly.  No
    # centering-multiplicity conversion is applied; such a conversion was found
    # to cause false positives (non-maximal pairs with idx=4, cmult_G=2,
    # cmult_H=1 were incorrectly treated as prime-index maximal subgroups).
    # -----------------------------------------------------------------------
    print("Phase 1c: index-aware maximality filter ...", flush=True)
    t_1c = time.monotonic()

    _PRIME_INDICES = frozenset({2, 3, 5, 7})

    # Build adjacency: g → set of direct subgroups h (before maximality filter)
    sub_of: dict[int, set[int]] = {g: set() for g in ita_numbers}
    for g, h in valid_pairs:
        sub_of[g].add(h)

    maximal_pairs: set[tuple[int, int]] = set()
    for g, h in valid_pairs:
        # ITA-verified pairs: transformation matrix confirmed independently;
        # trust ITA's assertion of maximality and bypass graph check.
        if (g, h) in ita_fallback_pairs:
            maximal_pairs.add((g, h))
            continue

        indices = pair_indices.get((g, h), frozenset())

        # Prime-index results are trivially maximal — keep unconditionally.
        if indices & _PRIME_INDICES:
            maximal_pairs.add((g, h))
            continue

        # All indices are composite (4 or 9): apply graph-reachability check.
        # Keep only if no M ≠ g, M ≠ h satisfies g→M and M→h.
        is_maximal = not any(
            m != g and m != h and h in sub_of[m]
            for m in sub_of[g]
        )
        if is_maximal:
            maximal_pairs.add((g, h))

    elapsed_1c = time.monotonic() - t_1c
    n_removed  = len(valid_pairs) - len(maximal_pairs)
    print(
        f"Phase 1c done: {len(maximal_pairs)} maximal pairs"
        f" ({n_removed} non-maximal removed) in {elapsed_1c:.1f}s",
        flush=True,
    )

    # Build output: all 230 SG numbers as keys, sorted subgroup lists as values.
    # H values are always in 1–230, so iterate over ita_numbers directly.
    result = {
        g: sorted(h for h in ita_numbers if (g, h) in maximal_pairs)
        for g in ita_numbers
    }

    print(f"\nWriting {out_path} ...", flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in result.items()}, f, indent=2)

    total = sum(len(v) for v in result.values())
    print(f"Done.  {total} maximal subgroup relationships stored.", flush=True)


if __name__ == "__main__":
    main()
