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
    """Return True if H could possibly be a subgroup of G."""
    pg, ph = _SG_PREFILTER[g], _SG_PREFILTER[h]
    return (
        pg["pgorder"] % ph["pgorder"] == 0
        and ph["rank"]  <= pg["rank"]
        and ph["cmult"] <= pg["cmult"]
    )


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _compute_ita_pair(pair: tuple) -> tuple:
    """Return ((g, h), True) if barnighausen_step finds a valid embedding."""
    g, h = pair
    return (g, h), bool(barnighausen_step(g, h))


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
    t_1b       = time.monotonic()
    valid_pairs: set = set()

    with mp.Pool(processes=ncpus, initializer=_worker_init) as pool:
        for done, ((g, h), is_valid) in enumerate(
            pool.imap_unordered(_compute_ita_pair, candidates, chunksize=4),
            1,
        ):
            if is_valid:
                valid_pairs.add((g, h))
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
    # Phase 1c: maximality filter.
    # Keep (G, H) only if there is no intermediate M such that both
    # (G, M) and (M, H) are valid pairs.  This removes non-maximal
    # relationships that barnighausen_step may find (e.g. subgroups at
    # composite indices that factor through an intermediate group).
    # O(|valid_pairs| * 230), manageable given |valid_pairs| ~ a few thousand.
    # -----------------------------------------------------------------------
    print("Phase 1c: maximality filter ...", flush=True)
    t_1c = time.monotonic()

    # Build adjacency: g → set of direct subgroups h (before maximality filter)
    sub_of: dict[int, set[int]] = {g: set() for g in ita_numbers}
    for g, h in valid_pairs:
        sub_of[g].add(h)

    maximal_pairs: set[tuple[int, int]] = set()
    for g, h in valid_pairs:
        # Check whether any M ≠ g, M ≠ h satisfies g→M and M→h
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
