#!/usr/bin/env python3
"""generate_barnighausen_hall.py

Generate barnighausen_hall.json: complete Bärnighausen tree step data for
every (supergroup G, subgroup H) Hall-symbol pair drawn from
spacegroup_data.json.

Only pairs where H is a genuine subgroup of G (i.e. barnighausen_step_hall
returns a non-empty list) are stored.

Run from the data/ directory, same convention as the other generators:

    cd data && python ../generators/generate_barnighausen_hall.py

Output
------
barnighausen_hall.json in the current working directory.
Two-level dict keyed by from_hall (G) then to_hall (H):

    {
      "<from_hall>": {
        "<to_hall>": [
          {
            "index"               : <int>,
            "transformation_matrix": [["<frac>", ...], ...],   # 3×3
            "origin_shift"        : ["<frac>", ...],           # 3-vector
            "wyckoff_splitting"   : {
              "<G-letter>": [
                ["<H-letter>", "<first_orbit_xyz>",
                 [["<frac>", ...], ...]]                        # 3×4 affine
              ],
              ...
            }
          },
          ...          ← multiple transforms when symmetry allows
        ]
      },
      ...
    }

Fraction values are serialised as "numerator/denominator" strings
(e.g. "1/2", "0", "1"), which round-trip exactly via fractions.Fraction().
"""

import argparse
import functools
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

import generators.barnighausen_hall as _bnh_mod
from generators.barnighausen      import barnighausen_step as _orig_std_step
from generators.barnighausen_hall import barnighausen_step_hall

# Cache _cb_op_matrices so that Phase 2 workers, which inherit this cache
# via fork after the pre-warm loop, avoid repeating cctbx lookups on every
# barnighausen_step_hall call.
_bnh_mod._cb_op_matrices = functools.lru_cache(maxsize=None)(
    _bnh_mod._cb_op_matrices
)

# ---------------------------------------------------------------------------
# Crystallographic pre-filter for Phase 1a
#
# Three necessary conditions for B to be a subgroup of A.  All three can be
# evaluated from a precomputed per-SG table — no P-matrix enumeration, no
# cctbx group operations per pair.
#
# (1) Point-group order of A is divisible by point-group order of B.
#     (Necessary: the image of pt_B under conjugation by P must be a
#     subgroup of pt_A, so |pt_B| must divide |pt_A|.)
#
# (2) Crystal-system rank of B does not exceed that of A.
#     (Hexagonal 6-fold axes can't embed in tetragonal, cubic 3-fold
#     multi-directions can't embed in hexagonal, etc.)
#     Trigonal and tetragonal share rank 3; residual cases there are
#     caught by condition (1) since trigonal pgorders (3,6,12) share
#     a factor of 3 with no tetragonal pgorder (4,8,16).
#
# (3) Centering multiplicity of B does not exceed that of A.
#     (More centering vectors in B than A forces |B| > |A| in the
#     same-point-group case and is ruled out in the mixed case by (1).)
# ---------------------------------------------------------------------------

from cctbx import sgtbx as _sgtbx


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


def _possible_subgroup(a, b):
    """Return True if B could possibly be a subgroup of A.

    Checks the three necessary conditions above.  Returns False immediately
    when any condition fails (provably not a subgroup); returns True when all
    pass (barnighausen_step decides the exact answer).
    """
    ga, gb = _SG_PREFILTER[a], _SG_PREFILTER[b]
    return (
        ga["pgorder"] % gb["pgorder"] == 0
        and gb["rank"]  <= ga["rank"]
        and gb["cmult"] <= ga["cmult"]
    )


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------

def _convert(obj):
    """Recursively convert Fraction → "num/den" str; tuple → list."""
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert(item) for item in obj]
    return obj


# ---------------------------------------------------------------------------
# Worker globals (set in main before each Pool creation; inherited via fork)
# ---------------------------------------------------------------------------

_G_hall_keys: list = []     # used by Hall-phase workers
_G_ita_for: dict = {}       # used by Hall-phase workers
_G_valid_ita_pairs: frozenset = frozenset()  # used by Hall-phase workers
_G_ita_results: dict = {}   # Phase 0 pre-computed barnighausen_step results


def _worker_init():
    print(f"  worker started  pid={os.getpid()}  ppid={os.getppid()}", flush=True)


# ---------------------------------------------------------------------------
# ITA pre-computation worker
# ---------------------------------------------------------------------------

def _compute_ita_pair(pair: tuple) -> tuple:
    """Compute barnighausen_step(g, h) for one ITA pair, returning ((g,h), result)."""
    g, h = pair
    return (g, h), _orig_std_step(g, h)


def _fast_std_step(g: int, h: int):
    """Fast barnighausen_step using Phase 0 pre-computed results.

    Same-SG pairs (g==h) fall back to the original function which returns
    the trivial identity transform; all other pairs use the pre-computed dict.
    """
    if g == h:
        return _orig_std_step(g, h)
    return _G_ita_results.get((g, h), [])


# ---------------------------------------------------------------------------
# Hall-phase worker
# ---------------------------------------------------------------------------

def _process_from_hall(from_hall: str) -> tuple:
    """Compute all Hall-pair results for one supergroup Hall key."""
    from_ita = _G_ita_for[from_hall]
    row: dict = {}
    for to_hall in _G_hall_keys:
        to_ita = _G_ita_for[to_hall]
        if (from_ita, to_ita) not in _G_valid_ita_pairs:
            continue
        results = barnighausen_step_hall(from_hall, to_hall)
        if results:
            row[to_hall] = _convert(results)
    return from_hall, row


# ---------------------------------------------------------------------------
# Single-SG profiling mode
# ---------------------------------------------------------------------------

def _run_single_sg(from_ita, hall_keys, ita_for, valid_ita_pairs):
    """Compute and print all Hall-pair results for one ITA space group number.

    Runs entirely in the main process with no pools, so a profiler sees all
    call stacks.  Results are written as JSON to stdout; timing to stderr.
    """
    from_halls = [hk for hk in hall_keys if ita_for[hk] == from_ita]
    if not from_halls:
        print(f"No Hall symbols found for ITA {from_ita}", file=sys.stderr)
        return

    print(f"# SG {from_ita}: {len(from_halls)} Hall symbol(s): {from_halls}",
          file=sys.stderr, flush=True)

    output: dict = {}
    t0 = time.monotonic()
    for from_hall in from_halls:
        for to_hall in hall_keys:
            to_ita = ita_for[to_hall]
            if (from_ita, to_ita) not in valid_ita_pairs:
                continue
            results = barnighausen_step_hall(from_hall, to_hall)
            if results:
                output.setdefault(from_hall, {})[to_hall] = _convert(results)

    n_pairs = sum(len(v) for v in output.values())
    print(f"# SG {from_ita}: {n_pairs} subgroup pairs  in {time.monotonic()-t0:.2f}s",
          file=sys.stderr, flush=True)
    print(json.dumps(output, indent=2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global _G_hall_keys, _G_ita_for, _G_valid_ita_pairs, _G_ita_results

    parser = argparse.ArgumentParser(
        description="Generate barnighausen_hall.json Bärnighausen tree data.")
    parser.add_argument(
        '--sg', type=int, metavar='N',
        help='Profiling mode: compute and print results for ITA space group N '
             'only; runs in the main process with no worker pools.',
    )
    args = parser.parse_args()

    sg_json_path = Path("spacegroup_data.json")
    out_path     = Path("barnighausen_hall.json")

    print(f"Loading {sg_json_path} ...", flush=True)
    with open(sg_json_path, encoding="utf-8") as f:
        sg_data = json.load(f)

    # Inject the already-loaded data so barnighausen_hall doesn't try to
    # resolve it from a path relative to the generators/ source directory.
    _bnh_mod._SG_DATA = sg_data

    hall_keys = list(sg_data.keys())
    ita_for   = {hk: sg_data[hk]["ita_number"] for hk in hall_keys}
    n         = len(hall_keys)
    print(f"  {n} Hall entries → {n * n:,} pairs to examine", flush=True)

    ncpus = os.cpu_count() or 1

    ita_numbers = sorted(set(ita_for.values()))
    m = len(ita_numbers)

    # ------------------------------------------------------------------
    # Single-SG profiling mode: short-circuit before any worker pools.
    #
    # Compute the valid ITA pairs for just this one supergroup row using
    # the rotation pre-filter + barnighausen_step, entirely in the main
    # process so that a profiler sees complete call stacks.
    # ------------------------------------------------------------------
    if args.sg is not None:
        from_ita = args.sg
        cand_h = [h for h in ita_numbers if _possible_subgroup(from_ita, h)]
        valid_sg_pairs = frozenset(
            (from_ita, h) for h in cand_h if _orig_std_step(from_ita, h)
        )
        _run_single_sg(from_ita, hall_keys, ita_for, valid_sg_pairs)
        return

    phase0_needed = True


    # ------------------------------------------------------------------
    # Enhanced slow path: two-sub-phase approach.
    #
    # Sub-phase 1a – Instant necessary-condition pre-filter:
    #   Checks three cheap conditions for every (G, H) pair using the
    #   precomputed _SG_PREFILTER table (point-group order, crystal-system
    #   rank, centering multiplicity).  No P-matrix enumeration, no cctbx
    #   group operations per pair.  Runs in the main thread in < 1 s and
    #   reduces ~52 900 pairs to ~16 000 candidates.
    #
    # Sub-phase 1b – Full barnighausen_step on the surviving candidates:
    #   Runs barnighausen_step only for the pre-filtered pairs.  Results
    #   are stored in _G_ita_results so that Phase 0 below can be skipped
    #   entirely — workers in Phase 2 will inherit the cache via fork.
    # ------------------------------------------------------------------

    # ---- Sub-phase 1a: instant necessary-condition pre-filter ----
    n_total = m * m
    t_1a = time.monotonic()
    rot_cand_pairs = [
        (g, h) for g in ita_numbers for h in ita_numbers
        if g != h and _possible_subgroup(g, h)
    ]
    elapsed_1a = time.monotonic() - t_1a
    n_rot      = len(rot_cand_pairs)
    eliminated = n_total - m - n_rot   # same-SG pairs not counted
    print(
        f"Phase 1a: {n_rot} pairs after necessary-condition pre-filter"
        f"  ({eliminated:,} of {n_total - m:,} eliminated in {elapsed_1a:.3f}s)",
        flush=True,
    )

    # ---- Sub-phase 1b: full barnighausen_step on candidates ----
    # Populates _G_ita_results as a side-effect; Phase 0 will be skipped.
    print(
        f"Phase 1b: barnighausen_step for {n_rot} pairs"
        f"  ({ncpus} workers) ...",
        flush=True,
    )
    t_1b = time.monotonic()
    _G_ita_results.clear()
    valid_ita_pairs_set: set = set()

    with mp.Pool(processes=ncpus, initializer=_worker_init) as pool1b:
        for done, ((g, h), result) in enumerate(
            pool1b.imap_unordered(_compute_ita_pair, rot_cand_pairs, chunksize=4),
            1,
        ):
            _G_ita_results[(g, h)] = result
            if result:
                valid_ita_pairs_set.add((g, h))
            if done % 50 == 0 or done == n_rot:
                elapsed_1b = time.monotonic() - t_1b
                rate_1b    = done / elapsed_1b if elapsed_1b > 0 else 0
                eta_1b     = (n_rot - done) / rate_1b if rate_1b > 0 else 0
                print(
                    f"  1b [{done:4d}/{n_rot}]"
                    f"  valid={len(valid_ita_pairs_set)}"
                    f"  ETA {eta_1b:.0f}s",
                    flush=True,
                )

    # Add same-SG pairs (trivial identity embedding).
    for g in ita_numbers:
        valid_ita_pairs_set.add((g, g))

    valid_ita_pairs = frozenset(valid_ita_pairs_set)
    elapsed_ita = time.monotonic() - t_1a
    print(
        f"  {len(valid_ita_pairs)} valid ITA pairs"
        f"  (Phases 1a+1b: {elapsed_ita:.1f}s total, Phase 0 skipped)",
        flush=True,
    )
    phase0_needed = False

    # ------------------------------------------------------------------
    # Phase 0: Pre-compute barnighausen_step for all valid ITA pairs.
    #
    # Running this in the parent process (with workers inheriting via fork)
    # eliminates per-worker recomputation of barnighausen_step: without this,
    # each worker independently recomputes every ITA pair it encounters.
    # Phase 0 reduces total work from O(n_pairs × n_workers) to O(n_pairs).
    #
    # Skipped when the enhanced slow Phase 1 path already populated
    # _G_ita_results as a side-effect of running barnighausen_step on
    # rotation-compatible candidates (phase0_needed == False).
    # ------------------------------------------------------------------
    if phase0_needed:
        phase0_pairs = sorted(p for p in valid_ita_pairs if p[0] != p[1])
        n0 = len(phase0_pairs)
        print(
            f"Phase 0: pre-computing {n0} ITA pairs"
            f"  ({ncpus} workers) ...",
            flush=True,
        )
        t0_phase0 = time.monotonic()
        _G_ita_results.clear()
        with mp.Pool(processes=ncpus, initializer=_worker_init) as pool0:
            for done, ((g, h), result) in enumerate(
                pool0.imap_unordered(_compute_ita_pair, phase0_pairs, chunksize=4),
                1,
            ):
                _G_ita_results[(g, h)] = result
                if done % 50 == 0 or done == n0:
                    elapsed0 = time.monotonic() - t0_phase0
                    rate0 = done / elapsed0 if elapsed0 > 0 else 0
                    eta0  = (n0 - done) / rate0 if rate0 > 0 else 0
                    print(
                        f"  Phase0 [{done:4d}/{n0}]"
                        f"  stored={sum(1 for r in _G_ita_results.values() if r)}"
                        f"  ETA {eta0:.0f}s",
                        flush=True,
                    )

        elapsed0 = time.monotonic() - t0_phase0
        nonzero0 = sum(1 for r in _G_ita_results.values() if r)
        print(
            f"  Phase 0 done: {nonzero0}/{n0} pairs with results  in {elapsed0:.1f}s",
            flush=True,
        )
    else:
        n0       = sum(1 for p in valid_ita_pairs if p[0] != p[1])
        nonzero0 = sum(1 for r in _G_ita_results.values() if r)
        print(
            f"Phase 0: skipped"
            f"  ({nonzero0}/{n0} ITA pair results already computed in Phase 1b)",
            flush=True,
        )

    # Patch barnighausen_step to use the pre-computed dict (inherited via fork).
    # Must run regardless of which Phase 1 / Phase 0 path was taken.
    _bnh_mod.barnighausen_step = _fast_std_step

    # Pre-warm WP label map cache in the parent process so Phase 2 workers
    # inherit the fully populated cache via fork.
    print("Pre-warming WP label map cache ...", flush=True)
    t_warm = time.monotonic()
    for hk in hall_keys:
        _bnh_mod._build_wp_label_map_cached(hk.replace('_', ' '))
    print(f"  Done in {time.monotonic() - t_warm:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Phase 2: Hall-level computation in parallel.
    #
    # Set all worker globals BEFORE creating the pool so that forked
    # children inherit the fully initialised state.
    # ------------------------------------------------------------------
    _G_hall_keys = hall_keys
    _G_ita_for = ita_for
    _G_valid_ita_pairs = valid_ita_pairs

    print(
        f"Processing {n} supergroups"
        f"  ({ncpus} workers, main pid={os.getpid()}) ...",
        flush=True,
    )

    output: dict = {}
    stored = 0
    t0 = time.monotonic()

    with mp.Pool(processes=ncpus, initializer=_worker_init) as pool:
        for i, (from_hall, row) in enumerate(
            pool.imap_unordered(_process_from_hall, hall_keys, chunksize=1),
            1,
        ):
            if row:
                output[from_hall] = row
                stored += len(row)

            elapsed = time.monotonic() - t0
            rate    = i / elapsed if elapsed > 0 else 0
            eta     = (n - i) / rate if rate > 0 else 0
            print(
                f"  [{i:3d}/{n}]  {from_hall:<32s}"
                f"  stored={stored}  ETA {eta:.0f}s",
                flush=True,
            )

    print(f"\nWriting {out_path} ...", flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    elapsed = time.monotonic() - t0
    print(
        f"Done.  {stored} subgroup pairs stored in {elapsed:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
