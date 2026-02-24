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

# ---------------------------------------------------------------------------
# Performance: cache barnighausen_step and _cb_op_matrices.
#
# barnighausen_step(from_ita, to_ita) is called once per (from_ita, to_ita)
# pair.  Many Hall entries share the same ITA number (axis choices, origin
# choices), so within each worker process the same ITA pair is encountered
# many times and the lru_cache avoids recomputing it.
#
# _cb_op_matrices(hall_symbol) is called once per Hall symbol encountered
# by a worker; the lru_cache avoids repeated cctbx lookups.
#
# Both are patched into generators.barnighausen_hall so that
# barnighausen_step_hall() transparently benefits from the cache.
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _std_step_cached(from_ita, to_ita):
    return _orig_std_step(from_ita, to_ita)


# Patch cached versions into the barnighausen_hall module namespace.
# barnighausen_step_hall() resolves both names through its module globals,
# so replacing them here is sufficient.
_bnh_mod.barnighausen_step   = _std_step_cached
_bnh_mod._cb_op_matrices     = functools.lru_cache(maxsize=None)(
    _bnh_mod._cb_op_matrices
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

_G_ita_numbers: list = []   # used by ITA-phase workers
_G_hall_keys: list = []     # used by Hall-phase workers
_G_ita_for: dict = {}       # used by Hall-phase workers
_G_valid_ita_pairs: frozenset = frozenset()  # used by Hall-phase workers


def _worker_init():
    print(f"  worker started  pid={os.getpid()}  ppid={os.getppid()}", flush=True)


# ---------------------------------------------------------------------------
# ITA pre-computation worker
# ---------------------------------------------------------------------------

def _check_ita_row(g: int) -> tuple:
    """Find all h values for which barnighausen_step(g, h) is non-empty."""
    valid_h = [h for h in _G_ita_numbers if _orig_std_step(g, h)]
    return g, valid_h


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
# Main
# ---------------------------------------------------------------------------

def main():
    global _G_ita_numbers, _G_hall_keys, _G_ita_for, _G_valid_ita_pairs

    sg_json_path = Path("data/spacegroup_data.json")
    out_path     = Path("data/barnighausen_hall.json")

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
    # Phase 1: determine valid (g, h) ITA pairs.
    #
    # Fast path: if wpsplittings_ita.json exists in the project root,
    # read the known subgroup pairs from it directly (~1 second).
    # This file lists all ITA Bärnighausen tree entries and covers every
    # pair that barnighausen_step can find.
    #
    # Slow path: fall back to brute-force 230×230 barnighausen_step calls
    # in parallel (may take hours on slow hardware).
    # ------------------------------------------------------------------
    ita_ref_path = _ROOT / "wpsplittings_ita.json"

    if ita_ref_path.exists():
        print(f"Loading valid ITA pairs from {ita_ref_path} ...", flush=True)
        t_ita = time.monotonic()
        with open(ita_ref_path, encoding="utf-8") as f:
            ita_ref = json.load(f)

        valid_ita_pairs_set: set = set()
        for from_ita_str, sg_entry in ita_ref.items():
            from_ita = int(from_ita_str)
            for rel in sg_entry["data"].values():
                to_ita = rel["int_number"]
                valid_ita_pairs_set.add((from_ita, to_ita))

        # Always include same-SG pairs (trivial identity embedding).
        for g in ita_numbers:
            valid_ita_pairs_set.add((g, g))

        valid_ita_pairs = frozenset(valid_ita_pairs_set)
        elapsed_ita = time.monotonic() - t_ita
        print(
            f"  {len(valid_ita_pairs)} valid ITA pairs loaded in {elapsed_ita:.2f}s"
            f"  (skipped brute-force Phase 1)",
            flush=True,
        )

    else:
        # ------------------------------------------------------------------
        # Slow path: brute-force Phase 1.
        # Each worker receives one supergroup ITA number g and checks all
        # 230 possible subgroup ITA numbers h.  Results are collected into
        # a frozenset used as an O(1) pre-filter in Phase 2.
        # ------------------------------------------------------------------

        # Set the global read by _check_ita_row BEFORE creating the pool.
        _G_ita_numbers = ita_numbers

        print(
            f"Pre-computing valid ITA pairs"
            f"  ({m}×{m}={m*m:,} checks, {ncpus} workers,"
            f"  start_method={mp.get_start_method()}) ...",
            flush=True,
        )

        valid_ita_pairs_list: list = []
        t_ita = time.monotonic()

        with mp.Pool(processes=ncpus, initializer=_worker_init) as ita_pool:
            for gi, (g, valid_h) in enumerate(
                ita_pool.imap_unordered(_check_ita_row, ita_numbers, chunksize=1),
                1,
            ):
                valid_ita_pairs_list.extend((g, h) for h in valid_h)
                elapsed = time.monotonic() - t_ita
                rate    = gi / elapsed if elapsed > 0 else 0
                eta     = (m - gi) / rate if rate > 0 else 0
                print(
                    f"  ITA [{gi:3d}/{m}]  g={g:<4d}"
                    f"  found={len(valid_ita_pairs_list)}  ETA {eta:.0f}s",
                    flush=True,
                )

        valid_ita_pairs = frozenset(valid_ita_pairs_list)
        elapsed_ita = time.monotonic() - t_ita
        print(
            f"  {len(valid_ita_pairs)} valid ITA pairs found in {elapsed_ita:.1f}s",
            flush=True,
        )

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
