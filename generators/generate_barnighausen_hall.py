#!/usr/bin/env python3
"""generate_barnighausen_hall.py

Generate barnighausen_hall.json: complete Bärnighausen tree step data for
every (supergroup G, subgroup H) Hall-symbol pair drawn from
spacegroup_data.json.

Only pairs where H is a genuine subgroup of G (i.e. barnighausen_step_hall
returns a non-empty list) are stored.

Requires group_to_subgroup_map.json (produced by generate_group_to_subgroup_map.py)
to be present in the same directory.  That file encodes which (G, H) ITA pairs
have a valid subgroup relationship, avoiding the expensive 230×230 pair-filtering
step on every regeneration run.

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

    sg_json_path  = Path("spacegroup_data.json")
    map_path      = Path("group_to_subgroup_map.json")
    out_path      = Path("barnighausen_hall.json")

    print(f"Loading {sg_json_path} ...", flush=True)
    with open(sg_json_path, encoding="utf-8") as f:
        sg_data = json.load(f)

    # Inject the already-loaded data so barnighausen_hall doesn't try to
    # resolve it from a path relative to the generators/ source directory.
    _bnh_mod._SG_DATA = sg_data

    hall_keys = list(sg_data.keys())
    ita_for   = {hk: sg_data[hk]["ita_number"] for hk in hall_keys}
    n         = len(hall_keys)
    print(f"  {n} Hall entries", flush=True)

    # Load the pre-computed ITA subgroup map produced by
    # generate_group_to_subgroup_map.py.
    print(f"Loading {map_path} ...", flush=True)
    with open(map_path, encoding="utf-8") as f:
        subgroup_map: dict[int, list[int]] = {
            int(k): v for k, v in json.load(f).items()
        }

    # Build valid_ita_pairs from the map plus trivial same-SG pairs.
    ita_numbers = sorted(set(ita_for.values()))
    valid_ita_pairs_set: set = {(g, g) for g in ita_numbers}
    for g, hs in subgroup_map.items():
        for h in hs:
            valid_ita_pairs_set.add((g, h))
    valid_ita_pairs = frozenset(valid_ita_pairs_set)

    n_cross = len(valid_ita_pairs) - len(ita_numbers)
    print(
        f"  {n_cross} cross-SG subgroup pairs from map"
        f" + {len(ita_numbers)} same-SG  ({len(valid_ita_pairs)} total)",
        flush=True,
    )

    ncpus = os.cpu_count() or 1

    # ------------------------------------------------------------------
    # Single-SG profiling mode: short-circuit before any worker pools.
    #
    # Runs entirely in the main process so a profiler sees all call stacks.
    # ------------------------------------------------------------------
    if args.sg is not None:
        from_ita = args.sg
        valid_sg_pairs = frozenset(
            {(from_ita, from_ita)} | {(from_ita, h) for h in subgroup_map.get(from_ita, [])}
        )
        _run_single_sg(from_ita, hall_keys, ita_for, valid_sg_pairs)
        return

    # ------------------------------------------------------------------
    # Phase 0: Pre-compute barnighausen_step for all valid cross-SG pairs.
    #
    # Running this in the parent process (with workers inheriting via fork)
    # eliminates per-worker recomputation: without this, each worker would
    # independently recompute every ITA pair it encounters.
    # Phase 0 is now fast because valid_ita_pairs contains only the pairs
    # confirmed by group_to_subgroup_map.json, not the full ~16 000
    # pre-filter candidates.
    # ------------------------------------------------------------------
    phase0_pairs = sorted(p for p in valid_ita_pairs if p[0] != p[1])
    n0 = len(phase0_pairs)
    print(
        f"Phase 0: pre-computing {n0} ITA pairs  ({ncpus} workers) ...",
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
                rate0    = done / elapsed0 if elapsed0 > 0 else 0
                eta0     = (n0 - done) / rate0 if rate0 > 0 else 0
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

    # Patch barnighausen_step to use the pre-computed dict (inherited via fork).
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
