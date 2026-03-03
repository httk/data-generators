#!/usr/bin/env python3
"""generate_barnighausen_hall.py

Generate barnighausen_hall.json: Bärnighausen tree step data for
every (supergroup G, subgroup H) Hall-symbol pair drawn from
spacegroup_data.json, restricted to maximal subgroup relations as
defined in maximal_subgroup_relations.json.

Only pairs where H is a maximal subgroup of G (according to
maximal_subgroup_relations.json) and barnighausen_step_hall returns
a non-empty list are stored.

Output
------
barnighausen_hall.json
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

_G_hall_keys: list = []     # used by Hall-phase workers
_G_ita_for: dict = {}       # used by Hall-phase workers
_G_valid_ita_pairs: frozenset = frozenset()  # used by Hall-phase workers
_G_from_halls_by_ita: dict = {}  # used by Hall-phase workers
_G_to_halls_by_ita: dict = {}    # used by Hall-phase workers
_G_valid_to_itas_by_from_ita: dict = {}  # used by Hall-phase workers


def _worker_init():
    print(f"  worker started  pid={os.getpid()}  ppid={os.getppid()}", flush=True)


# ---------------------------------------------------------------------------
# Hall-phase worker
# ---------------------------------------------------------------------------

def _process_from_ita(from_ita: int) -> tuple:
    """Compute all Hall-pair results for every Hall key with the same from_ita."""
    rows = []
    valid_to_itas = _G_valid_to_itas_by_from_ita.get(from_ita, ())
    to_halls = [
        to_hall
        for to_ita in valid_to_itas
        for to_hall in _G_to_halls_by_ita.get(to_ita, [])
    ]

    for from_hall in _G_from_halls_by_ita[from_ita]:
        row: dict = {}
        for to_hall in to_halls:
            results = barnighausen_step_hall(from_hall, to_hall)
            if results:
                row[to_hall] = _convert(results)
        rows.append((from_hall, row))

    return from_ita, rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global _G_hall_keys, _G_ita_for, _G_valid_ita_pairs
    global _G_from_halls_by_ita, _G_to_halls_by_ita, _G_valid_to_itas_by_from_ita

    sg_json_path  = Path("spacegroup_data.json")
    sub_json_path = Path("maximal_subgroup_relations.json")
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
    from_halls_by_ita: dict = {}
    to_halls_by_ita: dict = {}
    for hk in hall_keys:
        ita = ita_for[hk]
        from_halls_by_ita.setdefault(ita, []).append(hk)
        to_halls_by_ita.setdefault(ita, []).append(hk)
    from_ita_keys = sorted(from_halls_by_ita)
    n_ita = len(from_ita_keys)

    ncpus = os.cpu_count() or 1

    # ------------------------------------------------------------------
    # Load maximal subgroup relations and build valid ITA pairs.
    # ------------------------------------------------------------------
    print(f"Loading {sub_json_path} ...", flush=True)
    with open(sub_json_path, encoding="utf-8") as f:
        subgroup_relations = json.load(f)

    valid_ita_pairs = frozenset(
        (int(g), h)
        for g, subgroups in subgroup_relations.items()
        for h in subgroups
    )
    valid_to_itas_by_from_ita = {}
    for from_ita, to_ita in valid_ita_pairs:
        valid_to_itas_by_from_ita.setdefault(from_ita, []).append(to_ita)
    print(
        f"  {len(valid_ita_pairs)} valid ITA pairs from maximal subgroup relations",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Hall-level computation in parallel.
    #
    # Set all worker globals BEFORE creating the pool so that forked
    # children inherit the fully initialised state.
    # ------------------------------------------------------------------
    _G_hall_keys = hall_keys
    _G_ita_for = ita_for
    _G_valid_ita_pairs = valid_ita_pairs
    _G_from_halls_by_ita = from_halls_by_ita
    _G_to_halls_by_ita = to_halls_by_ita
    _G_valid_to_itas_by_from_ita = valid_to_itas_by_from_ita

    print(
        f"Processing {n} Hall supergroups across {n_ita} ITA groups"
        f"  ({ncpus} workers, main pid={os.getpid()}) ...",
        flush=True,
    )

    output: dict = {}
    stored = 0
    t0 = time.monotonic()
    processed_halls = 0

    with mp.Pool(processes=ncpus, initializer=_worker_init) as pool:
        for i, (_from_ita, rows) in enumerate(
            pool.imap_unordered(_process_from_ita, from_ita_keys, chunksize=1),
            1,
        ):
            for from_hall, row in rows:
                if row:
                    output[from_hall] = row
                    stored += len(row)
                processed_halls += 1

            elapsed = time.monotonic() - t0
            rate    = processed_halls / elapsed if elapsed > 0 else 0
            eta     = (n - processed_halls) / rate if rate > 0 else 0
            print(
                f"  [{processed_halls:3d}/{n}]  ITA-group {i:3d}/{n_ita:3d}"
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
    
