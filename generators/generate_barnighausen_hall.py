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
# Performance: cache the two most expensive repeated calls.
#
# 1. barnighausen_step(from_ita, to_ita) — the core computation.
#    With 530 Hall entries there are at most 230×230 ≈ 53 000 unique ITA
#    pairs.  Many Hall entries share the same ITA number (axis choices,
#    origin choices), so without caching the same ITA pair is recomputed
#    dozens of times.
#
# 2. _cb_op_matrices(hall_symbol) — cctbx call that extracts
#    change-of-basis matrices.  Each Hall symbol appears in O(n) pairs,
#    but the result depends only on the symbol itself.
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
# Main
# ---------------------------------------------------------------------------

def main():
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

    output = {}    # { from_hall: { to_hall: [list of transform dicts] } }
    stored = 0
    t0     = time.monotonic()

    for i, from_hall in enumerate(hall_keys, 1):
        from_ita = ita_for[from_hall]
        row      = {}

        for to_hall in hall_keys:
            to_ita = ita_for[to_hall]

            # ITA-level pre-filter (cached): avoid triggering the cctbx
            # change-of-basis lookups inside barnighausen_step_hall for pairs
            # that are certainly not subgroup relationships.
            if not _std_step_cached(from_ita, to_ita):
                continue

            results = barnighausen_step_hall(from_hall, to_hall)
            if results:
                row[to_hall] = _convert(results)
                stored += 1

        if row:
            output[from_hall] = row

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
