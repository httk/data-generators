#!/usr/bin/env python3
"""generate_baernighausen_hall.py

Generate ``baernighausen_hall.json`` for every maximal subgroup relation in the
Hall-setting database.

The script combines three data sources:
    - ``symmetry_basics.json`` for the full list of Hall settings
    - ``maximal_subgroup_relations.json`` for the allowed ITA-level G -> H pairs
    - ``baernighausen_step_hall()`` for the actual subgroup transforms

Only Hall pairs whose ITA numbers form a maximal subgroup relation are tried.
Only non-empty results are written. Exact self-pairs ``from_hall == to_hall``
are intentionally omitted from the output: same-Hall reparameterizations are
handled separately by the isomorphic-subgroup and Euclidean-normalizer datasets.

Performance strategy
--------------------
This generator is dominated by repeated calls into the standard-setting search.
The important implementation choices are therefore documented explicitly:

1. ``baernighausen_step(from_ita, to_ita)`` is wrapped in an unbounded
   ``lru_cache``.
2. ``_cb_op_matrices(hall_symbol)`` inside ``baernighausen_hall.py`` is also
   wrapped in an ``lru_cache``.
3. Work is partitioned by ``from_ita``, not by individual ``from_hall``.
   That is deliberate: many Hall settings share the same ITA number, so
   grouping them in the same worker allows the per-process caches to be reused
   heavily instead of recomputing the same ITA-pair search in multiple workers.
4. Every worker receives the loaded symmetry data and lookup maps through
   its initializer, including when the process start method is spawn.

Output format
-------------
``baernighausen_hall.json`` is a nested dictionary:

    {
      "<from_hall>": {
        "<to_hall>": [
          {
            "index": <int>,
            "subgroup_type": "t" | "k",
            "k_subtype": null | "loss_of_centering_translation" | "enlarged_unit_cell",
            "conjugacy_class": <int>,
            "n_conjugate_subgroups": <int>,
            "n_equivalent_subgroups": <int>,
            "affine_transformation": {
              "matrix": [["<frac>", ...], ...],
              "vector": ["<frac>", ...]
            },
            "wyckoff_splitting": {
              "<G-letter>": [
                ["<H-letter>", "<first_orbit_xyz>", [["<frac>", ...], ...]]
              ]
            }
          }
        ]
      }
    }

All ``Fraction`` values are serialized as exact strings such as ``"1/2"`` so
the JSON round-trips losslessly.
"""

import argparse
import functools
import multiprocessing as mp
import os
import time
from fractions import Fraction
from pathlib import Path

import data_generators.baernighausen_hall as _bnh_mod
from data_generators.affine_transformation import normalize_affine_tree
from data_generators.baernighausen import affine_normalizer_generators_from_cosets
from data_generators.baernighausen import baernighausen_step as _orig_std_step
from data_generators.baernighausen import set_affine_normalizer_generators
from data_generators.baernighausen_hall import baernighausen_step_hall
from data_generators.json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    write_jsonld_entries,
)

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]

# ---------------------------------------------------------------------------
# Performance: cache baernighausen_step and _cb_op_matrices.
#
# baernighausen_step(from_ita, to_ita) is called once per (from_ita, to_ita)
# pair.  Many Hall entries share the same ITA number (axis choices, origin
# choices), so within each worker process the same ITA pair is encountered
# many times and the lru_cache avoids recomputing it.
#
# _cb_op_matrices(hall_symbol) is called once per Hall symbol encountered
# by a worker; the lru_cache avoids repeated cctbx lookups.
#
# Both are patched into generators.baernighausen_hall so that
# baernighausen_step_hall() transparently benefits from the cache.
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _std_step_cached(from_ita, to_ita, indices=None):
    """Cache the expensive standard-setting subgroup search by ITA pair.

    ``baernighausen_step_hall()`` ultimately delegates to
    ``baernighausen_step(from_ita, to_ita)``.  Many Hall pairs collapse to the
    same ITA pair, so caching at this boundary removes the dominant duplicate
    work inside each worker process.
    """
    return _orig_std_step(from_ita, to_ita, indices=indices)


# Patch cached versions into the baernighausen_hall module namespace.
# baernighausen_step_hall() resolves both names through its module globals,
# so replacing them here is sufficient.
_bnh_mod.baernighausen_step = _std_step_cached
_bnh_mod._cb_op_matrices = functools.lru_cache(maxsize=None)(_bnh_mod._cb_op_matrices)

# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------


def _convert(obj):
    """Recursively convert in-memory results into JSON-safe exact values.

    The conversion rules intentionally preserve mathematical exactness:
    - ``Fraction`` becomes its canonical string form
    - tuples become lists so the structure is JSON-serializable
    - dicts/lists are traversed recursively
    """
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert(item) for item in obj]
    return obj


# ---------------------------------------------------------------------------
# Worker globals (passed explicitly to the Pool initializer)
# ---------------------------------------------------------------------------

_G_hall_keys: list = []  # used by Hall-phase workers
_G_ita_for: dict = {}  # used by Hall-phase workers
_G_valid_ita_pairs: frozenset = frozenset()
_G_valid_ita_indices: dict = {}  # used by Hall-phase workers
_G_from_halls_by_ita: dict = {}  # used by Hall-phase workers
_G_to_halls_by_ita: dict = {}  # used by Hall-phase workers
_G_valid_to_itas_by_from_ita: dict = {}  # used by Hall-phase workers


def _worker_init(sg_data, ita_for, from_halls, to_halls, to_itas, indices, normalizer_generators=None):
    """Initialize every worker explicitly under fork, spawn and forkserver.

    ``normalizer_generators`` are the affine-normalizer generators that define
    the subgroup classes; when omitted the engine loads them from the default
    data location on first use.
    """
    global _G_ita_for, _G_from_halls_by_ita, _G_to_halls_by_ita
    global _G_valid_to_itas_by_from_ita, _G_valid_ita_indices
    _bnh_mod._SG_DATA = sg_data
    set_affine_normalizer_generators(normalizer_generators)
    _G_ita_for = ita_for
    _G_from_halls_by_ita = from_halls
    _G_to_halls_by_ita = to_halls
    _G_valid_to_itas_by_from_ita = to_itas
    _G_valid_ita_indices = indices
    print(f"  worker started  pid={os.getpid()}  ppid={os.getppid()}", flush=True)


# ---------------------------------------------------------------------------
# Hall-phase worker
# ---------------------------------------------------------------------------


def _process_from_ita(from_ita: int) -> tuple:
    """Compute all stored rows for one ITA supergroup bucket.

    Every Hall key whose ITA number is ``from_ita`` is handled in the same
    worker invocation.  This is the core work-partitioning trick that preserves
    cache locality for ``_std_step_cached()`` across all Hall variants of the
    same supergroup.

    Returns ``(from_ita, rows)`` where ``rows`` is a list of
    ``(from_hall, row_dict)`` pairs ready to be merged by the parent process.
    """
    rows = []
    valid_to_itas = _G_valid_to_itas_by_from_ita.get(from_ita, ())
    to_halls = [to_hall for to_ita in valid_to_itas for to_hall in _G_to_halls_by_ita.get(to_ita, [])]

    for from_hall in _G_from_halls_by_ita[from_ita]:
        row: dict = {}
        for to_hall in to_halls:
            if from_hall == to_hall:
                continue
            indices = _G_valid_ita_indices[(from_ita, _G_ita_for[to_hall])]
            results = baernighausen_step_hall(from_hall, to_hall, frozenset(indices))
            results = [result for result in results if result["index"] in indices]
            missing = sorted(set(indices) - {result["index"] for result in results})
            if missing:
                raise RuntimeError(f"No Bärnighausen transform for {from_hall} → {to_hall} at index {missing}")
            row[to_hall] = normalize_affine_tree(_convert(results))
        rows.append((from_hall, row))

    return from_ita, rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Load inputs, run the parallel Hall-pair expansion, and write JSON output.

    The parent process is responsible for:
    - loading and broadcasting the input datasets
    - building the ITA-level maximal-subgroup filter
    - preparing the worker-global lookup tables before the pool is created
    - merging worker results and reporting progress / ETA

    The resulting file is written into the current working directory, which is
    expected to be ``data-generators/data`` when invoked by the project Makefile
    but also works when run directly from the generators directory.
    """
    global _G_hall_keys, _G_ita_for, _G_valid_ita_pairs, _G_valid_ita_indices
    global _G_from_halls_by_ita, _G_to_halls_by_ita, _G_valid_to_itas_by_from_ita

    parser = argparse.ArgumentParser(
        description=("Generate Bärnighausen transforms between Hall settings for " "maximal subgroup ITA pairs.")
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=Path("symmetry_basics.json.gz"),
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--relations",
        type=Path,
        default=Path("maximal_subgroup_relations.json.gz"),
        help=("Path to maximal_subgroup_relations.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--affine-normalizer-cosets",
        type=Path,
        default=Path("affine_normalizer_cosets.json.gz"),
        help=(
            "Path to affine_normalizer_cosets.json.gz; its coset representatives define "
            "which maximal subgroups are listed as separate classes"
        ),
    )
    parser.add_argument(
        "--from-it",
        action="append",
        type=int,
        default=[],
        help="Debug: restrict to Hall settings of this supergroup IT number (repeatable)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: build-data/baernighausen_hall.json.gz, or .json with --pretty)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Write indented, uncompressed JSON.",
    )
    args = parser.parse_args()

    sg_json_path = args.symmetry_basics
    sub_json_path = args.relations
    out_path = resolve_output_path(
        args.output, str(Path(__file__).resolve().parents[2] / "build-data/baernighausen_hall"), args.pretty
    )

    print(f"Loading {sg_json_path} ...", flush=True)
    sg_data = load_symmetry_basics(sg_json_path)

    # Inject the already-loaded data so baernighausen_hall doesn't try to
    # resolve it from a path relative to the package source directory.
    _bnh_mod._SG_DATA = sg_data

    hall_keys = list(sg_data.keys())
    ita_for = {hk: sg_data[hk]["it_number"] for hk in hall_keys}
    n = len(hall_keys)
    from_halls_by_ita: dict = {}
    to_halls_by_ita: dict = {}
    for hk in hall_keys:
        ita = ita_for[hk]
        from_halls_by_ita.setdefault(ita, []).append(hk)
        to_halls_by_ita.setdefault(ita, []).append(hk)
    from_ita_keys = sorted(ita for ita in from_halls_by_ita if not args.from_it or ita in set(args.from_it))
    n_ita = len(from_ita_keys)
    n = sum(len(from_halls_by_ita[ita]) for ita in from_ita_keys)

    ncpus = max(1, int(args.workers))

    # ------------------------------------------------------------------
    # Load maximal subgroup relations and build valid ITA pairs.
    # ------------------------------------------------------------------
    print(f"Loading {sub_json_path} ...", flush=True)
    subgroup_relations = load_json(sub_json_path)

    _G_valid_ita_indices = {}
    for from_ita, relations in subgroup_relations.items():
        for relation in relations:
            pair = (int(from_ita), int(relation["it_number"]))
            _G_valid_ita_indices.setdefault(pair, set()).add(int(relation["index"]))
    valid_ita_pairs = frozenset(_G_valid_ita_indices)
    # Sorted, so that the order of subgroup settings inside each row does not
    # depend on set iteration order.
    valid_to_itas_by_from_ita = {}
    for from_ita, to_ita in sorted(valid_ita_pairs):
        valid_to_itas_by_from_ita.setdefault(from_ita, []).append(to_ita)

    print(f"Loading {args.affine_normalizer_cosets} ...", flush=True)
    normalizer_generators = affine_normalizer_generators_from_cosets(load_json(args.affine_normalizer_cosets))
    set_affine_normalizer_generators(normalizer_generators)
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
        f"Processing {n} Hall supergroups across {n_ita} ITA groups" f"  ({ncpus} workers, main pid={os.getpid()}) ...",
        flush=True,
    )

    output: dict = {}
    stored = 0
    t0 = time.monotonic()
    processed_halls = 0

    with mp.Pool(
        processes=ncpus,
        initializer=_worker_init,
        initargs=(
            sg_data,
            ita_for,
            from_halls_by_ita,
            to_halls_by_ita,
            valid_to_itas_by_from_ita,
            _G_valid_ita_indices,
            normalizer_generators,
        ),
    ) as pool:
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
            rate = processed_halls / elapsed if elapsed > 0 else 0
            eta = (n - processed_halls) / rate if rate > 0 else 0
            print(
                f"  [{processed_halls:3d}/{n}]  ITA-group {i:3d}/{n_ita:3d}" f"  stored={stored}  ETA {eta:.0f}s",
                flush=True,
            )

    # Workers finish in an arbitrary order; store rows in the order of the
    # Hall settings in symmetry_basics so the file is reproducible.
    output = {hall_key: output[hall_key] for hall_key in hall_keys if hall_key in output}

    print(f"\nWriting {out_path} ...", flush=True)
    write_jsonld_entries(
        out_path,
        output,
        pretty=args.pretty,
        ensure_ascii=False,
        dataset_type="transformations",
    )

    elapsed = time.monotonic() - t0
    print(
        f"Done.  {stored} subgroup pairs stored in {elapsed:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
