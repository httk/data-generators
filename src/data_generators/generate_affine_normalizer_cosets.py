#!/usr/bin/env python3
"""Generate affine normalizer coset representatives N_A(G)/G for Hall settings.

For each Hall entry, compute two non-trivial coset-representative sets modulo
the space group itself:
- orthogonal_affine_normalizer_cosets: old signed-permutation linear parts;
- affine_normalizer_cosets: bounded unimodular integer linear parts.

Each coset representative is annotated with the crystal systems whose metric
it preserves, so that at runtime only metric-compatible normalizer elements
are applied.

Output shape
------------
{
  "data": {
    "affine_normalizer_coset_data": [
      {
        "hall_entry": "<hall_entry>",
        "it_number": <int>,
        "crystal_system": "<str>",
        "orthogonal_affine_normalizer_cosets": [...],
        "affine_normalizer_cosets": [...],
        "n_orthogonal_cosets": <int>,
        "n_cosets": <int>
      },
      ...
    ]
  },
  "indicies": {
    "hall_symbol_to_affine_normalizer_coset_data": {
      "<hall_entry>": <zero-based list index>
    }
  }
}

All matrix/vector entries are exact strings (integers or fractions such as
"1/2") to preserve round-tripping.
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction
from math import gcd
from pathlib import Path

from cctbx import sgtbx  # must be imported before numpy
import numpy as np


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"

sys.path.insert(0, str(_ROOT))

from data_generators.affine_transformation import wrap_basis_transform
from data_generators.json_io import load_symmetry_basics, resolve_output_path, write_jsonld_collections


# ---------------------------------------------------------------------------
# Candidate rotation matrices
# ---------------------------------------------------------------------------

def _build_signed_permutation_matrices() -> list[np.ndarray]:
    """All 48 signed permutation matrices (det = ±1, entries in {-1,0,1},
    exactly one nonzero per row and column)."""
    result = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            M = np.zeros((3, 3), dtype=int)
            for i, j in enumerate(perm):
                M[i, j] = signs[i]
            result.append(M)
    return result


_SIGNED_PERMS = _build_signed_permutation_matrices()
_MAX_ABS_AFFINE_LINEAR_ENTRY = 1


def _det3_int(R: np.ndarray) -> int:
    return int(
        R[0, 0] * (R[1, 1] * R[2, 2] - R[1, 2] * R[2, 1])
        - R[0, 1] * (R[1, 0] * R[2, 2] - R[1, 2] * R[2, 0])
        + R[0, 2] * (R[1, 0] * R[2, 1] - R[1, 1] * R[2, 0])
    )


def _build_bounded_unimodular_matrices(max_abs_entry: int) -> list[np.ndarray]:
    result = []
    values = range(-max_abs_entry, max_abs_entry + 1)
    for entries in itertools.product(values, repeat=9):
        R = np.array(entries, dtype=int).reshape(3, 3)
        if abs(_det3_int(R)) == 1:
            result.append(R)
    result.sort(key=lambda R: tuple(int(v) for v in R.ravel()))
    return result


_BOUNDED_AFFINE_LINEAR_PARTS = _build_bounded_unimodular_matrices(
    _MAX_ABS_AFFINE_LINEAR_ENTRY
)


def _inverse_unimodular_int(R: np.ndarray) -> np.ndarray:
    det = _det3_int(R)
    if abs(det) != 1:
        raise ValueError(f"Expected unimodular matrix, got det={det}")
    inv = np.empty((3, 3), dtype=int)
    inv[0, 0] = R[1, 1] * R[2, 2] - R[1, 2] * R[2, 1]
    inv[0, 1] = R[0, 2] * R[2, 1] - R[0, 1] * R[2, 2]
    inv[0, 2] = R[0, 1] * R[1, 2] - R[0, 2] * R[1, 1]
    inv[1, 0] = R[1, 2] * R[2, 0] - R[1, 0] * R[2, 2]
    inv[1, 1] = R[0, 0] * R[2, 2] - R[0, 2] * R[2, 0]
    inv[1, 2] = R[0, 2] * R[1, 0] - R[0, 0] * R[1, 2]
    inv[2, 0] = R[1, 0] * R[2, 1] - R[1, 1] * R[2, 0]
    inv[2, 1] = R[0, 1] * R[2, 0] - R[0, 0] * R[2, 1]
    inv[2, 2] = R[0, 0] * R[1, 1] - R[0, 1] * R[1, 0]
    return det * inv


# ---------------------------------------------------------------------------
# Crystal system compatibility
# ---------------------------------------------------------------------------

_SYSTEM_ORDER = [
    "triclinic", "monoclinic", "orthorhombic",
    "tetragonal", "trigonal", "hexagonal", "cubic",
]


def _compatible_crystal_systems(R: np.ndarray) -> list[str]:
    """Determine which crystal systems' metrics are preserved by integer
    rotation matrix R.

    R preserves metric G iff R^T G R = G.  We test against the representative
    metric for each crystal system.
    """
    result = []

    # Triclinic: R must be ±I (only transformations preserving a fully
    # general metric).
    if (np.array_equal(R, np.eye(3, dtype=int))
            or np.array_equal(R, -np.eye(3, dtype=int))):
        result.append("triclinic")

    # Monoclinic (b-unique standard): must preserve b-axis independently,
    # and the (a,c) sub-block must preserve a general 2×2 metric => diagonal.
    if (R[1, 0] == 0 and R[1, 2] == 0 and abs(R[1, 1]) == 1
            and R[0, 1] == 0 and R[2, 1] == 0):
        sub = R[np.ix_([0, 2], [0, 2])]
        if sub[0, 1] == 0 and sub[1, 0] == 0:
            result.append("monoclinic")

    # Orthorhombic: must be diagonal ±1 (preserves diag(a², b², c²) with
    # a != b != c).
    if all(R[i, j] == 0 for i in range(3) for j in range(3) if i != j):
        result.append("orthorhombic")

    # Tetragonal: preserves c-axis, orthogonal in (x,y) plane
    # (preserves diag(a², a², c²)).
    if (R[2, 0] == 0 and R[2, 1] == 0 and abs(R[2, 2]) == 1
            and R[0, 2] == 0 and R[1, 2] == 0):
        sub = R[np.ix_([0, 1], [0, 1])]
        if np.array_equal(sub.T @ sub, np.eye(2, dtype=int)):
            result.append("tetragonal")

    # Trigonal / Hexagonal: preserves c-axis and the hexagonal metric
    # G2 = [[1, -1/2], [-1/2, 1]] in the (x,y) plane.
    if (R[2, 0] == 0 and R[2, 1] == 0 and abs(R[2, 2]) == 1
            and R[0, 2] == 0 and R[1, 2] == 0):
        sub = R[np.ix_([0, 1], [0, 1])].astype(float)
        G2 = np.array([[1.0, -0.5], [-0.5, 1.0]])
        if np.allclose(sub.T @ G2 @ sub, G2):
            result.append("trigonal")
            result.append("hexagonal")

    # Cubic: R^T R = I (preserves a^2 * I).
    if np.array_equal(R.T @ R, np.eye(3, dtype=int)):
        result.append("cubic")

    return result


# ---------------------------------------------------------------------------
# Fraction-arithmetic helpers
# ---------------------------------------------------------------------------

def _lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // gcd(a, b)


def _frac_str(f: Fraction) -> str:
    return str(f)


def _frac_mod1(f: Fraction) -> Fraction:
    """Reduce a Fraction to [0, 1)."""
    return f - Fraction(int(f)) if f >= 0 else f - Fraction(int(f) - 1)


def _frac_matvec(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Integer matrix times Fraction vector -> Fraction vector."""
    return np.array([
        sum(Fraction(int(R[i, j])) * v[j] for j in range(3))
        for i in range(3)
    ])


# ---------------------------------------------------------------------------
# Space group operations as exact Fraction arrays
# ---------------------------------------------------------------------------

def _sg_ops_from_cctbx(hall_key: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract all (R, t) pairs from cctbx for a Hall symbol.

    R: 3x3 integer ndarray, t: 3-vector of Fraction.
    """
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    sg = sgi.group()

    ops = []
    for s in sg:
        r_vals = s.r().as_double()
        R = np.array([int(round(v)) for v in r_vals], dtype=int).reshape(3, 3)
        t_num = list(s.t().num())
        t_den = int(s.t().den())
        t = np.array([Fraction(int(t_num[i]), t_den) for i in range(3)])
        ops.append((R, t))
    return ops


def _point_group_set(
    ops: list[tuple[np.ndarray, np.ndarray]],
) -> set[tuple[int, ...]]:
    """Unique rotation matrices as hashable tuples."""
    return {tuple(R.ravel()) for R, _t in ops}


def _ops_by_rotation(
    ops: list[tuple[np.ndarray, np.ndarray]],
) -> dict[tuple[int, ...], list[np.ndarray]]:
    """Map rotation tuple -> list of translation vectors that appear with it."""
    d: dict[tuple[int, ...], list[np.ndarray]] = {}
    for R, t in ops:
        key = tuple(R.ravel())
        d.setdefault(key, []).append(t)
    return d


# ---------------------------------------------------------------------------
# Affine normalizer computation
# ---------------------------------------------------------------------------

def _is_in_group(
    R: np.ndarray,
    t: np.ndarray,
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
) -> bool:
    """Check if (R, t) is a space group element."""
    key = tuple(R.ravel())
    ts = by_rot.get(key)
    if ts is None:
        return False
    t_mod = np.array([_frac_mod1(c) for c in t])
    for t_g in ts:
        if all(_frac_mod1(t_mod[i] - t_g[i]) == 0 for i in range(3)):
            return True
    return False


def _affine_compose(
    R1: np.ndarray, t1: np.ndarray,
    R2: np.ndarray, t2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose two affine transformations: (R1,t1) . (R2,t2)."""
    R = R1 @ R2
    t = _frac_matvec(R1, t2) + t1
    t = np.array([_frac_mod1(c) for c in t])
    return R, t


def _conjugation_check(
    R_cand: np.ndarray,
    t_cand: np.ndarray,
    ops: list[tuple[np.ndarray, np.ndarray]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
) -> bool:
    """Check if (R_cand, t_cand) conjugates every op in the group to
    another group element."""
    R_inv = _inverse_unimodular_int(R_cand)
    t_inv = np.array([_frac_mod1(c) for c in -_frac_matvec(R_inv, t_cand)])

    for R_g, t_g in ops:
        # (R_cand, t_cand) . (R_g, t_g) . (R_inv, t_inv)
        R_mid, t_mid = _affine_compose(R_cand, t_cand, R_g, t_g)
        R_conj, t_conj = _affine_compose(R_mid, t_mid, R_inv, t_inv)
        if not _is_in_group(R_conj, t_conj, by_rot):
            return False
    return True


def _find_all_normalizer_elements(
    ops: list[tuple[np.ndarray, np.ndarray]],
    pg_set: set[tuple[int, ...]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
    candidate_linear_parts: list[np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Find all elements of N_A(G) as (R, t) pairs."""
    # Determine translation grid denominator from group translations
    denoms = set()
    for _R, t in ops:
        for c in t:
            denoms.add(c.denominator)
    base_den = 1
    for d in denoms:
        base_den = _lcm(base_den, d)
    if base_den > 12:
        base_den = 12

    normalizer_elements: list[tuple[np.ndarray, np.ndarray]] = []

    for R_cand in candidate_linear_parts:
        R_inv = _inverse_unimodular_int(R_cand)

        # Quick check: does R_cand preserve the point group?
        pg_ok = True
        for R_g, _t_g in ops:
            conj_R = R_cand @ R_g @ R_inv
            if tuple(conj_R.ravel()) not in pg_set:
                pg_ok = False
                break
        if not pg_ok:
            continue

        # Try all translations on the grid
        for a, b, c in itertools.product(range(base_den), repeat=3):
            t_cand = np.array([
                Fraction(a, base_den),
                Fraction(b, base_den),
                Fraction(c, base_den),
            ])
            if _conjugation_check(R_cand, t_cand, ops, by_rot):
                normalizer_elements.append((R_cand.copy(), t_cand))

    return normalizer_elements


def _select_coset_representatives(
    normalizer_elements: list[tuple[np.ndarray, np.ndarray]],
    ops: list[tuple[np.ndarray, np.ndarray]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """From the full normalizer, select one representative per non-trivial
    coset of G.

    Two elements n1, n2 are in the same left coset of G iff n1^{-1} . n2 in G.
    """
    # Build a set of all normalizer element signatures for quick lookup
    def sig(R, t):
        t_mod = tuple(_frac_mod1(c) for c in t)
        return (tuple(R.ravel()), t_mod)

    taken: set[tuple] = set()
    representatives = []

    for R_n, t_n in normalizer_elements:
        s = sig(R_n, t_n)
        if s in taken:
            continue

        # Skip if this is a group element (identity coset)
        if _is_in_group(R_n, t_n, by_rot):
            # Mark all elements in the identity coset as taken
            for R_g, t_g in ops:
                R_prod, t_prod = _affine_compose(R_n, t_n, R_g, t_g)
                # Actually for identity coset: n . g where n is in G
                # But we want to mark all normalizer elements in the same
                # coset.  The identity coset = G itself.
                pass
            # Just mark group elements individually
            taken.add(s)
            continue

        # This is a non-trivial coset representative
        representatives.append((R_n, t_n))

        # Mark all elements in this coset as taken:
        # coset = {n . g : g in G}
        for R_g, t_g in ops:
            R_prod, t_prod = _affine_compose(R_n, t_n, R_g, t_g)
            taken.add(sig(R_prod, t_prod))

    return representatives


def _xyz_str(R: np.ndarray, t: np.ndarray) -> str:
    """Build xyz string from integer R matrix and Fraction t vector."""
    var_names = ["x", "y", "z"]
    parts = []
    for i in range(3):
        terms = []
        for j in range(3):
            c = int(R[i, j])
            if c == 0:
                continue
            v = var_names[j]
            if c == 1:
                terms.append(f"+{v}")
            elif c == -1:
                terms.append(f"-{v}")
            else:
                terms.append(f"{c:+d}*{v}")
        ti = _frac_mod1(t[i])
        if ti != 0:
            terms.append(f"+{ti}" if ti > 0 else str(ti))
        expr = "".join(terms)
        if expr.startswith("+"):
            expr = expr[1:]
        if not expr:
            expr = "0"
        parts.append(expr)
    return ",".join(parts)


def _crystal_system_from_cctbx(hall_key: str) -> str:
    """Get the crystal system string from cctbx."""
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    return sgi.group().crystal_system().lower()


def _coset_payload_for_candidates(
    ops: list[tuple[np.ndarray, np.ndarray]],
    pg_set: set[tuple[int, ...]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
    candidate_linear_parts: list[np.ndarray],
) -> tuple[list[dict], int, int]:
    all_elements = _find_all_normalizer_elements(
        ops, pg_set, by_rot, candidate_linear_parts
    )
    representatives = _select_coset_representatives(all_elements, ops, by_rot)

    coset_reps = []
    for R, t in representatives:
        t_mod = np.array([_frac_mod1(c) for c in t])
        systems = _compatible_crystal_systems(R)
        if not systems:
            continue
        coset_reps.append(
            wrap_basis_transform(
                {
                    "matrix": [
                        [_frac_str(Fraction(int(R[i, j]))) for j in range(3)]
                        for i in range(3)
                    ],
                    "vector": [_frac_str(c) for c in t_mod],
                    "xyz": _xyz_str(R, t_mod),
                    "det": _det3_int(R),
                    "is_orthogonal": bool(np.array_equal(R.T @ R, np.eye(3, dtype=int))),
                    "compatible_systems": sorted(systems, key=_SYSTEM_ORDER.index),
                }
            )
        )

    coset_reps.sort(key=lambda c: c["affine_transformation"]["xyz"])
    return coset_reps, len(all_elements), len(representatives)


def _compute_cosets_for_hall(hall_key: str, entry: dict) -> dict:
    """Compute affine normalizer coset representatives for one Hall entry."""
    ops = _sg_ops_from_cctbx(hall_key)
    pg_set = _point_group_set(ops)
    by_rot = _ops_by_rotation(ops)
    crystal_system = entry.get(
        "crystal_system", _crystal_system_from_cctbx(hall_key),
    )

    orthogonal_reps, n_orthogonal_raw, n_orthogonal_pre_filter = (
        _coset_payload_for_candidates(ops, pg_set, by_rot, _SIGNED_PERMS)
    )
    coset_reps, n_raw, n_pre_filter = _coset_payload_for_candidates(
        ops, pg_set, by_rot, _BOUNDED_AFFINE_LINEAR_PARTS
    )

    return {
        "hall_entry": hall_key,
        "it_number": int(entry.get("it_number", 0)),
        "crystal_system": crystal_system,
        "orthogonal_affine_normalizer_cosets": orthogonal_reps,
        "affine_normalizer_cosets": coset_reps,
        "n_orthogonal_cosets": len(orthogonal_reps),
        "n_cosets": len(coset_reps),
        "candidate_sets": {
            "orthogonal_affine_normalizer_cosets": {
                "candidate_set": "signed_permutation_matrices",
                "n_linear_candidates": len(_SIGNED_PERMS),
                "n_raw_candidates": n_orthogonal_raw,
                "n_coset_representatives_before_metric_filter": n_orthogonal_pre_filter,
            },
            "affine_normalizer_cosets": {
                "candidate_set": "bounded_unimodular_integer_matrices",
                "n_linear_candidates": len(_BOUNDED_AFFINE_LINEAR_PARTS),
                "n_raw_candidates": n_raw,
                "n_coset_representatives_before_metric_filter": n_pre_filter,
                "bounds": {
                    "det_abs": 1,
                    "max_abs_linear_entry": _MAX_ABS_AFFINE_LINEAR_ENTRY,
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

_G_DATA: dict = {}


def _worker_init(data: dict):
    global _G_DATA
    _G_DATA = data


def _worker_one(hall_key: str):
    return hall_key, _compute_cosets_for_hall(hall_key, _G_DATA[hall_key])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate affine normalizer coset representatives N_A(G)/G for "
            "Hall entries, keyed by hall_entry."
        ),
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help="Path to symmetry_basics.json.gz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for generated data "
            f"(default: {_DATA_DIR / 'affine_normalizer_cosets.json.gz'})"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--hall-key",
        action="append",
        default=[],
        help="Optional Hall key filter (repeatable).",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    print(f"Loading {args.symmetry_basics} ...", flush=True)
    data = load_symmetry_basics(args.symmetry_basics)

    if args.hall_key:
        missing = [hk for hk in args.hall_key if hk not in data]
        if missing:
            raise KeyError(f"Unknown hall key(s): {missing}")
        hall_keys = list(args.hall_key)
    else:
        hall_keys = list(data.keys())

    total = len(hall_keys)
    workers = max(1, int(args.workers))

    print(
        f"Computing orthogonal and bounded affine normalizer cosets for "
        f"{total} Hall entries using "
        f"{workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    output = {}

    if workers == 1:
        _worker_init(data)
        iterator = map(_worker_one, hall_keys)
        pool = None
    else:
        pool = mp.Pool(
            processes=workers, initializer=_worker_init, initargs=(data,),
        )
        iterator = pool.imap_unordered(_worker_one, hall_keys)

    try:
        for done, (hall_key, payload) in enumerate(iterator, 1):
            output[hall_key] = payload
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            n_o = payload["n_orthogonal_cosets"]
            n = payload["n_cosets"]
            print(
                f"  [{done:3d}/{total}] {hall_key:<28s} "
                f"OA={n_o:2d} A={n:2d} cosets  "
                f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    ordered = [output[hk] for hk in hall_keys]
    hall_symbol_to_affine_normalizer_coset_data = {
        entry["hall_entry"]: index for index, entry in enumerate(ordered)
    }

    out_path = resolve_output_path(
        args.output,
        str(_DATA_DIR / "affine_normalizer_cosets"),
        args.pretty,
    )
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_collections(
        out_path,
        {
            "affine_normalizer_coset_data": ordered,
            "hall_symbol_to_affine_normalizer_coset_data": (
                hall_symbol_to_affine_normalizer_coset_data
            ),
        },
        pretty=args.pretty,
        ensure_ascii=False,
    )

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
