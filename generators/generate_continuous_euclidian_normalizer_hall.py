#!/usr/bin/env python3
"""Generate continuous Euclidian normalizer data for Hall settings.

For each Hall entry, the continuous Euclidian normalizer (continuous allowed
origin shifts) is the common fixed subspace of all rotation parts:

    (R - I) p = 0

This script uses symmetry operators already present in ``symmetry_basics.json``
to extract unique rotation matrices, solves the linear system exactly with
``Fraction`` arithmetic, and writes a basis of the solution subspace in
fractional coordinates.

Output shape
------------
{
  "<hall_entry>": {
    "continuous_euclidian_normalizer": {
      "dimension": <0..3>,
      "coordinate_system": "fractional",
      "basis_vectors": [["0", "1", "0"], ...]
    }
  },
  ...
}
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction
from math import gcd
from pathlib import Path

from cctbx import sgtbx


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
_DATA_DIR = _ROOT / "data"

sys.path.insert(0, str(_ROOT))

from generators.generate_basics_hall import VARS, parse_linear


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate continuous Euclidian normalizer data for Hall settings "
            "from symmetry_basics.json."
        )
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json",
        help=(
            "Path to symmetry_basics.json "
            f"(default: {_DATA_DIR / 'symmetry_basics.json'})"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DATA_DIR / "continuous_euclidian_normalizer_hall.json",
        help=(
            "Output JSON path "
            f"(default: {_DATA_DIR / 'continuous_euclidian_normalizer_hall.json'})"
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
        help=(
            "Optional Hall key filter (repeatable). If omitted, all hall keys "
            "from symmetry_basics.json are processed."
        ),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def _lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // gcd(a, b)


def _extract_rotation_from_xyz(xyz: str) -> list[list[int]]:
    parts = [p.strip() for p in xyz.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Invalid xyz operator: {xyz!r}")

    rows = []
    for expr in parts:
        coeffs, _const = parse_linear(expr)
        row = []
        for var in VARS:
            val = coeffs.get(var, Fraction(0))
            if val.denominator != 1:
                raise ValueError(
                    f"Non-integer rotation coefficient {val} in xyz {xyz!r}"
                )
            row.append(int(val))
        rows.append(row)
    return rows


def _unique_rotations(symops: list[dict]) -> list[list[list[int]]]:
    seen = set()
    rots = []
    for op in symops:
        xyz = op.get("xyz")
        if not xyz:
            continue
        R = _extract_rotation_from_xyz(xyz)
        key = tuple(R[i][j] for i in range(3) for j in range(3))
        if key in seen:
            continue
        seen.add(key)
        rots.append(R)
    return rots


def _unique_rotations_cctbx(hall_key: str) -> list[list[list[int]]]:
    """Unique 3x3 integer rotations from full cctbx space-group ops."""
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    sg = sgi.group()

    seen = set()
    rots = []
    for op in sg:
        vals = op.r().as_double()
        rowmajor = tuple(int(round(v)) for v in vals)
        R = [
            [rowmajor[0], rowmajor[1], rowmajor[2]],
            [rowmajor[3], rowmajor[4], rowmajor[5]],
            [rowmajor[6], rowmajor[7], rowmajor[8]],
        ]
        key = tuple(R[i][j] for i in range(3) for j in range(3))
        if key in seen:
            continue
        seen.add(key)
        rots.append(R)
    return rots


def _build_constraint_matrix(rots: list[list[list[int]]]) -> list[list[Fraction]]:
    rows = []
    for R in rots:
        for i in range(3):
            rows.append(
                [Fraction(R[i][j] - (1 if i == j else 0)) for j in range(3)]
            )
    return rows


def _rref(M: list[list[Fraction]], ncols: int) -> tuple[list[list[Fraction]], list[int]]:
    A = [row[:] for row in M]
    m = len(A)
    pivots: list[int] = []
    r = 0
    for c in range(ncols):
        pivot = None
        for i in range(r, m):
            if A[i][c] != 0:
                pivot = i
                break
        if pivot is None:
            continue
        A[r], A[pivot] = A[pivot], A[r]
        f = A[r][c]
        A[r] = [v / f for v in A[r]]
        for i in range(m):
            if i == r or A[i][c] == 0:
                continue
            f2 = A[i][c]
            A[i] = [A[i][j] - f2 * A[r][j] for j in range(ncols)]
        pivots.append(c)
        r += 1
        if r == m:
            break
    return A, pivots


def _nullspace_basis(A: list[list[Fraction]], ncols: int = 3) -> list[list[Fraction]]:
    if not A:
        return [
            [Fraction(1), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(1), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(1)],
        ]

    R, pivot_cols = _rref(A, ncols)
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(ncols) if c not in pivot_set]
    if not free_cols:
        return []

    basis = []
    for free in free_cols:
        v = [Fraction(0) for _ in range(ncols)]
        v[free] = Fraction(1)
        for row_idx, pivot_col in enumerate(pivot_cols):
            s = Fraction(0)
            for fc in free_cols:
                s += R[row_idx][fc] * v[fc]
            v[pivot_col] = -s
        basis.append(v)
    return basis


def _primitive_integer_vector(v: list[Fraction]) -> list[int]:
    den_lcm = 1
    for x in v:
        den_lcm = _lcm(den_lcm, x.denominator)
    nums = [int(x * den_lcm) for x in v]

    g = 0
    for n in nums:
        g = gcd(g, abs(n))
    if g > 1:
        nums = [n // g for n in nums]

    for n in nums:
        if n == 0:
            continue
        if n < 0:
            nums = [-x for x in nums]
        break
    return nums


def _continuous_normalizer_payload(hall_key: str, entry: dict) -> dict:
    symops = entry.get("symops", [])
    rots_from_basics = _unique_rotations(symops)
    rots_from_cctbx = _unique_rotations_cctbx(hall_key)

    # Prefer symmetry_basics rotations when complete, otherwise fall back
    # to cctbx full group rotations.
    set_basics = {
        tuple(R[i][j] for i in range(3) for j in range(3))
        for R in rots_from_basics
    }
    set_cctbx = {
        tuple(R[i][j] for i in range(3) for j in range(3))
        for R in rots_from_cctbx
    }
    rots = rots_from_basics if set_basics == set_cctbx else rots_from_cctbx

    A = _build_constraint_matrix(rots)
    basis_frac = _nullspace_basis(A, ncols=3)
    basis_int = [_primitive_integer_vector(v) for v in basis_frac]
    basis_int.sort()
    basis_vectors = [[str(Fraction(x)) for x in vec] for vec in basis_int]

    return {
        "continuous_euclidian_normalizer": {
            "dimension": len(basis_vectors),
            "coordinate_system": "fractional",
            "basis_vectors": basis_vectors,
        }
    }


_G_DATA: dict = {}


def _worker_init(data: dict):
    global _G_DATA
    _G_DATA = data


def _worker_one(hall_key: str):
    return hall_key, _continuous_normalizer_payload(hall_key, _G_DATA[hall_key])


def main():
    args = _parse_args()

    print(f"Loading {args.symmetry_basics} ...", flush=True)
    with args.symmetry_basics.open(encoding="utf-8") as f:
        data = json.load(f)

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
        f"Computing continuous Euclidian normalizers for {total} Hall entries "
        f"using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    output = {}

    if workers == 1:
        _worker_init(data)
        iterator = map(_worker_one, hall_keys)
        pool = None
    else:
        pool = mp.Pool(processes=workers, initializer=_worker_init, initargs=(data,))
        iterator = pool.imap_unordered(_worker_one, hall_keys)

    try:
        for done, (hall_key, payload) in enumerate(iterator, 1):
            output[hall_key] = payload
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  [{done:3d}/{total}] {hall_key:<28s} "
                f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    ordered = {hk: output[hk] for hk in hall_keys}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {args.output} ...", flush=True)
    with args.output.open("w", encoding="utf-8") as f:
        if args.pretty:
            json.dump(ordered, f, ensure_ascii=False, indent=2)
        else:
            json.dump(ordered, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
