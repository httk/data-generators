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
import time
from fractions import Fraction
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Any

from cctbx import sgtbx  # must be imported before numpy

import numpy as np

from data_generators.affine_transformation import wrap_basis_transform
from data_generators.integer_lattice import integer_diagonalize as _integer_diagonalize
from data_generators.integer_lattice import lattice_basis as _lattice_basis
from data_generators.json_io import (
    load_symmetry_basics,
    resolve_output_path,
    write_jsonld_collections,
)

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"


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


_BOUNDED_AFFINE_LINEAR_PARTS = _build_bounded_unimodular_matrices(_MAX_ABS_AFFINE_LINEAR_ENTRY)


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
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
]


def _metric_tensor_basis(system):
    """Span the general reference-setting metric, including its cross terms."""
    diagonal = [np.diag([int(i == j) for i in range(3)]) for j in range(3)]
    cross = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        tensor = np.zeros((3, 3), dtype=int)
        tensor[i, j] = tensor[j, i] = 1
        cross.append(tensor)
    if system == "triclinic":
        return diagonal + cross
    if system == "monoclinic":
        return diagonal + [cross[1]]
    if system == "orthorhombic":
        return diagonal
    if system == "tetragonal":
        return [diagonal[0] + diagonal[1], diagonal[2]]
    if system in ("trigonal", "hexagonal"):
        return [2 * (diagonal[0] + diagonal[1]) - cross[0], diagonal[2]]
    if system == "cubic":
        return [sum(diagonal)]
    raise ValueError(f"Unknown crystal system: {system}")


@lru_cache(maxsize=None)
def _reference_metric_systems(rotation):
    matrix = np.array(rotation, dtype=object).reshape(3, 3)
    return tuple(
        system
        for system in _SYSTEM_ORDER
        if all(np.array_equal(matrix.T @ metric @ matrix, metric) for metric in _metric_tensor_basis(system))
    )


def _compatible_crystal_systems(R: np.ndarray, to_reference=None) -> list[str]:
    """Return metric families preserved exactly in the actual Hall basis.

    Family names denote reference-setting metrics transported to this Hall
    basis. This includes unique-axis changes and rhombohedral/hexagonal axes.
    """
    matrix = tuple(tuple(Fraction(int(v)) for v in row) for row in R)
    if to_reference is not None:
        matrix = _frac_matmul(_frac_matmul(to_reference, matrix), _fraction_matrix_inverse(to_reference))
    return list(_reference_metric_systems(tuple(value for row in matrix for value in row)))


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
    return f % 1


def _frac_matvec(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Integer matrix times Fraction vector -> Fraction vector."""
    return np.array([sum(Fraction(int(R[i, j])) * v[j] for j in range(3)) for i in range(3)])


def _frac_matmul(left, right):
    """Multiply small exact matrices represented by nested sequences."""
    return tuple(
        tuple(sum((left[i][k] * right[k][j] for k in range(3)), Fraction(0)) for j in range(3)) for i in range(3)
    )


def _fraction_matrix_inverse(matrix):
    """Inverse of a nonsingular 3x3 Fraction matrix."""
    a = matrix
    cofactors = (
        (
            a[1][1] * a[2][2] - a[1][2] * a[2][1],
            a[1][2] * a[2][0] - a[1][0] * a[2][2],
            a[1][0] * a[2][1] - a[1][1] * a[2][0],
        ),
        (
            a[0][2] * a[2][1] - a[0][1] * a[2][2],
            a[0][0] * a[2][2] - a[0][2] * a[2][0],
            a[0][1] * a[2][0] - a[0][0] * a[2][1],
        ),
        (
            a[0][1] * a[1][2] - a[0][2] * a[1][1],
            a[0][2] * a[1][0] - a[0][0] * a[1][2],
            a[0][0] * a[1][1] - a[0][1] * a[1][0],
        ),
    )
    determinant = sum((a[0][j] * cofactors[0][j] for j in range(3)), Fraction(0))
    if determinant == 0:
        raise ValueError("singular 3x3 matrix")
    return tuple(tuple(cofactors[column][row] / determinant for column in range(3)) for row in range(3))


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


def _translation_lattice(
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
) -> tuple[tuple[Fraction, ...], ...]:
    """Return a column-basis matrix for the group's translation lattice.

    The lattice is generated by integer translations and the translations of
    operations with identity linear part.  Keeping this lattice (rather than
    reducing every equation only modulo ``Z^3``) is essential for centred
    settings, where the translation subgroup is finer than the primitive
    integer lattice.
    """
    identity_key = tuple(np.eye(3, dtype=int).ravel())
    centrings = [tuple(_frac_mod1(value) for value in vector) for vector in by_rot.get(identity_key, [])]
    scale = 1
    for vector in centrings:
        for value in vector:
            scale = _lcm(scale, value.denominator)
    generators = [tuple(int(value * scale) for value in vector) for vector in centrings]
    generators.extend(tuple(scale if i == j else 0 for j in range(3)) for i in range(3))
    rows = _lattice_basis(generators)
    vectors = [tuple(Fraction(value, scale) for value in row) for row in rows]
    # _lattice_basis returns row vectors; expose columns as the runtime lift
    # code does, so ``lattice @ u`` is a translation in the original axes.
    return tuple(tuple(vectors[column][row] for column in range(3)) for row in range(3))


def _pure_translation_kernel(
    ops: list[tuple[np.ndarray, np.ndarray]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
) -> list[np.ndarray]:
    """Enumerate torsion representatives of the pure translation normalizer.

    The stacked equations are ``(I-W)t in T_G`` for every distinct point-group
    rotation ``W``.  Smith-style integer diagonalization gives exact finite
    torsion representatives.  A zero diagonal denotes a continuous direction;
    it is deliberately represented by *one* zero coefficient, rather than by
    sampling an arbitrary denominator along that direction.
    """
    lattice = _translation_lattice(by_rot)
    lattice_inverse = _fraction_matrix_inverse(lattice)
    seen: set[tuple[int, ...]] = set()
    rows: list[tuple[int, ...]] = []
    identity = np.eye(3, dtype=int)
    for rotation, _translation in ops:
        key = tuple(rotation.ravel())
        if key in seen:
            continue
        seen.add(key)
        matrix = tuple(tuple(Fraction(int(identity[i, j] - rotation[i, j])) for j in range(3)) for i in range(3))
        conjugated = _frac_matmul(_frac_matmul(lattice_inverse, matrix), lattice)
        for row in conjugated:
            if any(value.denominator != 1 for value in row):
                raise ValueError("translation lattice was not invariant under point-group rotation")
            rows.append(tuple(value.numerator for value in row))

    diagonal, transform = _integer_diagonalize(tuple(rows))
    axes = [[Fraction(step, divisor) for step in range(divisor)] if divisor else [Fraction(0)] for divisor in diagonal]
    representatives: set[tuple[Fraction, ...]] = set()
    for coefficients in itertools.product(*axes):
        unit = tuple(
            sum((transform[row][column] * coefficients[column] for column in range(3)), Fraction(0)) for row in range(3)
        )
        translation = tuple(
            _frac_mod1(sum((lattice[row][column] * unit[column] for column in range(3)), Fraction(0)))
            for row in range(3)
        )
        representatives.add(translation)
    # Smith representatives are modulo the full translation lattice T_G.  The
    # generator's affine elements, however, are represented modulo Z^3 and
    # must retain the distinct centring translations as separate elements.
    identity_key = tuple(np.eye(3, dtype=int).ravel())
    centring_variants = [tuple(_frac_mod1(value) for value in vector) for vector in by_rot.get(identity_key, [])]
    expanded: set[tuple[Fraction, ...]] = set()
    for representative in representatives:
        for centring in centring_variants:
            expanded.add(tuple(_frac_mod1(representative[index] + centring[index]) for index in range(3)))
    return [np.array(translation) for translation in sorted(expanded)]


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
    R1: np.ndarray,
    t1: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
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

    for R_g, t_g in ops:
        # For C=(R,t), C*(W,w)*C^-1 has linear part W'=R W R^-1 and translation
        # R*w + t - W'*t.  Computing this directly avoids three Fraction-heavy affine
        # compositions for every point in the translation search grid.
        R_conj = R_cand @ R_g @ R_inv
        t_conj = _frac_matvec(R_cand, t_g) + t_cand - _frac_matvec(R_conj, t_cand)
        if not _is_in_group(R_conj, t_conj, by_rot):
            return False
    return True


def _det2(values: tuple[tuple[int, int], tuple[int, int]]) -> int:
    return values[0][0] * values[1][1] - values[0][1] * values[1][0]


def _translation_denominator_bound(ops: list[tuple[np.ndarray, np.ndarray]], candidate: np.ndarray) -> int:
    """Bound the extra denominator introduced by the translation equations for ``candidate``.

    For a fixed linear part ``R``, all conjugation constraints have the form

    ``A_i t = b_i (mod Z^3)``, where ``A_i = I - R W_i R^-1`` and each ``b_i`` has the
    denominator of a group translation.  The finite torsion part of the homogeneous solution
    group is controlled by any non-zero maximal-rank minor of the stacked integer matrix ``A``.  A
    Smith-normal-form solution therefore has a representative whose denominator divides the
    group denominator times this minor bound.  Using the first such minor avoids factoring Smith
    factors and is a cheap conservative bound in dimension three.

    Rank-zero systems have only continuous translation freedom and need no extra denominator.
    """
    identity = np.eye(3, dtype=int)
    inverse = _inverse_unimodular_int(candidate)
    rows: list[tuple[int, ...]] = []
    for rotation, _translation in ops:
        transformed = candidate @ rotation @ inverse
        matrix = identity - transformed
        rows.extend(tuple(int(value) for value in row) for row in matrix)

    nonzero_rows = [row for row in rows if any(row)]
    if not nonzero_rows:
        return 1

    # Any nonzero maximal-rank minor is a safe (possibly loose) multiple for the Smith torsion
    # exponent.  Return the first one: scanning for the largest minor needlessly turns the cubic
    # 48-operation case into a quadratic search for every candidate matrix.
    if len(nonzero_rows) >= 3:
        for first, second, third in itertools.combinations(nonzero_rows, 3):
            minor = (
                first[0] * (second[1] * third[2] - second[2] * third[1])
                - first[1] * (second[0] * third[2] - second[2] * third[0])
                + first[2] * (second[0] * third[1] - second[1] * third[0])
            )
            if minor:
                return abs(minor)

    if len(nonzero_rows) >= 2:
        for first, second in itertools.combinations(nonzero_rows, 2):
            for columns in itertools.combinations(range(3), 2):
                minor = _det2(
                    (
                        (first[columns[0]], first[columns[1]]),
                        (second[columns[0]], second[columns[1]]),
                    )
                )
                if minor:
                    return abs(minor)

    return max(abs(value) for row in nonzero_rows for value in row)


def _full_rank_translation_candidates(
    candidate: np.ndarray,
    ops: list[tuple[np.ndarray, np.ndarray]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
    cache: dict[tuple[Any, ...], tuple[tuple[Fraction, ...], ...]] | None = None,
) -> tuple[np.ndarray, ...] | None:
    """Return the finite candidates from one full-rank conjugation equation.

    For a fixed operation, the affine-normalizer condition is

    ``(I - R W R^-1) t = u - R w + n``,

    where ``u`` is one of the translations tabulated for the conjugated point
    operation and ``n`` is integral.  If the coefficient matrix is nonsingular,
    enumerate the finite integer box implied by ``0 <= t < 1`` and solve it
    exactly.  This avoids scanning the full denominator cube when the selected
    equation already has a finite solution set (in particular, P-1's 8
    half-grid translations instead of an 8^3 grid for every linear candidate).

    ``None`` means that every equation is rank-deficient; callers must retain
    their continuous-kernel path in that case.
    """
    identity = np.eye(3, dtype=int)
    inverse = _inverse_unimodular_int(candidate)
    equations: list[tuple[int, int, tuple[tuple[int, ...], ...], np.ndarray, np.ndarray]] = []
    for rotation, translation in ops:
        conjugated = candidate @ rotation @ inverse
        matrix = identity - conjugated
        determinant = _det3_int(matrix)
        if not determinant:
            continue
        targets = by_rot.get(tuple(conjugated.ravel()), ())
        if not targets:
            continue
        rows = tuple(tuple(int(value) for value in row) for row in matrix)
        equations.append((abs(determinant) * len(targets), abs(determinant), rows, rotation, translation))
    if not equations:
        return None
    _cost, _determinant, rows, source_rotation, source_translation = min(equations, key=lambda item: item[0])
    matrix_inverse = _fraction_matrix_inverse(tuple(tuple(Fraction(value) for value in row) for row in rows))

    def integer_options(row: tuple[int, ...], constant: Fraction) -> range:
        low = sum((min(0, value) for value in row), Fraction(0)) - constant
        high = sum((max(0, value) for value in row), Fraction(0)) - constant
        # The upper endpoint only adds harmless boundary branches; the final
        # exact [0, 1) check removes them.
        lower = -((-low.numerator) // low.denominator)
        upper = high.numerator // high.denominator
        return range(lower, upper + 1)

    candidates: set[tuple[Fraction, ...]] = set()
    conjugated = candidate @ source_rotation @ inverse
    for target_translation in by_rot[tuple(conjugated.ravel())]:
        constant = tuple(
            _frac_mod1(value - contribution)
            for value, contribution in zip(
                target_translation,
                _frac_matvec(candidate, source_translation),
                strict=True,
            )
        )
        cache_key = (rows, tuple(constant))
        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                candidates.update(cached)
                continue
        options = tuple(integer_options(row, value) for row, value in zip(rows, constant, strict=True))
        local: set[tuple[Fraction, ...]] = set()
        for integers in itertools.product(*(tuple(option) for option in options)):
            rhs = tuple(value + integer for value, integer in zip(constant, integers, strict=True))
            solution = tuple(
                _frac_mod1(sum((coefficient * value for coefficient, value in zip(row, rhs, strict=True)), Fraction(0)))
                for row in matrix_inverse
            )
            # Matrix inversion plus wrapping is exact; reject only the rare
            # branches that landed on the excluded t == 1 boundary.
            if all(0 <= value < 1 for value in solution):
                local.add(solution)
        candidates.update(local)
        if cache is not None:
            cache[cache_key] = tuple(sorted(local))
    result = tuple(sorted(candidates))
    return tuple(np.array(value) for value in result)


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

    def valid_translation(R_cand: np.ndarray, t_cand: np.ndarray) -> bool:
        return _conjugation_check(R_cand, t_cand, ops, by_rot)

    # For one fixed linear part, the valid translations are either empty or a coset of the pure
    # translation normalizer.  Compute its *finite torsion quotient* exactly.  Continuous kernel
    # directions are represented by one zero coordinate; sampling them on an arbitrary denominator
    # would manufacture a huge, incorrect finite set (and can dominate generation time).
    pure_kernel = _pure_translation_kernel(ops, by_rot)
    full_rank_cache: dict[tuple[Any, ...], tuple[tuple[Fraction, ...], ...]] = {}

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

        # The group translation denominator is not, by itself, a sufficient search grid.  Solving
        # (I - R W R^-1)t = rhs modulo Z^3 can introduce extra denominators from the integer
        # coefficient matrix (the signed-permutation + quarter-translation normalizers of the cubic
        # groups are the small, visible example).  Every solution has a representative on the grid
        # below: ``_translation_denominator_bound`` bounds the torsion exponent of the stacked
        # homogeneous system, while the conjugation check below still handles all inhomogeneous
        # target-translation branches exactly.
        particular: np.ndarray | None = None
        exact_candidates = _full_rank_translation_candidates(R_cand, ops, by_rot, full_rank_cache)
        if exact_candidates is not None:
            particular = next((value for value in exact_candidates if valid_translation(R_cand, value)), None)
        else:
            for denominator in (base_den, base_den * _translation_denominator_bound(ops, R_cand)):
                for a, b, c in itertools.product(range(denominator), repeat=3):
                    t_cand = np.array([Fraction(a, denominator), Fraction(b, denominator), Fraction(c, denominator)])
                    if valid_translation(R_cand, t_cand):
                        particular = t_cand
                        break
                if particular is not None:
                    break
        if particular is None:
            continue

        for kernel_translation in pure_kernel:
            # Right multiplication by a pure translation gives t' = t + R h.  The linear
            # normalizer R maps the pure kernel to the kernel of the conjugated point group.
            translated = particular + _frac_matvec(R_cand, kernel_translation)
            translated = np.array([_frac_mod1(c) for c in translated])
            # ``particular`` is already a valid normalizer and ``kernel_translation`` is an
            # exact pure-translation normalizer.  Their product is therefore valid by closure;
            # repeating the full conjugation check for every kernel member was the dominant cost
            # for low-symmetry groups.
            normalizer_elements.append((R_cand.copy(), translated))

    return normalizer_elements


def _hermite_rows(generators: list[tuple[Fraction, ...]], dimension: int) -> tuple[tuple[Fraction, ...], ...]:
    """Row Hermite basis (upper triangular, positive pivots) of a full-rank rational lattice."""
    if dimension == 0:
        return ()
    scale = 1
    for vector in generators:
        for value in vector:
            scale = _lcm(scale, value.denominator)
    rows = [[int(value * scale) for value in vector] for vector in generators]
    for column in range(dimension):
        pivot = next((index for index in range(column, len(rows)) if rows[index][column]), None)
        if pivot is None:
            raise ValueError("projected translation lattice does not have full rank")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for index in range(column + 1, len(rows)):
            while rows[index][column]:
                factor = rows[column][column] // rows[index][column]
                rows[column] = [a - factor * b for a, b in zip(rows[column], rows[index], strict=True)]
                rows[column], rows[index] = rows[index], rows[column]
        if rows[column][column] < 0:
            rows[column] = [-value for value in rows[column]]
    return tuple(tuple(Fraction(value, scale) for value in row) for row in rows[:dimension])


def _coset_key_function(
    ops: list[tuple[np.ndarray, np.ndarray]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
):
    """Return ``key(R, t)`` identifying an affine map modulo ``T_G`` and continuous translations.

    The continuous translations of the normalizer are the common fixed space
    ``V`` of the point group.  Translations are compared after projecting out
    ``V`` and reducing modulo the projected translation lattice of ``G``
    (centring translations included), so that ``(R, t)`` and ``(R, t')`` get
    the same key exactly when ``t - t'`` lies in ``T_G + V``.
    """
    identity = np.eye(3, dtype=int)
    seen: set[tuple[int, ...]] = set()
    rows: list[tuple[int, ...]] = []
    for rotation, _translation in ops:
        rotation_key = tuple(int(value) for value in rotation.ravel())
        if rotation_key in seen:
            continue
        seen.add(rotation_key)
        rows.extend(tuple(int(value) for value in row) for row in identity - rotation)
    diagonal, transform = _integer_diagonalize(tuple(rows))
    inverse = _fraction_matrix_inverse(tuple(tuple(Fraction(value) for value in row) for row in transform))
    projection = tuple(inverse[index] for index in range(3) if diagonal[index])
    dimension = len(projection)
    lattice = _translation_lattice(by_rot)
    generators = [
        tuple(sum((row[k] * lattice[k][column] for k in range(3)), Fraction(0)) for row in projection)
        for column in range(3)
    ]
    basis = _hermite_rows(generators, dimension)

    def key(rotation: np.ndarray, translation) -> tuple:
        projected = [sum((row[k] * translation[k] for k in range(3)), Fraction(0)) for row in projection]
        for index in range(dimension):
            quotient = projected[index] // basis[index][index]
            if quotient:
                projected = [value - quotient * step for value, step in zip(projected, basis[index], strict=True)]
        return (tuple(int(value) for value in rotation.ravel()), tuple(projected))

    return key


def _select_coset_representatives(
    normalizer_elements: list[tuple[np.ndarray, np.ndarray]],
    ops: list[tuple[np.ndarray, np.ndarray]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Select one representative per non-trivial coset of ``G * T_cont``.

    ``T_cont`` is the group of continuous normalizer translations.  Two
    normalizer elements belong to the same coset when they differ by an
    operation of ``G`` and a continuous translation.  Comparing only modulo
    ``G`` (and ``Z^3``) would list, for polar groups with a screw axis or
    glide plane along the polar direction, the pure rotation or mirror as a
    separate "non-trivial" element although it is a group operation followed
    by a continuous shift.
    """
    key = _coset_key_function(ops, by_rot)
    # The identity coset is G * T_cont itself.
    taken: set[tuple] = {key(rotation, translation) for rotation, translation in ops}
    representatives = []
    for R_n, t_n in normalizer_elements:
        if key(R_n, t_n) in taken:
            continue
        representatives.append((R_n, t_n))
        for R_g, t_g in ops:
            R_prod, t_prod = _affine_compose(R_n, t_n, R_g, t_g)
            taken.add(key(R_prod, t_prod))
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
    to_reference=None,
    crystal_system=None,
) -> tuple[list[dict], int, int]:
    all_elements = _find_all_normalizer_elements(ops, pg_set, by_rot, candidate_linear_parts)
    representatives = _select_coset_representatives(all_elements, ops, by_rot)

    coset_reps = []
    for R, t in representatives:
        t_mod = np.array([_frac_mod1(c) for c in t])
        systems = _compatible_crystal_systems(R, to_reference)
        if not systems:
            # The filter is a property of the coset, not of the element the
            # search happened to meet first: keep the coset if any of its
            # elements preserves a reference metric family.
            for R_g, t_g in ops:
                R_alt, t_alt = _affine_compose(R, t, R_g, t_g)
                systems = _compatible_crystal_systems(R_alt, to_reference)
                if systems:
                    R, t = R_alt, t_alt
                    break
        if not systems:
            continue
        coset_reps.append(
            wrap_basis_transform(
                {
                    "matrix": [[_frac_str(Fraction(int(R[i, j]))) for j in range(3)] for i in range(3)],
                    "vector": [_frac_str(c) for c in t_mod],
                    "xyz": _xyz_str(R, t_mod),
                    "det": _det3_int(R),
                    "is_orthogonal": crystal_system in systems,
                    "compatible_systems": sorted(systems, key=_SYSTEM_ORDER.index),
                }
            )
        )

    coset_reps.sort(key=lambda c: c["affine_transformation"]["xyz"])
    return coset_reps, len(all_elements), len(representatives)


_METRIC_FILTER_NOTE = (
    "Listed representatives preserve at least one of the seven reference metric families "
    "in reference-setting axes (see compatible_systems); cosets without such an operation are omitted."
)


def _compute_cosets_for_hall(hall_key: str, entry: dict) -> dict:
    """Compute affine normalizer coset representatives for one Hall entry."""
    info = sgtbx.space_group_info(symbol="Hall: " + hall_key.replace("_", " "))
    change = info.change_of_basis_op_to_reference_setting().c().r()
    to_reference = tuple(tuple(Fraction(change.num()[3 * i + j], change.den()) for j in range(3)) for i in range(3))
    ops = _sg_ops_from_cctbx(hall_key)
    pg_set = _point_group_set(ops)
    by_rot = _ops_by_rotation(ops)
    crystal_system = entry.get(
        "crystal_system",
        _crystal_system_from_cctbx(hall_key),
    )

    orthogonal_reps, n_orthogonal_raw, n_orthogonal_pre_filter = _coset_payload_for_candidates(
        ops, pg_set, by_rot, _SIGNED_PERMS, to_reference, crystal_system
    )
    coset_reps, n_raw, n_pre_filter = _coset_payload_for_candidates(
        ops, pg_set, by_rot, _BOUNDED_AFFINE_LINEAR_PARTS, to_reference, crystal_system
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
                "metric_filter": _METRIC_FILTER_NOTE,
            },
            "affine_normalizer_cosets": {
                "candidate_set": "bounded_unimodular_integer_matrices",
                "n_linear_candidates": len(_BOUNDED_AFFINE_LINEAR_PARTS),
                "n_raw_candidates": n_raw,
                "n_coset_representatives_before_metric_filter": n_pre_filter,
                "metric_filter": _METRIC_FILTER_NOTE,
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
            "Generate affine normalizer coset representatives N_A(G)/G for Hall entries, keyed by hall_entry."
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
        help=(f"Output path for generated data (default: {_DATA_DIR / 'affine_normalizer_cosets.json.gz'})"),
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
            processes=workers,
            initializer=_worker_init,
            initargs=(data,),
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
    hall_symbol_to_affine_normalizer_coset_data = {entry["hall_entry"]: index for index, entry in enumerate(ordered)}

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
            "hall_symbol_to_affine_normalizer_coset_data": (hall_symbol_to_affine_normalizer_coset_data),
        },
        pretty=args.pretty,
        ensure_ascii=False,
    )

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
