"""Helpers for backward-lift criteria derived from Bärnighausen splits.

The generated criteria are keyed by parent Wyckoff label. Each stored row is a
single modular linear constraint on one or more subgroup occurrence
representatives:

    sum_i M_i x_i == target (mod 1)

where ``x_i`` is the full 3D representative coordinate for one subgroup role.

Elimination uses the saturated integer annihilator of the full coordinate
image. Only integer coefficients define equations on coordinates modulo the
lattice. Equations intrinsic to the subgroup representative manifolds are
omitted after elimination.

Minimal basis
-------------
Let ``L`` be the lattice of all integer coefficient vectors (three per role)
whose linear form is constant on the images of the parent representative, and
``L_int`` its sublattice of *intrinsic* vectors: those that are constant on the
child representative manifolds themselves (``c . A = 0`` for the published
branch ``x = A u + d`` of every role), which hold for any point on the child
branches and say nothing about the lift.  The stored rows of one parent
position are a *minimal basis of L modulo L_int*:

* together with ``L_int`` they generate all of ``L`` (nothing is lost: the
  rows and the child-branch equations have the same solutions as the full
  annihilator, so the rows are necessary and sufficient);
* their number is ``rank L - rank L_int``, i.e. they are linearly independent
  modulo the child-branch equations: no row can be dropped, and no row follows
  from the other rows and the child branches.

Among the bases with this property the stored one is fixed by a canonical
form, so the output is deterministic.  It is reached in three steps:

1. *Reduction.*  The *parameter action* of a row, the vector of ``(c . A)_k``
   over the free parameters ``u_k`` of the child branches in role order, then
   parameter order (scaled to integers by the least common denominator), is
   brought to row Hermite normal form across the rows: pivots positive,
   entries above a pivot reduced to ``[-p/2, p/2)``.  This fixes the basis up
   to the next two steps;
2. *Placement.*  The coefficients of each role are moved onto the coordinates
   that decode the role's free parameters (``x_j = A_jk u_k + d_j`` for one
   coordinate ``j`` per parameter ``k``) whenever that is possible with
   integers; this changes the row by an intrinsic vector only.  Where it is
   not possible the role's coefficients stay as the elimination produced them;
3. *Serialization.*  A row is multiplied by -1 if its first non-zero
   coefficient (roles in the order listed in the row, coordinates x, y, z) is
   negative; the target is reduced into ``[0, 1)``; and the rows are sorted in
   ascending order of ``(roles, coefficients, target)``, with ``roles`` the
   tuple of ``(letter, role index)`` pairs of the row, the coefficients
   flattened role by role and compared as exact rationals, and letters
   compared as strings (:func:`_constraint_sort_key`).

The stored rows are therefore the Hermite basis of step 1 only up to the sign
of each row and the order of the rows: they are not in pivot order (for P-1 ->
P1, index 2, the three rows of parent ``a`` read z, y, x), and a pivot is
negative where step 3 changed the sign of its row.

A parent position has an empty row list exactly when ``L = L_int``.

Consumer contract
-----------------
The rows are exact, but they are equations on *particular* points of the
subgroup orbits, namely the images of the parent representative under the
split maps of the corresponding ``baernighausen`` record.  An orbit of the
subgroup H usually has several points on the published ``first_orbit`` branch
of its Wyckoff position (images under site-symmetry-normalizing operations and
under centring translations), and nothing but the rows themselves tells which
of them the split map produces.  No linear rule can: the set of acceptable
representative tuples is a finite union of cosets, not a single coset.

A consumer that holds a set of H orbits and wants to know whether they are the
split of one G orbit at parent Wyckoff letter L must therefore:

1. take the ordered roles of L from the ``wyckoff_splitting`` of the same
   transform: role ``(letter, k)`` is the k-th piece with that child letter;
2. for every orbit compute its *branch representatives*: all points ``g x``
   (``g`` running over every symmetry operation of H, centring translations
   included) that lie on the child letter's ``first_orbit`` manifold modulo
   integer translations (:func:`branch_representatives`);
3. accept if and only if some assignment of the orbits to the roles (any
   bijection between the orbits of one letter and the roles of that letter)
   and some choice of one branch representative per role satisfies every row
   (:func:`find_lift_assignment`).

An empty row list means that the split is unconstrained: every set of orbits
with the right letters is a lift.  With this procedure the criteria are both
necessary and sufficient for generic and special parameter values alike;
evaluating the rows on one arbitrary representative per orbit rejects true
lifts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import gcd, lcm
from typing import Any, cast

from data_generators.integer_lattice import (
    extended_gcd,
    integer_kernel,
    rational_combination,
)

VARS = ("x", "y", "z")


@dataclass(frozen=True)
class ParametricOrbit:
    """A first-orbit representative written as ``coords = A u + d``."""

    matrix: list[list[Fraction]]  # 3 x n_params
    offset: list[Fraction]  # 3
    decode_matrix: list[list[Fraction]]  # n_params x 3
    decode_offset: list[Fraction]  # n_params, so u = D x + q

    @property
    def n_params(self) -> int:
        return len(self.decode_matrix)


@dataclass(frozen=True)
class AffineImage:
    """A 3D affine image written as ``coords = A u + d``."""

    matrix: list[list[Fraction]]  # 3 x n_params
    offset: list[Fraction]  # 3


@dataclass(frozen=True)
class RoleImage:
    """One split piece in both subgroup-local and 3D representative form."""

    role_ref: tuple[str, int]
    subgroup_label: str
    subgroup_orbit: ParametricOrbit
    image_3d: AffineImage
    image_local_matrix: list[list[Fraction]]
    image_local_offset: list[Fraction]

    @property
    def n_local_params(self) -> int:
        return len(self.image_local_matrix)


def role_id_for_piece(split_pieces: list[list], piece_index: int) -> int:
    """Return the local role id of one split piece within its subgroup label."""
    target_label = split_pieces[piece_index][0]
    role_id = 0
    for idx, piece in enumerate(split_pieces):
        if piece[0] != target_label:
            continue
        if idx == piece_index:
            return role_id
        role_id += 1
    raise IndexError(f"Invalid piece_index {piece_index} for split pieces")


def _parse_linear_expr(expr: str) -> tuple[dict[str, Fraction], Fraction]:
    """Parse one linear expression over x,y,z with optional rational constants.

    Supports both ``1/2*x`` and compact forms such as ``2x``.
    """
    expr = expr.replace(" ", "")
    parts = re.findall(r"[+-]?[^+-]+", expr)
    coeffs = {var: Fraction(0) for var in VARS}
    const = Fraction(0)

    for part in parts:
        if not part or part == "+":
            continue
        sign = 1
        if part[0] == "+":
            part = part[1:]
        elif part[0] == "-":
            sign = -1
            part = part[1:]

        if not part:
            continue

        var = part[-1]
        if var in VARS:
            coeff_str = part[:-1].rstrip("*")
            if coeff_str == "":
                coeff = Fraction(sign)
            else:
                coeff = Fraction(sign) * Fraction(coeff_str)
            coeffs[var] += coeff
            continue

        const += Fraction(sign) * Fraction(part)

    coeffs = {var: coeff for var, coeff in coeffs.items() if coeff}
    return coeffs, const


def _zeros(rows: int, cols: int) -> list[list[Fraction]]:
    return [[Fraction(0) for _ in range(cols)] for _ in range(rows)]


def _matmul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    if not A:
        return []
    if not B:
        return _zeros(len(A), 0)
    rows = len(A)
    cols = len(B[0])
    inner = len(B)
    return [
        [sum((A[i][k] * B[k][j] for k in range(inner)), start=Fraction(0)) for j in range(cols)] for i in range(rows)
    ]


def _matvec(A: list[list[Fraction]], v: list[Fraction]) -> list[Fraction]:
    if not A:
        return []
    return [sum((A[i][j] * v[j] for j in range(len(v))), start=Fraction(0)) for i in range(len(A))]


def _transpose(A: list[list[Fraction]]) -> list[list[Fraction]]:
    if not A:
        return []
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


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


def _nullspace_basis(A: list[list[Fraction]], ncols: int) -> list[list[Fraction]]:
    if ncols == 0:
        return []
    if not A:
        return [[Fraction(1 if i == j else 0) for i in range(ncols)] for j in range(ncols)]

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


def _normalize_mod1(value: Fraction) -> Fraction:
    return value % 1


def _is_zero_vec(values: list[Fraction]) -> bool:
    return all(v == 0 for v in values)


def _first_nonzero_sign(constraint: dict) -> int:
    for coeff in constraint["coeffs"]:
        for value in coeff[0]:
            if value > 0:
                return 1
            if value < 0:
                return -1
    return 1


def _constraint_sort_key(constraint: dict) -> tuple:
    flat_roles = tuple((label, role_id) for label, role_id in constraint["roles"])
    flat_coeffs = tuple(value for coeff in constraint["coeffs"] for value in coeff[0])
    return flat_roles, flat_coeffs, tuple(constraint["target"])


def build_parametric_orbit(first_orbit: str) -> ParametricOrbit:
    """Convert one ``first_orbit`` string into an exact local parameterization.

    The parameters are a maximal set of linearly independent coordinate forms,
    taken in coordinate order: the first coordinate that is not a rational
    combination of the parameters found so far defines the next one (its
    constant included).  Every other coordinate is written as its combination
    of the parameters, so ``x,y,-x-y`` has two parameters and the third
    coordinate is ``-u0 - u1``; ``x,2x,z`` and ``x,-x+1/2,z`` have the
    proportional forms they always had.
    """
    parsed = [_parse_linear_expr(component) for component in first_orbit.split(",")]

    forms: list[tuple[tuple[Fraction, Fraction, Fraction], Fraction]] = []
    component_map: list[list[Fraction] | None] = []

    for coeffs, const in parsed:
        if not coeffs:
            component_map.append(None)
            continue

        cvec = cast(tuple[Fraction, Fraction, Fraction], tuple(coeffs.get(var, Fraction(0)) for var in VARS))
        combination = rational_combination(cvec, [fvec for fvec, _fconst in forms])
        if combination is None:
            forms.append((cvec, const))
            combination = [Fraction(0)] * (len(forms) - 1) + [Fraction(1)]
        component_map.append(combination)

    n_forms = len(forms)
    matrix = _zeros(3, n_forms)
    offset = [Fraction(0), Fraction(0), Fraction(0)]

    for row_idx, ((_, const), combination) in enumerate(zip(parsed, component_map)):
        if combination is None:
            offset[row_idx] = const
            continue
        for form_idx, ratio in enumerate(combination):
            matrix[row_idx][form_idx] = ratio
        offset[row_idx] = const - sum(
            (ratio * forms[form_idx][1] for form_idx, ratio in enumerate(combination)), start=Fraction(0)
        )

    decode_matrix, decode_offset = _build_decoder(matrix, offset)
    return ParametricOrbit(
        matrix=matrix,
        offset=offset,
        decode_matrix=decode_matrix,
        decode_offset=decode_offset,
    )


def _build_decoder(matrix: list[list[Fraction]], offset: list[Fraction]) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Choose a deterministic exact decoder ``u = D x + q`` for one orbit."""
    n_params = len(matrix[0]) if matrix else 0
    decode_matrix = _zeros(n_params, 3)
    decode_offset = [Fraction(0) for _ in range(n_params)]

    for col in range(n_params):
        candidates = []
        for row in range(3):
            coeff = matrix[row][col]
            if coeff == 0:
                continue
            if any(matrix[row][other] != 0 for other in range(n_params) if other != col):
                continue
            score = (
                0 if coeff == 1 else 1 if coeff == -1 else 2,
                abs(coeff.numerator),
                coeff.denominator,
                row,
            )
            candidates.append((score, row, coeff))

        if not candidates:
            raise ValueError(f"Could not decode local parameter {col} from orbit matrix {matrix!r}")

        _, row, coeff = min(candidates)
        decode_matrix[col][row] = Fraction(1) / coeff
        decode_offset[col] = -offset[row] / coeff

    return decode_matrix, decode_offset


def apply_affine_to_parent_rep(affine_3x4: list[list[Fraction]], parent_rep: ParametricOrbit) -> AffineImage:
    """Apply one 3x4 exact affine split matrix to the parent representative."""
    linear = [row[:3] for row in affine_3x4]
    matrix = _matmul(linear, parent_rep.matrix)
    offset = [sum(affine_3x4[i][j] * parent_rep.offset[j] for j in range(3)) + affine_3x4[i][3] for i in range(3)]
    return AffineImage(matrix=matrix, offset=offset)


def apply_parent_orbit_affine_to_parent_rep(
    affine_4x4: list[list[Fraction]], parent_rep: ParametricOrbit
) -> AffineImage:
    """Apply one 4x4 parent orbit-member affine to the parent representative."""
    linear = [row[:3] for row in affine_4x4[:3]]
    matrix = _matmul(linear, parent_rep.matrix)
    offset = [sum(affine_4x4[i][j] * parent_rep.offset[j] for j in range(3)) + affine_4x4[i][3] for i in range(3)]
    return AffineImage(matrix=matrix, offset=offset)


def _build_role_images(
    parent_rep: ParametricOrbit,
    split_pieces: list[list],
    subgroup_wyckoff: dict[str, dict],
    *,
    parent_orbit_affine_indices: tuple[int, ...] | None = None,
    parent_orbit_affines: list[list[list[str]]] | None = None,
) -> list[RoleImage]:
    role_count: dict[str, int] = {}
    role_images: list[RoleImage] = []

    for piece_index, (subgroup_label, _subgroup_orbit_expr, affine_json) in enumerate(split_pieces):
        role_id = role_count.get(subgroup_label, 0)
        role_count[subgroup_label] = role_id + 1

        subgroup_orbit = build_parametric_orbit(subgroup_wyckoff[subgroup_label]["first_orbit"])
        affine = [[Fraction(value) for value in row] for row in affine_json]
        if parent_orbit_affine_indices is not None:
            assert parent_orbit_affines is not None
            orbit_idx = int(parent_orbit_affine_indices[piece_index])
            orbit_affine = [[Fraction(value) for value in row] for row in parent_orbit_affines[orbit_idx]]
            parent_image = apply_parent_orbit_affine_to_parent_rep(orbit_affine, parent_rep)
            image_3d = apply_affine_to_parent_rep(
                affine,
                ParametricOrbit(
                    matrix=parent_image.matrix,
                    offset=parent_image.offset,
                    decode_matrix=parent_rep.decode_matrix,
                    decode_offset=parent_rep.decode_offset,
                ),
            )
        else:
            image_3d = apply_affine_to_parent_rep(affine, parent_rep)
        local_matrix = _matmul(subgroup_orbit.decode_matrix, image_3d.matrix)
        local_offset = [
            _normalize_mod1(lhs + rhs)
            for lhs, rhs in zip(
                _matvec(subgroup_orbit.decode_matrix, image_3d.offset),
                subgroup_orbit.decode_offset,
            )
        ]

        role_images.append(
            RoleImage(
                role_ref=(subgroup_label, role_id),
                subgroup_label=subgroup_label,
                subgroup_orbit=subgroup_orbit,
                image_3d=image_3d,
                image_local_matrix=local_matrix,
                image_local_offset=local_offset,
            )
        )

    return role_images


def build_role_images_for_parent(
    parent_first_orbit: str,
    split_pieces: list[list],
    subgroup_wyckoff: dict[str, dict],
    *,
    parent_orbit_affine_indices: tuple[int, ...] | None = None,
    parent_orbit_affines: list[list[list[str]]] | None = None,
) -> list[RoleImage]:
    """Public wrapper for building per-role symbolic images for one parent WP."""
    parent_rep = build_parametric_orbit(parent_first_orbit)
    return _build_role_images(
        parent_rep,
        split_pieces,
        subgroup_wyckoff,
        parent_orbit_affine_indices=parent_orbit_affine_indices,
        parent_orbit_affines=parent_orbit_affines,
    )


def build_piece_role_image(
    parent_first_orbit: str,
    split_pieces: list[list],
    piece_index: int,
    subgroup_wyckoff: dict[str, dict],
    *,
    parent_orbit_index: int = 0,
    parent_orbit_affines: list[list[list[str]]] | None = None,
) -> RoleImage:
    """Build one split-piece image for a chosen parent orbit-member index."""
    parent_rep = build_parametric_orbit(parent_first_orbit)
    subgroup_label, _subgroup_orbit_expr, affine_json = split_pieces[piece_index]
    role_id = role_id_for_piece(split_pieces, piece_index)
    subgroup_orbit = build_parametric_orbit(subgroup_wyckoff[subgroup_label]["first_orbit"])
    affine = [[Fraction(value) for value in row] for row in affine_json]
    if parent_orbit_affines is not None:
        assert parent_orbit_affines is not None
        orbit_affine = [[Fraction(value) for value in row] for row in parent_orbit_affines[parent_orbit_index]]
        parent_image = apply_parent_orbit_affine_to_parent_rep(orbit_affine, parent_rep)
        image_3d = apply_affine_to_parent_rep(
            affine,
            ParametricOrbit(
                matrix=parent_image.matrix,
                offset=parent_image.offset,
                decode_matrix=parent_rep.decode_matrix,
                decode_offset=parent_rep.decode_offset,
            ),
        )
    else:
        image_3d = apply_affine_to_parent_rep(affine, parent_rep)
    local_matrix = _matmul(subgroup_orbit.decode_matrix, image_3d.matrix)
    local_offset = [
        _normalize_mod1(lhs + rhs)
        for lhs, rhs in zip(
            _matvec(subgroup_orbit.decode_matrix, image_3d.offset),
            subgroup_orbit.decode_offset,
        )
    ]
    return RoleImage(
        role_ref=(subgroup_label, role_id),
        subgroup_label=subgroup_label,
        subgroup_orbit=subgroup_orbit,
        image_3d=image_3d,
        image_local_matrix=local_matrix,
        image_local_offset=local_offset,
    )


def _row_hermite_normal_form(rows: list[list[int]], pivot_cols: int) -> list[list[int]]:
    """Return the rows of the integer row Hermite normal form on the leading columns.

    Pivots are searched only in the first ``pivot_cols`` columns; row
    operations act on whole rows, so trailing columns record the unimodular
    combinations. Rows whose leading part reduces to zero are dropped. Pivots
    are positive and entries above a pivot are reduced to ``[-p/2, p/2)``.
    """
    work = [list(row) for row in rows if any(row[:pivot_cols])]
    rank = 0
    for col in range(pivot_cols):
        pivot = next((i for i in range(rank, len(work)) if work[i][col]), None)
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        for i in range(rank + 1, len(work)):
            if not work[i][col]:
                continue
            top, other = work[rank], work[i]
            divisor, left, right = extended_gcd(top[col], other[col])
            a, b = top[col] // divisor, other[col] // divisor
            work[rank] = [left * u + right * v for u, v in zip(top, other)]
            work[i] = [b * u - a * v for u, v in zip(top, other)]
        if work[rank][col] < 0:
            work[rank] = [-v for v in work[rank]]
        p = work[rank][col]
        for i in range(rank):
            q = (work[i][col] + p // 2) // p
            if q:
                work[i] = [u - q * v for u, v in zip(work[i], work[rank])]
        rank += 1
        work = work[:rank] + [row for row in work[rank:] if any(row[:pivot_cols])]
    return work[:rank]


def _project_to_decoder_rows(coeff_row: list[Fraction], orbit: ParametricOrbit) -> list[Fraction]:
    """Rewrite one role's coefficient row on the coordinates decoding its parameters.

    On the representative manifold ``x = A u + d`` the linear form ``c . x``
    equals ``sum_k (c . A)_k u_k`` plus a constant, and each decoder row ``r_k``
    carries only ``u_k`` (``x_{r_k} = A[r_k][k] u_k + d_{r_k}``). The returned
    row is supported on those rows and differs from ``c`` by an intrinsic
    annihilator of the manifold. If the rewrite would not be integral, ``c``
    is returned unchanged.
    """
    projected = [Fraction(0), Fraction(0), Fraction(0)]
    for k, decode_row in enumerate(orbit.decode_matrix):
        row = next(j for j in range(3) if decode_row[j])
        projected[row] = sum((coeff_row[j] * orbit.matrix[j][k] for j in range(3)), start=Fraction(0)) / (
            orbit.matrix[row][k]
        )
    if any(v.denominator != 1 for v in projected):
        return list(coeff_row)
    return projected


def _require_image_on_child_branch(role: RoleImage) -> None:
    """Raise unless the split image of ``role`` lies on its child branch modulo integer translations.

    The child branch is ``{A u + d}``.  The integer vectors ``k`` with
    ``k . A = 0`` form a saturated lattice, and a point ``x`` is on the branch
    modulo integer translations exactly when ``k . (x - d)`` is an integer for
    every ``k`` of a basis of that lattice.  The image ``A' v + d'`` therefore
    needs ``k . A' = 0`` and ``k . (d' - d)`` integral for each basis vector.
    The test uses the complete basis: a contradiction can lie in a combination
    of the vectors that the later reduction of the criteria no longer shows.
    """
    child = role.subgroup_orbit
    for vector in integer_kernel(_transpose(child.matrix), ncols=3):
        direction = [
            sum((vector[j] * role.image_3d.matrix[j][k] for j in range(3)), start=Fraction(0))
            for k in range(len(role.image_3d.matrix[0]) if role.image_3d.matrix else 0)
        ]
        shift = sum((vector[j] * (role.image_3d.offset[j] - child.offset[j]) for j in range(3)), start=Fraction(0))
        if any(direction) or shift.denominator != 1:
            raise ValueError(
                f"Split image of role {role.role_ref[0]}{role.role_ref[1]} does not satisfy "
                "its subgroup representative equations"
            )


def derive_constraints_from_split_images(parent_rep_vars: int, split_images: list[RoleImage]) -> list[dict]:
    """Eliminate parent variables and emit modular constraints on 3D role coords.

    The rows are the minimal basis, in canonical form, of the annihilator
    lattice modulo the intrinsic equations of the child representatives (see
    "Minimal basis" in the module docstring).
    """
    stacked_matrix = [row for role in split_images for row in role.image_3d.matrix]
    if any(len(row) != parent_rep_vars for row in stacked_matrix):
        raise ValueError("Split image parameter dimensions disagree")
    for role in split_images:
        _require_image_on_child_branch(role)
    ncols = 3 * len(split_images)
    relations = [
        [Fraction(v) for v in relation] for relation in integer_kernel(_transpose(stacked_matrix), ncols=ncols)
    ]

    def parameter_action(relation):
        out = []
        for index, role in enumerate(split_images):
            coeff_row = relation[3 * index : 3 * index + 3]
            out.extend(
                sum((coeff_row[j] * role.subgroup_orbit.matrix[j][k] for j in range(3)), start=Fraction(0))
                for k in range(role.n_local_params)
            )
        return out

    def offset_value(relation, use_subgroup_orbit):
        total = Fraction(0)
        for index, role in enumerate(split_images):
            offset = role.subgroup_orbit.offset if use_subgroup_orbit else role.image_3d.offset
            total += sum(relation[3 * index + j] * offset[j] for j in range(3))
        return total

    augmented = []
    actions = [parameter_action(relation) for relation in relations]
    scale = 1
    for action in actions:
        for value in action:
            scale = scale * value.denominator // gcd(scale, value.denominator)
    for relation, action in zip(relations, actions):
        if not any(action):
            # Intrinsic: implied by the subgroup representative equations.
            if (offset_value(relation, False) - offset_value(relation, True)) % 1:
                raise ValueError("Split image does not satisfy its subgroup representative equations")
            continue
        augmented.append([int(v * scale) for v in action] + [int(v) for v in relation])
    n_action = len(actions[0]) if actions else 0

    constraints = []
    for reduced in _row_hermite_normal_form(augmented, n_action):
        relation = []
        for index, role in enumerate(split_images):
            relation.extend(
                _project_to_decoder_rows(
                    [Fraction(v) for v in reduced[n_action + 3 * index : n_action + 3 * index + 3]],
                    role.subgroup_orbit,
                )
            )
        roles = []
        coeffs = []
        for index, role in enumerate(split_images):
            coeff_row = relation[3 * index : 3 * index + 3]
            if _is_zero_vec(coeff_row):
                continue
            roles.append([role.role_ref[0], role.role_ref[1]])
            coeffs.append([coeff_row])

        constraint: dict[str, Any] = {
            "roles": roles,
            "coeffs": coeffs,
            "target": [_normalize_mod1(offset_value(relation, False))],
        }
        if _first_nonzero_sign(constraint) < 0:
            constraint = {
                "roles": constraint["roles"],
                "coeffs": [[[-value for value in coeff[0]]] for coeff in constraint["coeffs"]],
                "target": [_normalize_mod1(-constraint["target"][0])],
            }
        constraints.append(constraint)

    # De-duplicate and sort deterministically.
    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for constraint in constraints:
        key = (
            tuple((label, role_id) for label, role_id in constraint["roles"]),
            tuple(tuple(coeff[0]) for coeff in constraint["coeffs"]),
            tuple(constraint["target"]),
        )
        deduped[key] = constraint
    return sorted(deduped.values(), key=_constraint_sort_key)


def generate_backward_criteria_for_transform(
    supergroup_info: dict, subgroup_info: dict, transform_entry: dict
) -> dict[str, list[dict]]:
    """Generate backward-lift criteria for one standard-setting transform."""
    criteria = {}

    for parent_wyckoff, split_pieces in transform_entry["wyckoff_splitting"].items():
        parent_rep = build_parametric_orbit(supergroup_info["wyckoff"][parent_wyckoff]["first_orbit"])
        split_images = _build_role_images(
            parent_rep=parent_rep,
            split_pieces=split_pieces,
            subgroup_wyckoff=subgroup_info["wyckoff"],
        )
        criteria[parent_wyckoff] = derive_constraints_from_split_images(
            parent_rep_vars=parent_rep.n_params,
            split_images=split_images,
        )

    return criteria


Point = tuple[Fraction, Fraction, Fraction]
ExactOp = tuple[Sequence[Sequence[Fraction]], Sequence[Fraction]]


def _branch_projector(orbit: ParametricOrbit) -> list[list[Fraction]]:
    """Return the projector ``A D`` onto the direction space of a representative manifold."""
    return [
        [
            sum((orbit.matrix[i][k] * orbit.decode_matrix[k][j] for k in range(orbit.n_params)), start=Fraction(0))
            for j in range(3)
        ]
        for i in range(3)
    ]


def is_on_branch(point: Sequence[Fraction], first_orbit: str) -> bool:
    """Whether ``point`` lies on the ``first_orbit`` manifold modulo integer translations.

    The manifold is ``{A u + d}``.  With the projector ``Pi = A D`` the point
    ``x + z`` is on it exactly when ``(I - Pi)(x + z - d) = 0``; this condition
    is periodic in the integer shift ``z`` with the denominator of ``Pi``.
    """
    orbit = build_parametric_orbit(first_orbit)
    projector = _branch_projector(orbit)
    residual = [[Fraction(int(i == j)) - projector[i][j] for j in range(3)] for i in range(3)]
    period = lcm(*(value.denominator for row in residual for value in row))
    base = [Fraction(point[i]) - orbit.offset[i] for i in range(3)]
    for shift in product(range(period), repeat=3):
        moved = [base[i] + shift[i] for i in range(3)]
        delta = [sum((residual[i][j] * moved[j] for j in range(3)), start=Fraction(0)) for i in range(3)]
        if all(value.denominator == 1 for value in delta):
            return True
    return False


def branch_representatives(point: Sequence[Fraction], first_orbit: str, symops: Iterable[ExactOp]) -> list[Point]:
    """Return the points of the orbit of ``point`` that lie on the ``first_orbit`` branch.

    ``symops`` must hold every operation of the space group modulo integer
    translations, centring translations included, as exact ``(matrix, vector)``
    pairs.  The result is reduced modulo 1 and sorted; it is what step 2 of the
    consumer contract in the module docstring asks for.
    """
    found: set[Point] = set()
    for matrix, vector in symops:
        image = cast(
            Point,
            tuple(
                (sum((Fraction(matrix[i][j]) * Fraction(point[j]) for j in range(3)), start=Fraction(0)) + vector[i])
                % 1
                for i in range(3)
            ),
        )
        if image not in found and is_on_branch(image, first_orbit):
            found.add(image)
    return sorted(found)


def criteria_row_holds(row: dict, role_points: dict[tuple[str, int], Sequence[Fraction]]) -> bool:
    """Evaluate one stored row on a concrete representative per role."""
    total = Fraction(0)
    for (label, role_id), coeff in zip(row["roles"], row["coeffs"]):
        point = role_points[(label, int(role_id))]
        total += sum((Fraction(coeff[0][j]) * Fraction(point[j]) for j in range(3)), start=Fraction(0))
    return (total - Fraction(row["target"][0])) % 1 == 0


def find_lift_assignment(
    rows: Sequence[dict],
    roles: Sequence[tuple[str, int]],
    orbit_representatives: dict[str, Sequence[Sequence[Sequence[Fraction]]]],
) -> dict[tuple[str, int], tuple[int, Point]] | None:
    """Search for a role assignment and representative choice satisfying every row.

    Parameters
    ----------
    rows:
        The stored criteria of one parent Wyckoff letter.
    roles:
        The ordered roles ``(child_letter, role_id)`` of that parent letter.
    orbit_representatives:
        For every child letter, one entry per candidate orbit, each entry being
        the list returned by :func:`branch_representatives` for that orbit.
        The number of orbits per letter must equal the number of roles with
        that letter.

    Returns a map ``role -> (orbit index within its letter, representative)``
    for the first solution found, or ``None`` if the orbits are not a lift.
    """
    roles = [(label, int(role_id)) for label, role_id in roles]
    needed: dict[str, int] = {}
    for label, _role_id in roles:
        needed[label] = needed.get(label, 0) + 1
    if {label: len(orbits) for label, orbits in orbit_representatives.items() if orbits} != needed:
        return None

    row_roles = [{(label, int(role_id)) for label, role_id in row["roles"]} for row in rows]
    for members in row_roles:
        if not members <= set(roles):
            raise ValueError(f"Criteria row refers to roles {sorted(members - set(roles))!r} absent from the splitting")
    # Assign the roles in an order that makes rows testable as early as
    # possible; a row is checked as soon as its last role has been assigned.
    ordered: list[tuple[str, int]] = []
    remaining = list(roles)
    while remaining:
        done = set(ordered)
        best = max(remaining, key=lambda role: sum(1 for m in row_roles if role in m and m - {role} <= done))
        ordered.append(best)
        remaining.remove(best)
    roles = ordered
    position = {role: index for index, role in enumerate(roles)}
    rows_by_last: list[list[dict]] = [[] for _ in roles]
    for row, members in zip(rows, row_roles):
        rows_by_last[max(position[role] for role in members)].append(row)

    chosen: dict[tuple[str, int], tuple[int, Point]] = {}
    points: dict[tuple[str, int], Sequence[Fraction]] = {}
    used: dict[str, set[int]] = {label: set() for label in needed}

    def assign(index: int) -> bool:
        if index == len(roles):
            return True
        role = roles[index]
        label = role[0]
        for orbit_index, representatives in enumerate(orbit_representatives[label]):
            if orbit_index in used[label]:
                continue
            used[label].add(orbit_index)
            for representative in representatives:
                points[role] = representative
                if all(criteria_row_holds(row, points) for row in rows_by_last[index]):
                    chosen[role] = (orbit_index, cast(Point, tuple(Fraction(v) for v in representative)))
                    if assign(index + 1):
                        return True
            points.pop(role, None)
            chosen.pop(role, None)
            used[label].discard(orbit_index)
        return False

    return dict(chosen) if assign(0) else None


def splitting_roles(split_pieces: Sequence[Sequence[Any]]) -> list[tuple[str, int]]:
    """Return the ordered roles ``(child_letter, role_id)`` of one parent's split pieces."""
    counts: dict[str, int] = {}
    roles = []
    for piece in split_pieces:
        label = piece[0]
        roles.append((label, counts.get(label, 0)))
        counts[label] = counts.get(label, 0) + 1
    return roles


def convert_for_json(obj):
    """Recursively convert Fractions to exact strings."""
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {key: convert_for_json(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [convert_for_json(value) for value in obj]
    return obj


def resolve_reference_hall(ita: int | str, std_to_hall: dict[str, str], symmetry_basics: dict[str, dict]) -> str:
    """Resolve the reference Hall key for an IT number from project tables."""
    ita_str = str(int(ita))
    hall = std_to_hall.get(ita_str)
    if hall is not None:
        return hall

    for hall_key, payload in symmetry_basics.items():
        if payload.get("is_reference_setting") and str(int(payload["it_number"])) == ita_str:
            return hall_key

    raise KeyError(f"Missing reference Hall entry for IT {ita_str}")
