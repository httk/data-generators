"""Helpers for backward-lift criteria derived from Bärnighausen splits.

The generated criteria are keyed by parent Wyckoff label. Each stored row is a
single modular linear constraint on one or more subgroup occurrence
representatives:

    sum_i M_i x_i == target (mod 1)

where ``x_i`` is the full 3D representative coordinate for one subgroup role.

The key design point is that elimination happens through the subgroup
``first_orbit`` local parameterization, not through unconstrained 3D role
coordinates. This removes subgroup-intrinsic branch equations and keeps only the
relations induced by the parent/split geometry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, cast


VARS = ("x", "y", "z")


@dataclass(frozen=True)
class ParametricOrbit:
    """A first-orbit representative written as ``coords = A u + d``."""

    matrix: list[list[Fraction]]         # 3 x n_params
    offset: list[Fraction]               # 3
    decode_matrix: list[list[Fraction]]  # n_params x 3
    decode_offset: list[Fraction]        # n_params, so u = D x + q

    @property
    def n_params(self) -> int:
        return len(self.decode_matrix)


@dataclass(frozen=True)
class AffineImage:
    """A 3D affine image written as ``coords = A u + d``."""

    matrix: list[list[Fraction]]  # 3 x n_params
    offset: list[Fraction]        # 3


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


def _proportional_ratio(v1: tuple[Fraction, ...],
                        v2: tuple[Fraction, ...]) -> Fraction | None:
    ratio = None
    for a, b in zip(v1, v2):
        if b == 0:
            if a != 0:
                return None
            continue
        current = a / b
        if ratio is None:
            ratio = current
        elif current != ratio:
            return None
    return ratio


def _zeros(rows: int, cols: int) -> list[list[Fraction]]:
    return [[Fraction(0) for _ in range(cols)] for _ in range(rows)]


def _matmul(A: list[list[Fraction]],
            B: list[list[Fraction]]) -> list[list[Fraction]]:
    if not A:
        return []
    if not B:
        return _zeros(len(A), 0)
    rows = len(A)
    cols = len(B[0])
    inner = len(B)
    return [
        [sum((A[i][k] * B[k][j] for k in range(inner)), start=Fraction(0)) for j in range(cols)]
        for i in range(rows)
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
        return [
            [Fraction(1 if i == j else 0) for i in range(ncols)]
            for j in range(ncols)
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
    flat_coeffs = tuple(
        value
        for coeff in constraint["coeffs"]
        for value in coeff[0]
    )
    return flat_roles, flat_coeffs, tuple(constraint["target"])


def build_parametric_orbit(first_orbit: str) -> ParametricOrbit:
    """Convert one ``first_orbit`` string into an exact local parameterization."""
    parsed = [_parse_linear_expr(component) for component in first_orbit.split(",")]

    forms: list[tuple[tuple[Fraction, Fraction, Fraction], Fraction]] = []
    component_map: list[tuple[int, Fraction] | None] = []

    for coeffs, const in parsed:
        if not coeffs:
            component_map.append(None)
            continue

        cvec = cast(tuple[Fraction, Fraction, Fraction], tuple(coeffs.get(var, Fraction(0)) for var in VARS))
        for form_idx, (fvec, _fconst) in enumerate(forms):
            ratio = _proportional_ratio(cvec, fvec)
            if ratio is not None:
                component_map.append((form_idx, ratio))
                break
        else:
            form_idx = len(forms)
            forms.append((cvec, const))
            component_map.append((form_idx, Fraction(1)))

    n_forms = len(forms)
    matrix = _zeros(3, n_forms)
    offset = [Fraction(0), Fraction(0), Fraction(0)]

    for row_idx, ((_, const), mapping) in enumerate(zip(parsed, component_map)):
        if mapping is None:
            offset[row_idx] = const
            continue
        form_idx, ratio = mapping
        _fvec, fconst = forms[form_idx]
        matrix[row_idx][form_idx] = ratio
        offset[row_idx] = const - ratio * fconst

    decode_matrix, decode_offset = _build_decoder(matrix, offset)
    return ParametricOrbit(
        matrix=matrix,
        offset=offset,
        decode_matrix=decode_matrix,
        decode_offset=decode_offset,
    )


def _build_decoder(matrix: list[list[Fraction]],
                   offset: list[Fraction]) -> tuple[list[list[Fraction]], list[Fraction]]:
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
            raise ValueError(
                f"Could not decode local parameter {col} from orbit matrix {matrix!r}"
            )

        _, row, coeff = min(candidates)
        decode_matrix[col][row] = Fraction(1) / coeff
        decode_offset[col] = -offset[row] / coeff

    return decode_matrix, decode_offset


def apply_affine_to_parent_rep(affine_3x4: list[list[Fraction]],
                               parent_rep: ParametricOrbit) -> AffineImage:
    """Apply one 3x4 exact affine split matrix to the parent representative."""
    linear = [row[:3] for row in affine_3x4]
    matrix = _matmul(linear, parent_rep.matrix)
    offset = [
        sum(affine_3x4[i][j] * parent_rep.offset[j] for j in range(3)) + affine_3x4[i][3]
        for i in range(3)
    ]
    return AffineImage(matrix=matrix, offset=offset)


def apply_parent_orbit_affine_to_parent_rep(affine_4x4: list[list[Fraction]],
                                            parent_rep: ParametricOrbit) -> AffineImage:
    """Apply one 4x4 parent orbit-member affine to the parent representative."""
    linear = [row[:3] for row in affine_4x4[:3]]
    matrix = _matmul(linear, parent_rep.matrix)
    offset = [
        sum(affine_4x4[i][j] * parent_rep.offset[j] for j in range(3)) + affine_4x4[i][3]
        for i in range(3)
    ]
    return AffineImage(matrix=matrix, offset=offset)


def _build_role_images(parent_rep: ParametricOrbit,
                       split_pieces: list[list],
                       subgroup_wyckoff: dict[str, dict],
                       *,
                       parent_orbit_affine_indices: tuple[int, ...] | None = None,
                       parent_orbit_affines: list[list[list[str]]] | None = None) -> list[RoleImage]:
    role_count: dict[str, int] = {}
    role_images: list[RoleImage] = []

    for piece_index, (subgroup_label, _subgroup_orbit_expr, affine_json) in enumerate(split_pieces):
        role_id = role_count.get(subgroup_label, 0)
        role_count[subgroup_label] = role_id + 1

        subgroup_orbit = build_parametric_orbit(
            subgroup_wyckoff[subgroup_label]["first_orbit"]
        )
        affine = [[Fraction(value) for value in row] for row in affine_json]
        if parent_orbit_affine_indices is not None:
            assert parent_orbit_affines is not None
            orbit_idx = int(parent_orbit_affine_indices[piece_index])
            orbit_affine = [
                [Fraction(value) for value in row]
                for row in parent_orbit_affines[orbit_idx]
            ]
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


def build_role_images_for_parent(parent_first_orbit: str,
                                 split_pieces: list[list],
                                 subgroup_wyckoff: dict[str, dict],
                                 *,
                                 parent_orbit_affine_indices: tuple[int, ...] | None = None,
                                 parent_orbit_affines: list[list[list[str]]] | None = None) -> list[RoleImage]:
    """Public wrapper for building per-role symbolic images for one parent WP."""
    parent_rep = build_parametric_orbit(parent_first_orbit)
    return _build_role_images(
        parent_rep,
        split_pieces,
        subgroup_wyckoff,
        parent_orbit_affine_indices=parent_orbit_affine_indices,
        parent_orbit_affines=parent_orbit_affines,
    )


def build_piece_role_image(parent_first_orbit: str,
                           split_pieces: list[list],
                           piece_index: int,
                           subgroup_wyckoff: dict[str, dict],
                           *,
                           parent_orbit_index: int = 0,
                           parent_orbit_affines: list[list[list[str]]] | None = None) -> RoleImage:
    """Build one split-piece image for a chosen parent orbit-member index."""
    parent_rep = build_parametric_orbit(parent_first_orbit)
    subgroup_label, _subgroup_orbit_expr, affine_json = split_pieces[piece_index]
    role_id = role_id_for_piece(split_pieces, piece_index)
    subgroup_orbit = build_parametric_orbit(
        subgroup_wyckoff[subgroup_label]["first_orbit"]
    )
    affine = [[Fraction(value) for value in row] for row in affine_json]
    if parent_orbit_affines is not None:
        assert parent_orbit_affines is not None
        orbit_affine = [
            [Fraction(value) for value in row]
            for row in parent_orbit_affines[parent_orbit_index]
        ]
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


def derive_constraints_from_split_images(parent_rep_vars: int,
                                         split_images: list[RoleImage]) -> list[dict]:
    """Eliminate parent variables and emit modular constraints on 3D role coords."""
    del parent_rep_vars  # kept for signature parity with the proposal

    total_local = sum(role.n_local_params for role in split_images)
    if total_local == 0:
        return []

    stacked_matrix: list[list[Fraction]] = []
    for role in split_images:
        stacked_matrix.extend(role.image_local_matrix)

    left_nullspace = _nullspace_basis(
        _transpose(stacked_matrix),
        ncols=total_local,
    )

    constraints = []
    for relation in left_nullspace:
        roles = []
        coeffs = []
        relation_offset = 0
        target = Fraction(0)

        for role in split_images:
            segment = relation[relation_offset:relation_offset + role.n_local_params]
            relation_offset += role.n_local_params
            coeff_row = _matmul([segment], role.subgroup_orbit.decode_matrix)[0]
            if _is_zero_vec(coeff_row):
                continue
            roles.append([role.role_ref[0], role.role_ref[1]])
            coeffs.append([coeff_row])
            target += sum(
                coeff_row[j] * role.image_3d.offset[j]
                for j in range(3)
            )

        if not roles:
            continue

        constraint: dict[str, Any] = {
            "roles": roles,
            "coeffs": coeffs,
            "target": [_normalize_mod1(target)],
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


def generate_backward_criteria_for_transform(supergroup_info: dict,
                                             subgroup_info: dict,
                                             transform_entry: dict) -> dict[str, list[dict]]:
    """Generate backward-lift criteria for one standard-setting transform."""
    criteria = {}

    for parent_wyckoff, split_pieces in transform_entry["wyckoff_splitting"].items():
        parent_rep = build_parametric_orbit(
            supergroup_info["wyckoff"][parent_wyckoff]["first_orbit"]
        )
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


def convert_for_json(obj):
    """Recursively convert Fractions to exact strings."""
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {key: convert_for_json(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [convert_for_json(value) for value in obj]
    return obj


def resolve_reference_hall(ita: int | str,
                           std_to_hall: dict[str, str],
                           symmetry_basics: dict[str, dict]) -> str:
    """Resolve the reference Hall key for an IT number from project tables."""
    ita_str = str(int(ita))
    hall = std_to_hall.get(ita_str)
    if hall is not None:
        return hall

    for hall_key, payload in symmetry_basics.items():
        if (
            payload.get("is_reference_setting")
            and str(int(payload["it_number"])) == ita_str
        ):
            return hall_key

    raise KeyError(f"Missing reference Hall entry for IT {ita_str}")
