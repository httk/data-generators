"""Tabulate which parent orbit members map to subgroup canonical member 0."""

from __future__ import annotations

import re
from fractions import Fraction

from .generate_basics_hall import VARS
from .asu_branch_feasibility import build_first_orbit_parameterization


_SAMPLE_DOFS = (
    Fraction(2, 11),
    Fraction(3, 11),
    Fraction(5, 11),
)


def _qfrac(value) -> Fraction:
    if isinstance(value, Fraction):
        return value
    return Fraction(str(value))


def _qmat(rows):
    return [[_qfrac(value) for value in row] for row in rows]


def _wrap01(value: Fraction) -> Fraction:
    return value % 1


def _parse_linear_expr(expr: str) -> tuple[dict[str, Fraction], Fraction]:
    """Parse one exact linear expression over x,y,z.

    Supports compact variable terms such as ``2x`` and fractional forms such as
    ``1/2*x``.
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
            coeff = Fraction(1) if coeff_str == "" else Fraction(coeff_str)
            coeffs[var] += Fraction(sign) * coeff
            continue

        const += Fraction(sign) * Fraction(part)

    coeffs = {var: coeff for var, coeff in coeffs.items() if coeff}
    return coeffs, const


def _sample_param_vector(hasfreedom) -> list[Fraction]:
    params = [Fraction(0), Fraction(0), Fraction(0), Fraction(1)]
    sample_iter = iter(_SAMPLE_DOFS)
    for axis, free in enumerate(hasfreedom):
        if free:
            params[axis] = next(sample_iter)
    return params


def _apply_orbit_affine(affine_4x4, hasfreedom) -> list[Fraction]:
    params = _sample_param_vector(hasfreedom)
    mat = _qmat(affine_4x4)
    return [
        _wrap01(sum(mat[row][col] * params[col] for col in range(4)))
        for row in range(3)
    ]


def _apply_split_affine(affine_3x4, coord_3) -> list[Fraction]:
    mat = _qmat(affine_3x4)
    point = list(coord_3) + [Fraction(1)]
    return [
        _wrap01(sum(mat[row][col] * point[col] for col in range(4)))
        for row in range(3)
    ]


def _build_first_orbit(first_orbit: str, dofs) -> list[Fraction]:
    param = build_first_orbit_parameterization(first_orbit)
    if len(dofs) != len(param["forms"]):
        raise ValueError(
            f"Expected {len(param['forms'])} dofs for {first_orbit!r}, got {len(dofs)}"
        )
    out = []
    for component in param["components"]:
        form_idx = component["form_idx"]
        if form_idx is None:
            out.append(_wrap01(component["const"]))
        else:
            out.append(_wrap01(component["ratio"] * dofs[form_idx] + component["const"]))
    return out


def _compact_dofs_from_first_orbit(first_orbit: str, full_coord) -> list[Fraction] | None:
    param = build_first_orbit_parameterization(first_orbit)
    dofs = [None] * len(param["forms"])
    for axis, component in enumerate(param["components"]):
        form_idx = component["form_idx"]
        if form_idx is None or dofs[form_idx] is not None:
            continue
        ratio = component["ratio"]
        if ratio == 0:
            continue
        dofs[form_idx] = _wrap01((full_coord[axis] - component["const"]) / ratio)

    if any(value is None for value in dofs):
        raise ValueError(f"Could not recover all compact dofs from {first_orbit!r}")

    recon = _build_first_orbit(first_orbit, dofs)
    if any(_wrap01(recon[i] - full_coord[i]) != 0 for i in range(3)):
        return None
    return dofs


def parent_orbit_indices_mapping_to_subgroup_canonical_member(
    parent_wyckoff_entry: dict,
    subgroup_wyckoff_entry: dict,
    split_affine_3x4,
) -> list[int]:
    parent_indices = []
    for orbit_idx, parent_affine in enumerate(parent_wyckoff_entry["orbit_affine"]):
        parent_coord = _apply_orbit_affine(parent_affine, parent_wyckoff_entry["hasfreedom"])
        subgroup_coord = _apply_split_affine(split_affine_3x4, parent_coord)
        dofs = _compact_dofs_from_first_orbit(
            subgroup_wyckoff_entry["first_orbit"],
            subgroup_coord,
        )
        if dofs is not None:
            parent_indices.append(orbit_idx)
    return parent_indices


def generate_canonical_orbit_origins_for_transform(supergroup_info, subgroup_info, transform_entry):
    output = {}
    for parent_label, split_pieces in transform_entry["wyckoff_splitting"].items():
        parent_entry = supergroup_info["wyckoff"][parent_label]
        rows = []
        for piece_index, piece in enumerate(split_pieces):
            subgroup_label, _subgroup_expr, split_affine = piece
            subgroup_entry = subgroup_info["wyckoff"][subgroup_label]
            rows.append(
                {
                    "piece_index": piece_index,
                    "subgroup_label": subgroup_label,
                    "subgroup_orbit_index": 0,
                    "supergroup_orbit_indices": parent_orbit_indices_mapping_to_subgroup_canonical_member(
                        parent_entry,
                        subgroup_entry,
                        split_affine,
                    ),
                }
            )
        output[parent_label] = rows
    return output
