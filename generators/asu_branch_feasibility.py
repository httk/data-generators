"""Helpers to test whether a representative orbit branch can hit the ASU."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from itertools import product
from typing import Any, cast

import numpy as np
from scipy.optimize import linprog

try:
    from generators.asu import asu_as_cctbx_recursive_data
except ModuleNotFoundError:
    from asu import asu_as_cctbx_recursive_data


VARS = ("x", "y", "z")


def q(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if "/" in text:
        return float(Fraction(text))
    return float(text)


def _wrap01(values) -> np.ndarray:
    return np.asarray(values, dtype=float) % 1.0


def _eval_asu_expr(expr: dict | None, coord: np.ndarray, tol: float) -> bool:
    if expr is None:
        return True

    if expr["kind"] == "expr":
        lhs = _eval_asu_expr(expr["lhs"], coord, tol)
        rhs = _eval_asu_expr(expr["rhs"], coord, tol)
        if expr["op"] == "&":
            return lhs and rhs
        if expr["op"] == "|":
            return lhs or rhs
        raise ValueError(f"Unsupported ASU expression operator {expr['op']!r}")

    if expr["kind"] != "cut":
        raise ValueError(f"Unsupported ASU expression kind {expr['kind']!r}")

    gate = _eval_asu_expr(expr["condition"], coord, tol)
    if not gate:
        return True

    normal = np.array([q(value) for value in expr["normal"]], dtype=float)
    const = q(expr["const"])
    value = float(np.dot(normal, coord) + const)
    if expr["inclusive"]:
        return value >= -tol
    return value > tol


def coord_in_direct_space_asu(full_coord, direct_space_asu: dict, tol: float = 1e-8) -> bool:
    direct_space_asu = asu_as_cctbx_recursive_data(direct_space_asu)
    coord = np.asarray(full_coord, dtype=float)
    return all(_eval_asu_expr(cut, coord, tol) for cut in direct_space_asu["cuts"])


def _parse_linear_expr(expr: str) -> tuple[dict[str, Fraction], Fraction]:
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
            coeff = Fraction(sign) if coeff_str == "" else Fraction(sign) * Fraction(coeff_str)
            coeffs[var] += coeff
            continue

        const += Fraction(sign) * Fraction(part)

    coeffs = {var: coeff for var, coeff in coeffs.items() if coeff}
    return coeffs, const


def _proportional_ratio(v1: tuple[Fraction, ...], v2: tuple[Fraction, ...]) -> Fraction | None:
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


def build_first_orbit_parameterization(first_orbit: str) -> dict:
    parsed = [_parse_linear_expr(component) for component in first_orbit.split(",")]
    forms: list[tuple[tuple[Fraction, Fraction, Fraction], Fraction]] = []
    components: list[dict[str, Any]] = []

    for coeffs, const in parsed:
        if not coeffs:
            components.append({"form_idx": None, "ratio": None, "const": const})
            continue

        cvec = cast(tuple[Fraction, Fraction, Fraction], tuple(coeffs.get(var, Fraction(0)) for var in VARS))
        for form_idx, (fvec, fconst) in enumerate(forms):
            ratio = _proportional_ratio(cvec, fvec)
            if ratio is not None:
                components.append(
                    {"form_idx": form_idx, "ratio": ratio, "const": const - ratio * fconst}
                )
                break
        else:
            form_idx = len(forms)
            forms.append((cvec, const))
            components.append({"form_idx": form_idx, "ratio": Fraction(1), "const": Fraction(0)})

    return {"forms": forms, "components": components}


def build_full_coord_from_wyckoff(first_orbit: str, dof_values) -> np.ndarray:
    param = build_first_orbit_parameterization(first_orbit)
    n_params = len(param["forms"])
    if len(dof_values) != n_params:
        raise ValueError(
            f"Expected {n_params} dof values for first_orbit {first_orbit!r}, got {len(dof_values)}"
        )

    dofs = [Fraction(str(value)) for value in dof_values]
    out = []
    for component in param["components"]:
        form_idx = component["form_idx"]
        if form_idx is None:
            out.append(float(component["const"]))
        else:
            value = component["ratio"] * dofs[form_idx] + component["const"]
            out.append(float(value % 1))
    return np.array(out, dtype=float)


def _first_orbit_linear_forms(first_orbit: str) -> tuple[np.ndarray, np.ndarray]:
    param = build_first_orbit_parameterization(first_orbit)
    n_params = len(param["forms"])
    A = np.zeros((3, n_params), dtype=float)
    d = np.zeros(3, dtype=float)
    for axis, component in enumerate(param["components"]):
        form_idx = component["form_idx"]
        d[axis] = float(component["const"])
        if form_idx is not None:
            A[axis, form_idx] = float(component["ratio"])
    return A, d


def _row_min_max(coeffs: np.ndarray, offset: float) -> tuple[float, float]:
    lo = offset + float(np.sum(np.minimum(coeffs, 0.0)))
    hi = offset + float(np.sum(np.maximum(coeffs, 0.0)))
    return lo, hi


def _candidate_wraps(A: np.ndarray, d: np.ndarray) -> list[tuple[int, int, int]]:
    ranges = []
    for axis in range(3):
        lo, hi = _row_min_max(A[axis], d[axis])
        k_lo = math.floor(lo) - 1
        k_hi = math.ceil(hi) + 1
        ranges.append(range(k_lo, k_hi + 1))

    return [
        (kx, ky, kz)
        for kx in ranges[0]
        for ky in ranges[1]
        for kz in ranges[2]
    ]


def _cut_linear_form(cut: dict, A: np.ndarray, shifted_offset: np.ndarray) -> tuple[np.ndarray, float]:
    normal = np.array([q(value) for value in cut["normal"]], dtype=float)
    const = q(cut["const"])
    alpha = normal @ A
    beta = float(np.dot(normal, shifted_offset) + const)
    return alpha, beta


def _lp_feasible(A_ub, b_ub, n_params: int) -> bool:
    bounds = [(0.0, 1.0)] * n_params
    if n_params == 0:
        return all(0.0 <= rhs + 1e-12 for rhs in b_ub)
    result = linprog(
        c=np.zeros(n_params, dtype=float),
        A_ub=np.array(A_ub, dtype=float) if A_ub else None,
        b_ub=np.array(b_ub, dtype=float) if b_ub else None,
        bounds=bounds,
        method="highs",
    )
    return bool(result.success)


def _add_inequality(state, alpha: np.ndarray, beta: float, sense: str, tol: float):
    A_ub, b_ub, n_params = state
    alpha = np.asarray(alpha, dtype=float)

    if sense == "ge":
        row = -alpha
        rhs = beta
    elif sense == "gt":
        row = -alpha
        rhs = beta - tol
    elif sense == "le":
        row = alpha
        rhs = -beta
    elif sense == "lt":
        row = alpha
        rhs = -beta - tol
    else:
        raise ValueError(f"Unsupported inequality sense {sense!r}")

    new_A = A_ub + [row.tolist()]
    new_b = b_ub + [rhs]
    if not _lp_feasible(new_A, new_b, n_params):
        return None
    return new_A, new_b, n_params


def _truth_for_cut(cut: dict, desired_truth: bool, state, A: np.ndarray, shifted_offset: np.ndarray, tol: float):
    cond = cut.get("condition")
    alpha, beta = _cut_linear_form(cut, A, shifted_offset)
    true_sense = "ge" if cut["inclusive"] else "gt"
    false_sense = "lt" if cut["inclusive"] else "le"

    if cond is None:
        return _add_inequality(state, alpha, beta, true_sense if desired_truth else false_sense, tol)

    if desired_truth:
        cond_false = _branch_states(cond, False, state, A, shifted_offset, tol)
        if cond_false:
            return cond_false[0]

        out = []
        for cond_true_state in _branch_states(cond, True, state, A, shifted_offset, tol):
            next_state = _add_inequality(cond_true_state, alpha, beta, true_sense, tol)
            if next_state is not None:
                out.append(next_state)
        return out[0] if out else None

    out = []
    for cond_true_state in _branch_states(cond, True, state, A, shifted_offset, tol):
        next_state = _add_inequality(cond_true_state, alpha, beta, false_sense, tol)
        if next_state is not None:
            out.append(next_state)
    return out[0] if out else None


def _branch_states(expr: dict, desired_truth: bool, state, A: np.ndarray, shifted_offset: np.ndarray, tol: float):
    if state is None:
        return []
    if expr["kind"] == "expr":
        op = expr["op"]
        if op == "&":
            if desired_truth:
                out = []
                for left_state in _branch_states(expr["lhs"], True, state, A, shifted_offset, tol):
                    out.extend(_branch_states(expr["rhs"], True, left_state, A, shifted_offset, tol))
                return out
            return (
                _branch_states(expr["lhs"], False, state, A, shifted_offset, tol)
                + _branch_states(expr["rhs"], False, state, A, shifted_offset, tol)
            )
        if op == "|":
            if desired_truth:
                return (
                    _branch_states(expr["lhs"], True, state, A, shifted_offset, tol)
                    + _branch_states(expr["rhs"], True, state, A, shifted_offset, tol)
                )
            out = []
            for left_state in _branch_states(expr["lhs"], False, state, A, shifted_offset, tol):
                out.extend(_branch_states(expr["rhs"], False, left_state, A, shifted_offset, tol))
            return out
        raise ValueError(f"Unsupported ASU expression operator {op!r}")

    next_state = _truth_for_cut(expr, desired_truth, state, A, shifted_offset, tol)
    return [next_state] if next_state is not None else []


def _asu_feasible_for_wrapped_branch(A: np.ndarray, shifted_offset: np.ndarray, direct_space_asu: dict, tol: float) -> bool:
    states: list[tuple[list[Any], list[Any], int]] = [([], [], A.shape[1])]
    for cut in direct_space_asu["cuts"]:
        next_states = []
        for state in states:
            next_states.extend(_branch_states(cut, True, state, A, shifted_offset, tol))
        if not next_states:
            return False
        states = next_states
    return True


def first_orbit_can_hit_asu(first_orbit: str, direct_space_asu: dict, tol: float = 1e-9) -> bool:
    direct_space_asu = asu_as_cctbx_recursive_data(direct_space_asu)
    n_params = len(build_first_orbit_parameterization(first_orbit)["forms"])
    A, d = _first_orbit_linear_forms(first_orbit)
    wrap_shifts = [np.array(shift, dtype=float) for shift in _candidate_wraps(A, d)]

    sample_values = [0.0, 0.125, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 0.875]
    sample_iter = product(sample_values, repeat=n_params) if n_params else [()]
    for dofs in sample_iter:
        coord = build_full_coord_from_wyckoff(first_orbit, dofs)
        for wrap_shift in wrap_shifts:
            if coord_in_direct_space_asu(coord - wrap_shift, direct_space_asu, tol=tol):
                return True

    for wrap_shift in wrap_shifts:
        shifted_offset = d - np.array(wrap_shift, dtype=float)
        if _asu_feasible_for_wrapped_branch(A, shifted_offset, direct_space_asu, tol):
            return True
    return False


def first_orbit_index_hitting_asu(orbit_xyz: list[str], direct_space_asu: dict, tol: float = 1e-9) -> int | None:
    direct_space_asu = asu_as_cctbx_recursive_data(direct_space_asu)
    for idx, first_orbit in enumerate(orbit_xyz):
        if first_orbit_can_hit_asu(first_orbit, direct_space_asu, tol=tol):
            return idx
    return None
