"""Helpers to test whether a representative orbit branch can hit the ASU."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from itertools import product
from math import lcm
from typing import Any, cast

import numpy as np

from data_generators.asu import asu_as_cctbx_recursive_data
from data_generators.integer_lattice import rational_combination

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

    normal = [Fraction(str(value)) for value in expr["normal"]]
    value = sum(n * Fraction(str(x)) for n, x in zip(normal, coord)) + Fraction(str(expr["const"]))
    if value < -tol:
        return False
    if value > tol:
        return True
    if expr["condition"] is None:
        return bool(expr["inclusive"])
    return _eval_asu_expr(expr["condition"], coord, tol)


def coord_in_direct_space_asu(full_coord, direct_space_asu: dict, tol: float = 1e-8) -> bool:
    direct_space_asu = asu_as_cctbx_recursive_data(direct_space_asu)
    coord = np.asarray(full_coord, dtype=object)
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


def build_first_orbit_parameterization(first_orbit: str) -> dict:
    """Degrees of freedom of a ``first_orbit`` expression.

    ``forms`` are the independent coordinate forms that serve as parameters (a
    coordinate that is a rational combination of earlier forms adds none, so
    ``x,y,-x-y`` has two).  Each entry of ``components`` gives one coordinate
    as ``sum(ratio * dof[form_idx] for form_idx, ratio in terms) + const``.
    """
    parsed = [_parse_linear_expr(component) for component in first_orbit.split(",")]
    forms: list[tuple[tuple[Fraction, Fraction, Fraction], Fraction]] = []
    components: list[dict[str, Any]] = []

    for coeffs, const in parsed:
        if not coeffs:
            components.append({"terms": [], "const": const})
            continue

        cvec = cast(tuple[Fraction, Fraction, Fraction], tuple(coeffs.get(var, Fraction(0)) for var in VARS))
        combination = rational_combination(cvec, [fvec for fvec, _fconst in forms])
        if combination is None:
            forms.append((cvec, const))
            components.append({"terms": [(len(forms) - 1, Fraction(1))], "const": Fraction(0)})
            continue
        terms = [(form_idx, ratio) for form_idx, ratio in enumerate(combination) if ratio]
        shift = sum((ratio * forms[form_idx][1] for form_idx, ratio in terms), start=Fraction(0))
        components.append({"terms": terms, "const": const - shift})

    return {"forms": forms, "components": components}


def build_full_coord_from_wyckoff(first_orbit: str, dof_values) -> np.ndarray:
    param = build_first_orbit_parameterization(first_orbit)
    n_params = len(param["forms"])
    if len(dof_values) != n_params:
        raise ValueError(f"Expected {n_params} dof values for first_orbit {first_orbit!r}, got {len(dof_values)}")

    dofs = [Fraction(str(value)) for value in dof_values]
    out = []
    for component in param["components"]:
        if not component["terms"]:
            out.append(float(component["const"]))
        else:
            value = sum((ratio * dofs[form_idx] for form_idx, ratio in component["terms"]), start=component["const"])
            out.append(float(value % 1))
    return np.array(out, dtype=float)


def _first_orbit_linear_forms(first_orbit: str):
    """Coordinates of the branch as ``matrix @ parameters + offset``.

    The parameters are the variables that occur in the expression, so a
    coordinate that depends on two of them (``x,y,-x-y``) is a combination of
    the same parameters and not a further independent one.
    """
    parsed = [_parse_linear_expr(component) for component in first_orbit.split(",")]
    variables = [var for var in VARS if any(coeffs.get(var) for coeffs, _ in parsed)]
    matrix = [[coeffs.get(var, Fraction(0)) for var in variables] for coeffs, _ in parsed]
    offset = [const for _, const in parsed]
    return matrix, offset


def _parameter_periods(matrix):
    """Smallest positive period of each parameter that repeats the branch modulo the lattice.

    A parameter enters the coordinates with rational coefficients; the branch
    repeats once every coefficient times the period is an integer (e.g.
    ``x/2,x,z`` has period 2, ``2x,x,z`` has period 1).
    """
    n_params = len(matrix[0]) if matrix else 0
    return [Fraction(lcm(1, *(row[j].denominator for row in matrix if row[j]))) for j in range(n_params)]


# Coordinate window assumed for an ASU that is unbounded along an axis (only
# synthetic inputs; every cctbx direct-space ASU is a bounded polytope).
_UNBOUNDED_ASU_WINDOW = (Fraction(-2), Fraction(2))


def _top_level_half_spaces(direct_space_asu: dict) -> list[tuple[tuple[Fraction, ...], Fraction]]:
    """Closed half-spaces ``a.x <= b`` whose intersection contains the ASU.

    Boundary conditions of the cuts only remove parts of faces, so the closed
    intersection of the top-level cuts is a superset of the ASU.
    """
    rows = []
    for cut in direct_space_asu["cuts"]:
        if cut["kind"] != "cut":
            raise ValueError(f"Unsupported top-level ASU expression kind {cut['kind']!r}")
        normal = tuple(Fraction(str(v)) for v in cut["normal"])
        rows.append((tuple(-v for v in normal), Fraction(str(cut["const"]))))
    return rows


def _asu_axis_bounds(direct_space_asu: dict) -> list[tuple[Fraction | None, Fraction | None]]:
    """Exact coordinate range of the ASU polytope along each axis (Fourier–Motzkin projection).

    ``None`` marks an unbounded side.  Raises if the top-level cuts are infeasible.
    """
    half_spaces = _top_level_half_spaces(direct_space_asu)
    bounds: list[tuple[Fraction | None, Fraction | None]] = []
    for axis in range(3):
        rows = list(half_spaces)
        for eliminate in (k for k in range(3) if k != axis):
            keep = [(c, b) for c, b in rows if c[eliminate] == 0]
            positive = [(c, b) for c, b in rows if c[eliminate] > 0]
            negative = [(c, b) for c, b in rows if c[eliminate] < 0]
            for pc, pb in positive:
                for nc, nb in negative:
                    coeffs = tuple(pc[i] / pc[eliminate] - nc[i] / nc[eliminate] for i in range(3))
                    keep.append((coeffs, pb / pc[eliminate] - nb / nc[eliminate]))
            rows = keep
        lower: Fraction | None = None
        upper: Fraction | None = None
        for coeffs, bound in rows:
            value = coeffs[axis]
            if value == 0:
                if bound < 0:
                    raise ValueError("ASU cuts have an empty intersection")
            elif value > 0:
                upper = bound / value if upper is None else min(upper, bound / value)
            else:
                lower = bound / value if lower is None else max(lower, bound / value)
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("ASU cuts have an empty intersection")
        bounds.append((lower, upper))
    return bounds


def _candidate_wraps(matrix, offset, periods, asu_bounds=None):
    """Integer lattice shifts ``k`` for which ``branch - k`` can reach the ASU.

    Along each axis the branch covers ``[lo, hi]`` over one full parameter
    period and the ASU covers ``[asu_lo, asu_hi]``; the shifted branch can
    intersect the ASU only for ``ceil(lo - asu_hi) <= k <= floor(hi - asu_lo)``.
    The range is derived from the ASU itself because ASUs are not confined to
    the unit cell (cctbx ASUs reach coordinate 2 and go below -1/2).
    """
    if asu_bounds is None:
        asu_bounds = [(None, None)] * 3
    ranges = []
    for row, const, (asu_lo, asu_hi) in zip(matrix, offset, asu_bounds):
        lo = const + sum(min(c, 0) * period for c, period in zip(row, periods))
        hi = const + sum(max(c, 0) * period for c, period in zip(row, periods))
        asu_lo = _UNBOUNDED_ASU_WINDOW[0] if asu_lo is None else asu_lo
        asu_hi = _UNBOUNDED_ASU_WINDOW[1] if asu_hi is None else asu_hi
        ranges.append(range(math.ceil(lo - asu_hi), math.floor(hi - asu_lo) + 1))
    return product(*ranges)


def _feasible(inequalities, periods):
    """Exact Fourier–Motzkin feasibility for at most three orbit parameters.

    Each row is (coefficients, upper bound, strict). Strictness survives
    elimination, so a face cannot satisfy an open half-space by LP tolerance.
    ``periods`` bounds each parameter to one full period ``[0, period]``; an
    integer is shorthand for that many unit-period parameters.
    """
    if isinstance(periods, int):
        periods = [Fraction(1)] * periods
    n_params = len(periods)
    rows = list(inequalities)
    for axis, period in enumerate(periods):
        unit = tuple(Fraction(int(i == axis)) for i in range(n_params))
        rows.extend(((unit, Fraction(period), False), (tuple(-v for v in unit), Fraction(0), False)))
    remaining = n_params
    while True:
        reduced = {}
        for coeffs, bound, strict in rows:
            scale = next((abs(v) for v in coeffs if v), None)
            if scale is None:
                if bound < 0 or (bound == 0 and strict):
                    return False
                continue
            key = tuple(v / scale for v in coeffs)
            value = (bound / scale, strict)
            previous = reduced.get(key)
            if previous is None or value[0] < previous[0] or (value[0] == previous[0] and strict):
                reduced[key] = value
        rows = [(key, value[0], value[1]) for key, value in reduced.items()]
        if not rows:
            return True
        axis = min(
            range(remaining), key=lambda i: sum(c[i] > 0 for c, _, _ in rows) * sum(c[i] < 0 for c, _, _ in rows)
        )
        positive = [r for r in rows if r[0][axis] > 0]
        negative = [r for r in rows if r[0][axis] < 0]
        next_rows = [(c[:axis] + c[axis + 1 :], b, strict) for c, b, strict in rows if c[axis] == 0]
        for pc, pb, ps in positive:
            for nc, nb, ns in negative:
                coeffs = tuple(pc[i] / pc[axis] - nc[i] / nc[axis] for i in range(remaining) if i != axis)
                next_rows.append((coeffs, pb / pc[axis] - nb / nc[axis], ps or ns))
        rows = next_rows
        remaining -= 1


def _add_inequality(state, alpha, beta, sense, periods):
    if state is None:
        return None
    if sense in ("ge", "gt"):
        row, bound = tuple(-a for a in alpha), beta
    else:
        row, bound = tuple(alpha), -beta
    # A cut varying along the branch must admit an open set of parameters.
    # A cut containing the whole branch retains its original boundary rule.
    out = state + [(row, bound, sense in ("gt", "lt") or any(alpha))]
    return out if _feasible(out, periods) else None


def _branch_states(expr, desired_truth, state, matrix, offset, periods):
    if state is None:
        return []
    if expr["kind"] == "expr":
        op = expr["op"]
        if op not in ("&", "|"):
            raise ValueError(f"Unsupported ASU expression operator {op!r}")
        sequential = (op == "&") == desired_truth
        left = _branch_states(expr["lhs"], desired_truth, state, matrix, offset, periods)
        if sequential:
            return [
                out
                for branch in left
                for out in _branch_states(expr["rhs"], desired_truth, branch, matrix, offset, periods)
            ]
        return left + _branch_states(expr["rhs"], desired_truth, state, matrix, offset, periods)
    if expr["kind"] != "cut":
        raise ValueError(f"Unsupported ASU expression kind {expr['kind']!r}")
    n_params = len(periods)
    normal = [Fraction(str(v)) for v in expr["normal"]]
    alpha = tuple(sum(normal[i] * matrix[i][j] for i in range(3)) for j in range(n_params))
    beta = sum(n * d for n, d in zip(normal, offset)) + Fraction(str(expr["const"]))
    condition = expr.get("condition")
    if condition is None:
        sense = ("ge" if expr["inclusive"] else "gt") if desired_truth else ("lt" if expr["inclusive"] else "le")
        out = _add_inequality(state, alpha, beta, sense, periods)
        return [out] if out is not None else []
    # The nested predicate owns only the zero plane; retain both alternatives.
    interior = _add_inequality(state, alpha, beta, "gt" if desired_truth else "lt", periods)
    boundary = _add_inequality(state, alpha, beta, "ge", periods)
    boundary = _add_inequality(boundary, alpha, beta, "le", periods)
    out = [interior] if interior is not None else []
    return out + _branch_states(condition, desired_truth, boundary, matrix, offset, periods)


def first_orbit_can_hit_asu(first_orbit: str, direct_space_asu: dict, tol: float = 1e-9) -> bool:
    """Test exact branch feasibility; ``tol`` is retained for caller compatibility.

    :return: Whether a lattice translate intersects the ASU on an open set of branch parameters.
    """
    direct_space_asu = asu_as_cctbx_recursive_data(direct_space_asu)
    matrix, offset = _first_orbit_linear_forms(first_orbit)
    periods = _parameter_periods(matrix)
    for shift in _candidate_wraps(matrix, offset, periods, _asu_axis_bounds(direct_space_asu)):
        shifted = [d - k for d, k in zip(offset, shift)]
        states: list[list] = [[]]
        for cut in direct_space_asu["cuts"]:
            states = [out for state in states for out in _branch_states(cut, True, state, matrix, shifted, periods)]
            if not states:
                break
        if states:
            return True
    return False


def first_orbit_index_hitting_asu(orbit_xyz: list[str], direct_space_asu: dict, tol: float = 1e-9) -> int | None:
    """Return the first orbit branch with a generic exact ASU intersection."""
    for idx, first_orbit in enumerate(orbit_xyz):
        if first_orbit_can_hit_asu(first_orbit, direct_space_asu, tol=tol):
            return idx
    return None
