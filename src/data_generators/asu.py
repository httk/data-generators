"""ASU conversion helpers."""

from __future__ import annotations

from fractions import Fraction
from typing import Any


def _frac_string(value: Any) -> str:
    frac = value if isinstance(value, Fraction) else Fraction(str(value))
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _serialize_asu_expr(expr: Any) -> dict[str, Any] | None:
    if expr is None:
        return None
    if hasattr(expr, "lhs") and hasattr(expr, "rhs") and hasattr(expr, "op"):
        op = str(expr.op)
        if op not in {"&", "|"}:
            raise ValueError(f"Unsupported cctbx ASU expression operator: {op!r}")
        return {
            "kind": "expr",
            "op": op,
            "lhs": _serialize_asu_expr(expr.lhs),
            "rhs": _serialize_asu_expr(expr.rhs),
        }
    return _serialize_asu_cut(expr)


def _serialize_asu_cut(cut: Any) -> dict[str, Any]:
    return {
        "kind": "cut",
        "inclusive": bool(cut.inclusive),
        "normal": [_frac_string(value) for value in cut.n],
        "const": _frac_string(cut.c),
        "condition": _serialize_asu_expr(cut.cut_expr),
    }


def cctbx_recursive_asu_data(sgi: Any) -> dict[str, Any]:
    """Return canonical recursive cctbx ASU data for one space-group info."""
    asu = sgi.direct_space_asu()
    shape_only = asu.shape_only()
    return {
        "cuts": [_serialize_asu_cut(cut) for cut in asu.cuts],
        "shape_only_cuts": [_serialize_asu_cut(cut) for cut in shape_only.cuts],
    }


def _plane_key(cut: dict[str, Any]) -> tuple[tuple[str, str, str], str]:
    normal = tuple(str(value) for value in cut["normal"])
    if len(normal) != 3:
        raise ValueError(f"Expected 3-vector normal, got {normal!r}")
    return normal, str(cut["const"])


def bounded_asu_from_cctbx_recursive_data(recursive: dict[str, Any]) -> dict[str, Any]:
    """Build the bounded rule-table ASU representation."""
    planes: dict[tuple[tuple[str, str, str], str], dict[str, Any]] = {}
    face_rules: list[dict[str, Any]] = []
    edge_rules: list[dict[str, Any]] = []
    vertex_rules: list[dict[str, Any]] = []

    def add_plane(cut: dict[str, Any]) -> str:
        key = _plane_key(cut)
        if key not in planes:
            plane_id = f"p{len(planes)}"
            planes[key] = {
                "id": plane_id,
                "normal": list(key[0]),
                "const": key[1],
            }
        return planes[key]["id"]

    def append_rule(level: str, dnf: list[list[dict[str, Any]]]) -> str:
        table = {
            "face": face_rules,
            "edge": edge_rules,
            "vertex": vertex_rules,
        }[level]
        rule_id = f"{level}_{len(table)}"
        table.append({"id": rule_id, "dnf": dnf})
        return rule_id

    def on_zero_for_cut(cut: dict[str, Any], current_level: str) -> dict[str, Any]:
        condition = cut.get("condition")
        if condition is None:
            return {"action": "include" if cut["inclusive"] else "exclude"}
        next_level = {"volume": "face", "face": "edge", "edge": "vertex"}.get(current_level)
        if next_level is None:
            raise ValueError(
                "Nested cctbx ASU condition goes deeper than vertex rules: "
                f"{cut!r}"
            )
        rule_id = append_rule(next_level, expr_to_dnf(condition, next_level))
        return {"action": f"evaluate_{next_level}_rule", "rule_id": rule_id}

    def cut_to_term(cut: dict[str, Any], level: str) -> dict[str, Any]:
        if cut["kind"] != "cut":
            raise ValueError(f"Expected cut term, got {cut!r}")
        return {
            "plane_id": add_plane(cut),
            "on_zero": on_zero_for_cut(cut, level),
        }

    def expr_to_dnf(expr: dict[str, Any], level: str) -> list[list[dict[str, Any]]]:
        if expr["kind"] == "cut":
            return [[cut_to_term(expr, level)]]
        if expr["kind"] != "expr":
            raise ValueError(f"Unsupported ASU expression kind: {expr['kind']!r}")
        lhs = expr_to_dnf(expr["lhs"], level)
        rhs = expr_to_dnf(expr["rhs"], level)
        if expr["op"] == "|":
            return lhs + rhs
        if expr["op"] == "&":
            return [a + b for a in lhs for b in rhs]
        raise ValueError(f"Unsupported ASU expression operator: {expr['op']!r}")

    full_by_key = {_plane_key(cut): cut for cut in recursive["cuts"]}
    volume_cuts = [
        {
            "id": f"v{i}",
            "plane_id": add_plane(cut),
            "when_positive": "include",
            "when_negative": "exclude",
            "when_zero": on_zero_for_cut(full_by_key[_plane_key(cut)], "volume"),
        }
        for i, cut in enumerate(recursive["shape_only_cuts"])
    ]
    return {
        "planes": list(planes.values()),
        "volume_cuts": volume_cuts,
        "face_rules": face_rules,
        "edge_rules": edge_rules,
        "vertex_rules": vertex_rules,
    }


def extract_bounded_asu(sgi: Any) -> dict[str, Any]:
    """Extract a bounded rule-table ASU from cctbx for one space-group info."""
    return bounded_asu_from_cctbx_recursive_data(cctbx_recursive_asu_data(sgi))


def bounded_asu_to_cctbx_recursive_data(bounded: dict[str, Any]) -> dict[str, Any]:
    """Recreate canonical cctbx-style recursive ASU cut data."""
    planes = {plane["id"]: plane for plane in bounded["planes"]}
    rules = {level: {rule["id"]: rule for rule in bounded[f"{level}_rules"]} for level in ("face", "edge", "vertex")}

    def expr_from_terms(terms: list[dict[str, Any] | None], op: str) -> dict[str, Any] | None:
        out = terms[0] if terms else None
        for term in terms[1:]:
            out = {"kind": "expr", "op": op, "lhs": out, "rhs": term}
        return out

    def expr_from_rule(level: str, rule_id: str) -> dict[str, Any] | None:
        clauses = []
        for clause in rules[level][rule_id]["dnf"]:
            clauses.append(expr_from_terms([cut_from_action(t["plane_id"], t["on_zero"], level) for t in clause], "&"))
        return expr_from_terms(clauses, "|")

    def cut_from_action(plane_id: str, action: dict[str, Any], level: str) -> dict[str, Any]:
        plane = planes[plane_id]
        if action["action"] in ("include", "exclude"):
            condition = None
            inclusive = action["action"] == "include"
        else:
            next_level = {"volume": "face", "face": "edge", "edge": "vertex"}[level]
            condition = expr_from_rule(next_level, action["rule_id"])
            inclusive = True
        return {
            "kind": "cut",
            "normal": plane["normal"],
            "const": plane["const"],
            "inclusive": inclusive,
            "condition": condition,
        }

    return {
        "cuts": [cut_from_action(cut["plane_id"], cut["when_zero"], "volume") for cut in bounded["volume_cuts"]],
        "shape_only_cuts": [
            {
                "kind": "cut",
                "normal": planes[cut["plane_id"]]["normal"],
                "const": planes[cut["plane_id"]]["const"],
                "inclusive": True,
                "condition": None,
            }
            for cut in bounded["volume_cuts"]
        ],
    }


def asu_as_cctbx_recursive_data(asu: dict[str, Any]) -> dict[str, Any]:
    """Accept either bounded or legacy recursive ASU data and return recursive data."""
    if asu is None:
        raise ValueError("ASU data is null")
    if "cuts" in asu and "shape_only_cuts" in asu:
        return asu
    if "planes" in asu and "volume_cuts" in asu:
        return bounded_asu_to_cctbx_recursive_data(asu)
    raise ValueError("Unrecognized ASU representation")
