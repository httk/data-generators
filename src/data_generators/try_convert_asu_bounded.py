#!/usr/bin/env python3
"""Experimental converter for bounded, non-recursive ASU descriptions.

This script is intentionally not wired into the public data build.  It tests the
hypothesis that every cctbx direct-space ASU can be represented as a bounded
top-level conjunction of half-spaces plus lower-dimensional boundary ownership
rules.  The converter stops as soon as it finds evidence that the cctbx
recursive predicate cannot be represented by that model.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any, cast

from cctbx import sgtbx

from boost_adaptbx.boost import rational

TOL = 0.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_json(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _spacegroup_rows(path: Path) -> list[dict[str, Any]]:
    payload = _load_json(path)
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        rows = payload["data"].get("spacegroups")
        if isinstance(rows, list):
            return rows
    raise ValueError(f"Could not locate data.spacegroups list in {path}")


def _frac_string(value: Any) -> str:
    frac = value if isinstance(value, Fraction) else Fraction(str(value))
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _q(value: Any) -> Fraction:
    return Fraction(str(value))


def _serialize_asu_expr(expr: Any) -> dict[str, Any] | None:
    if expr is None:
        return None

    if hasattr(expr, "lhs") and hasattr(expr, "rhs") and hasattr(expr, "op"):
        op = str(expr.op)
        if op not in {"&", "|"}:
            raise ValueError(f"Unsupported cctbx ASU expression operator: {op!r}")
        return {
            "kind": "expr",
            "ascii": str(expr),
            "xyz": expr.as_xyz(),
            "op": op,
            "lhs": _serialize_asu_expr(expr.lhs),
            "rhs": _serialize_asu_expr(expr.rhs),
        }

    return _serialize_asu_cut(expr)


def _serialize_asu_cut(cut: Any) -> dict[str, Any]:
    return {
        "kind": "cut",
        "ascii": str(cut),
        "xyz": cut.as_xyz(),
        "inclusive": bool(cut.inclusive),
        "base_symbol": cut.base_symbol(),
        "normal": [_frac_string(value) for value in cut.n],
        "const": _frac_string(cut.c),
        "condition": _serialize_asu_expr(cut.cut_expr),
    }


def _extract_asu_from_cctbx(hall: str) -> tuple[dict[str, Any], Any, Any]:
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall}")
    asu = sgi.direct_space_asu()
    shape_only = asu.shape_only()
    return (
        {
            "cuts": [_serialize_asu_cut(cut) for cut in asu.cuts],
            "shape_only_cuts": [_serialize_asu_cut(cut) for cut in shape_only.cuts],
        },
        asu,
        shape_only,
    )


def _eval_recursive(expr: dict[str, Any] | None, coord: tuple[Fraction, Fraction, Fraction]) -> bool:
    if expr is None:
        return True

    kind = expr["kind"]
    if kind == "expr":
        lhs = _eval_recursive(expr["lhs"], coord)
        rhs = _eval_recursive(expr["rhs"], coord)
        if expr["op"] == "&":
            return lhs and rhs
        if expr["op"] == "|":
            return lhs or rhs
        raise ValueError(f"Unsupported ASU operator in serialized data: {expr['op']!r}")

    if kind != "cut":
        raise ValueError(f"Unsupported ASU expression kind: {kind!r}")

    # Match cctbx.sgtbx.direct_space_asu.cut_plane.cut.is_inside():
    # a nested expression is evaluated only on the zero set of the parent cut.
    value = _plane_value(expr, coord)
    if value < -TOL:
        return False
    if value > TOL:
        return True
    if expr["condition"] is None:
        return bool(expr["inclusive"])
    return _eval_recursive(expr["condition"], coord)


def _eval_recursive_asu(asu: dict[str, Any], coord: tuple[Fraction, Fraction, Fraction]) -> bool:
    return all(_eval_recursive(cut, coord) for cut in asu["cuts"])


def _plane_key(cut: dict[str, Any]) -> tuple[tuple[str, str, str], str]:
    normal = tuple(str(value) for value in cut["normal"])
    if len(normal) != 3:
        raise ValueError(f"Expected 3-vector normal, got {normal!r}")
    return normal, str(cut["const"])


def _plane_value(cut: dict[str, Any], coord: tuple[Fraction, Fraction, Fraction]) -> Fraction:
    normal = cut.get("_normal_frac")
    if normal is None:
        normal = [_q(value) for value in cut["normal"]]
        cut["_normal_frac"] = normal
    const = cut.get("_const_frac")
    if const is None:
        const = _q(cut["const"])
        cut["_const_frac"] = const
    return sum(value * x for value, x in zip(normal, coord)) + const


def _eval_bounded_volume(asu: dict[str, Any], coord: tuple[Fraction, Fraction, Fraction]) -> bool:
    # This is the interior/volume part of the proposed representation:
    # shape_only_cuts become a top-level conjunction of half-spaces.  Boundary
    # rules are irrelevant away from zero-valued planes.
    return all(_plane_value(cut, coord) >= -TOL for cut in asu["shape_only_cuts"])


def _away_from_volume_boundaries(asu: dict[str, Any], coord: tuple[Fraction, Fraction, Fraction]) -> bool:
    return all(abs(_plane_value(cut, coord)) > TOL for cut in asu["shape_only_cuts"])


def _validate_basic_cctbx_shape(asu: dict[str, Any]) -> None:
    for field in ("cuts", "shape_only_cuts"):
        for cut in asu[field]:
            if cut["kind"] != "cut":
                raise ValueError(f"Top-level {field} item is not a cut: {cut!r}")
            _plane_key(cut)
            if field == "shape_only_cuts":
                if cut["condition"] is not None:
                    raise ValueError(f"shape_only cut unexpectedly has condition: {cut!r}")
                if not cut["inclusive"]:
                    raise ValueError(f"shape_only cut unexpectedly is exclusive: {cut!r}")


_UNIT_VALUES = (
    Fraction(0),
    Fraction(1, 8),
    Fraction(1, 4),
    Fraction(1, 3),
    Fraction(3, 8),
    Fraction(1, 2),
    Fraction(5, 8),
    Fraction(2, 3),
    Fraction(3, 4),
    Fraction(7, 8),
)


def _candidate_points(cctbx_asu: Any = None) -> list[tuple[Fraction, Fraction, Fraction]]:
    """Deterministic rational grid covering the ASU's own bounding box.

    Common boundary coordinates are included so the face/edge/vertex rule
    tables are exercised, not just the open volume.  cctbx ASUs are not
    confined to the unit cell (coordinates run from below -1/2 up to 2), so the
    grid is laid over the integer-rounded bounding box of the ASU vertices.
    Without an ASU the unit cube is used.
    """
    axes = []
    for axis in range(3):
        low, high = 0, 1
        if cctbx_asu is not None:
            coordinates = [Fraction(v[axis].numerator(), v[axis].denominator()) for v in cctbx_asu.shape_vertices()]
            low, high = math.floor(min(coordinates)), math.ceil(max(coordinates))
        axes.append([Fraction(k) + v for k in range(low, high) for v in _UNIT_VALUES] + [Fraction(high)])
    return cast(list[tuple[Fraction, Fraction, Fraction]], list(product(*axes)))


def _build_partial_bounded_candidate(asu: dict[str, Any]) -> dict[str, Any]:
    """Build a bounded, non-recursive rule-table ASU candidate."""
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
                "label": cut.get("base_symbol") or cut.get("ascii") or plane_id,
                "normal": list(key[0]),
                "const": key[1],
                "_normal_frac": [_q(value) for value in key[0]],
                "_const_frac": _q(key[1]),
            }
        return planes[key]["id"]

    def next_rule_id(level: str) -> str:
        if level == "face":
            return f"face_{len(face_rules)}"
        if level == "edge":
            return f"edge_{len(edge_rules)}"
        if level == "vertex":
            return f"vertex_{len(vertex_rules)}"
        raise ValueError(f"Unknown rule level: {level!r}")

    def append_rule(level: str, dnf: list[list[dict[str, Any]]]) -> str:
        rule_id = next_rule_id(level)
        table = {
            "face": face_rules,
            "edge": edge_rules,
            "vertex": vertex_rules,
        }[level]
        table.append({"id": rule_id, "dnf": dnf})
        return rule_id

    def on_zero_for_cut(cut: dict[str, Any], current_level: str) -> dict[str, Any]:
        condition = cut.get("condition")
        if condition is None:
            return {"action": "include" if cut["inclusive"] else "exclude"}
        next_level = {
            "volume": "face",
            "face": "edge",
            "edge": "vertex",
        }.get(current_level)
        if next_level is None:
            raise ValueError("Nested cctbx ASU condition goes deeper than vertex rules: " f"{cut['ascii']!r}")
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

    full_by_key = {_plane_key(cut): cut for cut in asu["cuts"]}

    volume_cuts = [
        {
            "id": f"v{i}",
            "plane_id": add_plane(cut),
            "when_positive": "include",
            "when_negative": "exclude",
            "when_zero": on_zero_for_cut(full_by_key[_plane_key(cut)], "volume"),
        }
        for i, cut in enumerate(asu["shape_only_cuts"])
    ]
    candidate: dict[str, Any] = {
        "planes": list(planes.values()),
        "volume_cuts": volume_cuts,
        "face_rules": face_rules,
        "edge_rules": edge_rules,
        "vertex_rules": vertex_rules,
    }
    candidate["_planes_by_id"] = {plane["id"]: plane for plane in candidate["planes"]}
    candidate["_rules_by_level"] = {
        "face": {rule["id"]: rule for rule in face_rules},
        "edge": {rule["id"]: rule for rule in edge_rules},
        "vertex": {rule["id"]: rule for rule in vertex_rules},
    }
    return candidate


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


def _plane_by_id(candidate: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cached = candidate.get("_planes_by_id")
    if cached is None:
        cached = {plane["id"]: plane for plane in candidate["planes"]}
        candidate["_planes_by_id"] = cached
    return cached


def _rules_by_id(candidate: dict[str, Any], level: str) -> dict[str, dict[str, Any]]:
    cached = candidate.get("_rules_by_level")
    if cached is None:
        cached = {}
        candidate["_rules_by_level"] = cached
    if level not in cached:
        cached[level] = {rule["id"]: rule for rule in candidate[f"{level}_rules"]}
    return cached[level]


def _value_for_plane(plane: dict[str, Any], coord: tuple[Fraction, Fraction, Fraction]) -> Fraction:
    normal = plane.get("_normal_frac")
    if normal is None:
        normal = [_q(value) for value in plane["normal"]]
        plane["_normal_frac"] = normal
    const = plane.get("_const_frac")
    if const is None:
        const = _q(plane["const"])
        plane["_const_frac"] = const
    return sum(value * x for value, x in zip(normal, coord)) + const


def _eval_rule(
    candidate: dict[str, Any],
    rule_id: str,
    level: str,
    coord: tuple[Fraction, Fraction, Fraction],
) -> bool:
    rule = _rules_by_id(candidate, level)[rule_id]
    return any(all(_eval_term(candidate, term, level, coord) for term in conjunction) for conjunction in rule["dnf"])


def _eval_zero_action(
    candidate: dict[str, Any],
    action: dict[str, Any],
    current_level: str,
    coord: tuple[Fraction, Fraction, Fraction],
) -> bool:
    kind = action["action"]
    if kind == "include":
        return True
    if kind == "exclude":
        return False
    expected = {
        "face": "evaluate_edge_rule",
        "edge": "evaluate_vertex_rule",
        "volume": "evaluate_face_rule",
    }[current_level]
    if kind != expected:
        raise ValueError(f"Unexpected zero action {kind!r} at {current_level} level")
    next_level = {
        "volume": "face",
        "face": "edge",
        "edge": "vertex",
    }[current_level]
    return _eval_rule(candidate, action["rule_id"], next_level, coord)


def _eval_term(
    candidate: dict[str, Any],
    term: dict[str, Any],
    level: str,
    coord: tuple[Fraction, Fraction, Fraction],
) -> bool:
    value = _value_for_plane(_plane_by_id(candidate)[term["plane_id"]], coord)
    if value < 0:
        return False
    if value > 0:
        return True
    return _eval_zero_action(candidate, term["on_zero"], level, coord)


def _eval_bounded_candidate(
    candidate: dict[str, Any],
    coord: tuple[Fraction, Fraction, Fraction],
) -> bool:
    planes = _plane_by_id(candidate)
    for cut in candidate["volume_cuts"]:
        value = _value_for_plane(planes[cut["plane_id"]], coord)
        if value < 0:
            return False
        if value > 0:
            continue
        if not _eval_zero_action(candidate, cut["when_zero"], "volume", coord):
            return False
    return True


def try_convert(row: dict[str, Any], points: list[tuple[Fraction, Fraction, Fraction]] | None = None) -> dict[str, Any]:
    """Convert one ASU and check the result point by point.

    ``points`` defaults to a grid over the bounding box of this ASU.  Each
    point is evaluated three ways: by cctbx itself (``is_inside`` on exact
    rationals), by this module's reading of the serialized recursive cuts, and
    by the bounded rule-table candidate.  All three must agree.
    """
    hall = row["hall"]
    asu, cctbx_asu, _cctbx_shape_only = _extract_asu_from_cctbx(hall)
    _validate_basic_cctbx_shape(asu)
    candidate = _build_partial_bounded_candidate(asu)
    if points is None:
        points = _candidate_points(cctbx_asu)

    for point in points:
        recursive = _eval_recursive_asu(asu, point)
        # Exact rationals: float evaluation misjudges boundary points of some ASUs.
        reference = bool(cctbx_asu.is_inside(tuple(rational.int(v.numerator, v.denominator) for v in point)))
        if recursive != reference:
            raise ValueError(
                "serialized recursive cuts disagree with cctbx is_inside. "
                f"hall_entry={row.get('hall_entry')!r}, hall={hall!r}, "
                f"point={[str(x) for x in point]}, cctbx={reference}, serialized={recursive}"
            )
        bounded_volume_anywhere = _eval_bounded_volume(asu, point)
        bounded = _eval_bounded_candidate(candidate, point)

        if recursive and not bounded_volume_anywhere:
            raise ValueError(
                "cctbx invariant violated: full ASU accepted a point outside "
                "the shape-only volume. "
                f"hall_entry={row.get('hall_entry')!r}, hall={hall!r}, "
                f"point={[float(x) for x in point]}"
            )

        if recursive != bounded:
            raise ValueError(
                "bounded rule-table candidate disagrees with corrected cctbx semantics. "
                f"hall_entry={row.get('hall_entry')!r}, hall={hall!r}, "
                f"point={[str(x) for x in point]}, "
                f"cctbx_recursive={recursive}, bounded={bounded}, "
                f"cctbx_cuts={[cut['ascii'] for cut in asu['cuts']]}, "
                f"candidate={candidate}"
            )

        if not _away_from_volume_boundaries(asu, point):
            continue
        bounded_volume = _eval_bounded_volume(asu, point)
        if recursive != bounded_volume:
            raise ValueError(
                "bounded volume mismatch away from boundaries; "
                "face/edge/vertex rules cannot repair this. "
                f"hall_entry={row.get('hall_entry')!r}, hall={hall!r}, "
                f"point={[float(x) for x in point]}, "
                f"cctbx_recursive={recursive}, bounded_volume={bounded_volume}, "
                f"cctbx_cuts={[cut['ascii'] for cut in asu['cuts']]}, "
                f"shape_only_cuts={[cut['ascii'] for cut in asu['shape_only_cuts']]}"
            )

    return candidate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=_repo_root() / "data" / "symmetry_basics.json.gz",
        help="Generated symmetry_basics.json.gz used to enumerate Hall settings.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Collect all failures instead of stopping at the first one.",
    )
    args = parser.parse_args()

    rows = _spacegroup_rows(args.symmetry_basics)
    failures: list[str] = []
    converted = 0

    for index, row in enumerate(rows):
        if index and index % 50 == 0:
            print(f"checked {index}/{len(rows)} ASUs", file=sys.stderr, flush=True)
        try:
            try_convert(row)
        except Exception as exc:
            message = f"[row {index} n:c={row.get('setting_it_nc')} hall_entry={row.get('hall_entry')}] {exc}"
            if not args.keep_going:
                raise SystemExit(message) from exc
            failures.append(message)
            continue
        converted += 1

    if failures:
        print(f"Converted {converted}/{len(rows)} settings; failures: {len(failures)}")
        for failure in failures[:20]:
            print(failure)
        if len(failures) > 20:
            print(f"... {len(failures) - 20} more failures")
        return 1

    print(f"All {converted} cctbx ASU definitions fit the bounded-stratified hypothesis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
