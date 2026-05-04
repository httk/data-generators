from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from cctbx import sgtbx

from data_generators.asu import (
    bounded_asu_to_cctbx_recursive_data,
    cctbx_recursive_asu_data,
    extract_bounded_asu,
)


ROOT = Path(__file__).resolve().parents[1]


def _canonical_cctbx_expr(expr: dict[str, Any] | None) -> dict[str, Any] | None:
    if expr is None:
        return None
    if expr["kind"] == "cut":
        return {
            "kind": "cut",
            "normal": expr["normal"],
            "const": expr["const"],
            "inclusive": expr["inclusive"],
            "condition": _canonical_cctbx_expr(expr["condition"]),
        }
    return {
        "kind": "expr",
        "op": expr["op"],
        "lhs": _canonical_cctbx_expr(expr["lhs"]),
        "rhs": _canonical_cctbx_expr(expr["rhs"]),
    }


def _canonical_cctbx_asu(asu: dict[str, Any]) -> dict[str, Any]:
    return {
        "cuts": [_canonical_cctbx_expr(cut) for cut in asu["cuts"]],
        "shape_only_cuts": [_canonical_cctbx_expr(cut) for cut in asu["shape_only_cuts"]],
    }


def test_bounded_asu_reconstructs_cctbx_recursive_data_for_all_hall_settings() -> None:
    with gzip.open(ROOT / "data" / "symmetry_basics.json.gz", "rt", encoding="utf-8") as handle:
        rows = json.load(handle)["data"]["spacegroups"]

    for row in rows:
        sgi = sgtbx.space_group_info(symbol=f"Hall: {row['hall']}")
        cctbx_asu = cctbx_recursive_asu_data(sgi)
        bounded_asu = extract_bounded_asu(sgi)

        assert bounded_asu_to_cctbx_recursive_data(bounded_asu) == _canonical_cctbx_asu(cctbx_asu), row[
            "setting_it_nc"
        ]
