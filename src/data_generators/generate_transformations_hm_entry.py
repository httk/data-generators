#!/usr/bin/env python3
"""Generate H-M-entry-keyed transformation datasets.

This combines the Euclidean-normalizer dataset with two affine-normalizer
coset-representative datasets (N_A(G)/G), filtered to keep practical entries:
- orthogonal affine representatives from signed-permutation linear parts;
- bounded affine representatives from small unimodular integer linear parts;
- deduplicated modulo group action (one representative per non-trivial coset),
- metric compatibility annotated per representative.
It also folds in the Hall-entry to IT-standard basis transforms used by the
std-setting lookup tables. The expensive normalizer sections are computed once
per distinct Hall symbol and then emitted once per ITB A1.4.2.7 H-M entry.

Output shape::

    {
      "data": {
        "transformations_per_hm_entry": [
          {
            "hm_entry": "<hm_entry>",
            "hall_entry": "<hall_entry>",
            "centering_translations": [ ... ],
            "centering_translations_xyz": [ ... ],
            "euclidean_normalizer": { ... },
            "hall_to_it_std_transform": { ... },
            "orthogonal_affine_normalizer": { ... },
            "affine_normalizer": { ... },
            "continuous_normalizer": { ... },
            "isomorphic_subgroups": { ... },
            "baernighausen": [ ... ]
          }
        ]
      },
      "indicies": {
        "index_hm_entry_to_transformations_per_hm_entry": { ... }
      }
    }
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import time
from fractions import Fraction
from math import gcd
from pathlib import Path

from cctbx import sgtbx  # must be imported before numpy

import numpy as np

from data_generators.affine_transformation import (
    affine_matrix,
    normalize_affine_tree,
    target_transform_groups,
    wrap_basis_transform,
    wrap_op,
)
from data_generators.hall_to_it_std_transform import (
    build_hall_to_it_std_transform,
)
from data_generators.json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    std_to_hall_from_symmetry_basics,
    write_jsonld_collections,
)

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"

_ROT_TYPE_LABELS = {
    1: "1",
    -1: "-1",
    2: "2",
    -2: "m",
    3: "3",
    -3: "-3",
    4: "4",
    -4: "-4",
    6: "6",
    -6: "-6",
}

_SYSTEM_ORDER = [
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
]

# Practical bound for non-orthogonal affine-normalizer representatives kept in
# the transformations table.  Bound 1 enumerates 6960 unimodular integer linear
# parts including the 48 signed permutations; bound 2 would be 135408.
_MAX_ABS_AFFINE_LINEAR_ENTRY = 1


def _build_signed_permutation_matrices() -> list[np.ndarray]:
    result = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            m = np.zeros((3, 3), dtype=int)
            for i, j in enumerate(perm):
                m[i, j] = signs[i]
            result.append(m)
    return result


_SIGNED_PERMS = _build_signed_permutation_matrices()


def _build_bounded_unimodular_matrices(max_abs_entry: int) -> list[np.ndarray]:
    result = []
    values = range(-max_abs_entry, max_abs_entry + 1)
    for entries in itertools.product(values, repeat=9):
        R = np.array(entries, dtype=int).reshape(3, 3)
        if abs(_det3_int(R)) == 1:
            result.append(R)
    result.sort(key=lambda R: tuple(int(v) for v in R.ravel()))
    return result


def _rot_type_str(r_type):
    return _ROT_TYPE_LABELS.get(r_type, str(r_type))


def _frac_str(num: int, den: int) -> str:
    return str(Fraction(int(num), int(den)))


def _frac_string(value: Fraction) -> str:
    return str(Fraction(value))


def _centering_offsets(sg) -> list[tuple[Fraction, Fraction, Fraction]]:
    """Return centring translations as exact vectors, keeping cctbx order."""
    offsets: list[tuple[Fraction, Fraction, Fraction]] = []
    seen = set()
    for tr in sg.ltr():
        den = tr.den()
        vec = tuple(Fraction(int(n), int(den)) % 1 for n in tr.num())
        if vec not in seen:
            seen.add(vec)
            offsets.append(vec)
    zero = (Fraction(0), Fraction(0), Fraction(0))
    if zero in seen and offsets[0] != zero:
        offsets = [zero] + [vec for vec in offsets if vec != zero]
    return offsets


def _format_vector(vec: tuple[Fraction, Fraction, Fraction]) -> list[str]:
    return [_frac_string(value) for value in vec]


def _format_vector_xyz(vec: tuple[Fraction, Fraction, Fraction]) -> str:
    return ",".join(_frac_string(value) for value in vec)


def _format_cctbx_fraction_vector(value) -> list[str]:
    return [part.strip() for part in str(value).split(",")]


def _frac_mod1(f: Fraction) -> Fraction:
    return f - Fraction(int(f)) if f >= 0 else f - Fraction(int(f) - 1)


def _lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // gcd(a, b)


def _vector_delta(
    a: tuple[Fraction, Fraction, Fraction],
    b: tuple[Fraction, Fraction, Fraction],
) -> tuple[Fraction, Fraction, Fraction]:
    return tuple((a[i] - b[i]) % 1 for i in range(3))


def _symop_linear_key(op: dict) -> tuple[tuple[Fraction, Fraction, Fraction], ...]:
    matrix = op["affine_transformation"]["matrix"]
    return tuple(tuple(Fraction(str(matrix[i][j])) for j in range(3)) for i in range(3))


def _symop_translation_vector(op: dict) -> tuple[Fraction, Fraction, Fraction]:
    vector = op["affine_transformation"]["vector"]
    return tuple(Fraction(str(vector[i])) % 1 for i in range(3))


def _factorize_symops_by_offsets(ops: list[dict], offsets: list[tuple[Fraction, Fraction, Fraction]]) -> list[dict]:
    """Return one symop representative for each class modulo centring offsets."""
    offset_set = set(offsets)
    classes: list[dict] = []

    for op in ops:
        linear = _symop_linear_key(op)
        translation = _symop_translation_vector(op)

        for group in classes:
            if linear != group["linear"]:
                continue
            if _vector_delta(translation, group["translation"]) in offset_set:
                group["ops"].append(op)
                break
        else:
            classes.append({"linear": linear, "translation": translation, "ops": [op]})

    factorized_ops = [
        min(group["ops"], key=lambda op: (_symop_translation_vector(op), op["affine_transformation"]["xyz"]))
        for group in classes
    ]
    return sorted(factorized_ops, key=lambda op: op["affine_transformation"]["xyz"])


def _symops_xyz(ops: list[dict]) -> list[str]:
    return [op["affine_transformation"]["xyz"] for op in ops]


def _frac_matvec(R: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.array([sum(Fraction(int(R[i, j])) * v[j] for j in range(3)) for i in range(3)])


def _compatible_crystal_systems(R: np.ndarray) -> list[str]:
    result = []

    if np.array_equal(R, np.eye(3, dtype=int)) or np.array_equal(R, -np.eye(3, dtype=int)):
        result.append("triclinic")

    if R[1, 0] == 0 and R[1, 2] == 0 and abs(R[1, 1]) == 1 and R[0, 1] == 0 and R[2, 1] == 0:
        sub = R[np.ix_([0, 2], [0, 2])]
        if sub[0, 1] == 0 and sub[1, 0] == 0:
            result.append("monoclinic")

    if all(R[i, j] == 0 for i in range(3) for j in range(3) if i != j):
        result.append("orthorhombic")

    if R[2, 0] == 0 and R[2, 1] == 0 and abs(R[2, 2]) == 1 and R[0, 2] == 0 and R[1, 2] == 0:
        sub = R[np.ix_([0, 1], [0, 1])]
        if np.array_equal(sub.T @ sub, np.eye(2, dtype=int)):
            result.append("tetragonal")

    if R[2, 0] == 0 and R[2, 1] == 0 and abs(R[2, 2]) == 1 and R[0, 2] == 0 and R[1, 2] == 0:
        sub = R[np.ix_([0, 1], [0, 1])].astype(float)
        g2 = np.array([[1.0, -0.5], [-0.5, 1.0]])
        if np.allclose(sub.T @ g2 @ sub, g2):
            result.append("trigonal")
            result.append("hexagonal")

    if np.array_equal(R.T @ R, np.eye(3, dtype=int)):
        result.append("cubic")

    return result


def _extract_euclidean_symop_payload(s):
    r_mx = s.r()
    r_den = int(r_mx.den())
    r_num = list(r_mx.num())
    R = [[_frac_str(r_num[3 * i + j], r_den) for j in range(3)] for i in range(3)]

    t_mx = s.t()
    t_den = int(t_mx.den())
    t_num = list(t_mx.num())
    t = [_frac_str(t_num[i], t_den) for i in range(3)]

    ri = sgtbx.rot_mx_info(r_mx)
    ti = sgtbx.translation_part_info(s)

    payload = {
        "xyz": s.as_xyz(),
        "matrix": R,
        "vector": t,
        "det": _det3_frac_str_matrix(R),
        "is_orthogonal": True,
        "rot_type": _rot_type_str(ri.type()),
        "sense": int(ri.sense()),
        "axis": [int(v) for v in ri.ev()],
        "screw_glide": _format_cctbx_fraction_vector(ti.intrinsic_part()),
        "origin_shift": _format_cctbx_fraction_vector(ti.origin_shift()),
        "operation_kind": "euclidean",
    }
    return wrap_op(payload)


def _det3_int(R: np.ndarray) -> int:
    return int(
        R[0, 0] * (R[1, 1] * R[2, 2] - R[1, 2] * R[2, 1])
        - R[0, 1] * (R[1, 0] * R[2, 2] - R[1, 2] * R[2, 0])
        + R[0, 2] * (R[1, 0] * R[2, 1] - R[1, 1] * R[2, 0])
    )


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


def _det3_frac_str_matrix(M: list[list[str]]) -> int:
    a = [[Fraction(v) for v in row] for row in M]
    det = (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )
    return int(det)


def _is_orthogonal_int(R: np.ndarray) -> bool:
    return bool(np.array_equal(R.T @ R, np.eye(3, dtype=int)))


def _max_abs_entry(R: np.ndarray) -> int:
    return int(np.max(np.abs(R)))


def _sg_ops_from_cctbx(hall_key: str) -> list[tuple[np.ndarray, np.ndarray]]:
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


def _point_group_set(ops: list[tuple[np.ndarray, np.ndarray]]) -> set[tuple[int, ...]]:
    return {tuple(R.ravel()) for R, _t in ops}


def _ops_by_rotation(
    ops: list[tuple[np.ndarray, np.ndarray]],
) -> dict[tuple[int, ...], list[np.ndarray]]:
    d: dict[tuple[int, ...], list[np.ndarray]] = {}
    for R, t in ops:
        d.setdefault(tuple(R.ravel()), []).append(t)
    return d


def _is_in_group(
    R: np.ndarray,
    t: np.ndarray,
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
) -> bool:
    ts = by_rot.get(tuple(R.ravel()))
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
    R_inv = _inverse_unimodular_int(R_cand)
    t_inv = np.array([_frac_mod1(c) for c in -_frac_matvec(R_inv, t_cand)])
    for R_g, t_g in ops:
        R_mid, t_mid = _affine_compose(R_cand, t_cand, R_g, t_g)
        R_conj, t_conj = _affine_compose(R_mid, t_mid, R_inv, t_inv)
        if not _is_in_group(R_conj, t_conj, by_rot):
            return False
    return True


def _find_all_normalizer_elements(
    ops: list[tuple[np.ndarray, np.ndarray]],
    pg_set: set[tuple[int, ...]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
    candidate_linear_parts: list[np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray]]:
    denoms = set()
    for _R, t in ops:
        for c in t:
            denoms.add(c.denominator)
    base_den = 1
    for d in denoms:
        base_den = _lcm(base_den, d)
    if base_den > 12:
        base_den = 12

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for R_cand in candidate_linear_parts:
        R_inv = _inverse_unimodular_int(R_cand)
        pg_ok = True
        for R_g, _t_g in ops:
            conj_R = R_cand @ R_g @ R_inv
            if tuple(conj_R.ravel()) not in pg_set:
                pg_ok = False
                break
        if not pg_ok:
            continue

        for a, b, c in itertools.product(range(base_den), repeat=3):
            t_cand = np.array([Fraction(a, base_den), Fraction(b, base_den), Fraction(c, base_den)])
            if _conjugation_check(R_cand, t_cand, ops, by_rot):
                out.append((R_cand.copy(), t_cand))
    return out


def _select_coset_representatives(
    normalizer_elements: list[tuple[np.ndarray, np.ndarray]],
    ops: list[tuple[np.ndarray, np.ndarray]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Select one representative per non-trivial left coset of G in N_A(G)."""

    def sig(R: np.ndarray, t: np.ndarray):
        return tuple(R.ravel()), tuple(_frac_mod1(c) for c in t)

    taken: set[tuple] = set()
    representatives: list[tuple[np.ndarray, np.ndarray]] = []

    for R_n, t_n in normalizer_elements:
        s = sig(R_n, t_n)
        if s in taken:
            continue

        if _is_in_group(R_n, t_n, by_rot):
            taken.add(s)
            continue

        representatives.append((R_n, t_n))
        for R_g, t_g in ops:
            R_prod, t_prod = _affine_compose(R_n, t_n, R_g, t_g)
            taken.add(sig(R_prod, t_prod))

    return representatives


def _xyz_str(R: np.ndarray, t: np.ndarray) -> str:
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
        parts.append(expr or "0")
    return ",".join(parts)


def _affine_sig(R: np.ndarray, t: np.ndarray) -> tuple[tuple[int, ...], tuple[Fraction, ...]]:
    return tuple(R.ravel()), tuple(_frac_mod1(c) for c in t)


def _affine_payload_from_candidates(
    *,
    ops: list[tuple[np.ndarray, np.ndarray]],
    pg_set: set[tuple[int, ...]],
    by_rot: dict[tuple[int, ...], list[np.ndarray]],
    candidate_linear_parts: list[np.ndarray],
    normalizer_kind: str,
    representation: str,
    candidate_set: str,
) -> dict:
    all_aff = _find_all_normalizer_elements(ops, pg_set, by_rot, candidate_linear_parts)

    dedup = {}
    for R, t in all_aff:
        dedup[_affine_sig(R, t)] = (R, t)
    unique_aff = list(dedup.values())
    representatives = _select_coset_representatives(unique_aff, ops, by_rot)

    aff_symops = []
    affine_linear_parts = set()
    n_coset_pre_filter = len(representatives)
    for R, t in representatives:
        t_mod = np.array([_frac_mod1(c) for c in t])
        systems = _compatible_crystal_systems(R)
        if not systems:
            continue
        det = _det3_int(R)
        P = [[str(Fraction(int(R[i, j]))) for j in range(3)] for i in range(3)]
        p = [str(c) for c in t_mod]
        affine_linear_parts.add(tuple(tuple(row) for row in P))
        aff_symops.append(
            wrap_basis_transform(
                {
                    "xyz": _xyz_str(R, t_mod),
                    "matrix": P,
                    "vector": p,
                    "det": det,
                    "is_orthogonal": _is_orthogonal_int(R),
                    "compatible_systems": sorted(systems, key=_SYSTEM_ORDER.index),
                    "operation_kind": normalizer_kind,
                }
            )
        )
    aff_symops.sort(key=lambda op: op["affine_transformation"]["xyz"])

    return {
        "normalizer_kind": normalizer_kind,
        "representation": representation,
        "candidate_set": candidate_set,
        "n_symops": len(aff_symops),
        "n_linear_parts": len(affine_linear_parts),
        "n_raw_candidates": len(all_aff),
        "n_unique_candidates": len(unique_aff),
        "n_coset_representatives": n_coset_pre_filter,
        "bounds": {
            "det_abs": 1,
            "max_abs_linear_entry": int(max(_max_abs_entry(R) for R in candidate_linear_parts)),
        },
        "symops": aff_symops,
    }


def _extract_for_hall(hall_key: str) -> tuple[dict, dict, dict, dict]:
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    centering_offsets = _centering_offsets(sgi.type().group())

    eucl_sg = sgi.type().expand_addl_generators_of_euclidean_normalizer(True, True)
    eucl_symops = [_extract_euclidean_symop_payload(s) for s in eucl_sg]
    eucl_symops.sort(key=lambda op: op["affine_transformation"]["xyz"])
    eucl_symops_mod_centering = _factorize_symops_by_offsets(eucl_symops, centering_offsets)

    ops = _sg_ops_from_cctbx(hall_key)
    pg_set = _point_group_set(ops)
    by_rot = _ops_by_rotation(ops)

    eucl_linear_parts = {tuple(tuple(row) for row in affine_matrix(op)) for op in eucl_symops}

    euclidean_payload = {
        "normalizer_kind": "euclidean",
        "n_centering_translations": int(eucl_sg.n_ltr()),
        "n_pointgroup_symops": int(eucl_sg.n_smx()),
        "n_symops": len(eucl_symops),
        "n_linear_parts": len(eucl_linear_parts),
        "symops": eucl_symops,
        "symops_mod_centering": eucl_symops_mod_centering,
        "symops_mod_centering_xyz": _symops_xyz(eucl_symops_mod_centering),
    }
    centering_payload = {
        "centering_translations": [_format_vector(vec) for vec in centering_offsets],
        "centering_translations_xyz": [_format_vector_xyz(vec) for vec in centering_offsets],
    }
    orthogonal_payload = _affine_payload_from_candidates(
        ops=ops,
        pg_set=pg_set,
        by_rot=by_rot,
        candidate_linear_parts=_SIGNED_PERMS,
        normalizer_kind="orthogonal_affine",
        representation="orthogonal_coset_representatives",
        candidate_set="signed_permutation_matrices",
    )
    affine_payload = _affine_payload_from_candidates(
        ops=ops,
        pg_set=pg_set,
        by_rot=by_rot,
        candidate_linear_parts=_BOUNDED_AFFINE_LINEAR_PARTS,
        normalizer_kind="affine",
        representation="bounded_coset_representatives",
        candidate_set="bounded_unimodular_integer_matrices",
    )
    return euclidean_payload, orthogonal_payload, affine_payload, centering_payload


def _worker_one(hall_key: str):
    return hall_key, _extract_for_hall(hall_key)


def _hm_entry_rows(sg_data: dict, hm_entry_filters: list[str]) -> list[tuple[str, str]]:
    filters = set(hm_entry_filters)
    rows: list[tuple[str, str]] = []
    for hall_key, entry in sg_data.items():
        hm_entries = [str(entry["hm_entry"]), *[str(alias) for alias in entry.get("hm_entry_aliases", [])]]
        for hm_entry in hm_entries:
            if filters and hm_entry not in filters:
                continue
            rows.append((hm_entry, hall_key))
    if filters:
        seen = {hm_entry for hm_entry, _hall_key in rows}
        missing = sorted(filters - seen)
        if missing:
            raise KeyError(f"Unknown H-M entry key(s): {missing}")
    return rows


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate Euclidean, orthogonal affine, and bounded affine "
            "normalizers for H-M entries, "
            "keyed by hm_entry."
        )
    )
    parser.add_argument(
        "--spacegroup-data",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--continuous-euclidean-normalizer",
        type=Path,
        default=_DATA_DIR / "continuous_euclidean_normalizer_hall.json.gz",
        help=("Path to continuous_euclidean_normalizer_hall.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--isomorphic-subgroups",
        type=Path,
        default=_DATA_DIR / "isomorphic_subgroups_hall.json.gz",
        help="Path to isomorphic_subgroups_hall.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--baernighausen",
        type=Path,
        default=_DATA_DIR / "baernighausen_hall.json.gz",
        help="Path to baernighausen_hall.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(f"Output path (default: {_DATA_DIR / 'transformations_hm_entry.json.gz'}, " "or .json with --pretty)"),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--hm-entry",
        action="append",
        default=[],
        help="Optional H-M entry filter (repeatable).",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    print(f"Loading {args.spacegroup_data} ...", flush=True)
    sg_data = load_symmetry_basics(args.spacegroup_data)
    std_to_hall = std_to_hall_from_symmetry_basics(sg_data)
    hall_to_it_std_transform = build_hall_to_it_std_transform(sg_data, std_to_hall)
    print(f"Loading {args.continuous_euclidean_normalizer} ...", flush=True)
    continuous_data = load_json(args.continuous_euclidean_normalizer)
    print(f"Loading {args.isomorphic_subgroups} ...", flush=True)
    isomorphic_subgroups_data = load_json(args.isomorphic_subgroups)
    print(f"Loading {args.baernighausen} ...", flush=True)
    baernighausen_data = load_json(args.baernighausen)
    hm_rows = _hm_entry_rows(sg_data, args.hm_entry)
    hall_keys = list(dict.fromkeys(hall_key for _hm_entry, hall_key in hm_rows))

    total = len(hall_keys)
    workers = max(1, int(args.workers))
    print(
        f"Computing normalizers for {total} distinct Hall entries used by "
        f"{len(hm_rows)} H-M entries using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    euclidean_output = {}
    orthogonal_affine_output = {}
    affine_output = {}
    centering_output = {}
    if workers == 1:
        iterator = map(_worker_one, hall_keys)
        pool = None
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap_unordered(_worker_one, hall_keys)

    try:
        for done, (hall_key, payload) in enumerate(iterator, 1):
            euclidean_payload, orthogonal_payload, affine_payload, centering_payload = payload
            euclidean_output[hall_key] = euclidean_payload
            orthogonal_affine_output[hall_key] = orthogonal_payload
            affine_output[hall_key] = affine_payload
            centering_output[hall_key] = centering_payload
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            n_e = euclidean_payload["n_symops"]
            n_o = orthogonal_payload["n_symops"]
            n_a = affine_payload["n_symops"]
            print(
                f"  [{done:3d}/{total}] {hall_key:<28s} "
                f"E={n_e:4d} OA={n_o:4d} A={n_a:4d} "
                f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    transformations_per_hm_entry = []
    for hm_entry, hk in hm_rows:
        continuous_entry = continuous_data[hk]
        transformations_per_hm_entry.append(
            {
                "hm_entry": hm_entry,
                "hall_entry": hk,
                "centering_translations": centering_output[hk]["centering_translations"],
                "centering_translations_xyz": centering_output[hk]["centering_translations_xyz"],
                "euclidean_normalizer": euclidean_output[hk],
                "hall_to_it_std_transform": hall_to_it_std_transform[hk],
                "orthogonal_affine_normalizer": orthogonal_affine_output[hk],
                "affine_normalizer": affine_output[hk],
                "continuous_normalizer": continuous_entry["continuous_euclidean_normalizer"],
                "isomorphic_subgroups": normalize_affine_tree(isomorphic_subgroups_data[hk]),
                "baernighausen": target_transform_groups(
                    baernighausen_data.get(hk, {}),
                    "target_hall_entry",
                ),
            }
        )

    index_hm_entry_to_transformations_per_hm_entry = {
        row["hm_entry"]: index for index, row in enumerate(transformations_per_hm_entry)
    }

    out_path = resolve_output_path(args.output, str(_DATA_DIR / "transformations_hm_entry"), args.pretty)
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_collections(
        out_path,
        {
            "transformations_per_hm_entry": transformations_per_hm_entry,
            "index_hm_entry_to_transformations_per_hm_entry": (index_hm_entry_to_transformations_per_hm_entry),
        },
        pretty=args.pretty,
        ensure_ascii=False,
    )
    print(f"Done in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
