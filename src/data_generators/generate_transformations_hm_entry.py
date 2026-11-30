"""Generate H-M-entry-keyed transformation datasets.

This combines the Euclidean-normalizer dataset with two affine-normalizer
coset-representative datasets (N_A(G)/G), filtered to keep practical entries:
- orthogonal affine representatives from signed-permutation linear parts;
- bounded affine representatives from small unimodular integer linear parts;
- deduplicated modulo group action (one representative per non-trivial coset),
- metric compatibility annotated per representative.
It also folds in the Hall-entry to IT-standard basis transforms used by the
std-setting lookup tables. The canonical affine sections are read from affine_normalizer_cosets;
finite Euclidean normalizers are computed once per distinct Hall symbol and then emitted once per ITB A1.4.2.7 H-M entry.

Output shape::

    {
      "data": {
        "transformations_per_hm_entry": [
          {
            "hm_entry": "<hm_entry>",
            "hall_entry": "<hall_entry>",
            "centering_translations": [ ... ],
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

# cctbx must be imported before numpy; this intentional order conflicts with isort.
# ruff: noqa: I001
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from cctbx import sgtbx  # must be imported before numpy

from data_generators.affine_transformation import (
    affine_matrix,
    normalize_affine_tree,
    target_transform_groups,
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
from data_generators.symmetry_helpers import centering_offsets as _centering_offsets
from data_generators.symmetry_helpers import rot_type_str as _rot_type_str

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"


def _frac_str(num: int, den: int) -> str:
    return str(Fraction(int(num), int(den)))


def _frac_string(value: Fraction) -> str:
    return str(Fraction(value))


def _format_vector(vec: tuple[Fraction, ...]) -> list[str]:
    return [_frac_string(value) for value in vec]


def _format_cctbx_fraction_vector(value) -> list[str]:
    return [part.strip() for part in str(value).split(",")]


def _vector_delta(
    a: tuple[Fraction, ...],
    b: tuple[Fraction, ...],
) -> tuple[Fraction, ...]:
    return tuple((a[i] - b[i]) % 1 for i in range(3))


def _symop_linear_key(op: dict) -> tuple[tuple[Fraction, ...], ...]:
    matrix = op["affine_transformation"]["matrix"]
    return tuple(tuple(Fraction(str(matrix[i][j])) for j in range(3)) for i in range(3))


def _symop_translation_vector(op: dict) -> tuple[Fraction, ...]:
    vector = op["affine_transformation"]["vector"]
    return tuple(Fraction(str(vector[i])) % 1 for i in range(3))


def _factorize_symops_by_offsets(ops: list[dict], offsets: Sequence[tuple[Fraction, ...]]) -> list[dict]:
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


def _det3_frac_str_matrix(M: list[list[str]]) -> int:
    a = [[Fraction(v) for v in row] for row in M]
    det = (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )
    return int(det)


def _composed_affine_payload(cosets, key, kind):
    """Expose the canonical cosets without independently recomputing them.

    ``n_symops`` counts the listed representatives.  ``n_coset_representatives``
    keeps its schema meaning, the number of cosets found by the bounded search
    *before* the metric-compatibility filter; the same number is repeated under
    the explicit name ``n_coset_representatives_before_metric_filter``.
    """
    symops = [{**op, "operation_kind": kind} for op in cosets[key]]
    candidates = cosets["candidate_sets"][key]
    before_filter = candidates["n_coset_representatives_before_metric_filter"]
    payload = {
        "normalizer_kind": kind,
        "representation": (
            "orthogonal_coset_representatives" if kind == "orthogonal_affine" else "coset_representatives"
        ),
        "candidate_set": candidates["candidate_set"],
        "n_symops": len(symops),
        "n_linear_parts": len({tuple(tuple(row) for row in affine_matrix(op)) for op in symops}),
        "n_raw_candidates": candidates["n_raw_candidates"],
        "n_coset_representatives": before_filter,
        "n_coset_representatives_before_metric_filter": before_filter,
        "bounds": candidates.get("bounds", {"det_abs": 1, "max_abs_linear_entry": 1}),
        "symops": symops,
    }
    for optional in ("search_hall_entry", "metric_filter"):
        if optional in candidates:
            payload[optional] = candidates[optional]
    return payload


def _extract_for_hall(hall_key: str, cosets: dict) -> tuple[dict, dict, dict, dict]:
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    centering_offsets = _centering_offsets(sgi.type().group())

    eucl_sg = sgi.type().expand_addl_generators_of_euclidean_normalizer(True, True)
    eucl_symops = [_extract_euclidean_symop_payload(s) for s in eucl_sg]
    eucl_symops.sort(key=lambda op: op["affine_transformation"]["xyz"])
    eucl_symops_mod_centering = _factorize_symops_by_offsets(eucl_symops, centering_offsets)

    eucl_linear_parts = {tuple(tuple(row) for row in affine_matrix(op)) for op in eucl_symops}

    euclidean_payload = {
        "normalizer_kind": "euclidean",
        "n_centering_translations": int(eucl_sg.n_ltr()),
        "n_pointgroup_symops": eucl_sg.order_z() // eucl_sg.n_ltr(),
        "n_symops": len(eucl_symops),
        "n_linear_parts": len(eucl_linear_parts),
        "symops": eucl_symops,
        "symops_mod_centering": eucl_symops_mod_centering,
    }
    centering_payload = {
        "centering_translations": [_format_vector(vec) for vec in centering_offsets],
    }
    orthogonal_payload = _composed_affine_payload(cosets, "orthogonal_affine_normalizer_cosets", "orthogonal_affine")
    affine_payload = _composed_affine_payload(cosets, "affine_normalizer_cosets", "affine")
    return euclidean_payload, orthogonal_payload, affine_payload, centering_payload


def _worker_one(task):
    hall_key, cosets = task
    return hall_key, _extract_for_hall(hall_key, cosets)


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
        "--affine-normalizer-cosets",
        type=Path,
        default=_DATA_DIR / "affine_normalizer_cosets.json.gz",
        help="Canonical Hall-setting affine normalizer cosets.",
    )
    parser.add_argument(
        "--continuous-euclidean-normalizer",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/continuous_euclidean_normalizer_hall.json.gz",
        help=("Path to continuous_euclidean_normalizer_hall.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--isomorphic-subgroups",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/isomorphic_subgroups_hall.json.gz",
        help="Path to isomorphic_subgroups_hall.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--baernighausen",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/baernighausen_hall.json.gz",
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
    normalizers = load_json(args.affine_normalizer_cosets)
    hm_rows = _hm_entry_rows(sg_data, args.hm_entry)
    hall_keys = list(dict.fromkeys(hall_key for _hm_entry, hall_key in hm_rows))

    tasks = [(hall_key, normalizers[hall_key]) for hall_key in hall_keys]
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
        iterator = map(_worker_one, tasks)
        pool = None
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap_unordered(_worker_one, tasks)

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
        description=(
            "H-M-entry-keyed transformation records. This is a composed dataset derived from canonical setting and "
            "standard-setting data through Hall-setting transport relationships, with per-setting normalizer "
            "sections."
        ),
    )
    print(f"Done in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
