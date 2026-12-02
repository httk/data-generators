#!/usr/bin/env python3
"""Transport the standard-setting isomorphic-subgroup table to every Hall setting.

No subgroup search is done here.  For every Hall symbol in
``symmetry_basics.json`` the records of ``isomorphic_subgroups_std`` for its
space-group type are conjugated with the change of basis between the Hall
setting and the standard setting (the same operator and formulas that
``baernighausen_hall`` uses, with G and H in the same setting):

    P_hall = T^-1 P_std T
    p_hall = T^-1 (p_std - t + P_std t)        (mod 1)

where ``x_std = T x_hall + t``.  The Wyckoff splitting is recomputed in the Hall
setting so that letters and representative branches are those published for
that setting.  Every transported record is verified exactly: the conjugated
group must be a subgroup of the Hall-setting group with the recorded index.

Because the table is transported, every setting of a space-group type has the
same number of records per index, in the same order, as the standard setting.
The ``is_maximal`` flag of each record is carried over, and checked: the
transported subgroup must be maximal in the Hall-setting group exactly when the
flag says so.

The output is written as exact strings (integers/Fractions) to preserve
lossless round-tripping, with the shape:

    {
      "<hall_key>": {
        "items": [
          {
            "index": <int>,
            "is_maximal": <bool>,
            "affine_transformation": {
              "matrix": [[...], [...], [...]],
              "vector": [...]
            },
            "wyckoff_splitting": {...}
          },
          ...
        ]
      },
      ...
    }
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from fractions import Fraction
from pathlib import Path

from cctbx import sgtbx

from data_generators import baernighausen as _bh
from data_generators import subgroup_embedding as _se
from data_generators.affine_transformation import (
    affine_matrix,
    affine_vector,
    wrap_basis_transform,
)
from data_generators.baernighausen_hall import (
    _cb_op_matrices,
    _transform_p,
    _transform_P,
)
from data_generators.json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    write_jsonld_entries,
)

_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
_DATA_DIR = _ROOT / "data"


# Worker globals
_G_MAX_INDEX = 9
_G_STD_ITEMS: dict[str, list[tuple[int, list, list]]] = {}


def _parse_args():
    parser = argparse.ArgumentParser(
        description=("Transport the standard-setting isomorphic subgroup transforms to every Hall setting.")
    )
    parser.add_argument(
        "--spacegroup-data",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help=("Path to symmetry_basics.json.gz " "(falls back to .json if present)"),
    )
    parser.add_argument(
        "--isomorphic-subgroups-std",
        type=Path,
        default=_ROOT / "build-data/isomorphic_subgroups_std.json.gz",
        help="Path to the standard-setting table to transport (isomorphic_subgroups_std.json.gz)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for generated isomorphic subgroup data "
            f"(default: {_ROOT / 'build-data/isomorphic_subgroups_hall.json.gz'}, or .json with --pretty)"
        ),
    )
    parser.add_argument(
        "--max-index",
        type=int,
        default=9,
        help="Largest index to transport (default: 9)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--hall-key",
        action="append",
        default=[],
        help=("Optional Hall key to process (repeatable). " "If omitted, all Hall keys are processed."),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def _worker_init(max_index: int, std_items: dict):
    global _G_MAX_INDEX, _G_STD_ITEMS
    _G_MAX_INDEX = max_index
    _G_STD_ITEMS = std_items


def _std_items_by_it(std_table) -> dict[str, list[tuple[int, list, list, bool]]]:
    """Reduce the loaded standard table to exact ``(index, P, p, is_maximal)`` tuples per IT number."""
    out = {}
    for ita, payload in std_table.items():
        items = []
        for item in payload["items"]:
            if not isinstance(item.get("is_maximal"), bool):
                raise KeyError(
                    f"IT {ita}: a standard-setting isomorphic-subgroup record lacks the boolean 'is_maximal' "
                    "(the standard table was built by an older generator; rebuild it)"
                )
            items.append(
                (
                    int(item["index"]),
                    [[Fraction(v) for v in row] for row in affine_matrix(item)],
                    [Fraction(v) for v in affine_vector(item)],
                    item["is_maximal"],
                )
            )
        out[str(ita)] = items
    return out


def _exact_str(value):
    return str(Fraction(value))


def transport_items(hall_key, std_items, max_index=None, *, setting_code=None):
    """Conjugate standard-setting ``(index, P, p, is_maximal)`` records into the Hall setting ``hall_key``.

    ``setting_code`` selects one of the ITA setting labels of ``hall_key`` when
    a Hall setting carries two labels (space group 68, origin choice 1);
    defaults to the primary label.  Maximality is invariant under the change of
    setting; the transported flag is nevertheless recomputed from the lattices
    in the Hall setting and a disagreement is an error.
    """
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    sg = sgi.type().group()
    T, t, T_inv, _t_inv = _cb_op_matrices(hall_symbol, setting_code)
    parent_group = _se.ParentGroup(sgi)
    parent = parent_group.as_subgroup

    items = []
    for index, P_std, p_std, is_maximal in std_items:
        if max_index is not None and index > max_index:
            continue
        P_hall = _transform_P(P_std, T_inv, T)
        p_hall = _transform_p(p_std, T_inv, t, P_std, t)
        subgroup = _se.conjugate_subgroup(parent, P_hall, p_hall)
        if not _se.is_subgroup(parent, subgroup) or _se.subgroup_index(parent, subgroup) != index:
            raise RuntimeError(f"{hall_key}: transported transform of index {index} is not a subgroup of that index")
        if parent_group.klassengleiche_is_maximal(subgroup) != bool(is_maximal):
            raise RuntimeError(
                f"{hall_key}: transported transform of index {index} has is_maximal={is_maximal!r}, "
                "which the lattices in this setting contradict"
            )
        splitting = _bh._wyckoff_splitting(
            sgi,
            sg,
            sgi,
            sg,
            P_hall,
            p_hall,
            g_setting_code=setting_code,
            h_setting_code=setting_code,
        )
        items.append(
            wrap_basis_transform(
                {
                    "index": index,
                    "is_maximal": bool(is_maximal),
                    "wyckoff_splitting": _convert(splitting),
                    "matrix": [[_exact_str(v) for v in row] for row in P_hall],
                    "vector": [_exact_str(v) for v in p_hall],
                }
            )
        )
    return {"items": items}


def _convert(obj):
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert(v) for v in obj]
    return obj


def _worker_one(task):
    hall_key, ita = task
    return hall_key, transport_items(hall_key, _G_STD_ITEMS[str(ita)], _G_MAX_INDEX)


def main():
    args = _parse_args()
    global _G_MAX_INDEX

    if args.max_index < 1:
        raise ValueError("--max-index must be >= 1")
    _G_MAX_INDEX = int(args.max_index)

    print(f"Loading {args.spacegroup_data} ...", flush=True)
    sg_data = load_symmetry_basics(args.spacegroup_data)

    if args.hall_key:
        missing = [hk for hk in args.hall_key if hk not in sg_data]
        if missing:
            raise KeyError(f"Unknown hall key(s): {missing}")
        hall_keys = list(args.hall_key)
    else:
        hall_keys = list(sg_data.keys())

    print(f"Loading {args.isomorphic_subgroups_std} ...", flush=True)
    std_items = _std_items_by_it(load_json(args.isomorphic_subgroups_std))
    tasks = [(hall_key, int(sg_data[hall_key]["it_number"])) for hall_key in hall_keys]
    missing_std = sorted({ita for _hall_key, ita in tasks if str(ita) not in std_items})
    if missing_std:
        raise KeyError(f"Standard-setting isomorphic subgroup table lacks IT number(s): {missing_std}")

    workers = max(1, int(args.workers))
    total = len(hall_keys)

    print(
        f"Transporting isomorphic subgroup transforms to {total} Hall settings "
        f"(max index {args.max_index}) using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    result_map = {}

    if workers == 1:
        _worker_init(args.max_index, std_items)
        iterator = map(_worker_one, tasks)
        pool = None
    else:
        pool = mp.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(args.max_index, std_items),
        )
        iterator = pool.imap_unordered(_worker_one, tasks)

    try:
        for done, (hall_key, payload) in enumerate(iterator, 1):
            result_map[hall_key] = payload
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  [{done:3d}/{total}] {hall_key:<28s} " f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    output = {hk: result_map[hk] for hk in hall_keys}

    out_path = resolve_output_path(
        args.output, str(Path(__file__).resolve().parents[2] / "build-data/isomorphic_subgroups_hall"), args.pretty
    )
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_entries(
        out_path,
        output,
        pretty=args.pretty,
        ensure_ascii=False,
        dataset_type="transformations",
    )

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
