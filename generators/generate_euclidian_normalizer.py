#!/usr/bin/env python3
"""Generate full Euclidian normalizers for Hall settings.

For each Hall entry from ``symmetry_basics.json``, this script computes the
Euclidean normalizer returned by cctbx
``expand_addl_generators_of_euclidean_normalizer(True, True)`` and writes all
normalizer operations keyed by Hall entry.

Output shape
------------
{
  "<hall_entry>": {
    "euclidian_normalizer": {
      "centering_translation_vector_count": <int>,
      "pointgroup_symop_count": <int>,
      "symop_count": <int>,
      "symops": [
        {
          "xyz": "...",
          "R": [["...", "...", "..."], ...],
          "t": ["...", "...", "..."],
          "rot_type": "...",
          "sense": <int>,
          "axis": [<int>, <int>, <int>],
          "screw_glide": "...",
          "origin_shift": "..."
        },
        ...
      ]
    }
  },
  ...
}

All matrix/vector entries are exact strings (integers or fractions such as
"3/4") to preserve round-tripping.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

from cctbx import sgtbx


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
_DATA_DIR = _ROOT / "data"

sys.path.insert(0, str(_ROOT))

from json_io import load_symmetry_basics, resolve_output_path, write_jsonld_entries


_ROT_TYPE_LABELS = {
    1: "1", -1: "-1", 2: "2", -2: "m",
    3: "3", -3: "-3", 4: "4", -4: "-4",
    6: "6", -6: "-6",
}


def _rot_type_str(r_type):
    return _ROT_TYPE_LABELS.get(r_type, str(r_type))


def _frac_str(num: int, den: int) -> str:
    return str(Fraction(int(num), int(den)))


def _extract_symop_payload(s):
    """Serialize one cctbx rt_mx into exact JSON-friendly fields."""
    r_mx = s.r()
    r_den = int(r_mx.den())
    r_num = list(r_mx.num())
    R = [
        [_frac_str(r_num[3 * i + j], r_den) for j in range(3)]
        for i in range(3)
    ]

    t_mx = s.t()
    t_den = int(t_mx.den())
    t_num = list(t_mx.num())
    t = [_frac_str(t_num[i], t_den) for i in range(3)]

    ri = sgtbx.rot_mx_info(r_mx)
    ti = sgtbx.translation_part_info(s)

    return {
        "xyz": s.as_xyz(),
        "R": R,
        "t": t,
        "rot_type": _rot_type_str(ri.type()),
        "sense": int(ri.sense()),
        "axis": [int(v) for v in ri.ev()],
        "screw_glide": str(ti.intrinsic_part()),
        "origin_shift": str(ti.origin_shift()),
    }


def _extract_euclidian_normalizer_for_hall(hall_key: str):
    hall_symbol = hall_key.replace("_", " ")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_symbol}")
    eucl_sg = sgi.type().expand_addl_generators_of_euclidean_normalizer(True, True)

    # Use full group iteration (symop_count operations), not smx() representatives.
    symops = [_extract_symop_payload(s) for s in eucl_sg]
    symops.sort(key=lambda op: op["xyz"])

    return {
        "euclidian_normalizer": {
            "centering_translation_vector_count": int(eucl_sg.n_ltr()),
            "pointgroup_symop_count":             int(eucl_sg.n_smx()),
            "symop_count":                        int(eucl_sg.order_z()),
            "n_ops": len(symops),
            "symops": symops,
        }
    }


def _worker_one(hall_key: str):
    return hall_key, _extract_euclidian_normalizer_for_hall(hall_key)


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate full Euclidian normalizer operations for Hall entries, "
            "keyed by hall_entry."
        )
    )
    parser.add_argument(
        "--spacegroup-data",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help=(
            "Path to symmetry_basics.json.gz "
            "(falls back to .json if present)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for generated normalizer data "
            f"(default: {_DATA_DIR / 'euclidian_normalizer.json.gz'}, or .json with --pretty)"
        ),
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
        help=(
            "Optional Hall key filter (repeatable). If omitted, all hall keys "
            "from symmetry_basics.json are processed."
        ),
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

    if args.hall_key:
        missing = [hk for hk in args.hall_key if hk not in sg_data]
        if missing:
            raise KeyError(f"Unknown hall key(s): {missing}")
        hall_keys = list(args.hall_key)
    else:
        hall_keys = list(sg_data.keys())

    total = len(hall_keys)
    workers = max(1, int(args.workers))

    print(
        f"Computing Euclidian normalizers for {total} Hall entries using "
        f"{workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    output = {}

    if workers == 1:
        iterator = map(_worker_one, hall_keys)
        pool = None
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap_unordered(_worker_one, hall_keys)

    try:
        for done, (hall_key, payload) in enumerate(iterator, 1):
            output[hall_key] = payload
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"  [{done:3d}/{total}] {hall_key:<28s} "
                f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    ordered = {hk: output[hk] for hk in hall_keys}

    out_path = resolve_output_path(
        args.output, str(_DATA_DIR / "euclidian_normalizer"), args.pretty
    )
    print(f"Writing {out_path} ...", flush=True)
    write_jsonld_entries(out_path, ordered, pretty=args.pretty, ensure_ascii=False)

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
