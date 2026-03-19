#!/usr/bin/env python3
"""Generate one Hall-setting transform to the ITA reference Hall setting.

This writes a Hall-keyed table with one exact change-of-basis transform per
stored Hall entry:

    {
      "<from_hall_entry>": {
        "ita_number": <int>,
        "to_hall_entry": "<reference_hall_entry>",
        "to_hall_symbol": "<reference Hall symbol with spaces>",
        "index": 1,
        "transformation_matrix": [["<frac>", ...], ...],
        "origin_shift": ["<frac>", ...]
      }
    }

The matrix/shift convention matches the Bärnighausen generators:

    x_from_hall = P * x_to_ref_hall + p

For same-space-group ITA tables the chosen representative is the trivial
identity transform in the ITA reference setting.  Transporting that identity
through the exact Hall-setting change-of-basis machinery in
``barnighausen_hall.py`` therefore yields the same highest-priority transform
that ``barnighausen_step_hall(from_hall, ref_hall)`` would expose, without
rerunning the full subgroup search for every Hall entry.
"""

from __future__ import annotations

import argparse
import functools
import sys
from fractions import Fraction
from pathlib import Path


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
sys.path.insert(0, str(_ROOT))

import generators.barnighausen_hall as _bnh_mod
from generators.barnighausen_hall import _resolve_hall_key, _transform_P, _transform_p
from json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    write_jsonld_entries,
)


# Reuse the same exact Hall change-of-basis extraction as the Hall
# Bärnighausen wrapper, but cache it here since this generator calls it for all
# Hall entries in the database.
_bnh_mod._cb_op_matrices = functools.lru_cache(maxsize=None)(_bnh_mod._cb_op_matrices)


def _convert(obj):
    if isinstance(obj, Fraction):
        return str(obj)
    if isinstance(obj, dict):
        return {key: _convert(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_convert(value) for value in obj]
    return obj


def _identity_matrix():
    return [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
    ]


def _zero_shift():
    return [Fraction(0), Fraction(0), Fraction(0)]


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Hall-entry -> ITA reference-Hall transforms."
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=Path("symmetry_basics.json.gz"),
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--ita-to-hall",
        type=Path,
        default=Path("ita_to_hall_entry.json.gz"),
        help="Path to ita_to_hall_entry.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path (default: hall_to_ita_standard_transform.json.gz, "
            "or .json with --pretty)"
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

    symmetry_basics = load_symmetry_basics(args.symmetry_basics)
    ita_to_hall = load_json(args.ita_to_hall)

    # Share the already-loaded symmetry_basics object with barnighausen_hall so
    # its Hall-resolution helpers use the same in-memory data.
    _bnh_mod._SG_DATA = symmetry_basics

    identity = _identity_matrix()
    zero = _zero_shift()
    output = {}

    for from_hall_key, payload in symmetry_basics.items():
        ita_number = int(payload["it_number"])
        to_hall_key = ita_to_hall[str(ita_number)]
        _from_ita, from_hall_symbol = _resolve_hall_key(from_hall_key)
        _to_ita, to_hall_symbol = _resolve_hall_key(to_hall_key)

        T_G, t_G, T_G_inv, _t_G_inv = _bnh_mod._cb_op_matrices(from_hall_symbol)
        T_H, t_H, _T_H_inv, _t_H_inv = _bnh_mod._cb_op_matrices(to_hall_symbol)

        transform = {
            "ita_number": ita_number,
            "to_hall_entry": to_hall_key,
            "to_hall_symbol": to_hall_symbol,
            "index": 1,
            "transformation_matrix": _transform_P(identity, T_G_inv, T_H),
            "origin_shift": _transform_p(zero, T_G_inv, t_G, identity, t_H),
        }
        output[from_hall_key] = _convert(transform)

    out_path = resolve_output_path(
        args.output,
        "hall_to_ita_standard_transform",
        args.pretty,
    )
    write_jsonld_entries(out_path, output, pretty=args.pretty, ensure_ascii=False)
    print(f"Wrote {out_path} ({len(output)} Hall-entry transforms)")


if __name__ == "__main__":
    main()
