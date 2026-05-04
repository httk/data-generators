"""Build Hall-setting transforms to the IT reference Hall setting.

This module builds a Hall-keyed table with one exact change-of-basis transform per
stored Hall entry:

    {
      "<from_hall_entry>": {
        "it_number": <int>,
        "to_hall": "<reference_hall_entry>",
        "to_hall_symbol": "<reference Hall symbol with spaces>",
        "index": 1,
        "affine_transformation": {
          "matrix": [["<frac>", ...], ...],
          "vector": ["<frac>", ...]
        }
      }
    }

The matrix/shift convention matches the Bärnighausen generators:

    x_from_hall = P * x_to_ref_hall + p

For same-space-group ITA tables the chosen representative is the trivial
identity transform in the ITA reference setting.  Transporting that identity
through the exact Hall-setting change-of-basis machinery in
``baernighausen_hall.py`` therefore yields the same highest-priority transform
that ``baernighausen_step_hall(from_hall, ref_hall)`` would expose, without
rerunning the full subgroup search for every Hall entry.
"""

from __future__ import annotations

import functools
import sys
from fractions import Fraction
from pathlib import Path


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parents[1]
sys.path.insert(0, str(_GEN_DIR))
sys.path.insert(0, str(_ROOT))

import data_generators.baernighausen_hall as _bnh_mod
from data_generators.affine_transformation import wrap_basis_transform
from data_generators.baernighausen_hall import _resolve_hall_key, _transform_P, _transform_p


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


def build_hall_to_it_std_transform(symmetry_basics: dict, std_to_hall: dict) -> dict:
    """Build the Hall-entry keyed transform table to the ITA reference Hall setting."""
    _bnh_mod._SG_DATA = symmetry_basics
    identity = _identity_matrix()
    zero = _zero_shift()
    output = {}

    for from_hall_key, payload in symmetry_basics.items():
        it_number = int(payload["it_number"])
        to_hall_key = std_to_hall[str(it_number)]
        _from_ita, from_hall_symbol = _resolve_hall_key(from_hall_key)
        _to_ita, to_hall_symbol = _resolve_hall_key(to_hall_key)

        T_G, t_G, T_G_inv, _t_G_inv = _bnh_mod._cb_op_matrices(from_hall_symbol)
        T_H, t_H, _T_H_inv, _t_H_inv = _bnh_mod._cb_op_matrices(to_hall_symbol)

        transform = wrap_basis_transform(
            {
                "hall_entry": from_hall_key,
                "it_number": it_number,
                "to_hall": to_hall_key,
                "to_hall_symbol": to_hall_symbol,
                "index": 1,
                "matrix": _transform_P(identity, T_G_inv, T_H),
                "vector": _transform_p(zero, T_G_inv, t_G, identity, t_H),
            }
        )
        output[from_hall_key] = _convert(transform)

    return output
