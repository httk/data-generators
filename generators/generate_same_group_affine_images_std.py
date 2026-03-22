#!/usr/bin/env python3
"""Generate deduplicated same-group affine images for ITA reference settings.

For each ITA number, this generator builds the exact affine transforms used by
the symmetry-finder runtime when it explores same-group images:

- identity
- all Euclidian-normalizer operations in the reference Hall setting
- inverses of all cell-commensurator transforms in the ITA standard setting
- all pairwise compositions over that full pool

The result is deduplicated exactly and serialized as exact strings.

Output shape
------------
{
  "<ita>": {
    "hall_entry": "<reference_hall_entry>",
    "affine_images": [
      {
        "matrix": [["<frac>", ...], ...],
        "shift": ["<frac>", ...]
      },
      ...
    ]
  }
}
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

from json_io import load_json, resolve_output_path, write_json


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate deduplicated same-group affine images for ITA reference settings."
        )
    )
    parser.add_argument(
        "--normalizers",
        type=Path,
        default=Path("transformations_hall.json.gz"),
        help="Path to transformations_hall.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--transformations-std",
        type=Path,
        default=Path("transformations_std.json.gz"),
        help="Path to transformations_std.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--ita-to-hall",
        type=Path,
        default=Path("std_to_hall_entry.json.gz"),
        help="Path to std_to_hall_entry.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path (default: same_group_affine_images_std.json.gz, "
            "or .json with --pretty)"
        ),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def _q(value) -> Fraction:
    return value if isinstance(value, Fraction) else Fraction(str(value))


def _qvec(values):
    return [_q(value) for value in values]


def _qmat(rows):
    return [[_q(value) for value in row] for row in rows]


def _identity():
    return [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1)],
    ]


def _zero():
    return [Fraction(0), Fraction(0), Fraction(0)]


def _matmul(A, B):
    return [
        [
            sum(A[i][k] * B[k][j] for k in range(3))
            for j in range(3)
        ]
        for i in range(3)
    ]


def _matvec(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def _det3(M):
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def _adj3(M):
    return [
        [
            M[1][1] * M[2][2] - M[1][2] * M[2][1],
            -(M[0][1] * M[2][2] - M[0][2] * M[2][1]),
            M[0][1] * M[1][2] - M[0][2] * M[1][1],
        ],
        [
            -(M[1][0] * M[2][2] - M[1][2] * M[2][0]),
            M[0][0] * M[2][2] - M[0][2] * M[2][0],
            -(M[0][0] * M[1][2] - M[0][2] * M[1][0]),
        ],
        [
            M[1][0] * M[2][1] - M[1][1] * M[2][0],
            -(M[0][0] * M[2][1] - M[0][1] * M[2][0]),
            M[0][0] * M[1][1] - M[0][1] * M[1][0],
        ],
    ]


def _inv3(M):
    det = _det3(M)
    if det == 0:
        raise ZeroDivisionError(f"Singular 3x3 matrix: {M!r}")
    adj = _adj3(M)
    return [[adj[i][j] / det for j in range(3)] for i in range(3)]


def _mod1_vec(v):
    return [value % 1 for value in v]


def _compose(op2, op1):
    A2, t2 = op2
    A1, t1 = op1
    A = _matmul(A2, A1)
    t = _mod1_vec([a + b for a, b in zip(_matvec(A2, t1), t2)])
    return A, t


def _invert(op):
    A, t = op
    A_inv = _inv3(A)
    t_inv = _mod1_vec([-value for value in _matvec(A_inv, t)])
    return A_inv, t_inv


def _frac_key(value: Fraction):
    return (value.numerator, value.denominator)


def _op_key(op):
    A, t = op
    return (
        tuple(_frac_key(A[i][j]) for i in range(3) for j in range(3)),
        tuple(_frac_key(value) for value in t),
    )


def _serialize_fraction(value: Fraction) -> str:
    return str(value)


def _serialize_op(op):
    A, t = op
    return {
        "matrix": [
            [_serialize_fraction(A[i][j]) for j in range(3)]
            for i in range(3)
        ],
        "shift": [_serialize_fraction(value) for value in t],
    }


def _comm_transform_matrix(item: dict):
    matrix = item.get("transformation_matrix")
    if matrix is None:
        matrix = item.get("P")
    if matrix is None:
        raise KeyError("Commensurator entry missing transformation matrix (expected transformation_matrix or P)")
    return matrix


def _comm_origin_shift(item: dict):
    shift = item.get("origin_shift")
    if shift is None:
        shift = item.get("p")
    if shift is None:
        raise KeyError("Commensurator entry missing origin shift (expected origin_shift or p)")
    return shift


def _euclidian_symops_for_hall(normalizer_data: dict, hall_entry: str):
    payload = normalizer_data[hall_entry]
    # Backward compatible with old euclidian_normalizer.json payload shape.
    if "euclidian_normalizer" in payload:
        return payload["euclidian_normalizer"]["symops"]
    return payload["symops"]


def _euclidian_collection(payload: dict) -> dict:
    return payload["euclidian_normalizer"]


def _build_affine_images_for_ita(ita: int, hall_entry: str, normalizer_data: dict, comm_data: dict):
    base_ops = [(_identity(), _zero())]
    base_ops.extend(
        (_qmat(symop["R"]), _qvec(symop["t"]))
        for symop in _euclidian_symops_for_hall(normalizer_data, hall_entry)
    )
    base_ops.extend(
        _invert((_qmat(_comm_transform_matrix(item)), _qvec(_comm_origin_shift(item))))
        for item in comm_data[str(int(ita))]["affine_commensurator"]
    )

    dedup = {}
    for op in base_ops:
        dedup.setdefault(_op_key(op), op)
    for op1 in base_ops:
        for op2 in base_ops:
            op = _compose(op2, op1)
            dedup.setdefault(_op_key(op), op)

    return {
        "hall_entry": hall_entry,
        "affine_images": [_serialize_op(op) for op in dedup.values()],
    }


def main():
    args = _parse_args()

    normalizer_payload = load_json(args.normalizers)
    normalizer_data = _euclidian_collection(normalizer_payload)
    transformations_std = load_json(args.transformations_std)
    comm_data = transformations_std["cell_commensurator"]
    ita_to_hall = load_json(args.ita_to_hall)

    output = {}
    for ita in range(1, 231):
        ita_str = str(ita)
        hall_entry = ita_to_hall[ita_str]
        output[ita_str] = _build_affine_images_for_ita(
            ita,
            hall_entry,
            normalizer_data,
            comm_data,
        )

    out_path = resolve_output_path(
        args.output,
        "same_group_affine_images_std",
        args.pretty,
    )
    write_json(out_path, output, pretty=args.pretty, ensure_ascii=False)
    print(f"Wrote {out_path} ({len(output)} ITA entries)")


if __name__ == "__main__":
    main()
