"""Build deduplicated same-group affine images for IT reference settings.

For one ITA number, the builder forms the pool

- identity
- all operations of the generic-metric Euclidean normalizer in the reference
  Hall setting (the space group itself, cctbx's additional normalizer
  generators and the discrete normalizer translations; continuous
  translations excluded)
- inverses of all isomorphic subgroup transforms in the ITA standard setting

and lists every pool element and every product ``X2 X1`` of two pool elements.

Each image ``X = (A, t)`` satisfies ``X^-1 G X <= G``.  Two images that differ
by a lattice translation of ``G`` applied after ``X`` describe the same image
subgroup, so the translation of every listed image is reduced modulo the full
translation lattice of ``G`` (integer translations *and* centring
translations) and the list is deduplicated exactly.

The reduction is applied to results only.  A lattice translation applied
*before* an inverse subgroup embedding is not a lattice translation after it
(``P^-1 c`` for a centring vector ``c`` and a cell-enlarging ``P``), so the
pool elements enter the products as they are: normalizer operations as
published (translations in [0, 1), centring translates as separate
operations) and exact inverses ``(P^-1, -P^-1 p)`` of the subgroup
transforms.  Reducing a pool element first would lose products such as
``P^-1 c``, which is the embedding of the subgroup conjugated by ``c``.
Results are serialized as exact strings.

The number of images grows with the square of the pool size.  The two
triclinic types, whose isomorphic-subgroup tables are by far the largest, have
more than 200,000 images each; ``generate_same_space_group_affine_images_std``
therefore publishes them in a file of their own.

Record shape (one ITA number)
-----------------------------
{
  "it_number": <ita>,
  "hall": "<reference_hall_entry>",
  "affine_images": [
    {
      "affine_transformation": {
        "matrix": [["<frac>", ...], ...],
        "vector": ["<frac>", ...]
      }
    },
    ...
  ]
}
"""

from __future__ import annotations

from fractions import Fraction

from data_generators.affine_transformation import (
    affine_matrix,
    affine_vector,
    wrap_basis_transform,
)
from data_generators.integer_lattice import rational_lattice_basis, reduce_mod_lattice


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
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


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


def _compose(op2, op1):
    """Exact product ``op2 op1`` (``op1`` acts first); nothing is reduced."""
    A2, t2 = op2
    A1, t1 = op1
    A = _matmul(A2, A1)
    t = [a + b for a, b in zip(_matvec(A2, t1), t2)]
    return A, t


def _invert(op):
    """Exact inverse ``(A^-1, -A^-1 t)``; nothing is reduced."""
    A, t = op
    A_inv = _inv3(A)
    t_inv = [-value for value in _matvec(A_inv, t)]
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
    return wrap_basis_transform(
        {
            "matrix": [[_serialize_fraction(A[i][j]) for j in range(3)] for i in range(3)],
            "vector": [_serialize_fraction(value) for value in t],
        }
    )


def _isomorphic_subgroup_transform_matrix(item: dict):
    return affine_matrix(item)


def _isomorphic_subgroup_origin_shift(item: dict):
    return affine_vector(item)


def _euclidean_symops_for_hall(normalizer_data: dict, hall: str):
    return normalizer_data[hall]["symops"]


def _translation_lattice_basis(centering_translations):
    """Row Hermite basis of the translation lattice generated by Z^3 and the centring vectors."""
    generators = [tuple(Fraction(int(i == j)) for j in range(3)) for i in range(3)]
    generators.extend(tuple(_q(value) for value in vector) for vector in centering_translations or [])
    return rational_lattice_basis(generators)


def _reduce_translation(op, lattice_basis):
    A, t = op
    return A, list(reduce_mod_lattice(t, lattice_basis))


def _build_affine_images_for_ita(
    ita: int,
    hall: str,
    normalizer_data: dict,
    isomorphic_subgroups_data: dict,
    centering_translations=None,
):
    lattice_basis = _translation_lattice_basis(centering_translations)
    base_ops = [(_identity(), _zero())]
    base_ops.extend(
        (_qmat(affine_matrix(symop)), _qvec(affine_vector(symop)))
        for symop in _euclidean_symops_for_hall(normalizer_data, hall)
    )
    base_ops.extend(
        _invert(
            (
                _qmat(_isomorphic_subgroup_transform_matrix(item)),
                _qvec(_isomorphic_subgroup_origin_shift(item)),
            )
        )
        for item in isomorphic_subgroups_data[str(int(ita))]["items"]
    )

    # The pool keeps exact representatives: a lattice translation of G applied
    # before a cell-enlarging inverse embedding is not one after it, so pool
    # elements must not be reduced before they are multiplied.
    pool: dict[tuple, tuple] = {}
    for op in base_ops:
        pool.setdefault(_op_key(op), op)
    pool_ops = list(pool.values())

    # Images differing by a lattice translation of G (centring included)
    # applied last are the same image; reduce every result, then deduplicate.
    dedup: dict[tuple, tuple] = {}
    for op in pool_ops:
        op = _reduce_translation(op, lattice_basis)
        dedup.setdefault(_op_key(op), op)
    for op1 in pool_ops:
        for op2 in pool_ops:
            op = _reduce_translation(_compose(op2, op1), lattice_basis)
            dedup.setdefault(_op_key(op), op)

    return {
        "it_number": int(ita),
        "hall": hall,
        "affine_images": [_serialize_op(op) for op in dedup.values()],
    }


def build_affine_images_for_reference_setting(
    ita: int,
    hall: str,
    euclidean_normalizer: dict,
    centering_translations,
    isomorphic_subgroups: dict,
) -> dict:
    """Affine-image record of one IT number from its own inputs.

    ``euclidean_normalizer`` is the Euclidean-normalizer section of the
    reference Hall setting (its ``symops`` list is used),
    ``centering_translations`` the centring translations of the space group
    and ``isomorphic_subgroups`` the standard-setting isomorphic-subgroup
    section of the same IT number (its ``items`` list is used).
    """
    return _build_affine_images_for_ita(
        ita,
        hall,
        {hall: euclidean_normalizer},
        {str(int(ita)): isomorphic_subgroups},
        centering_translations,
    )
