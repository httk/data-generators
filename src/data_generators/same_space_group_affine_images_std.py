"""Build deduplicated same-group affine images for IT reference settings.

For one ITA number, an affine image of the reference space group ``G`` is a
transformation ``X = (A, t)`` satisfying ``X^-1 G X = H <= G`` for a same-type
subgroup ``H`` covered by ``isomorphic_subgroups_std`` (indices 1..9).

``isomorphic_subgroups_std`` lists one embedding ``(P_0, p_0)`` per conjugacy
class of same-type subgroups under the full Euclidean normalizer ``N_E(G)``
(including integer and centring translations).  Every affine image over those
classes therefore has the double-coset form

    X ≡ n_2 ∘ Y_0 ∘ (I, u) ∘ n_1    (mod T_G)

where ``Y_0 = (P_0, p_0)^-1 = (P_0^-1, -P_0^-1 p_0)`` (together with the
identity ``(I, 0)``), ``n_1, n_2`` run over the published discrete Euclidean
normalizer operations of ``G`` (translations in ``[0, 1)``, continuous
normalizer translations excluded), and ``u in Z^3`` runs over one integer
translation per coset of ``(P_0^-1 Z^3 + T_G) / T_G``.

Why both ``n_1`` (unreduced) and ``(I, u)`` are needed before ``Y_0``:
``normalizer_symops`` lists operations modulo ``Z^3``, so centring vectors
``c`` appear in ``n_1`` while integer lattice shifts ``u in Z^3`` do not.
Applied *before* a cell-enlarging ``Y_0 = (P_0, p_0)^-1``, neither ``P_0^-1 c``
nor ``P_0^-1 u`` is in general a translation of ``G``, and the image can be a
subgroup that no ``n_2 ∘ Y_0 ∘ n_1`` reaches: in ``P 2/m`` with
``P_0 = diag(1, 1, 4)``, ``Y_0`` maps ``G`` onto the subgroup with inversion
centres at ``z = 0, 2`` (modulo 4), and ``Y_0 ∘ (I, (0, 0, 1))`` onto its
conjugate with centres at ``z = 1, 3``.  Never multiplying two proper inverse
embeddings ``Y_2 Y_1`` keeps the image set strictly within the covered
subgroup indices and closed under left and right multiplication by
``N_E(G)``.

The set is therefore not every ``X`` with ``X^-1 G X <= G``: it leaves out
images of index above 9, images whose left factor is an affine-normalizer
element outside the generic-metric Euclidean normalizer (for instance the
integer shears of the monoclinic groups), and images through continuous
normalizer translations of polar groups.  Along a polar direction the shifts
``u`` nevertheless give several images of one subgroup that differ by such a
translation, since only translations of ``G`` are divided out.  An improper ``X``
maps a group of an enantiomorphic pair onto the other type and does not
occur for those groups.

Two images that differ by a translation of ``G`` (integer or centring) applied
*after* ``X`` describe the same image subgroup and map, so the translation of
every result is reduced modulo ``T_G`` and deduplicated exactly.  Because
``R_2 T_G = T_G`` for every ``n_2 = (R_2, t_2) in N_E(G)``, right-hand products
``Y_0 ∘ (I, u) ∘ n_1`` can be reduced modulo ``T_G`` and deduplicated before
the left action of ``n_2``.

Results are serialized as exact rational strings.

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
from math import lcm

import numpy as np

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


def integer_preimage_shifts(P_inv, lattice_basis) -> list[list[Fraction]]:
    """Representatives of ``(P_inv Z^3 + T_G) / T_G``, reduced modulo ``lattice_basis``."""
    columns = [[P_inv[row][col] for row in range(3)] for col in range(3)]
    zero = list(reduce_mod_lattice(_zero(), lattice_basis))
    seen: dict[tuple[Fraction, ...], list[Fraction]] = {tuple(zero): zero}
    queue = [zero]
    for current in queue:
        for col in columns:
            candidate = [current[i] + col[i] for i in range(3)]
            reduced = tuple(reduce_mod_lattice(candidate, lattice_basis))
            if reduced not in seen:
                vec = list(reduced)
                seen[reduced] = vec
                queue.append(vec)
    return list(seen.values())


def _enumerate_double_coset_exact_python(norm_ops, left_norm_ops, shifted_embeddings, lattice_basis):
    """Arbitrary-precision Fraction fallback when scaled integer bounds exceed int64."""
    right_dedup: dict[tuple, tuple] = {}
    for op_y in shifted_embeddings:
        for n1 in norm_ops:
            reduced = _reduce_translation(_compose(op_y, n1), lattice_basis)
            right_dedup.setdefault(_op_key(reduced), reduced)
    dedup: dict[tuple, tuple] = {}
    for n2 in left_norm_ops:
        for right_op in right_dedup.values():
            reduced = _reduce_translation(_compose(n2, right_op), lattice_basis)
            dedup.setdefault(_op_key(reduced), reduced)
    return list(dedup.values())


# Scaled integer products stay below this magnitude in the int64 path; larger
# bounds use the arbitrary-precision Fraction path instead.
SCALED_INT_LIMIT = 2**60


def reduced_vector_bound(bound: int, basis: list[list[int]]) -> int:
    """Bound on the entries of a vector after its reduction modulo the scaled Hermite ``basis``.

    The reduction subtracts ``floor(v_k / b_kk)`` times row ``k`` of ``basis``
    for each axis in turn; each step grows the entries by at most
    ``(|v| / b_kk + 1) * max|b|``.
    """
    max_b = max(abs(v) for row in basis for v in row)
    ratio = -(-max_b // min(row[k] for k, row in enumerate(basis)))
    for _ in range(3):
        bound = bound * (1 + ratio) + max_b
    return bound


def _enumerate_double_coset_images(norm_ops, left_norm_ops, shifted_embeddings, lattice_basis):
    """Exact evaluation of ``n_2 ∘ (P_inv, y_0 + s) ∘ n_1 (mod T_G)`` using scaled int64 arrays."""
    den_r1 = lcm(1, *(v.denominator for R, _ in norm_ops for row in R for v in row))
    den_t1 = lcm(1, *(v.denominator for _, t in norm_ops for v in t))
    den_r2 = lcm(1, *(v.denominator for R, _ in left_norm_ops for row in R for v in row))
    den_t2 = lcm(1, *(v.denominator for _, t in left_norm_ops for v in t))
    den_a0 = lcm(1, *(v.denominator for A, _ in shifted_embeddings for row in A for v in row))
    den_y0 = lcm(1, *(v.denominator for _, y in shifted_embeddings for v in y))
    den_lat = lcm(1, *(v.denominator for row in lattice_basis for v in row))

    s1_a = den_a0 * den_r1
    s1_t = lcm(den_a0 * den_t1, den_y0, den_lat)
    s2_a = den_r2 * s1_a
    s2_t = lcm(den_r2 * s1_t, den_t2, den_lat)

    max_r1 = max(abs(int(v * den_r1)) for R, _ in norm_ops for row in R for v in row)
    max_t1 = max(abs(int(v * (s1_t // den_a0))) for _, t in norm_ops for v in t)
    max_r2 = max(abs(int(v * den_r2)) for R, _ in left_norm_ops for row in R for v in row)
    max_t2 = max(abs(int(v * s2_t)) for _, t in left_norm_ops for v in t)
    max_a0 = max(abs(int(v * den_a0)) for A, _ in shifted_embeddings for row in A for v in row)
    max_y0 = max(abs(int(v * s1_t)) for _, y in shifted_embeddings for v in y)
    basis_s1 = [[int(v * s1_t) for v in row] for row in lattice_basis]
    basis_s2 = [[int(v * s2_t) for v in row] for row in lattice_basis]

    bound_mat = 9 * max_r2 * max_a0 * max_r1
    bound_s1_vec = reduced_vector_bound(3 * max_a0 * max_t1 + max_y0, basis_s1)
    bound_s2_vec = reduced_vector_bound(3 * max_r2 * bound_s1_vec * max(1, s2_t // (den_r2 * s1_t)) + max_t2, basis_s2)
    if max(bound_mat, bound_s2_vec, s2_a, s2_t) >= SCALED_INT_LIMIT:
        return _enumerate_double_coset_exact_python(norm_ops, left_norm_ops, shifted_embeddings, lattice_basis)

    B1 = np.array(basis_s1, dtype=np.int64)
    B2 = np.array(basis_s2, dtype=np.int64)
    r1_mats = np.array([[[int(v * den_r1) for v in row] for row in R] for R, _ in norm_ops], dtype=np.int64)
    t1_vecs = np.array([[int(v * (s1_t // den_a0)) for v in t] for _, t in norm_ops], dtype=np.int64)
    r2_mats = np.array([[[int(v * den_r2) for v in row] for row in R] for R, _ in left_norm_ops], dtype=np.int64)
    t2_vecs = np.array([[int(v * s2_t) for v in t] for _, t in left_norm_ops], dtype=np.int64)

    def _reduce_rows(mats, vecs, basis):
        vecs = vecs.copy()
        for axis in range(3):
            quotient = np.floor_divide(vecs[:, axis], basis[axis, axis])
            vecs -= quotient[:, None] * basis[axis]
        return np.concatenate([mats.reshape(len(mats), 9), vecs], axis=1)

    right_seen: dict[bytes, np.ndarray] = {}
    for A, y in shifted_embeddings:
        A_int = np.array([[int(v * den_a0) for v in row] for row in A], dtype=np.int64)
        y_int = np.array([int(v * s1_t) for v in y], dtype=np.int64)
        mats = A_int @ r1_mats
        vecs = (t1_vecs @ A_int.T) + y_int
        for row in _reduce_rows(mats, vecs, B1):
            right_seen.setdefault(row.tobytes(), row)

    right_arr = np.array(list(right_seen.values()), dtype=np.int64)
    r_mats = right_arr[:, :9].reshape(-1, 3, 3)
    r_vecs_scaled = right_arr[:, 9:] * (s2_t // (den_r2 * s1_t))

    final_seen: dict[bytes, np.ndarray] = {}
    for R2, t2 in zip(r2_mats, t2_vecs):
        mats = R2 @ r_mats
        vecs = (r_vecs_scaled @ R2.T) + t2
        for row in _reduce_rows(mats, vecs, B2):
            final_seen.setdefault(row.tobytes(), row)

    out = []
    for row in final_seen.values():
        m = [[Fraction(int(row[3 * i + j]), s2_a) for j in range(3)] for i in range(3)]
        v = [Fraction(int(row[9 + i]), s2_t) for i in range(3)]
        out.append((m, v))
    return out


def _build_affine_images_for_ita(
    ita: int,
    hall: str,
    normalizer_data: dict,
    isomorphic_subgroups_data: dict,
    centering_translations=None,
):
    lattice_basis = _translation_lattice_basis(centering_translations)

    norm_pool: dict[tuple, tuple] = {}
    for op in [
        (_identity(), _zero()),
        *(
            (_qmat(affine_matrix(symop)), _qvec(affine_vector(symop)))
            for symop in _euclidean_symops_for_hall(normalizer_data, hall)
        ),
    ]:
        norm_pool.setdefault(_op_key(op), op)
    norm_ops = list(norm_pool.values())

    left_pool: dict[tuple, tuple] = {}
    for op in norm_ops:
        reduced = _reduce_translation(op, lattice_basis)
        left_pool.setdefault(_op_key(reduced), reduced)
    left_norm_ops = list(left_pool.values())

    inv_pool: dict[tuple, tuple] = {}
    for op in [
        (_identity(), _zero()),
        *(
            _invert(
                (
                    _qmat(_isomorphic_subgroup_transform_matrix(item)),
                    _qvec(_isomorphic_subgroup_origin_shift(item)),
                )
            )
            for item in isomorphic_subgroups_data[str(int(ita))]["items"]
        ),
    ]:
        inv_pool.setdefault(_op_key(op), op)

    shifted_embeddings = []
    for P_inv, y0 in inv_pool.values():
        for shift in integer_preimage_shifts(P_inv, lattice_basis):
            shifted_embeddings.append((P_inv, [y0[i] + shift[i] for i in range(3)]))

    images = _enumerate_double_coset_images(norm_ops, left_norm_ops, shifted_embeddings, lattice_basis)

    return {
        "it_number": int(ita),
        "hall": hall,
        "affine_images": [_serialize_op(op) for op in images],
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
