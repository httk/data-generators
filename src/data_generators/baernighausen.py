"""baernighausen.py

Core engine for a single step in a Bärnighausen tree.

Given two ITA space-group numbers, G (supergroup) and H (subgroup), the module
produces subgroup embeddings of H inside G expressed in G's conventional
setting.  Each returned embedding consists of an exact affine transformation
(P, p) together with the induced Wyckoff-position splitting.

The public entry point is :func:`baernighausen_step`.  Its return value is a list
of dictionaries with:

    index                 ITA subgroup index
    pmat                  exact 3x3 basis-change matrix P
    pvec                  exact origin shift p in G fractional coordinates
    wyckoff_splitting     G-letter -> [(H-letter, first_orbit, affine_3x4), ...]
    conjugacy_class       1-based ordinal of the class of maximal subgroups
                          (only at indices where H is a maximal subgroup of G)

Two mechanisms produce the records:

* A bounded candidate search (described below) chooses, for each index, the
  representative that follows the International Tables.  It is the first
  record of its index, ``conjugacy_class`` 1.
* All maximal subgroups of G are constructed explicitly
  (``subgroup_embedding``) and partitioned into classes.  Each further class
  of subgroups of type H at that index receives its own record, with a
  transformation derived from the explicit subgroup rather than searched for.
  The same construction supplies every class when the candidate search finds
  nothing for a maximal-subgroup relation, so the search bounds cannot remove
  a relation from the output.

Algorithm overview
------------------
1. Build cctbx space-group objects for G and H.
2. Precompute symmetry operations in exact integer form on a shared
   translation grid with denominator ``_TRANS_DEN = 24``.
   This is a deliberate choice:
   - cctbx stores translations naturally on a twelfths grid;
   - ITA also needs eighth-based origin shifts such as 1/8 and 3/8;
   - 24 is the smallest fixed denominator that represents both exactly.
3. For each ITA-tabulated index in ``{1, 2, 3, 4, 5, 7, 9}``, search for all
   valid subgroup embeddings and then choose one representative.
4. Compute the full Wyckoff splitting only for the chosen representative.
5. Add one record for every further class of maximal subgroups (see
   "Classes of maximal subgroups" in the source).

There are two search branches per index:

Integer path (same-centering pairs, and also some cross-centering cases)
    ``det(P)`` is derived from the group-order ratio.  Candidate matrices are
    generated from signed-permutation matrices times 3x3 Hermite normal forms,
    plus a small curated set of additional basis families that cover the
    tetragonal, hexagonal, and cubic-to-rhombohedral cases missed by the pure
    HNF construction.  For ``det(P) = 1`` there is an additional bounded
    unimodular fallback for cases where the standard pool still misses a valid
    basis.

Centering-change path
    When G and H have different centering vectors, the search is performed in
    primitive settings.  Integer matrices ``Q`` are enumerated in primitive
    coordinates and converted back to conventional coordinates via
    ``P = Z_G_inv * Q * Z_H``.  The search itself is still carried out with
    exact integer arithmetic by scaling the fractional matrix entries to a
    common integer grid.

The performance-critical tricks are:
    - Candidate-specific, p-independent data are prepared once in
      ``_prepare_candidate_ops_precomputed()`` and reused across all origin
      shifts for that candidate.
    - Non-trivial origin shifts are not checked by running the full subgroup
      test repeatedly.  Instead, ``_filter_shift_pairs_fast()`` and
      ``_filter_shift_pairs_frac()`` intersect the exact subgroup congruences
      for the prepared candidate and retain only shifts that satisfy every
      constraint.
    - Expensive centering-change ``Q`` candidate pools are cached per
      determinant, since the same determinant values recur across many
      group-subgroup pairs.

Representative selection
------------------------
For a given ``(G, H, index)`` triple, the code keeps the full set of valid
``(P, p)`` candidates discovered at that index and then selects one
deterministically with a context-aware score:
    1. prefer bases whose transformed metric best matches the target group's
       conventional setting
    2. then prefer fewer sign flips
    3. then fall back to ``_canon_score(P)``, which prefers smaller and more
       identity-like integer matrices
    4. finally apply a deterministic exact ordering over origin shifts

Some ITA tables intentionally choose a different but equivalent representative.
Those editorial overrides are stored in
``baernighausen_IT_editorial_choices.json`` in one of two forms:

    - ``_IT_EDITORIAL_HINTS`` holds the explicit exact ``(P, p)`` of the ITA
      choice.  This is the form used by the bundled file: it does not depend
      on the order or scoring of the candidate search, and a hinted index
      skips the search altogether.
    - ``_IT_EDITORIAL_CHOICE_RANKS`` (legacy) selects a zero-based entry from
      the fully ordered exact candidate list.  A rank is valid only for the
      exact candidate ordering it was generated with.

Both forms are verified against the exact subgroup constraints before the
result is emitted.

The function returns ``[]`` if no searched index level yields a valid embedding
and H is not a maximal subgroup of G.
"""

import json
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import gcd, lcm
from pathlib import Path

from cctbx import sgtbx

import numpy as np  # must be imported after cctbx (native library conflict)

from .backward_lift_criteria import build_parametric_orbit
from .euclidean_normalizer import discrete_normalizer_translations
from .generate_basics_hall import _hall_symbol_to_key, wyckoff_for_hall
from .json_io import load_json
from .subgroup_embedding import (
    ParentGroup,
    classify_subgroup,
    conjugation_orbits,
    embedding_transforms,
    subgroup_from_transform,
    subgroup_index,
)

# Common denominator used for exact translation arithmetic in subgroup checks.
# 24 covers all cctbx translation numerators (stored in twelfths) and adds
# exact support for the 1/8 and 3/8 origin shifts used in ITA tables.
_TRANS_DEN = 24


# ---------------------------------------------------------------------------
# 3*3 integer / rational matrix utilities
# ---------------------------------------------------------------------------


def _det3(M):
    """Determinant of a 3*3 matrix (integer or Fraction entries)."""
    a = M
    return (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )


def _adj3(M):
    """Return the exact adjugate of a 3x3 matrix (integer or Fraction entries)."""
    a, b, c = M[0][0], M[0][1], M[0][2]
    d, e, f = M[1][0], M[1][1], M[1][2]
    g, h, i = M[2][0], M[2][1], M[2][2]
    return [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ]


def _mul3(A, B):
    """Return the exact matrix product ``A @ B`` of two 3x3 matrices (integer or Fraction entries)."""
    a00, a01, a02 = A[0][0], A[0][1], A[0][2]
    a10, a11, a12 = A[1][0], A[1][1], A[1][2]
    a20, a21, a22 = A[2][0], A[2][1], A[2][2]

    b00, b01, b02 = B[0][0], B[0][1], B[0][2]
    b10, b11, b12 = B[1][0], B[1][1], B[1][2]
    b20, b21, b22 = B[2][0], B[2][1], B[2][2]

    return [
        [
            a00 * b00 + a01 * b10 + a02 * b20,
            a00 * b01 + a01 * b11 + a02 * b21,
            a00 * b02 + a01 * b12 + a02 * b22,
        ],
        [
            a10 * b00 + a11 * b10 + a12 * b20,
            a10 * b01 + a11 * b11 + a12 * b21,
            a10 * b02 + a11 * b12 + a12 * b22,
        ],
        [
            a20 * b00 + a21 * b10 + a22 * b20,
            a20 * b01 + a21 * b11 + a22 * b21,
            a20 * b02 + a21 * b12 + a22 * b22,
        ],
    ]


def _mv3(M, v):
    """Multiply a 3x3 matrix by a length-3 vector.

    Like ``_mul3()``, this is written as fixed-size straight-line arithmetic
    because it sits in tight inner loops and must preserve exact ``Fraction``
    values when required.
    """
    m00, m01, m02 = M[0][0], M[0][1], M[0][2]
    m10, m11, m12 = M[1][0], M[1][1], M[1][2]
    m20, m21, m22 = M[2][0], M[2][1], M[2][2]
    v0, v1, v2 = v
    return [
        m00 * v0 + m01 * v1 + m02 * v2,
        m10 * v0 + m11 * v1 + m12 * v2,
        m20 * v0 + m21 * v1 + m22 * v2,
    ]


def _frac_mat(M):
    """Convert a 3x3 numeric matrix to exact ``Fraction`` entries.

    The implementation is intentionally specialized to 3x3 matrices so the
    conversion remains cheap when called repeatedly while constructing affine
    maps and exact subgroup transforms.
    """
    return [
        [Fraction(M[0][0]), Fraction(M[0][1]), Fraction(M[0][2])],
        [Fraction(M[1][0]), Fraction(M[1][1]), Fraction(M[1][2])],
        [Fraction(M[2][0]), Fraction(M[2][1]), Fraction(M[2][2])],
    ]


# ---------------------------------------------------------------------------
# Centering vector extraction
# ---------------------------------------------------------------------------


def _centering_vecs(sg):
    """Return centering translation vectors (Fraction tuples) including (0,0,0).

    These are the translation parts of all ops whose rotation part is identity.
    """
    vecs = []
    for op in sg:
        r = list(op.r().as_double())
        is_id = all(abs(r[3 * i + j] - (1 if i == j else 0)) < 1e-10 for i in range(3) for j in range(3))
        if is_id:
            t = list(op.t().as_double())
            tv = tuple(Fraction(round(x * _TRANS_DEN), _TRANS_DEN) for x in t)
            vecs.append(tv)
    return vecs


def _centering_num_tuples(cen_vecs):
    """Encode centering vectors on the common _TRANS_DEN grid."""
    return [tuple(int(v[i] * _TRANS_DEN) % _TRANS_DEN for i in range(3)) for v in cen_vecs]


def _get_z_matrices(sg):
    """Return (Z, Z_inv) as Fraction 3*3 matrices.

    Z: conventional → primitive  (z2p_op forward).
    Z_inv: primitive → conventional  (z2p_op inverse).

    sg must be a space_group object.
    """
    cb = sg.z2p_op()
    r_fwd = cb.c().r()
    d = r_fwd.den()
    n = r_fwd.num()
    Z = [[Fraction(n[3 * i + j], d) for j in range(3)] for i in range(3)]

    r_inv = cb.c_inv().r()
    d2 = r_inv.den()
    n2 = r_inv.num()
    Z_inv = [[Fraction(n2[3 * i + j], d2) for j in range(3)] for i in range(3)]

    return Z, Z_inv


# ---------------------------------------------------------------------------
# Candidate P matrix enumeration
# ---------------------------------------------------------------------------


def _hermite_normal_forms(n):
    """All 3*3 upper-triangular HNF integer matrices with determinant n.

    HNF: [[a,b,d],[0,c,e],[0,0,f]] with a*c*f == n, 0 <= b < a, 0 <= d < a,
    0 <= e < c.
    """
    forms = []
    for a in range(1, n + 1):
        if n % a != 0:
            continue
        rest = n // a
        for c in range(1, rest + 1):
            if rest % c != 0:
                continue
            f = rest // c
            for b in range(a):
                for d in range(a):
                    for e in range(c):
                        forms.append([[a, b, d], [0, c, e], [0, 0, f]])
    return forms


def _signed_perm_det1():
    """All 3*3 signed permutation matrices with det = +1 (24 matrices)."""
    mats = []
    for perm in permutations([0, 1, 2]):
        for sgns in product([-1, 1], repeat=3):
            M = [[0] * 3 for _ in range(3)]
            for i, j in enumerate(perm):
                M[i][j] = sgns[i]
            if _det3(M) == 1:
                mats.append(M)
    return mats


_SIGNED_PERMS = None  # cached
_UNIMOD_BOUNDED = None  # cached


def _get_signed_perms():
    """Return the cached list of determinant +1 signed permutation matrices.

    This is the base orientation pool for the integer ``P`` search.  The value
    is cached once because it is reused at every determinant level and across
    many subgroup pairs.
    """
    global _SIGNED_PERMS
    if _SIGNED_PERMS is None:
        _SIGNED_PERMS = _signed_perm_det1()
    return _SIGNED_PERMS


def _get_unimodular_bounded(max_entry=1):
    """Return a cached bounded unimodular pool for exhaustive small-basis search.

    The returned matrices have determinant ``+1`` and entries in
    ``[-max_entry, max_entry]``.  For ``max_entry = 1`` the set contains 3480
    matrices, which is large enough to cover the needed primitive-basis search
    but still finite enough to cache and reuse.

    This pool is used in two places:
    - the det=1 fallback in the integer path
    - construction of primitive-setting ``Q = U * H`` candidates for
      centering-change searches
    """
    global _UNIMOD_BOUNDED
    if _UNIMOD_BOUNDED is not None:
        return _UNIMOD_BOUNDED
    from itertools import product as iprod

    result = []
    for entries in iprod(range(-max_entry, max_entry + 1), repeat=9):
        e = entries
        det = (
            e[0] * (e[4] * e[8] - e[5] * e[7]) - e[1] * (e[3] * e[8] - e[5] * e[6]) + e[2] * (e[3] * e[7] - e[4] * e[6])
        )
        if det == 1:
            result.append([[e[3 * i + j] for j in range(3)] for i in range(3)])
    _UNIMOD_BOUNDED = result
    return result


def _p_identity_dev(M):
    """Deviation of M from identity: 0 for I, >0 for others.  Used for sorting."""
    return sum((M[i][i] - 1) ** 2 for i in range(3)) + sum(M[i][j] ** 2 for i in range(3) for j in range(3) if i != j)


def _is_signed_perm(P):
    """True if P is a signed permutation matrix (each row/col has exactly one
    nonzero entry, which is +/-1)."""
    for row in P:
        nonzero = [v for v in row if v != 0]
        if len(nonzero) != 1 or abs(nonzero[0]) != 1:
            return False
    return True


@lru_cache(maxsize=None)
def _crystal_system_from_it(sg_number):
    """Return a coarse crystal-system label from an ITA space-group number."""
    if sg_number <= 2:
        return 'triclinic'
    if sg_number <= 15:
        return 'monoclinic'
    if sg_number <= 74:
        return 'orthorhombic'
    if sg_number <= 142:
        return 'tetragonal'
    if sg_number <= 194:
        # Treat trigonal groups in the standard hex setting together with the
        # hexagonal family for conventional-basis scoring.
        return 'hexagonal'
    return 'cubic'


@lru_cache(maxsize=None)
def _ideal_metric_for_system(system):
    """Return a small exact Gram matrix modelling a conventional basis.

    These matrices are used only for ranking equivalent subgroup
    representatives.  They encode:
    - distinct axis lengths where axis order matters
    - equal in-plane lengths for tetragonal and hexagonal settings
    - a-c coupling for monoclinic unique-axis-b settings
    - the 120 degree hexagonal ab angle
    """
    if system == 'triclinic':
        return [
            [Fraction(3), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(4), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(5)],
        ]
    if system == 'monoclinic':
        return [
            [Fraction(3), Fraction(0), Fraction(1)],
            [Fraction(0), Fraction(4), Fraction(0)],
            [Fraction(1), Fraction(0), Fraction(5)],
        ]
    if system == 'orthorhombic':
        return [
            [Fraction(3), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(4), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(5)],
        ]
    if system == 'tetragonal':
        return [
            [Fraction(3), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(3), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(5)],
        ]
    if system == 'hexagonal':
        return [
            [Fraction(4), Fraction(-2), Fraction(0)],
            [Fraction(-2), Fraction(4), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(5)],
        ]
    if system == 'cubic':
        return [
            [Fraction(3), Fraction(0), Fraction(0)],
            [Fraction(0), Fraction(3), Fraction(0)],
            [Fraction(0), Fraction(0), Fraction(3)],
        ]
    raise ValueError(f"Unknown crystal system: {system}")


def _transpose3(M):
    """Transpose a 3x3 matrix."""
    return [
        [M[0][0], M[1][0], M[2][0]],
        [M[0][1], M[1][1], M[2][1]],
        [M[0][2], M[1][2], M[2][2]],
    ]


def _basis_metric(P, metric):
    """Return ``P^T * metric * P`` for a 3x3 exact matrix ``P``."""
    P_frac = _frac_mat(P)
    return _mul3(_transpose3(P_frac), _mul3(metric, P_frac))


def _target_metric_penalty(to_sg, basis_metric):
    """Score how well a candidate basis matches the target conventional setting.

    The result is a lexicographic tuple of exact non-negative ``Fraction``
    values.  Smaller is better.
    """
    sys = _crystal_system_from_it(to_sg)
    m00, m01, m02 = basis_metric[0]
    m10, m11, m12 = basis_metric[1]
    m20, m21, m22 = basis_metric[2]

    if sys == 'triclinic':
        return (Fraction(0),)

    if sys == 'monoclinic':
        return (
            abs(m01),
            abs(m10),
            abs(m12),
            abs(m21),
            abs(m02) + abs(m20),
        )

    if sys == 'orthorhombic':
        return (abs(m01) + abs(m10) + abs(m02) + abs(m20) + abs(m12) + abs(m21),)

    if sys == 'tetragonal':
        off_diag = abs(m01) + abs(m10) + abs(m02) + abs(m20) + abs(m12) + abs(m21)
        return (off_diag, abs(m00 - m11), abs(m22 - m00))

    if sys == 'hexagonal':
        c_coupling = abs(m02) + abs(m20) + abs(m12) + abs(m21)
        equal_ab = abs(m00 - m11)
        hex_angle = abs(2 * m01 + m00) + abs(2 * m10 + m11)
        return (c_coupling, equal_ab, hex_angle)

    if sys == 'cubic':
        off_diag = abs(m01) + abs(m10) + abs(m02) + abs(m20) + abs(m12) + abs(m21)
        equal_axes = abs(m00 - m11) + abs(m11 - m22) + abs(m00 - m22)
        return (off_diag, equal_axes)

    raise ValueError(f"Unsupported crystal system: {sys}")


def _sign_complexity(P):
    """Return a weak penalty favoring representatives with fewer sign flips."""
    return sum(1 for i in range(3) for j in range(3) if P[i][j] < 0)


def _canon_score(P):
    """Canonicalization score for ranking P matrices.  Lower = better.

    Tuple components (all compared lexicographically):
      max_entry : max |P[i][j]| — prefer smaller integers (user priority)
      id_dev    : sum of squared deviations from identity
      lex       : flat tuple of P entries (deterministic tiebreaker)

    Note: is_signed_perm is not included because within a fixed det level
    all candidates have the same is_perm value (always 0 for det>1,
    always 1 for det=1), so it cannot discriminate.
    """
    max_entry = max(abs(P[i][j]) for i in range(3) for j in range(3))
    id_dev = _p_identity_dev(P)
    lex = tuple(P[i][j] for i in range(3) for j in range(3))
    return (max_entry, id_dev, lex)


def _origin_shift_score(p):
    """Return a deterministic preference key for an exact origin shift.

    This is intentionally weaker than the basis score.  It keeps the order
    total for distinct ``p`` values without reintroducing a hard global
    preference for ``p = 0``.
    """
    p_mod = tuple(Fraction(v) % 1 for v in p)
    dens = tuple(v.denominator for v in p_mod)
    return (
        sum(v != 0 for v in p_mod),
        max(dens),
        dens,
        p_mod,
    )


def _exact_matrix_strings(matrix):
    return [[str(value) for value in row] for row in matrix]


def _exact_vector_strings(vector):
    return [str(value) for value in vector]


def _candidate_P_score(from_sg, to_sg, P):
    """Return the deterministic ranking key for a basis matrix alone.

    This is the p-independent prefix of ``_candidate_choice_score()`` and is
    used to select the best representative inside a deduplication class whose
    subgroup behavior is identical for all origin shifts.
    """
    basis_metric = _basis_metric(
        P,
        _ideal_metric_for_system(_crystal_system_from_it(from_sg)),
    )
    return (
        _target_metric_penalty(to_sg, basis_metric),
        _sign_complexity(P),
        _canon_score(P),
    )


def _candidate_choice_score(from_sg, to_sg, index, P, p):
    """Return the full deterministic ranking key for a valid ``(P, p)`` pair.

    Ordering priorities are:
    1. how well ``P`` realizes the target group's conventional metric inside an
       idealized metric for the parent group
    2. fewer sign flips in ``P``
    3. the generic small-integer fallback score from ``_canon_score(P)``
    4. a deterministic exact ordering of origin shifts

    ``index`` is accepted for future refinement so call sites remain stable if
    additional context-dependent rules are later introduced.
    """
    del index
    return (
        _candidate_P_score(from_sg, to_sg, P),
        _origin_shift_score(p),
    )


def _exact_choice_pair_key(P, p):
    """Return a hashable exact key for a concrete ``(P, p)`` choice.

    This is used only for the optional editorial rank path.  Unlike the fast
    deduplication keys used during subgroup search, this key intentionally keeps
    the concrete basis matrix and origin shift so that a rank override can
    address distinct representatives inside the same subgroup-equivalence class.
    """
    return (
        tuple(tuple(P[i][j] for j in range(3)) for i in range(3)),
        tuple(p),
    )


def _append_ranked_choice_pairs(rank_pairs, seen_exact, P_candidates, p):
    """Append exact ``(P, p)`` candidates for the editorial rank list.

    ``P_candidates`` are all concrete representatives in one deduplication
    class.  Once the class has been proven valid for a specific ``p``, every
    representative in that class is also valid for the same ``p`` because the
    prepared-op dedup key already guarantees identical subgroup behavior for all
    origin shifts.  Exact duplicates are removed here so the editorial rank
    index addresses a stable list.
    """
    for P in P_candidates:
        key = _exact_choice_pair_key(P, p)
        if key in seen_exact:
            continue
        seen_exact.add(key)
        rank_pairs.append((P, p))


def _sort_exact_choice_pairs(from_sg, to_sg, index, rank_pairs):
    """Return ``rank_pairs`` sorted by the full deterministic choice order.

    The fully expanded exact candidate list can contain many repeated basis
    matrices (paired with different origin shifts) and many repeated origin
    shifts across different matrices.  A naive ``list.sort(key=...)`` would
    therefore recompute the expensive ``Fraction``-heavy basis and shift scores
    once per exact pair.

    This helper caches:
    - the p-independent basis score once per concrete ``P``
    - the origin-shift score once per concrete ``p``

    and sorts a decorated list instead.  The resulting order is identical to
    sorting directly by ``_candidate_choice_score()``.
    """
    del index
    p_score_cache = {}
    by_P = {}

    for P, p in rank_pairs:
        P_key = tuple(tuple(P[i][j] for j in range(3)) for i in range(3))
        entry = by_P.get(P_key)
        if entry is None:
            entry = [
                _candidate_P_score(from_sg, to_sg, P),
                P,
                [],
            ]
            by_P[P_key] = entry

        p_key = tuple(p)
        p_score = p_score_cache.get(p_key)
        if p_score is None:
            p_score = _origin_shift_score(p)
            p_score_cache[p_key] = p_score

        entry[2].append((p_score, p))

    ordered = []
    for P_score, P, p_entries in sorted(by_P.values(), key=lambda item: item[0]):
        del P_score
        p_entries.sort(key=lambda item: item[0])
        ordered.extend((P, p) for _p_score, p in p_entries)

    return ordered


def _subgroup_classification(n_smx_G, n_smx_H, n_ltr_G, n_ltr_H, P):
    """Classify loss of translations and point symmetry independently.

    General subgroups (both losses), and the identity embedding, have no t/k
    classification. Callers omit the maximal-subgroup metadata for these.
    """
    p_det = abs(Fraction(_det3(P)))
    translation_index = p_det * Fraction(n_ltr_G, n_ltr_H)
    if translation_index.denominator != 1 or translation_index < 1:
        raise ValueError("Invalid translation subgroup index")
    if n_smx_G == n_smx_H and translation_index > 1:
        subtype = "loss_of_centering_translation" if n_ltr_H < n_ltr_G and p_det == 1 else "enlarged_unit_cell"
        return "k", subtype
    if translation_index == 1 and n_smx_H < n_smx_G:
        return "t", None
    return None, None


@lru_cache(maxsize=None)
def _extra_index_bases(n):
    """Small non-HNF index bases that the generic HNF search misses.

    These are added on top of the standard signed_perm * HNF pool.  They cover
    the recurring tetragonal, hexagonal, and cubic->rhombohedral families
    responsible for the remaining missing subgroup relations, including the
    monoclinic/orthorhombic shear conventions that arise as alternative ITA
    representatives.
    """
    extra = {
        1: (
            ((-1, 0, 1), (0, 1, 0), (-1, 0, 0)),
            ((0, 1, 0), (1, 0, -1), (0, 0, -1)),
            ((-1, 0, 0), (-1, 0, 1), (0, 1, 0)),
            ((0, 0, -1), (0, 1, 0), (1, 0, -1)),
            ((0, 1, 0), (-1, 0, 0), (-1, 0, 1)),
            ((1, 0, -1), (0, 0, -1), (0, 1, 0)),
            ((0, 1, 0), (-1, 0, 1), (0, 0, 1)),
        ),
        2: (
            ((1, 1, 0), (-1, 1, 0), (0, 0, 1)),
            ((1, 0, 0), (0, 1, 0), (-1, 0, 2)),
            ((1, 0, 0), (0, 1, 0), (-2, 0, 2)),
            ((2, 0, -2), (0, 1, 0), (0, 0, 1)),
            ((0, 1, 0), (-1, 1, 0), (0, 0, 2)),
            ((0, -2, 0), (1, -1, 0), (0, 0, 1)),
            ((0, -1, 1), (0, -1, -1), (1, 0, 0)),
        ),
        3: (
            ((1, 1, 0), (-1, 2, 0), (0, 0, 1)),
            ((1, 0, 1), (-1, 1, 1), (0, -1, 1)),
            ((3, 0, -4), (0, 1, 0), (0, 0, 1)),
        ),
        4: (
            ((1, 1, 0), (-1, 1, 0), (0, 0, 2)),
            ((2, 0, -1), (0, 2, 0), (0, 0, 1)),
            ((0, 2, 0), (-2, 2, 0), (0, 0, 1)),
        ),
        5: (
            ((5, 0, -8), (0, 1, 0), (0, 0, 1)),
            ((2, 1, 0), (-1, 2, 0), (0, 0, 1)),
            ((1, 2, 0), (-2, 1, 0), (0, 0, 1)),
            ((0, 1, 0), (-1, 1, 0), (0, 0, 5)),
        ),
        7: (
            ((7, 0, -12), (0, 1, 0), (0, 0, 1)),
            ((2, 1, 0), (-1, 3, 0), (0, 0, 1)),
        ),
        9: (((2, -1, 0), (1, 1, 0), (0, 0, 3)),),
    }
    return extra.get(n, ())


@lru_cache(maxsize=None)
def _candidate_P_matrices(n):
    """Enumerate integer candidate ``P`` matrices with determinant ``n``.

    The candidate pool is:
    - ``signed_perm * HNF`` for every 3x3 Hermite normal form with determinant
      ``n``
    - the same signed-permutation augmentation applied to
      ``_extra_index_bases(n)``, which captures the specific det>1 basis
      families that the plain HNF construction misses in the ITA tables

    The result is deduplicated exactly and sorted by ``_canon_score()`` so
    that the most identity-like small-integer matrices are considered first.
    Search completeness does not depend on that order; it only affects how
    quickly the common cases are found.
    """
    seen = set()
    result = []

    def _add(M):
        key = tuple(M[i][j] for i in range(3) for j in range(3))
        if key not in seen:
            seen.add(key)
            result.append([list(row) for row in M])

    if n == 1:
        # Identity first, then remaining signed permutation matrices
        _add([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        for M in _get_signed_perms():
            _add(M)
        for base in _extra_index_bases(n):
            _add([list(row) for row in base])
    else:
        hnfs = _hermite_normal_forms(n)
        for hnf in hnfs:
            for spm in _get_signed_perms():
                _add(_mul3(spm, hnf))
        for base in _extra_index_bases(n):
            base_list = [list(row) for row in base]
            for spm in _get_signed_perms():
                _add(_mul3(spm, base_list))

    # Sort: identity-like (smallest diagonal deviation) first, then lex
    result.sort(key=_canon_score)
    return result


@lru_cache(maxsize=None)
def _q_candidate_matrices(n):
    """Enumerate cached primitive-setting ``Q`` candidates with determinant ``n``.

    ``Q`` matrices are built as ``U * H``, where ``U`` comes from the bounded
    unimodular pool and ``H`` is a 3x3 Hermite normal form of determinant
    ``n``.  This is the exhaustive primitive-basis search used for
    centering-change pairs after converting back through the z-to-primitive
    change-of-basis matrices.

    The expansion is expensive, so it is cached per determinant.  The returned
    order is deterministic first-seen order; no extra sorting is done because
    completeness and final representative ranking are handled later.
    """
    seen = set()
    result = []
    hnfs = _hermite_normal_forms(n)
    for U in _get_unimodular_bounded():
        for H in hnfs:
            Q = _mul3(U, H)
            key = tuple(Q[i][j] for i in range(3) for j in range(3))
            if key not in seen:
                seen.add(key)
                result.append([list(row) for row in Q])
    return result


def _point_group_rots(sg):
    """Return the unique proper point-group rotations of ``sg`` as 3x3 integers.

    This helper is currently retained as a diagnostic/experimental utility.  It
    is not part of the main candidate enumeration path, but it remains useful
    when comparing the search basis against a space group's native rotational
    symmetries.
    """
    seen = set()
    rots = []
    for i in range(sg.order_z()):
        op = sg(i)
        r = op.r()
        if r.den() != 1:
            continue
        R = tuple(r.num())
        det = (
            R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6])
        )
        if det != 1:
            continue
        if R not in seen:
            seen.add(R)
            rots.append([[R[3 * i + j] for j in range(3)] for i in range(3)])
    return rots


# ---------------------------------------------------------------------------
# Lattice compatibility pre-filter
# ---------------------------------------------------------------------------


def _lattice_compat(P, cen_G, cen_H):
    """Check that P * v_H is a G-centering vector for every H-centering v_H.

    cen_G, cen_H: lists of Fraction 3-tuples (including (0,0,0)).
    """
    P_frac = _frac_mat(P)
    cen_G_set = set(cen_G)

    for v_H in cen_H:
        if all(x == Fraction(0) for x in v_H):
            continue  # (0,0,0) always maps to (0,0,0)
        Pv = _mv3(P_frac, list(v_H))
        Pv_mod = tuple(x % 1 for x in Pv)
        if Pv_mod not in cen_G_set:
            return False
    return True


def _lattice_compat_scaled(P_int_np, scale, cen_G_nums, cen_H_nums):
    """Integer-grid version of _lattice_compat.

    P_int_np represents P * scale as an integer 3x3 matrix.  Centering vectors
    are encoded on the _TRANS_DEN grid.
    """
    mod = scale * _TRANS_DEN
    cen_G_scaled = {tuple((scale * v[i]) % mod for i in range(3)) for v in cen_G_nums}
    zero = (0, 0, 0)

    for v_H in cen_H_nums:
        if v_H == zero:
            continue
        v_H_np = np.array(v_H, dtype=np.int64)
        Pv = P_int_np @ v_H_np
        Pv_key = tuple(int(x) % mod for x in Pv)
        if Pv_key not in cen_G_scaled:
            return False
    return True


# ---------------------------------------------------------------------------
# Subgroup check via numpy integer arithmetic (fast)
# ---------------------------------------------------------------------------


def _precompute_g_ops(sg_G):
    """Encode G's symmetry operations into exact integer lookup keys.

    Each operation is stored as ``(r_key, t_key)`` where:
    - ``r_key`` is the flattened 3x3 integer rotation matrix
    - ``t_key`` is the translation vector on the shared ``_TRANS_DEN`` grid

    This representation is the backbone of the exact subgroup checks.  By
    reducing every operation to hashable integer tuples once, the inner loops
    can perform only integer arithmetic and set lookups.
    """
    ops = set()
    for op in sg_G:
        r = tuple(int(round(x)) for x in op.r().as_double())
        t = tuple(int(round(x * _TRANS_DEN)) % _TRANS_DEN for x in op.t().as_double())
        ops.add((r, t))
    return ops


def _group_g_ops_by_rotation(g_ops_set):
    """Re-index ``g_ops_set`` by rotation for inner-loop translation tests.

    The subgroup congruence filters repeatedly ask:
    "for this derived rotation, which translations are allowed in G?"
    Storing the data as ``{r_key: {t_key, ...}}`` avoids rebuilding combined
    ``(rotation, translation)`` tuples during every shift test.
    """
    grouped = {}
    for r_key, t_key in g_ops_set:
        grouped.setdefault(r_key, set()).add(t_key)
    return grouped


def _precompute_h_ops(sg_H):
    """Precompute H's symmetry operations in array form for repeated transforms.

    Returns ``[(R_H_np, t_H_n_np), ...]`` with ``int64`` NumPy arrays.  The
    actual subgroup search is still exact integer arithmetic; NumPy is used here
    only where dense tiny-matrix products are repeatedly applied to many
    candidates and the arrays are already available.
    """
    ops = []
    for op in sg_H:
        R = np.array([round(x) for x in op.r().as_double()], dtype=np.int64).reshape(3, 3)
        t_n = np.array([round(x * _TRANS_DEN) for x in op.t().as_double()], dtype=np.int64)
        ops.append((R, t_n))
    return ops


_I3_NP = np.eye(3, dtype=np.int64)


def _rot_and_inject_ok(h_ops_np, P):
    """p-independent pre-check: returns True only if, for every H-op,
    R_G = P @ R_H @ P_adj / det is an integer matrix.

    Changing p cannot fix a rotation failure, so P matrices that fail need not
    be retried with non-trivial origin shifts.
    """
    det = _det3(P)
    if det == 0:
        return False
    P_np = np.array([[P[i][j] for j in range(3)] for i in range(3)], dtype=np.int64)
    P_adj = np.array(_adj3(P), dtype=np.int64)

    for R_H, t_H_n in h_ops_np:
        R_G_det = P_np @ R_H @ P_adj
        if np.any(R_G_det % det != 0):
            return False  # non-integer rotation
    return True


def _rot_inject_dedup_key_precomputed(h_ops_np, P_np, P_adj, det, mod_base):
    """Precomputed-matrix variant of _rot_inject_dedup_key."""
    dedup_parts = []
    mod_val = mod_base * abs(det)
    for R_H, t_H_n in h_ops_np:
        R_G_det = P_np @ R_H @ P_adj
        if np.any(R_G_det % det != 0):
            return False, None
        R_G = R_G_det // det
        r_key = tuple(int(x) for x in R_G.flatten())
        Pt_H = P_np @ t_H_n
        dedup_parts.append((r_key, tuple(int(x) % mod_val for x in Pt_H)))
    return True, frozenset(dedup_parts)


def _prepare_candidate_ops_precomputed(h_ops_np, P_np, P_adj, det, mod_base):
    """Precompute all p-independent data for a candidate transform matrix.

    For each H operation this derives:
    - ``R_G`` (the induced rotation in G), rejecting the candidate if the
      rotation is not integral
    - ``A = I - R_G``
    - ``base = P * t_H`` on the chosen integer grid

    The returned ``prepared_ops`` list contains ``(r_key, A_flat, base)``
    tuples.  Once this preparation is done, every later origin-shift check is
    reduced to plugging a candidate ``p`` into

        t_G = A * p + base

    and performing a translation-set lookup.  This is the key optimization that
    prevents the code from recomputing ``P * R_H * P^-1`` for every trial shift.

    ``dedup_key`` summarizes the p-independent subgroup behavior of the
    candidate.  Two candidates with the same key are equivalent for all tested
    shifts, so only one needs to continue through the expensive path.
    """
    dedup_parts = []
    prepared_ops = []
    mod_val = mod_base * abs(det)

    for R_H, t_H_n in h_ops_np:
        R_G_det = P_np @ R_H @ P_adj
        g00 = int(R_G_det[0, 0])
        g01 = int(R_G_det[0, 1])
        g02 = int(R_G_det[0, 2])
        g10 = int(R_G_det[1, 0])
        g11 = int(R_G_det[1, 1])
        g12 = int(R_G_det[1, 2])
        g20 = int(R_G_det[2, 0])
        g21 = int(R_G_det[2, 1])
        g22 = int(R_G_det[2, 2])
        if (
            g00 % det
            or g01 % det
            or g02 % det
            or g10 % det
            or g11 % det
            or g12 % det
            or g20 % det
            or g21 % det
            or g22 % det
        ):
            return False, None, None
        r00 = g00 // det
        r01 = g01 // det
        r02 = g02 // det
        r10 = g10 // det
        r11 = g11 // det
        r12 = g12 // det
        r20 = g20 // det
        r21 = g21 // det
        r22 = g22 // det
        r_key = (r00, r01, r02, r10, r11, r12, r20, r21, r22)
        A_flat = (
            1 - r00,
            -r01,
            -r02,
            -r10,
            1 - r11,
            -r12,
            -r20,
            -r21,
            1 - r22,
        )
        base = P_np @ t_H_n
        base_3 = (int(base[0]), int(base[1]), int(base[2]))
        prepared_ops.append((r_key, A_flat, base_3))
        dedup_parts.append((r_key, tuple(int(x) % mod_val for x in base_3)))

    return True, frozenset(dedup_parts), prepared_ops


def _check_prepared_ops_fast(g_ops_by_rot, prepared_ops, p_n):
    """Evaluate a prepared integer candidate for one exact origin shift.

    This is the cheap inner-loop check after ``_prepare_candidate_ops_precomputed``.
    It performs only integer arithmetic on the shared translation grid and then
    checks membership in ``g_ops_by_rot``.
    """
    p0, p1, p2 = p_n
    for r_key, A, base in prepared_ops:
        t0 = (A[0] * p0 + A[1] * p1 + A[2] * p2 + base[0]) % _TRANS_DEN
        t1 = (A[3] * p0 + A[4] * p1 + A[5] * p2 + base[1]) % _TRANS_DEN
        t2 = (A[6] * p0 + A[7] * p1 + A[8] * p2 + base[2]) % _TRANS_DEN
        t_set = g_ops_by_rot.get(r_key)
        if t_set is None or (t0, t1, t2) not in t_set:
            return False
    return True


def _check_prepared_ops_frac(g_ops_by_rot, prepared_ops, lcd, p_den_lcd):
    """Evaluate a prepared fractional candidate for one exact origin shift.

    ``prepared_ops`` is still integer data, but the candidate ``P`` was scaled
    by ``lcd``.  The extra divisibility test by ``lcd`` ensures that the
    resulting translation is crystallographic before it is reduced back to the
    common ``_TRANS_DEN`` grid.
    """
    p0, p1, p2 = p_den_lcd
    for r_key, A, base in prepared_ops:
        n0 = A[0] * p0 + A[1] * p1 + A[2] * p2 + base[0]
        n1 = A[3] * p0 + A[4] * p1 + A[5] * p2 + base[1]
        n2 = A[6] * p0 + A[7] * p1 + A[8] * p2 + base[2]
        if n0 % lcd != 0 or n1 % lcd != 0 or n2 % lcd != 0:
            return False
        t0 = (n0 // lcd) % _TRANS_DEN
        t1 = (n1 // lcd) % _TRANS_DEN
        t2 = (n2 // lcd) % _TRANS_DEN
        t_set = g_ops_by_rot.get(r_key)
        if t_set is None or (t0, t1, t2) not in t_set:
            return False
    return True


def _filter_shift_pairs_fast(g_ops_by_rot, prepared_ops, shift_pairs):
    """Intersect all subgroup congruences for an integer candidate shift search.

    This is the replacement for the old "run the full subgroup check for every
    non-trivial p" brute-force loop.  For the fixed candidate matrix, each
    prepared H operation contributes an exact congruence constraint on ``p``.
    The function applies those constraints in order of increasing allowed
    translation-set size, which tends to eliminate invalid shifts quickly while
    remaining exact and exhaustive.

    ``shift_pairs`` is an ordered list of ``(p_object, p_integer_encoding)``.
    The output preserves that order, so callers can still choose "the first
    valid non-trivial shift" with the same semantics as before.
    """
    constraints = []
    for r_key, A, base in prepared_ops:
        t_set = g_ops_by_rot.get(r_key)
        if t_set is None:
            return []
        constraints.append((len(t_set), A, base, t_set))

    constraints.sort(key=lambda item: item[0])
    survivors = shift_pairs

    for _size, A, base, t_set in constraints:
        next_survivors = []
        for p_obj, p_n in survivors:
            p0, p1, p2 = p_n
            t0 = (A[0] * p0 + A[1] * p1 + A[2] * p2 + base[0]) % _TRANS_DEN
            t1 = (A[3] * p0 + A[4] * p1 + A[5] * p2 + base[1]) % _TRANS_DEN
            t2 = (A[6] * p0 + A[7] * p1 + A[8] * p2 + base[2]) % _TRANS_DEN
            if (t0, t1, t2) in t_set:
                next_survivors.append((p_obj, p_n))
        survivors = next_survivors
        if not survivors:
            break

    return survivors


def _filter_shift_pairs_frac(g_ops_by_rot, prepared_ops, lcd, shift_pairs):
    """Fractional-``P`` analogue of ``_filter_shift_pairs_fast()``.

    The logic is the same, but every candidate shift first has to pass the
    divisibility test induced by the scaling factor ``lcd`` before its reduced
    translation can be compared against G's allowed translation set.
    """
    constraints = []
    for r_key, A, base in prepared_ops:
        t_set = g_ops_by_rot.get(r_key)
        if t_set is None:
            return []
        constraints.append((len(t_set), A, base, t_set))

    constraints.sort(key=lambda item: item[0])
    survivors = shift_pairs

    for _size, A, base, t_set in constraints:
        next_survivors = []
        for p_obj, p_den_lcd in survivors:
            p0, p1, p2 = p_den_lcd
            n0 = A[0] * p0 + A[1] * p1 + A[2] * p2 + base[0]
            n1 = A[3] * p0 + A[4] * p1 + A[5] * p2 + base[1]
            n2 = A[6] * p0 + A[7] * p1 + A[8] * p2 + base[2]
            if n0 % lcd != 0 or n1 % lcd != 0 or n2 % lcd != 0:
                continue
            t0 = (n0 // lcd) % _TRANS_DEN
            t1 = (n1 // lcd) % _TRANS_DEN
            t2 = (n2 // lcd) % _TRANS_DEN
            if (t0, t1, t2) in t_set:
                next_survivors.append((p_obj, p_den_lcd))
        survivors = next_survivors
        if not survivors:
            break

    return survivors


def _check_subgroup_exact(g_ops_set, h_ops_np, P, p):
    """Verify rational affine subgroup inclusion, including unit translations."""
    P = [[Fraction(value) for value in row] for row in P]
    p = [Fraction(value) for value in p]
    determinant = _det3(P)
    if determinant == 0:
        return False
    inverse = [[value / determinant for value in row] for row in _adj3(P)]
    identity = tuple(int(i == j) for i in range(3) for j in range(3))

    def belongs(rotation, translation):
        flattened = tuple(value for row in rotation for value in row)
        encoded = tuple(value * _TRANS_DEN for value in translation)
        if any(Fraction(value).denominator != 1 for value in flattened + encoded):
            return False
        return (tuple(int(v) for v in flattened), tuple(int(v) % _TRANS_DEN for v in encoded)) in g_ops_set

    # The finite operation table omits the three unit-cell translations.
    identity_matrix = [list(identity[i : i + 3]) for i in range(0, 9, 3)]
    if any(not belongs(identity_matrix, [P[i][j] for i in range(3)]) for j in range(3)):
        return False
    for rotation, translation in h_ops_np:
        mapped_rotation = _mul3(_mul3(P, rotation.tolist()), inverse)
        mapped_translation = _mv3(P, [Fraction(int(v), _TRANS_DEN) for v in translation])
        rotated_origin = _mv3(mapped_rotation, p)
        shifted = [mapped_translation[i] + p[i] - rotated_origin[i] for i in range(3)]
        if not belongs(mapped_rotation, shifted):
            return False
    return True


def _frac_lcd(P_frac):
    """Compute LCD (least common denominator) of all entries in a Fraction matrix."""
    lcd = 1
    for row in P_frac:
        for x in row:
            d = x.denominator
            lcd = lcd * d // gcd(lcd, d)
    return lcd


def _scale_P_to_int(P_frac):
    """Scale a Fraction 3*3 matrix to integer by multiplying by LCD.

    Returns (P_np_int64, P_adj_np_int64, det_int, lcd).
    """
    lcd = _frac_lcd(P_frac)
    P_int = [[int(P_frac[i][j] * lcd) for j in range(3)] for i in range(3)]
    det_int = _det3(P_int)  # = det(P_frac) * lcd^3, always integer
    P_np = np.array(P_int, dtype=np.int64)
    P_adj_np = np.array(_adj3(P_int), dtype=np.int64)
    return P_np, P_adj_np, det_int, lcd


def _rot_and_inject_ok_frac(h_ops_np, P_frac):
    """p-independent pre-check for centering-change P matrices.

    Same logic as _rot_and_inject_ok but works with non-integer P entries
    by scaling to integer via LCD and using numpy int64 arithmetic.
    """
    det = _det3(P_frac)
    if det == 0:
        return False
    P_np, P_adj_np, det_int, _lcd = _scale_P_to_int(P_frac)

    for R_H_np, _t_H_n_np in h_ops_np:
        R_G_det = P_np @ R_H_np @ P_adj_np
        if np.any(R_G_det % det_int != 0):
            return False
    return True


def _rot_inject_dedup_key(h_ops_np, P_list):
    """Combined rotation+injectivity check with dedup key computation.

    Returns (True, dedup_key) if P passes the rotation/injectivity check,
    or (False, None) if it fails.

    The dedup_key is a frozenset of (R_G_tuple, (P @ t_H) mod (_TRANS_DEN*|det|))
    tuples.  Two P matrices with the same dedup_key produce identical
    subgroup check results for any origin shift p, so only one needs to
    be checked in pass 2.
    """
    det = _det3(P_list)
    if det == 0:
        return False, None
    P_np = np.array(P_list, dtype=np.int64)
    P_adj = np.array(_adj3(P_list), dtype=np.int64)
    return _rot_inject_dedup_key_precomputed(h_ops_np, P_np, P_adj, det, _TRANS_DEN)


def _g_lattice_images_in_h_cell(P):
    """Enumerate the finite group P^-1 Z^3 modulo Z^3 exactly.

    This also supports rational P: determinant integrality alone does not
    determine this group's order in nonprimitive coordinate systems.
    """
    det = Fraction(_det3(P))
    if not det:
        raise ValueError("Singular subgroup basis")
    adj = _adj3(P)
    generators = [tuple(Fraction(adj[i][j]) / det % 1 for i in range(3)) for j in range(3)]
    zero = (Fraction(0),) * 3
    seen = {zero}
    queue = [zero]
    for x in queue:
        for g in generators:
            y = tuple((a + b) % 1 for a, b in zip(x, g))
            if y not in seen:
                seen.add(y)
                queue.append(y)
    return sorted(seen)


# ---------------------------------------------------------------------------
# Affine map computation and formatting
# ---------------------------------------------------------------------------


def _affine_coord_str(row, var_names=('x', 'y', 'z')):
    """Format one row of a 3*4 Fraction affine matrix as a coordinate string.

    Example: [0, -1, 0, Fraction(1,2)]  →  '-y+1/2'
    """
    parts = []
    for j, vn in enumerate(var_names):
        c = row[j]
        if c == 0:
            continue
        if c == 1:
            parts.append(f'+{vn}')
        elif c == -1:
            parts.append(f'-{vn}')
        else:
            s = f'+{c}' if c > 0 else str(c)
            parts.append(f'{s}*{vn}')
    const = row[3]
    if const != 0:
        parts.append(f'+{const}' if const > 0 else str(const))
    if not parts:
        return '0'
    s = ''.join(parts)
    return s[1:] if s[0] == '+' else s


def affine_to_xyz_str(affine_3x4, var_names=('x', 'y', 'z')):
    """Format a 3*4 Fraction affine matrix as an 'expr_x,expr_y,expr_z' string.

    This is a public helper for displaying the affine matrices stored in the
    wyckoff_splitting entries returned by baernighausen_step().

    Parameters
    ----------
    affine_3x4 : list of 3 lists of 4 Fraction
        The affine map M; x_H = M[:, :3] @ x_G + M[:, 3].
    var_names : tuple of 3 str
        Names to use for the G-WP coordinate variables (default: 'x', 'y', 'z').

    Example
    -------
    For G-WP 'n' = (0, y, z) in I4/mmm mapping to P4/mmm WP 's':
        affine_to_xyz_str(affine)          →  'y,-x,z'
        affine_to_xyz_str(affine, ('0','y','z'))  (substitute x=0)
    Applying affine to (0, y, z) gives the H-WP 's' canonical position (y, 0, z).
    """
    return ','.join(_affine_coord_str(row, var_names) for row in affine_3x4)


# ---------------------------------------------------------------------------
# Wyckoff splitting computation
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _splitting_wyckoff_data(hall_symbol):
    sgi = sgtbx.space_group_info(symbol="Hall: " + hall_symbol)
    return wyckoff_for_hall(_hall_symbol_to_key(hall_symbol), sgi)


def _exact_group_ops(sg):
    return [
        (
            [[Fraction(op.r().num()[3 * i + j], op.r().den()) for j in range(3)] for i in range(3)],
            [Fraction(v, op.t().den()) for v in op.t().num()],
        )
        for op in sg
    ]


def _representative_affine(first_orbit):
    rep = build_parametric_orbit(first_orbit)
    return [row + [Fraction(0)] * (3 - rep.n_params) for row in rep.matrix], rep.offset


def _act_on_affine(op, affine):
    r, t = op
    a, b = affine
    return _mul3(r, a), [x + y for x, y in zip(_mv3(r, b), t)]


def _symbolic_orbit_key(affine, parent_rep):
    a, b = _act_on_affine(affine, parent_rep)
    return tuple(tuple(row) + (off % 1,) for row, off in zip(a, b))


def _on_representative_branch(affine, parent_rep, target):
    """Move an image onto the target branch using only lattice translations."""
    a, b = affine
    target_rep = build_parametric_orbit(target)
    n = target_rep.n_params
    projector = [
        [
            sum((target_rep.matrix[i][k] * target_rep.decode_matrix[k][j] for k in range(n)), Fraction(0))
            for j in range(3)
        ]
        for i in range(3)
    ]
    image_a, image_b = _act_on_affine(affine, parent_rep)
    if _mul3(projector, image_a) != image_a:
        return None
    # Integer shifts modulo the projector denominator suffice to test every
    # possible lattice translate of a rational representative manifold.
    den = lcm(*(v.denominator for row in projector for v in row))
    d = target_rep.offset
    for shift in product(range(den), repeat=3):
        point = [image_b[i] + shift[i] for i in range(3)]
        projected = [v + d[i] for i, v in enumerate(_mv3(projector, [point[j] - d[j] for j in range(3)]))]
        delta = [projected[i] - point[i] for i in range(3)]
        if all(v.denominator == 1 for v in delta):
            return a, [b[i] + shift[i] + delta[i] for i in range(3)]
    return None


def _wyckoff_splitting(sgi_G, sg_G, sgi_H, sg_H, P, p):
    """Partition transformed symbolic parent orbits into disjoint H-orbits.

    Returned maps act on the published parent ``first_orbit`` coordinates and
    land on the published child representative branch. All partitioning and
    branch tests are exact; a failed group/orbit invariant raises an error.
    """
    g_data = _splitting_wyckoff_data(sgi_G.type().hall_symbol())
    h_data = _splitting_wyckoff_data(sgi_H.type().hall_symbol())
    det = Fraction(_det3(P))
    inv = [[Fraction(v) / det for v in row] for row in _adj3(P)]
    g_ops, h_ops = _exact_group_ops(sg_G), _exact_group_ops(sg_H)
    images = _g_lattice_images_in_h_cell(P)
    p = [Fraction(v) for v in p]
    output = {}
    for letter, wp in g_data.items():
        parent = _representative_affine(wp['first_orbit'])
        points = {}
        for r, t in g_ops:
            a = _mul3(inv, r)
            base = _mv3(inv, [t[i] - p[i] for i in range(3)])
            for image in images:
                affine = a, [base[i] + image[i] for i in range(3)]
                points.setdefault(_symbolic_orbit_key(affine, parent), affine)
        expected = Fraction(wp['multiplicity']) * abs(det)
        if len(points) != expected:
            raise ValueError(f"Invalid transformed orbit size for {letter}: {len(points)} != {expected}")
        pieces = []
        while points:
            seed = points[min(points)]
            orbit = {}
            for op in h_ops:
                affine = _act_on_affine(op, seed)
                orbit.setdefault(_symbolic_orbit_key(affine, parent), affine)
            if not orbit.keys() <= points.keys():
                raise ValueError(f"Child orbit is not a disjoint subset of parent {letter}")
            matches = []
            for child, child_wp in h_data.items():
                if child_wp['multiplicity'] != len(orbit):
                    continue
                for affine in orbit.values():
                    canonical = _on_representative_branch(affine, parent, child_wp['first_orbit'])
                    if canonical is not None:
                        a, b = canonical
                        matches.append((child, child_wp['first_orbit'], [row + [off] for row, off in zip(a, b)]))
                        break
            if len(matches) != 1:
                raise ValueError(f"Expected one child Wyckoff position for {letter}, found {[m[0] for m in matches]}")
            pieces.append(matches[0])
            for key in orbit:
                del points[key]
        output[letter] = sorted(pieces, key=lambda piece: (piece[0], piece[2]))
    return output


# ---------------------------------------------------------------------------
# Splitting signature for deduplication
# ---------------------------------------------------------------------------


def _splitting_signature(splitting):
    """Canonical hashable key for a splitting dict (ignores repr_xyz and affine).

    Uses a sorted tuple of h_letters (not frozenset) so that duplicate entries
    — e.g. two copies of 'u' for a 2:1 orbit ratio — are preserved.
    """
    return frozenset(
        (g_letter, tuple(sorted(h_letter for h_letter, _expr, _affine in h_list)))
        for g_letter, h_list in splitting.items()
    )


# ---------------------------------------------------------------------------
# Origin shift candidates
# ---------------------------------------------------------------------------


def _origin_shifts_p0():
    """Return the trivial p=0 origin shift."""
    return [[Fraction(0), Fraction(0), Fraction(0)]]


def _origin_shifts_nontrivial():
    """Return the deterministic pool of non-trivial origin shifts.

    This is intentionally a finite curated search set, not a generic lattice
    solve.  It is designed to cover the ITA origin conventions that actually
    occur in the dataset while keeping the search space bounded:
    - eighth-based shifts for the many 1/8, 3/8, 5/8, 7/8 cases
    - sixths for the remaining trigonal/hexagonal 1/6 editorial cases
    - thirds for the standard trigonal/hexagonal conventions
    - selected twelfths for the 1/12, 5/12, 7/12, 11/12 editorial cases

    The pool is ordered by construction and deduplicated exactly so that:
    - the congruence filters can preserve the original priority order
    - "first surviving non-trivial shift" remains deterministic
    """
    shifts = []
    seen = set()
    vals_eighths = [
        Fraction(1, 8),
        Fraction(1, 4),
        Fraction(3, 8),
        Fraction(1, 2),
        Fraction(5, 8),
        Fraction(3, 4),
        Fraction(7, 8),
    ]
    vals_sixths = [Fraction(1, 6), Fraction(5, 6)]
    vals_thirds = [Fraction(1, 3), Fraction(2, 3)]
    vals_twelfths = [Fraction(1, 12), Fraction(5, 12), Fraction(7, 12), Fraction(11, 12)]
    zero = Fraction(0)

    def _add(v):
        key = tuple(v)
        if key not in seen:
            seen.add(key)
            shifts.append(list(v))

    # Single-axis
    for v in vals_eighths + vals_sixths + vals_thirds + vals_twelfths:
        _add((v, zero, zero))
        _add((zero, v, zero))
        _add((zero, zero, v))

    # Two-axis: full eighth-grid plus the existing third-based cases.
    for a in vals_eighths:
        for b in vals_eighths:
            _add((a, b, zero))
            _add((a, zero, b))
            _add((zero, a, b))
    for a in vals_thirds:
        for b in vals_thirds:
            _add((a, b, zero))
            _add((a, zero, b))
            _add((zero, a, b))
    for a in vals_sixths:
        for b in vals_sixths:
            _add((a, b, zero))
            _add((a, zero, b))
            _add((zero, a, b))
    for a in vals_sixths + vals_twelfths:
        _add((a, zero, zero))
        _add((zero, a, zero))
        _add((zero, zero, a))

    # Three-axis: eighth-grid only.  This keeps the search tractable while
    # covering the missing 1/8, 3/8, 5/8 patterns in the ITA tables.
    for a in vals_eighths:
        for b in vals_eighths:
            for c in vals_eighths:
                _add((a, b, c))

    return shifts


# ---------------------------------------------------------------------------
# Lookup table of editorial disambiguation choices in ITA tables that are
# underivable by canonicalization.
#
# Maps (from_it, to_it, index) → (P_3x3, p_3vec).
# These are group–subgroup–index triples where ITA's chosen conjugacy class
# representative cannot be selected by the canonicalization scoring rule;
# the choice is an editorial convention in the International Tables.
# ---------------------------------------------------------------------------
# Editorial IT representative choices are data, not algorithm.  They live in
# ``baernighausen_IT_editorial_choices.json`` next to this module so the search
# code remains separate from the evolving set of ITA-specific conventions.
_IT_EDITORIAL_CHOICES_PATH = Path(__file__).with_name('baernighausen_IT_editorial_choices.json')


def _parse_ita_editorial_key(key_str):
    """Parse a compact JSON key ``"from,to,index"`` into an integer triple."""
    parts = key_str.split(',')
    if len(parts) != 3:
        raise ValueError(f'Invalid IT editorial key: {key_str!r}')
    return tuple(int(part) for part in parts)


def _load_ita_editorial_choices():
    """Load IT editorial rank and explicit-hint data from JSON.

    The external file stores every exact rational entry as a string so this
    loader can reconstruct the full ``Fraction`` data without any float
    round-tripping.
    """
    with _IT_EDITORIAL_CHOICES_PATH.open(encoding='utf-8') as f:
        raw = json.load(f)

    version = raw.get('format_version')
    if version != 1:
        raise ValueError(f'Unsupported IT editorial choice file version: {version!r}')

    choice_ranks = {}
    for key_str, rank in raw.get('choice_ranks', {}).items():
        choice_ranks[_parse_ita_editorial_key(key_str)] = int(rank)

    explicit_hints = {}
    for key_str, payload in raw.get('explicit_hints', {}).items():
        key = _parse_ita_editorial_key(key_str)
        P = [[Fraction(value) for value in row] for row in payload['pmat']]
        p = [Fraction(value) for value in payload['pvec']]
        explicit_hints[key] = (P, p)

    return choice_ranks, explicit_hints


# Preferred long-term format: store only the rank of ITA's editorial choice in
# the fully ordered list of valid exact ``(P, p)`` candidates produced by the
# search.  The list is generated only when a rank override is present, so the
# external file can keep growing without changing the search code.
# The stored ranks are therefore coupled to the current deterministic search and
# scoring order; if that ordering changes, the JSON data must be regenerated.
#
# Maps (from_it, to_it, index) → zero-based rank in the sorted exact choice
# list for that triple.
_IT_EDITORIAL_CHOICE_RANKS, _IT_EDITORIAL_HINTS = _load_ita_editorial_choices()

# ---------------------------------------------------------------------------
# Classes of maximal subgroups
#
# The candidate search above selects one embedding per (G, H, index).  A space
# group can have several maximal subgroups of the same type and index that are
# not related by any symmetry of G: Pnma, for instance, has the index-2
# subgroups P2_1/n11 and P112_1/a, both of type P2_1/c.  These are found by
# constructing every maximal subgroup explicitly (``subgroup_embedding``) and
# partitioning them into classes.
#
# Two maximal subgroups are placed in the same class when they are conjugate
# under the group generated by G and the tabulated affine-normalizer coset
# representatives of G.  One record is emitted per class, so every maximal
# subgroup is obtained from a published record by conjugating it with elements
# of G and published normalizer cosets.  For triclinic and monoclinic groups
# the tabulated normalizer cosets are a bounded selection of an infinite
# group; a subgroup that is equivalent only through an untabulated normalizer
# element is then listed as a class of its own, which is redundant but valid.
# ---------------------------------------------------------------------------

_AFFINE_NORMALIZER_COSETS_PATH = Path(__file__).resolve().parents[2] / 'data' / 'affine_normalizer_cosets.json.gz'
_AFFINE_NORMALIZER_GENERATORS = None

# Bounds on the candidate transformations examined when choosing the published
# representative of an additional class.  They only limit how "nice" the
# chosen (P, p) can be; every class always receives a verified transformation.
_CLASS_MEMBER_LIMIT = 48
_CLASS_TRANSFORMS_PER_MEMBER = 12
_CLASS_SHIFT_LIMIT = 64


def affine_normalizer_generators_from_cosets(coset_data):
    """Extract, per IT number, the affine-normalizer coset representatives of the standard setting.

    ``coset_data`` is the Hall-keyed mapping returned by ``load_json`` for
    ``affine_normalizer_cosets.json.gz``.  The result maps each IT number to a
    tuple of exact ``(W, w)`` pairs expressed in the cctbx reference setting.
    """
    by_number = {}
    for hall_entry, row in coset_data.items():
        by_number.setdefault(int(row['it_number']), []).append((hall_entry, row))
    generators = {}
    for number in range(1, 231):
        reference = sgtbx.space_group_info(number=number).group()
        for hall_entry, row in by_number.get(number, []):
            if sgtbx.space_group(hall_entry.replace('_', ' ')) != reference:
                continue
            ops = []
            for coset in row['affine_normalizer_cosets']:
                affine = coset['affine_transformation']
                ops.append(
                    (
                        tuple(tuple(Fraction(value) for value in matrix_row) for matrix_row in affine['matrix']),
                        tuple(Fraction(value) for value in affine['vector']),
                    )
                )
            generators[number] = tuple(ops)
            break
        else:
            raise RuntimeError(f'No affine-normalizer coset row for the standard setting of SG {number}')
    return generators


def set_affine_normalizer_generators(generators):
    """Install the per-IT-number normalizer generators used to form subgroup classes.

    The generator drivers load ``affine_normalizer_cosets.json.gz`` once (so it
    is recorded as an input of the output file) and pass the extracted
    generators to their worker processes through this function.  Without it
    the data file at its default location is loaded on first use.
    """
    global _AFFINE_NORMALIZER_GENERATORS
    _AFFINE_NORMALIZER_GENERATORS = None if generators is None else dict(generators)
    _maximal_subgroup_classes.cache_clear()


def _affine_normalizer_generators(it_number):
    global _AFFINE_NORMALIZER_GENERATORS
    if _AFFINE_NORMALIZER_GENERATORS is None:
        _AFFINE_NORMALIZER_GENERATORS = affine_normalizer_generators_from_cosets(
            load_json(_AFFINE_NORMALIZER_COSETS_PATH)
        )
    return _AFFINE_NORMALIZER_GENERATORS[int(it_number)]


@lru_cache(maxsize=2)
def _maximal_subgroup_classes(from_sg):
    """Construct all maximal subgroups of ``from_sg`` and partition them into classes.

    Returns a dictionary with:
    ``lookup``        explicit subgroup -> ``(it_number, index, class_position)``
    ``classes``       ``(it_number, index)`` -> list of classes; each class is the
                      sorted list of its member subgroups, and the classes are
                      ordered by their first member
    ``n_conjugates``  explicit subgroup -> number of subgroups conjugate to it under G
    """
    parent = ParentGroup.from_it_number(from_sg)
    subgroups = parent.maximal_subgroups()
    g_generators = parent.conjugation_generators()
    g_labels = conjugation_orbits(subgroups, g_generators)
    class_labels = conjugation_orbits(subgroups, g_generators + list(_affine_normalizer_generators(from_sg)))

    type_of_g_label = {}
    g_sizes = {}
    for label, subgroup in zip(g_labels, subgroups):
        g_sizes[label] = g_sizes.get(label, 0) + 1
        if label not in type_of_g_label:
            type_of_g_label[label] = int(classify_subgroup(subgroup))

    grouped = {}
    for g_label, class_label, subgroup in zip(g_labels, class_labels, subgroups):
        key = (type_of_g_label[g_label], int(subgroup_index(parent.as_subgroup, subgroup)))
        grouped.setdefault(key, {}).setdefault(class_label, []).append(subgroup)

    classes = {}
    lookup = {}
    for key, by_label in grouped.items():
        ordered = sorted(
            (sorted(members, key=lambda sub: sub.sort_key()) for members in by_label.values()),
            key=lambda members: members[0].sort_key(),
        )
        classes[key] = ordered
        for position, members in enumerate(ordered):
            for member in members:
                lookup[member] = (key[0], key[1], position)
    n_conjugates = {subgroup: g_sizes[label] for label, subgroup in zip(g_labels, subgroups)}
    return {'lookup': lookup, 'classes': classes, 'n_conjugates': n_conjugates}


@lru_cache(maxsize=None)
def _normalizer_shift_group(it_number):
    """Discrete normalizer translations of the standard setting of ``it_number``, modulo its lattice.

    Adding one of these to the origin of an embedding leaves the embedded
    subgroup unchanged, so they are free choices when selecting a simple
    origin shift.  At most ``_CLASS_SHIFT_LIMIT`` elements are returned.
    """
    group = sgtbx.space_group_info(number=int(it_number)).group()
    centering = _centering_vecs(group)
    lattice_reps = [tuple(Fraction(v) for v in vec) for vec in centering]
    generators = discrete_normalizer_translations(group)

    def reduce(vec):
        # canonical representative modulo the lattice (unit cell plus centring)
        best = None
        for cen in lattice_reps:
            candidate = tuple((vec[i] + cen[i]) % 1 for i in range(3))
            if best is None or candidate < best:
                best = candidate
        return best

    zero = reduce((Fraction(0), Fraction(0), Fraction(0)))
    elements = [zero]
    seen = {zero}
    frontier = [zero]
    while frontier and len(elements) < _CLASS_SHIFT_LIMIT:
        current = frontier.pop(0)
        for generator in generators:
            image = reduce(tuple(current[i] + generator[i] for i in range(3)))
            if image not in seen:
                seen.add(image)
                elements.append(image)
                frontier.append(image)
                if len(elements) >= _CLASS_SHIFT_LIMIT:
                    break
    return tuple(elements)


def _class_representative_transform(from_sg, to_sg, index, members):
    """Choose a simple exact ``(P, p)`` for a class of maximal subgroups.

    The transformation is derived from the explicit subgroups, not searched
    for: every member of the class (up to ``_CLASS_MEMBER_LIMIT``) is matched
    against the standard setting of ``to_sg``, origin choices are varied by
    the normalizer translations of the subgroup and by lattice translations of
    the parent, and the candidate with the best representative-selection score
    is returned.
    """
    member_set = set(members)
    shifts = _normalizer_shift_group(to_sg)
    score_cache = {}
    best = None
    for member in members[:_CLASS_MEMBER_LIMIT]:
        for matrix, origin in embedding_transforms(member, to_sg, limit=_CLASS_TRANSFORMS_PER_MEMBER):
            P = [list(row) for row in matrix]
            P_key = tuple(tuple(row) for row in matrix)
            P_score = score_cache.get(P_key)
            if P_score is None:
                P_score = score_cache[P_key] = _candidate_P_score(from_sg, to_sg, P)
            for shift in shifts:
                moved = _mv3(P, shift)
                # Reducing modulo 1 conjugates by a lattice translation of the
                # parent, which stays inside the class.
                p = [(origin[i] + moved[i]) % 1 for i in range(3)]
                key = (P_score, _origin_shift_score(p), P_key, tuple(p))
                if best is None or key < best[0]:
                    best = (key, P, p)
    if best is None:
        raise RuntimeError(f'No transformation found for a subgroup class of SG{from_sg}→SG{to_sg} idx={index}')
    _key, P, p = best
    if subgroup_from_transform(to_sg, P, p) not in member_set:
        raise RuntimeError(f'Class representative for SG{from_sg}→SG{to_sg} idx={index} left its class')
    return P, p


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------


def baernighausen_step(from_sg, to_sg, *, indices=None, _return_choice_pairs=False):
    """Compute the subgroup representatives for ``from_sg -> to_sg``.

    The result has one record per class of maximal subgroups at each index at
    which ``to_sg`` is a maximal subgroup of ``from_sg`` (see
    ``_expand_subgroup_classes``), plus the single chosen representative at
    any other searched index.

    The routine searches every ITA index level supported by this generator and,
    for each index, keeps the full set of valid ``(P, p)`` candidates found by
    the search.  It then selects one representative for output using the same
    deterministic policy used throughout this module:
    - a context-aware conventional-basis score
    - then a weaker sign-complexity preference
    - then the generic ``_canon_score(P)`` fallback
    - then a deterministic exact origin-shift order
    - unless an editorial override applies

    Editorial overrides are supported in two forms:
    - ``_IT_EDITORIAL_HINTS`` gives the explicit ITA ``(P, p)``; the candidate
      search is skipped for that index and the hint is verified exactly
    - ``_IT_EDITORIAL_CHOICE_RANKS`` (legacy) selects a zero-based entry from
      the full deterministically sorted exact candidate list for that triple;
      a rank takes precedence over a hint for the same triple

    Both tables are loaded from ``baernighausen_IT_editorial_choices.json``.

    Search structure per index:
    - integer path:
      derive ``det(P)``, enumerate cached integer candidates, reject quickly by
      lattice compatibility and rotation integrality, then test ``p = 0`` and
      finally the surviving non-trivial shifts from the congruence filter
    - centering-change path:
      derive ``det(Q)`` in primitive coordinates, enumerate cached ``Q``
      candidates, convert them back to fractional conventional ``P``, and apply
      the same prepared-ops / congruence-filter machinery on the scaled integer
      representation

    The expensive geometric step, ``_wyckoff_splitting()``, is run only after a
    final representative has been chosen for that index.

    The search preserves every exact representative inside each validated
    deduplication class and always chooses from that full deterministically
    sorted exact candidate list.  This keeps normal generation aligned with the
    editorial-rank tooling: rank ``0`` means "take the first exact candidate"
    in exactly the same list exported by ``generate_baernighausen_std_all.py``.

    Parameters
    ----------
    from_sg : int
        ITA number of the supergroup ``G``.
    to_sg : int
        ITA number of the subgroup ``H``.
    indices : iterable of int, optional
        Restrict the computation to these subgroup indices.  The records for
        the requested indices are identical to those of an unrestricted call;
        the restriction only avoids searching index levels the caller would
        discard, which is the bulk of the cost for low-symmetry subgroups.
    _return_choice_pairs : bool, optional
        Internal maintenance hook.  When true, return a second value mapping
        each successful searched index to the full deterministically sorted
        exact ``(P, p)`` candidate list already used by the normal selection
        path.  Normal callers should leave this at the default ``False``.

    Returns
    -------
    list[dict]
        The list is ordered by increasing index and, within an index, by
        ``conjugacy_class``.  Each dictionary contains ``index``, ``pmat``,
        ``pvec`` and ``wyckoff_splitting``; ``subgroup_type`` and
        ``k_subtype`` for t- and k-subgroups; and, at maximal-subgroup
        indices, ``conjugacy_class`` (1 for the chosen representative),
        ``n_conjugate_subgroups`` (subgroups conjugate under G to the listed
        one) and ``n_equivalent_subgroups`` (subgroups in the whole class).
    tuple[list[dict], dict[int, list[tuple[list[list[Fraction]], list[Fraction]]]]]
        Only when ``_return_choice_pairs`` is true.  The first item is the
        normal result list; the second maps each successful index to the exact
        sorted choice list that the editorial rank table indexes into.

    Returns an empty list if no searched index level yields a valid subgroup
    embedding and ``to_sg`` is not a maximal subgroup of ``from_sg``.
    """
    sgi_G = sgtbx.space_group_info(number=from_sg)
    sgi_H = sgtbx.space_group_info(number=to_sg)
    sg_G = sgi_G.type().group()
    sg_H = sgi_H.type().group()

    # Precompute once for the fast numpy subgroup check
    g_ops_set = _precompute_g_ops(sg_G)
    g_ops_by_rot = _group_g_ops_by_rotation(g_ops_set)
    h_ops_np = _precompute_h_ops(sg_H)

    # Centering vectors and order decomposition
    cen_G = _centering_vecs(sg_G)
    cen_H = _centering_vecs(sg_H)

    order_G = sg_G.order_z()
    order_H = sg_H.order_z()
    n_ltr_G = len(cen_G)  # centering multiplicity
    n_ltr_H = len(cen_H)
    n_smx_G = order_G // n_ltr_G  # point-group order
    n_smx_H = order_H // n_ltr_H

    # idx_ratio as Fraction to handle centering changes
    idx_ratio = Fraction(order_G, order_H)

    # Centering-change detection: different centering vectors
    is_centering_change = set(cen_G) != set(cen_H)
    Z_G_inv = Z_H = None
    z_G_inv_np = z_H_np = None
    total_z_scale = 1
    if is_centering_change:
        _Z_G, Z_G_inv = _get_z_matrices(sg_G)
        Z_H, _Z_H_inv = _get_z_matrices(sg_H)
        # Precompute Z matrices as numpy int64 for fast Q-based path.
        # P_scaled = z_G_inv_np @ Q @ z_H_np  equals  P_frac * total_z_scale.
        lcd_G_inv = _frac_lcd(Z_G_inv)
        lcd_H = _frac_lcd(Z_H)
        total_z_scale = lcd_G_inv * lcd_H
        z_G_inv_np = np.array([[int(Z_G_inv[i][j] * lcd_G_inv) for j in range(3)] for i in range(3)], dtype=np.int64)
        z_H_np = np.array([[int(Z_H[i][j] * lcd_H) for j in range(3)] for i in range(3)], dtype=np.int64)

    # -----------------------------------------------------------------------
    # For each det level, collect ALL valid (P, p) pairs and pick the best
    # representative by the full deterministic context-aware score, or use the
    # editorial lookup table for pairs where ITA's choice is still underivable
    # by scoring.
    #
    # This search selects one embedding per (G, H, index).  The remaining
    # classes of maximal subgroups are added by _expand_subgroup_classes().
    # -----------------------------------------------------------------------
    results = []
    choice_pairs_by_index = {} if _return_choice_pairs else None

    p0 = _origin_shifts_p0()[0]  # [Fraction(0), Fraction(0), Fraction(0)]
    p0_n = (0, 0, 0)
    p_nontrivial = _origin_shifts_nontrivial()
    p_nontrivial_n = [tuple(int(v * _TRANS_DEN) for v in p) for p in p_nontrivial]
    p_nontrivial_pairs = list(zip(p_nontrivial, p_nontrivial_n))
    cen_G_nums = _centering_num_tuples(cen_G)
    cen_H_nums = _centering_num_tuples(cen_H)
    if is_centering_change:
        p0_scaled_n = tuple(v * total_z_scale for v in p0_n)
        p_nontrivial_scaled_n = [tuple(v * total_z_scale for v in p_n) for p_n in p_nontrivial_n]
        p_nontrivial_scaled_pairs = list(zip(p_nontrivial, p_nontrivial_scaled_n))
    else:
        p0_scaled_n = None
        p_nontrivial_scaled_n = []
        p_nontrivial_scaled_pairs = []

    # Search all ITA-tabulated index levels.  For each index, compute the
    # required det(P) (same-centering) or det(Q) (centering-change) and
    # skip if not achievable with integer matrices of det ≤ 9.
    _COVERED_INDICES = frozenset({1, 2, 3, 4, 5, 7, 9})
    wanted_indices = None if indices is None else frozenset(int(index) for index in indices)

    for index in sorted(_COVERED_INDICES):
        if wanted_indices is not None and index not in wanted_indices:
            continue

        # Editorial overrides come in two layers:
        # - rank-based: select from the full sorted exact candidate list
        # - explicit: inject the exact ITA (P, p) for the small set of
        #   remaining non-rankable editorial choices
        choice_rank = _IT_EDITORIAL_CHOICE_RANKS.get((from_sg, to_sg, index))
        if choice_rank is None:
            hint = _IT_EDITORIAL_HINTS.get((from_sg, to_sg, index))
        else:
            hint = None

        if hint is not None:
            hint_P, hint_p = hint
            # Certify the entire infinite subgroup and the stated index.
            _hint_ok = abs(Fraction(_det3(hint_P))) * idx_ratio == index and _check_subgroup_exact(
                g_ops_set, h_ops_np, hint_P, hint_p
            )
            if not _hint_ok:
                raise RuntimeError(
                    f"Editorial hint for SG{from_sg}→SG{to_sg} idx={index} "
                    f"(P={hint_P}, p={hint_p}) failed subgroup verification"
                )
            splitting = _wyckoff_splitting(sgi_G, sg_G, sgi_H, sg_H, hint_P, hint_p)
            subgroup_type, k_subtype = _subgroup_classification(n_smx_G, n_smx_H, n_ltr_G, n_ltr_H, hint_P)
            results.append(
                {
                    "index": index,
                    **({"subgroup_type": subgroup_type, "k_subtype": k_subtype} if subgroup_type else {}),
                    "pmat": _exact_matrix_strings(hint_P),
                    "pvec": _exact_vector_strings(hint_p),
                    "wyckoff_splitting": splitting,
                }
            )
            if choice_pairs_by_index is not None:
                choice_pairs_by_index[index] = [(hint_P, hint_p)]
            continue

        valid_pairs = []  # list of one surviving representative per class
        rank_pairs = []  # full exact candidate list for this index
        rank_pairs_seen = set()

        # --- Integer path (always attempted) ---
        # det(P) = index / idx_ratio; must be a positive integer ≤ 9.
        det_P = Fraction(index) / idx_ratio
        if det_P.denominator == 1 and 1 <= int(det_P) <= 9:
            n = int(det_P)

            candidates = _candidate_P_matrices(n)
            dedup_best = {}
            for P in candidates:
                P_np = np.array(P, dtype=np.int64)
                if not _lattice_compat_scaled(P_np, 1, cen_G_nums, cen_H_nums):
                    continue
                P_adj = np.array(_adj3(P), dtype=np.int64)
                ok, dedup_key, prepared_ops = _prepare_candidate_ops_precomputed(h_ops_np, P_np, P_adj, n, _TRANS_DEN)
                if not ok:
                    continue
                cand_score = _candidate_P_score(from_sg, to_sg, P)
                prev = dedup_best.get(dedup_key)
                if prev is None:
                    dedup_best[dedup_key] = [
                        cand_score,
                        P,
                        prepared_ops,
                        [P] if rank_pairs is not None else None,
                    ]
                    continue
                if rank_pairs is not None:
                    prev[3].append(P)
                if cand_score < prev[0]:
                    prev[0] = cand_score
                    prev[1] = P
                    prev[2] = prepared_ops

            for _cand_score, P, prepared_ops, P_class in sorted(dedup_best.values(), key=lambda item: item[0]):
                p0_ok = _check_prepared_ops_fast(g_ops_by_rot, prepared_ops, p0_n)
                survivors = []
                if rank_pairs is not None:
                    survivors = _filter_shift_pairs_fast(g_ops_by_rot, prepared_ops, p_nontrivial_pairs)
                elif not p0_ok:
                    survivors = _filter_shift_pairs_fast(g_ops_by_rot, prepared_ops, p_nontrivial_pairs)

                selected_p = None
                if p0_ok:
                    selected_p = p0
                    if rank_pairs is not None:
                        _append_ranked_choice_pairs(rank_pairs, rank_pairs_seen, P_class, p0)
                else:
                    if survivors:
                        selected_p = survivors[0][0]
                if rank_pairs is not None and survivors:
                    for survivor_p, _survivor_p_n in survivors:
                        _append_ranked_choice_pairs(rank_pairs, rank_pairs_seen, P_class, survivor_p)
                if selected_p is None:
                    continue
                valid_pairs.append((P, selected_p))

            # Fallback: if standard signed_perm * HNF found nothing at
            # det=1, try broader unimodular candidates.  Only det=1 needs
            # this because for det>1 the signed_perm * HNF pool is already
            # diverse.  Skipping det>1 avoids a costly search at every
            # (G, H, index) that simply has no subgroup relation.
            if not valid_pairs and n == 1:
                hnfs = _hermite_normal_forms(n)
                seen = set(tuple(P[i][j] for i in range(3) for j in range(3)) for P in candidates)
                # Build candidates, dedup by rotation-injection key
                # to avoid redundant expensive subgroup checks while keeping
                # the best representative in each deduplication class.
                dedup_best = {}
                for U in _get_unimodular_bounded():
                    for H in hnfs:
                        P = _mul3(U, H)
                        key = tuple(P[i][j] for i in range(3) for j in range(3))
                        if key in seen:
                            continue
                        seen.add(key)
                        P_np = np.array(P, dtype=np.int64)
                        if not _lattice_compat_scaled(P_np, 1, cen_G_nums, cen_H_nums):
                            continue
                        P_adj = np.array(_adj3(P), dtype=np.int64)
                        ok, dk, prepared_ops = _prepare_candidate_ops_precomputed(h_ops_np, P_np, P_adj, n, _TRANS_DEN)
                        if not ok:
                            continue
                        cand_score = _candidate_P_score(from_sg, to_sg, P)
                        prev = dedup_best.get(dk)
                        if prev is None:
                            dedup_best[dk] = [
                                cand_score,
                                P,
                                prepared_ops,
                                [P] if rank_pairs is not None else None,
                            ]
                            continue
                        if rank_pairs is not None:
                            prev[3].append(P)
                        if cand_score < prev[0]:
                            prev[0] = cand_score
                            prev[1] = P
                            prev[2] = prepared_ops

                for _cand_score, P, prepared_ops, P_class in sorted(dedup_best.values(), key=lambda item: item[0]):
                    p0_ok = _check_prepared_ops_fast(g_ops_by_rot, prepared_ops, p0_n)
                    survivors = []
                    if rank_pairs is not None:
                        survivors = _filter_shift_pairs_fast(g_ops_by_rot, prepared_ops, p_nontrivial_pairs)
                    elif not p0_ok:
                        survivors = _filter_shift_pairs_fast(g_ops_by_rot, prepared_ops, p_nontrivial_pairs)

                    selected_p = None
                    if p0_ok:
                        selected_p = p0
                        if rank_pairs is not None:
                            _append_ranked_choice_pairs(rank_pairs, rank_pairs_seen, P_class, p0)
                    else:
                        if survivors:
                            selected_p = survivors[0][0]
                    if rank_pairs is not None and survivors:
                        for survivor_p, _survivor_p_n in survivors:
                            _append_ranked_choice_pairs(rank_pairs, rank_pairs_seen, P_class, survivor_p)
                    if selected_p is None:
                        continue
                    valid_pairs.append((P, selected_p))

        # --- Centering-change Q-based path (additional) ---
        # Searches P = Z_G_inv · Q · Z_H where Q is an integer matrix in
        # primitive settings.  Finds transformations outside the HNF*signed_perm
        # candidate pool (e.g. non-standard basis changes) and fractional P.
        if is_centering_change:
            assert z_G_inv_np is not None and z_H_np is not None
            det_Q = Fraction(index * n_smx_H, n_smx_G)
            if det_Q.denominator == 1 and 1 <= int(det_Q) <= 9:
                det_Q_int = int(det_Q)
                q_best = {}
                for Q in _q_candidate_matrices(det_Q_int):
                    # P_scaled = z_G_inv_np @ Q @ z_H_np = P_frac * total_z_scale
                    Q_np = np.array(Q, dtype=np.int64)
                    P_scaled_np = z_G_inv_np @ Q_np @ z_H_np
                    P_scaled_list = [[int(P_scaled_np[i][j]) for j in range(3)] for i in range(3)]
                    P_adj_np = np.array(_adj3(P_scaled_list), dtype=np.int64)
                    det_int = _det3(P_scaled_list)

                    # Combined rotation/injectivity check + dedup.
                    # P matrices with the same dedup key produce identical
                    # subgroup results for any origin shift p.
                    ok, dedup_key, prepared_ops = _prepare_candidate_ops_precomputed(
                        h_ops_np, P_scaled_np, P_adj_np, det_int, _TRANS_DEN
                    )
                    if not ok:
                        continue

                    if not _lattice_compat_scaled(P_scaled_np, total_z_scale, cen_G_nums, cen_H_nums):
                        continue

                    P_frac = [[Fraction(P_scaled_list[i][j], total_z_scale) for j in range(3)] for i in range(3)]
                    cand_score = _candidate_P_score(from_sg, to_sg, P_frac)
                    prev = q_best.get(dedup_key)
                    if prev is None:
                        q_best[dedup_key] = [
                            cand_score,
                            P_frac,
                            prepared_ops,
                            [P_frac] if rank_pairs is not None else None,
                        ]
                        continue
                    if rank_pairs is not None:
                        prev[3].append(P_frac)
                    if cand_score < prev[0]:
                        prev[0] = cand_score
                        prev[1] = P_frac
                        prev[2] = prepared_ops

                for _cand_score, P_frac, prepared_ops, P_class in sorted(q_best.values(), key=lambda item: item[0]):
                    p0_ok = _check_prepared_ops_frac(g_ops_by_rot, prepared_ops, total_z_scale, p0_scaled_n)
                    survivors = []
                    if rank_pairs is not None:
                        survivors = _filter_shift_pairs_frac(
                            g_ops_by_rot,
                            prepared_ops,
                            total_z_scale,
                            p_nontrivial_scaled_pairs,
                        )
                    elif not p0_ok:
                        survivors = _filter_shift_pairs_frac(
                            g_ops_by_rot,
                            prepared_ops,
                            total_z_scale,
                            p_nontrivial_scaled_pairs,
                        )

                    selected_p = None
                    if p0_ok:
                        selected_p = p0
                        if rank_pairs is not None:
                            _append_ranked_choice_pairs(rank_pairs, rank_pairs_seen, P_class, p0)
                    else:
                        if survivors:
                            selected_p = survivors[0][0]
                    if rank_pairs is not None and survivors:
                        for survivor_p, _survivor_p_n in survivors:
                            _append_ranked_choice_pairs(rank_pairs, rank_pairs_seen, P_class, survivor_p)
                    if selected_p is None:
                        continue
                    valid_pairs.append((P_frac, selected_p))

        # Pick from the full exact candidate list.  The default choice is rank
        # 0; the editorial table can choose any later exact candidate.
        if rank_pairs:
            choice_pairs = _sort_exact_choice_pairs(from_sg, to_sg, index, rank_pairs)
            if choice_pairs_by_index is not None:
                choice_pairs_by_index[index] = list(choice_pairs)
            choice_idx = 0 if choice_rank is None else choice_rank
            if not 0 <= choice_idx < len(choice_pairs):
                raise RuntimeError(
                    f"Editorial rank for SG{from_sg}→SG{to_sg} idx={index} "
                    f"requested candidate {choice_idx}, but only "
                    f"{len(choice_pairs)} exact candidates were found"
                )
            best_P, best_p = choice_pairs[choice_idx]
            if not _check_subgroup_exact(g_ops_set, h_ops_np, best_P, best_p):
                raise RuntimeError("Chosen transform failed exact infinite-group inclusion")
            splitting = _wyckoff_splitting(sgi_G, sg_G, sgi_H, sg_H, best_P, best_p)
            subgroup_type, k_subtype = _subgroup_classification(n_smx_G, n_smx_H, n_ltr_G, n_ltr_H, best_P)
            results.append(
                {
                    "index": index,
                    **({"subgroup_type": subgroup_type, "k_subtype": k_subtype} if subgroup_type else {}),
                    "pmat": _exact_matrix_strings(best_P),
                    "pvec": _exact_vector_strings(best_p),
                    "wyckoff_splitting": splitting,
                }
            )

    if choice_pairs_by_index is not None:
        # Maintenance export of the raw candidate ordering: classes are not expanded.
        return results, choice_pairs_by_index

    def _record(index, P, p, class_fields):
        if abs(Fraction(_det3(P))) * idx_ratio != index or not _check_subgroup_exact(g_ops_set, h_ops_np, P, p):
            raise RuntimeError(
                f"Class representative for SG{from_sg}→SG{to_sg} idx={index} "
                f"(P={P}, p={p}) failed subgroup verification"
            )
        splitting = _wyckoff_splitting(sgi_G, sg_G, sgi_H, sg_H, P, p)
        subgroup_type, k_subtype = _subgroup_classification(n_smx_G, n_smx_H, n_ltr_G, n_ltr_H, P)
        return {
            "index": index,
            **({"subgroup_type": subgroup_type, "k_subtype": k_subtype} if subgroup_type else {}),
            **class_fields,
            "pmat": _exact_matrix_strings(P),
            "pvec": _exact_vector_strings(p),
            "wyckoff_splitting": splitting,
        }

    return _expand_subgroup_classes(from_sg, to_sg, results, _record, wanted_indices)


def _expand_subgroup_classes(from_sg, to_sg, results, make_record, wanted_indices=None):
    """Add class metadata to the chosen records and append one record per further class.

    ``results`` holds the representative chosen by the candidate search (or by
    an editorial hint) for each index.  For every index at which ``to_sg`` is a
    maximal subgroup of ``from_sg`` this function

    * identifies the class of the chosen representative, which becomes
      ``conjugacy_class`` 1 and is left otherwise untouched;
    * appends a record, derived from the explicit subgroups, for each further
      class (``conjugacy_class`` 2, 3, ... in a deterministic order);
    * derives all classes from the explicit subgroups when the candidate
      search found no embedding at all for a maximal index.

    Records at indices that are not maximal-subgroup indices are passed
    through unchanged, without class metadata.
    """
    table = _maximal_subgroup_classes(from_sg)
    classes_by_index = {
        index: classes
        for (number, index), classes in table['classes'].items()
        if number == to_sg and (wanted_indices is None or index in wanted_indices)
    }

    def class_fields(ordinal, subgroup, members):
        if subgroup not in members:
            raise RuntimeError(f"Record for SG{from_sg}→SG{to_sg} is not a member of its subgroup class")
        return {
            "conjugacy_class": ordinal,
            "n_conjugate_subgroups": table['n_conjugates'][subgroup],
            "n_equivalent_subgroups": len(members),
        }

    def derived(index, ordinal, members):
        P, p = _class_representative_transform(from_sg, to_sg, index, members)
        return make_record(index, P, p, class_fields(ordinal, subgroup_from_transform(to_sg, P, p), members))

    out = []
    covered = set()
    for record in results:
        index = record["index"]
        classes = classes_by_index.get(index)
        if classes is None:
            out.append(record)
            continue
        covered.add(index)
        P = [[Fraction(value) for value in row] for row in record["pmat"]]
        p = [Fraction(value) for value in record["pvec"]]
        subgroup = subgroup_from_transform(to_sg, P, p)
        entry = table['lookup'].get(subgroup)
        if entry is None or entry[:2] != (to_sg, index):
            raise RuntimeError(
                f"Chosen embedding for SG{from_sg}→SG{to_sg} idx={index} is not among the "
                "explicitly constructed maximal subgroups"
            )
        primary = entry[2]
        fields = class_fields(1, subgroup, classes[primary])
        head = {key: record[key] for key in ("index", "subgroup_type", "k_subtype") if key in record}
        out.append({**head, **fields, **{key: value for key, value in record.items() if key not in head}})
        ordinal = 2
        for position, members in enumerate(classes):
            if position != primary:
                out.append(derived(index, ordinal, members))
                ordinal += 1
    for index in sorted(set(classes_by_index) - covered):
        # The bounded candidate search has no embedding for this maximal
        # subgroup relation; construct every class directly.
        for ordinal, members in enumerate(classes_by_index[index], 1):
            out.append(derived(index, ordinal, members))
    out.sort(key=lambda record: (record["index"], record.get("conjugacy_class", 1)))
    return out


def baernighausen_choice_pairs(from_sg, to_sg):
    """Return the full exact candidate ordering for each successful index.

    This helper is the stable export surface for editorial-choice maintenance.
    It bypasses the currently loaded editorial overrides and returns the raw
    deterministically sorted exact ``(P, p)`` candidate list for every
    successful searched index in the standard ITA settings.

    Parameters
    ----------
    from_sg : int
        ITA number of the supergroup ``G``.
    to_sg : int
        ITA number of the subgroup ``H``.

    Returns
    -------
    dict[int, list[tuple[list[list[Fraction]], list[Fraction]]]]
        Mapping from searched ITA index to the full exact candidate list in the
        same order that the editorial rank table indexes.
    """
    global _IT_EDITORIAL_CHOICE_RANKS, _IT_EDITORIAL_HINTS

    saved_ranks = _IT_EDITORIAL_CHOICE_RANKS
    saved_hints = _IT_EDITORIAL_HINTS
    try:
        _IT_EDITORIAL_CHOICE_RANKS = {}
        _IT_EDITORIAL_HINTS = {}
        _results, choice_map = baernighausen_step(from_sg, to_sg, _return_choice_pairs=True)
    finally:
        _IT_EDITORIAL_CHOICE_RANKS = saved_ranks
        _IT_EDITORIAL_HINTS = saved_hints

    return choice_map
