"""barnighausen.py

Computes one step in a Bärnighausen tree: given two ITA space group numbers
(G = supergroup, H = subgroup), returns all affine transformations (P, p)
expressing H as a maximal subgroup of G in G's conventional cell, together
with the Wyckoff position splitting table for each transformation.

Only results at ITA maximal-subgroup indices {2, 3, 4, 5, 7, 9} are returned.
Transformation matrices searched: det(P) ∈ {1, 2, 3, 4, 5, 7, 9}.  This
covers translationengleiche (t-) subgroups (det=1), klassengleiche (k-)
subgroups including centering-change and isomorphic subgroups (det > 1).

Output per transformation:
  index                 : int — [G:H] = |det(P)| * order_z(G) / order_z(H)
  transformation_matrix : list[list[int]] — 3×3 integer P
  origin_shift          : list[Fraction] — origin shift p in G fractional coords
  wyckoff_splitting     : dict — G-letter → list of (H-letter, repr_xyz_in_H)

Returns [] for non-subgroup pairs or pairs with no maximal-subgroup index.
"""

import functools
from collections import Counter
from fractions import Fraction
from itertools import permutations, product

from cctbx import sgtbx
import numpy as np  # must be imported after cctbx (native library conflict)

from .extract_spacegroup_data import simplify_wyckoff as _simplify_wyckoff


# ---------------------------------------------------------------------------
# 3×3 integer / rational matrix utilities
# ---------------------------------------------------------------------------

def _det3(M):
    """Determinant of a 3×3 matrix (integer or Fraction entries)."""
    a = M
    return (a[0][0] * (a[1][1]*a[2][2] - a[1][2]*a[2][1])
          - a[0][1] * (a[1][0]*a[2][2] - a[1][2]*a[2][0])
          + a[0][2] * (a[1][0]*a[2][1] - a[1][1]*a[2][0]))


def _adj3(M):
    """Adjugate (transpose of cofactor matrix) of a 3×3 matrix."""
    result = [[None]*3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            rows = [r for r in range(3) if r != i]
            cols = [c for c in range(3) if c != j]
            cof = ((-1)**(i+j)) * (
                M[rows[0]][cols[0]] * M[rows[1]][cols[1]]
                - M[rows[0]][cols[1]] * M[rows[1]][cols[0]])
            result[j][i] = cof   # transpose: result[j][i] = C[i][j]
    return result


def _mul3(A, B):
    """Multiply two 3×3 matrices."""
    return [[sum(A[i][k] * B[k][j] for k in range(3))
             for j in range(3)] for i in range(3)]


def _mv3(M, v):
    """Multiply 3×3 matrix M by 3-vector v."""
    return [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]


def _frac_mat(M):
    """Convert matrix with numeric entries to Fraction entries."""
    return [[Fraction(M[i][j]) for j in range(3)] for i in range(3)]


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
        is_id = all(
            abs(r[3*i+j] - (1 if i == j else 0)) < 1e-10
            for i in range(3) for j in range(3)
        )
        if is_id:
            t = list(op.t().as_double())
            tv = tuple(Fraction(round(x * 12), 12) for x in t)
            vecs.append(tv)
    return vecs


# ---------------------------------------------------------------------------
# Candidate P matrix enumeration
# ---------------------------------------------------------------------------

def _hermite_normal_forms(n):
    """All 3×3 upper-triangular HNF integer matrices with determinant n.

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
    """All 3×3 signed permutation matrices with det = +1 (24 matrices)."""
    mats = []
    for perm in permutations([0, 1, 2]):
        for sgns in product([-1, 1], repeat=3):
            M = [[0]*3 for _ in range(3)]
            for i, j in enumerate(perm):
                M[i][j] = sgns[i]
            if _det3(M) == 1:
                mats.append(M)
    return mats


_SIGNED_PERMS = None   # cached


def _get_signed_perms():
    global _SIGNED_PERMS
    if _SIGNED_PERMS is None:
        _SIGNED_PERMS = _signed_perm_det1()
    return _SIGNED_PERMS


# The 8 non-signed-permutation det=+1 matrices that appear in ITA t-subgroup
# transformation tables (extracted from wpsplittings_ita.json).  These are all
# crystallographic basis changes not expressible as signed permutations.
_EXTRA_T_SUBGROUP_MATS = [
    [[-1,  0,  0], [-1,  0,  1], [ 0,  1,  0]],
    [[-1,  0,  1], [ 0,  1,  0], [-1,  0,  0]],
    [[ 0,  0, -1], [ 0,  1,  0], [ 1,  0, -1]],
    [[ 0,  1,  0], [-1,  0,  0], [-1,  0,  1]],
    [[ 0,  1,  0], [-1,  0,  1], [ 0,  0,  1]],
    [[ 0,  1,  0], [-1,  0,  1], [ 1,  0,  0]],
    [[ 0,  1,  0], [ 1,  0, -1], [ 0,  0, -1]],
    [[ 1,  0, -1], [ 0,  0, -1], [ 0,  1,  0]],
]


# Centering-change and isomorphic P matrices that are not generated by the
# spm × HNF construction.  Grouped by |det|.  Extracted from the ITA reference
# file wpsplittings_ita.json.  Added to _candidate_P_matrices for each
# determinant level.
_EXTRA_CENTERING_MATS: dict[int, list] = {
    2: [
        [[-1, -1,  0], [ 1, -1,  0], [ 0,  0,  1]],
        [[-1,  1,  0], [-2,  0,  0], [ 0,  0,  1]],
        [[-1,  1,  0], [-1, -1,  0], [ 0,  0,  1]],
        [[ 0, -2,  0], [ 1, -1,  0], [ 0,  0,  1]],
        [[ 0, -1, -1], [ 0,  1, -1], [ 1,  0,  0]],
        [[ 0, -1,  1], [ 0, -1, -1], [ 1,  0,  0]],
        [[ 0,  1,  0], [-1,  1,  0], [ 0,  0,  2]],
        [[ 1,  0,  0], [ 0,  1,  0], [-2,  0,  2]],
        [[ 1,  0,  0], [ 0,  1,  0], [-1,  0,  2]],
        [[ 1,  1,  0], [-1,  1,  0], [ 0,  0,  1]],
        [[ 2,  0, -2], [ 0,  1,  0], [ 0,  0,  1]],
        [[ 2,  0,  0], [ 1,  1,  0], [ 0,  0,  1]],
    ],
    3: [
        [[ 1,  0,  1], [-1,  1,  1], [ 0, -1,  1]],
        [[ 1,  1,  0], [-1,  2,  0], [ 0,  0,  1]],
        [[ 3,  0, -4], [ 0,  1,  0], [ 0,  0,  1]],
    ],
    4: [
        [[ 0,  2,  0], [-2,  2,  0], [ 0,  0,  1]],
        [[ 1,  1,  0], [-1,  1,  0], [ 0,  0,  2]],
        [[ 2,  0, -1], [ 0,  2,  0], [ 0,  0,  1]],
    ],
    5: [
        [[ 0,  1,  0], [-1,  1,  0], [ 0,  0,  5]],
        [[ 1,  2,  0], [-2,  1,  0], [ 0,  0,  1]],
        [[ 2,  1,  0], [-1,  2,  0], [ 0,  0,  1]],
        [[ 5,  0, -8], [ 0,  1,  0], [ 0,  0,  1]],
    ],
    7: [
        [[ 2,  1,  0], [-1,  3,  0], [ 0,  0,  1]],
        [[ 7,  0,-12], [ 0,  1,  0], [ 0,  0,  1]],
    ],
    9: [
        [[ 2, -1,  0], [ 1,  1,  0], [ 0,  0,  3]],
    ],
}


def _p_identity_dev(M):
    """Deviation of M from identity: 0 for I, >0 for others.  Used for sorting."""
    return (sum((M[i][i] - 1)**2 for i in range(3))
            + sum(M[i][j]**2 for i in range(3) for j in range(3) if i != j))


def _candidate_P_matrices(n):
    """Candidate P matrices with determinant = n, deduplicated.

    Returns list sorted so that identity-like matrices come first.
    """
    seen = set()
    result = []

    def _add(M):
        key = tuple(M[i][j] for i in range(3) for j in range(3))
        if key not in seen:
            seen.add(key)
            result.append([list(row) for row in M])

    if n == 1:
        # 24 signed permutation matrices plus the 8 extra crystallographic
        # t-subgroup matrices extracted from the ITA reference.
        for M in _get_signed_perms():
            _add(M)
        for M in _EXTRA_T_SUBGROUP_MATS:
            _add(M)
    else:
        hnfs = _hermite_normal_forms(n)
        for hnf in hnfs:
            for spm in _get_signed_perms():
                _add(_mul3(spm, hnf))
        # Extra centering-change / isomorphic matrices not generated by spm × HNF.
        for M in _EXTRA_CENTERING_MATS.get(n, []):
            _add(M)

    # Sort: identity-like (smallest diagonal deviation) first, then lex
    result.sort(key=lambda M: (_p_identity_dev(M),
                               [M[i][j] for i in range(3) for j in range(3)]))
    return result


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
            continue   # (0,0,0) always maps to (0,0,0)
        Pv = _mv3(P_frac, list(v_H))
        Pv_mod = tuple(x % 1 for x in Pv)
        if Pv_mod not in cen_G_set:
            return False
    return True


# ---------------------------------------------------------------------------
# Subgroup check via numpy integer arithmetic (fast)
# ---------------------------------------------------------------------------

def _precompute_g_ops(sg_G):
    """Precompute G-ops as a frozenset of (r_9int_tuple, t_12_3int_tuple).

    r is the flattened 3×3 rotation matrix (row-major, integer entries).
    t is the translation vector encoded as integer numerators with denominator 12,
    normalised to [0, 12).
    """
    ops = set()
    for op in sg_G:
        r = tuple(int(round(x)) for x in op.r().as_double())
        t = tuple(int(round(x * 12)) % 12 for x in op.t().as_double())
        ops.add((r, t))
    return ops


def _precompute_h_ops(sg_H):
    """Precompute H-ops as numpy int64 arrays.

    Returns list of (R_H_np, t_H_n_np) where R_H is a 3×3 int64 ndarray
    and t_H_n is the translation vector with denominator 12 as int64 3-vector.
    """
    ops = []
    for op in sg_H:
        R = np.array([round(x) for x in op.r().as_double()],
                     dtype=np.int64).reshape(3, 3)
        t_n = np.array([round(x * 12) for x in op.t().as_double()],
                       dtype=np.int64)
        ops.append((R, t_n))
    return ops


_I3_NP = np.eye(3, dtype=np.int64)


def _rot_and_inject_ok(h_ops_np, P):
    """p-independent pre-check: returns True only if, for every H-op:
      (a) R_G = P @ R_H @ P_adj / det is an integer matrix, AND
      (b) the (R_G, P*t_H) pairs are all distinct (structural injectivity).

    Injectivity is checked using P*t_H WITHOUT mod 12, so that centering
    translations that map to full G-lattice vectors (P*t_H divisible by 12)
    are still treated as distinct from the zero translation.  This is correct
    for the infinite-group embedding: (E, n*lattice) and (E, 0) are different
    space-group elements even though both are represented by (E, 0) in the
    mod-1 quotient.

    Changing p cannot fix a failure here, so P matrices that fail need not be
    retried with non-trivial origin shifts.
    """
    det = _det3(P)
    if det == 0:
        return False
    P_np = np.array([[P[i][j] for j in range(3)] for i in range(3)],
                    dtype=np.int64)
    P_adj = np.array(_adj3(P), dtype=np.int64)

    seen = set()
    for (R_H, t_H_n) in h_ops_np:
        R_G_det = P_np @ R_H @ P_adj
        if np.any(R_G_det % det != 0):
            return False                        # non-integer rotation
        R_G_n = R_G_det // det
        r_key = tuple(int(x) for x in R_G_n.flatten())
        Pt_H_key = tuple(int(x) for x in (P_np @ t_H_n))   # no mod 12
        key = (r_key, Pt_H_key)
        if key in seen:
            return False                        # structurally non-injective
        seen.add(key)
    return True


def _precompute_for_P(h_ops_np, P):
    """Precompute all P-dependent quantities for the subgroup check.

    Returns (r_keys, I_minus_R_G_stack, Pt_H_stack) where:
      r_keys           : list of n_ops Python-int tuples  (rotation keys)
      I_minus_R_G_stack: ndarray (n_ops, 3, 3) int64  — (I - R_G) per H-op
      Pt_H_stack       : ndarray (n_ops, 3)    int64  — P @ t_H (unmodded) per H-op

    Pt_H is stored WITHOUT mod 12 so that centering translations that map to
    full G-lattice vectors remain distinguishable in the injectivity check.
    _check_p0_precomp and _check_precomp apply % 12 when querying g_ops_set.

    Returns None if:
      • det(P) == 0
      • any H-op yields a non-integer R_G  (rotation filter)
      • (R_G, P*t_H) pairs not all distinct  (injectivity filter, unmodded)

    Injectivity guaranteed for *all* p once this check passes:
      • If R_G_i == R_G_j and Pt_H_i != Pt_H_j → t_G_i - t_G_j = Pt_H_i - Pt_H_j ≠ 0
        (mod 12 may make them equal, but they remain distinct space-group elements)
      • If R_G_i != R_G_j → r_key_i != r_key_j → op_keys differ regardless of p
    So the image_set check is not needed in _check_p0_precomp / _check_precomp.
    """
    det = _det3(P)
    if det == 0:
        return None
    P_np  = np.array([[P[i][j] for j in range(3)] for i in range(3)], dtype=np.int64)
    P_adj = np.array(_adj3(P), dtype=np.int64)

    n_ops       = len(h_ops_np)
    I_minus_R_G = np.empty((n_ops, 3, 3), dtype=np.int64)
    Pt_H        = np.empty((n_ops, 3),    dtype=np.int64)
    r_keys      = []
    seen        = set()                     # (r_key, pt_h_key) injectivity guard

    for i, (R_H, t_H_n) in enumerate(h_ops_np):
        R_G_det = P_np @ R_H @ P_adj
        if np.any(R_G_det % det != 0):
            return None                     # non-integer rotation
        R_G_n    = R_G_det // det
        Pt_H_n   = P_np @ t_H_n            # no mod 12 — keep full integer value

        r_key    = tuple(R_G_n.flatten().tolist())
        pt_h_key = tuple(Pt_H_n.tolist())  # unmodded for injectivity
        inj_key  = (r_key, pt_h_key)
        if inj_key in seen:
            return None                     # non-injective for any p
        seen.add(inj_key)

        I_minus_R_G[i] = _I3_NP - R_G_n
        Pt_H[i]        = Pt_H_n            # stored unmodded
        r_keys.append(r_key)

    return (r_keys, I_minus_R_G, Pt_H)


def _check_p0_precomp(g_ops_set, precomp):
    """Check H ≤ G for origin shift p = 0 using precomputed P data.

    For p = 0: t_G = P @ t_H mod 1.  Pt_H is stored unmodded; apply % 12
    here for the g_ops_set membership test.
    Injectivity guaranteed by _precompute_for_P.
    """
    r_keys, _imrg, Pt_H = precomp
    for r_key, t_arr in zip(r_keys, Pt_H):
        if (r_key, tuple((t_arr % 12).tolist())) not in g_ops_set:
            return False
    return True


def _check_precomp(g_ops_set, precomp, p_n):
    """Check H ≤ G for origin shift p_n (int64 ×12 vector) using precomputed data.

    Vectorised: t_G for all H-ops computed in one numpy broadcast matmul.
    Injectivity guaranteed by _precompute_for_P (image_set not needed).
    """
    r_keys, I_minus_R_G, Pt_H = precomp
    t_G = (I_minus_R_G @ p_n + Pt_H) % 12         # (n_ops, 3) int64
    for r_key, t_arr in zip(r_keys, t_G):
        if (r_key, tuple(t_arr.tolist())) not in g_ops_set:
            return False
    return True


def _check_subgroup_fast(g_ops_set, h_ops_np, P, p):
    """Check if H ≤ G under the transformation (P, p) using integer arithmetic.

    For each H-op (R_H, t_H), computes:
        R_G = P * R_H * P_inv           (must be an integer matrix)
        t_G = (I - R_G) * p + P * t_H  (mod 1)
    and checks that (R_G, t_G) ∈ g_ops_set.

    All arithmetic is done with int64 numpy arrays.  Translations are encoded
    as integer numerators with denominator 12 (×12 units), so mod 1 becomes
    mod 12.

    Parameters
    ----------
    g_ops_set : set of (r_tuple, t_12_tuple)
        Precomputed from _precompute_g_ops.
    h_ops_np : list of (R_np, t_n_np)
        Precomputed from _precompute_h_ops.
    P : 3×3 list of int
        Candidate transformation matrix.
    p : list of 3 Fraction
        Origin shift in G fractional coordinates.
    """
    det = _det3(P)   # exact integer via cofactor expansion
    if det == 0:
        return False

    P_np = np.array([[P[i][j] for j in range(3)] for i in range(3)],
                    dtype=np.int64)
    P_adj = np.array(_adj3(P), dtype=np.int64)   # exact integer adjugate

    # Encode p as integer numerators ×12.  All allowed p values have
    # denominators dividing 12 (0, 1/4, 1/2, 3/4, 1/3, 2/3 → 0,3,6,9,4,8).
    p_n = np.array([int(Fraction(v) * 12) for v in p], dtype=np.int64)

    image_set = set()   # for injectivity check
    for (R_H, t_H_n) in h_ops_np:
        # R_G * det = P @ R_H @ P_adj  (all-integer product)
        R_G_det = P_np @ R_H @ P_adj

        # R_G must be integer: every entry of R_G_det must be divisible by det
        if np.any(R_G_det % det != 0):
            return False
        R_G_n = R_G_det // det   # the actual integer rotation matrix of G

        # t_G ×12 = (I - R_G) @ p×12 + P @ t_H×12   (mod 12)
        t_G_12 = ((_I3_NP - R_G_n) @ p_n + P_np @ t_H_n) % 12

        r_key = tuple(int(x) for x in R_G_n.flatten())
        t_key = tuple(int(x) for x in t_G_12)
        op_key = (r_key, t_key)

        if op_key not in g_ops_set:
            return False
        # Injectivity: two distinct H-ops must not map to the same G-op.
        # Non-injective mappings are quotients, not subgroup embeddings.
        if op_key in image_set:
            return False
        image_set.add(op_key)

    return True


# ---------------------------------------------------------------------------
# G-WP orbit computation (float)
# ---------------------------------------------------------------------------

# "Irrational" substitution values chosen to avoid accidental special positions
_GEN = [0.12345678, 0.23456789, 0.34567891]


def _get_orbit_float(wp, sg_G):
    """Return all orbit positions of a Wyckoff position as float tuples in [0,1)^3.

    Uses _GEN substitution for free parameters.
    """
    sop = wp.special_op()
    r_sop = list(sop.r().as_double())
    t_sop = list(sop.t().as_double())

    # Apply sop to generic point → constrained site
    site = [
        sum(r_sop[3*i+j] * _GEN[j] for j in range(3)) + t_sop[i]
        for i in range(3)
    ]

    positions = set()
    for op in sg_G:
        r = list(op.r().as_double())
        t = list(op.t().as_double())
        pos = tuple(
            (sum(r[3*i+j] * site[j] for j in range(3)) + t[i]) % 1.0
            for i in range(3)
        )
        positions.add(pos)

    return list(positions)


def _get_orbit_with_ops(wp, sg_G):
    """Like _get_orbit_float but also returns the generating G-op per position.

    Returns list of (pos_float_tuple, R_G_int_3x3, t_G_frac_3) where the op
    satisfies pos ≈ R_G @ sop(generic) + t_G  (mod 1).
    """
    sop = wp.special_op()
    r_sop = list(sop.r().as_double())
    t_sop = list(sop.t().as_double())

    site = [
        sum(r_sop[3*i+j] * _GEN[j] for j in range(3)) + t_sop[i]
        for i in range(3)
    ]

    seen = {}   # pos_key → (pos_float, R_int, t_frac)
    for op in sg_G:
        r = list(op.r().as_double())
        t = list(op.t().as_double())
        pos = tuple(
            (sum(r[3*i+j] * site[j] for j in range(3)) + t[i]) % 1.0
            for i in range(3)
        )
        key = _pos_key(pos)
        if key not in seen:
            R_int = [[round(r[3*i+j]) for j in range(3)] for i in range(3)]
            t_frac = [Fraction(round(x * 12), 12) for x in t]
            seen[key] = (pos, R_int, t_frac)
    return list(seen.values())


# ---------------------------------------------------------------------------
# H-WP identification
# ---------------------------------------------------------------------------

_SNAP_DEN = 24     # snap grid for exact crystallographic positions
_FLOAT_EPS = 1e-5  # tolerance for float position comparisons


def _snap(x):
    """Snap a float to nearest multiple of 1/_SNAP_DEN."""
    return round(x * _SNAP_DEN) / _SNAP_DEN


def _snap_pos(pos):
    return tuple(_snap(x % 1.0) for x in pos)


def _pos_key(pos):
    """Integer key for a position rounded to 5 decimal places.

    Coarser than _SNAP_DEN=24 grid but fine enough to distinguish generic
    irrational orbit positions without accidentally conflating distinct ones.
    """
    return tuple(round((x % 1.0) * 100000) for x in pos)


@functools.lru_cache(maxsize=None)
def _sg_ops_arrays(sg_H):
    """Pre-extract all ops of sg_H as numpy float64 arrays (cached by identity).

    Returns (R_all, t_all): shapes (n_ops, 3, 3) and (n_ops, 3), float64.
    Cached on the sg_H object so work is done at most once per unique group.
    """
    ops = list(sg_H)
    n = len(ops)
    R = np.empty((n, 3, 3), dtype=np.float64)
    t = np.empty((n, 3), dtype=np.float64)
    for i, op in enumerate(ops):
        R[i] = np.array(op.r().as_double(), dtype=np.float64).reshape(3, 3)
        t[i] = np.array(op.t().as_double(), dtype=np.float64)
    return R, t


def _h_orbit(x_H_float, sg_H):
    """Compute the full orbit of x_H_float under sg_H (vectorised numpy version).

    Returns list of distinct float 3-tuples deduplicated by _pos_key.
    """
    R_all, t_all = _sg_ops_arrays(sg_H)
    x = np.array(x_H_float, dtype=np.float64)
    ys = (R_all @ x + t_all) % 1.0    # shape (n_ops, 3)
    seen = set()
    orbit = []
    for y in ys:
        key = _pos_key(y.tolist())
        if key not in seen:
            seen.add(key)
            orbit.append(tuple(y.tolist()))
    return orbit


def _find_wyckoff(wt_H, sg_H, x_H_float):
    """Find the H-WP letter for a point x_H_float (3-vector of floats in [0,1)).

    Algorithm: x_H is in WP w iff, for some y in orbit(x_H), sop_w(y) is also
    in orbit(x_H).  This generalises the old fixed-point check sop(y)==y to
    allow for WPs whose special_op has half-integer rotation coefficients (e.g.
    sop = 1/2*x-1/2*y,...) where sop(y)≠y but sop(y) still lands on another
    orbit member.

    Iterates from most special (smallest mult) to general; returns first match.
    """
    orbit = list(_h_orbit(x_H_float, sg_H))
    orbit_keys = {_pos_key(y) for y in orbit}

    n = wt_H.size()
    # Sort WPs by multiplicity ascending (most special first)
    order = sorted(range(n), key=lambda i: wt_H.position(i).multiplicity())

    for i in order:
        wp = wt_H.position(i)
        sop = wp.special_op()
        r_sop = list(sop.r().as_double())
        t_sop = list(sop.t().as_double())

        for y in orbit:
            sop_y = tuple(
                (sum(r_sop[3*i2+j] * y[j] for j in range(3)) + t_sop[i2]) % 1.0
                for i2 in range(3)
            )
            if _pos_key(sop_y) in orbit_keys:
                letter = wp.letter()
                return 'A' if letter == '@' else letter

    # Fallback: general position (first in the cctbx table, largest mult)
    letter = wt_H.position(0).letter()
    return 'A' if letter == '@' else letter


def _find_wyckoff_with_h_op(wt_H, sg_H, x_H_float):
    """Like _find_wyckoff but also returns the H-op that maps x_H to canonical form.

    Returns (h_letter, R_H_int_3x3, t_H_frac_3) where (R_H, t_H) is the H-op
    such that R_H @ x_H + t_H (mod 1) maps to the lex-min orbit member.

    Single-pass implementation: uses pre-extracted numpy arrays from
    _sg_ops_arrays so the second loop over sg_H is eliminated.
    """
    R_all, t_all = _sg_ops_arrays(sg_H)
    x = np.array(x_H_float, dtype=np.float64)
    imgs = (R_all @ x + t_all) % 1.0   # (n_ops, 3)

    # Build orbit and record first op index for each distinct position
    seen = {}        # pos_key -> op_index of first occurrence
    orbit = []
    orbit_keys = set()
    for i, y in enumerate(imgs):
        key = _pos_key(y.tolist())
        if key not in seen:
            seen[key] = i
            orbit.append(tuple(y.tolist()))
            orbit_keys.add(key)

    n = wt_H.size()
    order = sorted(range(n), key=lambda idx: wt_H.position(idx).multiplicity())

    for idx in order:
        wp = wt_H.position(idx)
        sop = wp.special_op()
        r_sop = list(sop.r().as_double())
        t_sop = list(sop.t().as_double())

        matched = any(
            _pos_key(tuple(
                (sum(r_sop[3*k+j] * y[j] for j in range(3)) + t_sop[k]) % 1.0
                for k in range(3)
            )) in orbit_keys
            for y in orbit
        )
        if not matched:
            continue

        # Found the WP. Use lex-min orbit key as canonical position identifier.
        can_key = min(orbit_keys)

        # Retrieve op by index — no second loop over sg_H needed.
        op_idx = seen[can_key]
        r_h = R_all[op_idx]
        t_h = t_all[op_idx]

        R_H_int = [[round(float(r_h[k, j])) for j in range(3)] for k in range(3)]
        t_H_frac = [Fraction(round(float(t_h[k]) * 12), 12) for k in range(3)]
        letter = wp.letter()
        return ('A' if letter == '@' else letter), R_H_int, t_H_frac

    # Fallback: identity op for general position
    letter = wt_H.position(0).letter()
    return ('A' if letter == '@' else letter), [[1,0,0],[0,1,0],[0,0,1]], [Fraction(0)]*3


# ---------------------------------------------------------------------------
# G-lattice images in H-cell (for k-subgroups)
# ---------------------------------------------------------------------------

def _g_lattice_images_in_h_cell(P):
    """Return all G-lattice points that fall in [0,1)^3 expressed in H-coords.

    G-lattice vectors in H-coords are the columns of P_inv = P_adj / det.
    We enumerate all det(P) images as Fraction 3-tuples.
    """
    det = _det3(P)
    P_adj = _adj3(P)
    P_adj_frac = _frac_mat(P_adj)
    det_f = Fraction(det)
    n = abs(det)

    images = set()
    # Search integer vectors; the range up to n+1 per axis is sufficient
    # for HNF-based P matrices.
    r = n + 1
    for g0 in range(-r, r):
        for g1 in range(-r, r):
            for g2 in range(-r, r):
                v = _mv3(P_adj_frac, [Fraction(g0), Fraction(g1), Fraction(g2)])
                v_mod = tuple((vi / det_f) % 1 for vi in v)
                images.add(v_mod)
                if len(images) == n:
                    return list(images)
    return list(images)


# ---------------------------------------------------------------------------
# Affine map computation and formatting
# ---------------------------------------------------------------------------

def _compose_affine_3x4(R_G_int, t_G_frac, R_H_int, t_H_frac, P_adj_frac, det, p):
    """Compute 3×4 Fraction affine matrix M such that:

        x_H_canonical = M[:, :3] @ x_G + M[:, 3]   (mod 1 for constant col)

    where x_G is the G-WP first_orbit position (free params substituted) and
    x_H_canonical is the canonical H-WP orbit representative.

    The composition is:
        x_H = R_H · P_inv · (R_G · x_G + t_G_eff − p) + t_H
    with P_inv = P_adj / det and t_G_eff already incorporating any G-lattice
    image shift (t_G_eff = t_G + P @ img for the relevant lattice image img).
    """
    det_f = Fraction(det)
    R_G_frac = [[Fraction(R_G_int[i][j]) for j in range(3)] for i in range(3)]
    R_H_frac = [[Fraction(R_H_int[i][j]) for j in range(3)] for i in range(3)]

    # P_inv @ R_G  (3×3, Fraction)
    PiRG = [[sum(P_adj_frac[i][k] * R_G_frac[k][j] for k in range(3)) / det_f
             for j in range(3)] for i in range(3)]

    # R_H @ PiRG  (3×3, rotation part of composed map)
    rot = [[sum(R_H_frac[i][k] * PiRG[k][j] for k in range(3))
            for j in range(3)] for i in range(3)]

    # P_inv @ (t_G_eff − p)  (3-vector, Fraction)
    t_sub = [t_G_frac[k] - p[k] for k in range(3)]
    Pit = [sum(P_adj_frac[i][k] * t_sub[k] for k in range(3)) / det_f
           for i in range(3)]

    # R_H @ Pit + t_H  mod 1  (3-vector, translation part)
    trans = [(sum(R_H_frac[i][k] * Pit[k] for k in range(3)) + t_H_frac[i]) % 1
             for i in range(3)]

    return [[rot[i][j] for j in range(3)] + [trans[i]] for i in range(3)]


def _affine_coord_str(row, var_names=('x', 'y', 'z')):
    """Format one row of a 3×4 Fraction affine matrix as a coordinate string.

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
    """Format a 3×4 Fraction affine matrix as an 'expr_x,expr_y,expr_z' string.

    This is a public helper for displaying the affine matrices stored in the
    wyckoff_splitting entries returned by barnighausen_step().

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

def _wyckoff_splitting(sgi_G, sg_G, sgi_H, sg_H, P, p):
    """Compute the full Wyckoff splitting for transformation (P, p).

    Returns dict: G-letter → list of (H-letter, first_orbit_expr, affine_3x4).

    affine_3x4 is a 3×4 list of Fractions M such that:
        x_H_canonical = M[:, :3] @ x_G + M[:, 3]   (mod 1)
    maps the G-WP first_orbit position (with concrete free-parameter values
    substituted) to the corresponding H-WP canonical orbit position.
    Call affine_to_xyz_str(affine_3x4) for a human-readable expression.
    """
    wt_G = sgi_G.wyckoff_table()
    wt_H = sgi_H.wyckoff_table()

    # Precompute H-WP first_orbit strings and multiplicities
    h_first_orbit = {}
    h_mult = {}
    for i in range(wt_H.size()):
        wp = wt_H.position(i)
        letter = wp.letter()
        if letter == '@':
            letter = 'A'
        fo, _, _, _ = _simplify_wyckoff(wp, sg_H)
        h_first_orbit[letter] = fo
        h_mult[letter] = wp.multiplicity()

    # P_inv = P_adj / det  for mapping x_G → x_H = P_inv*(x_G - p)
    det = _det3(P)
    P_adj_frac = _frac_mat(_adj3(P))
    det_f = Fraction(det)
    p_float = [float(v) for v in p]

    # Integer P for computing lattice-image shifts in G fractional coords
    P_int = [[P[i][j] for j in range(3)] for i in range(3)]

    # G-lattice images in H-cell (one image for det=1, det images otherwise)
    g_images = _g_lattice_images_in_h_cell(P)   # list of Fraction 3-tuples

    splitting = {}
    h_op_cache: dict = {}   # _pos_key(tp) → (h_letter, R_H_int, t_H_frac)

    for ig in range(wt_G.size()):
        wp_G = wt_G.position(ig)
        g_letter = wp_G.letter()
        if g_letter == '@':
            g_letter = 'A'

        # Get all G-orbit positions with their generating G-ops
        orbit_G_with_ops = _get_orbit_with_ops(wp_G, sg_G)

        # Count how many G-orbit positions (×lattice-images) land on each H-WP.
        # Collect one witness (G-op, H-op) per DISTINCT H-orbit within each
        # H-WP letter.  Two positions are in the same H-orbit iff the canonical
        # H-WP position (fixed point of sop_H) is the same (up to _pos_key).
        h_count = Counter()
        # h_letter → dict{ canonical_pos_key → (R_G_int, t_G_eff, R_H_int, t_H_frac) }
        witnesses = {}

        for (x_G, R_G_int, t_G_frac) in orbit_G_with_ops:
            # Map to H coords: x_H = P_inv * (x_G - p)  (as float)
            x_sub_p = [x_G[k] - p_float[k] for k in range(3)]
            x_H_raw = [
                sum(float(P_adj_frac[k][j]) * x_sub_p[j] for j in range(3)) / det
                for k in range(3)
            ]

            # Enumerate all G-lattice images of this point in [0,1)^3 of H-cell
            for img in g_images:
                tp = tuple((x_H_raw[k] + float(img[k])) % 1.0 for k in range(3))
                tp_key = _pos_key(tp)
                if tp_key not in h_op_cache:
                    h_op_cache[tp_key] = _find_wyckoff_with_h_op(wt_H, sg_H, tp)
                h_letter, R_H_int, t_H_frac = h_op_cache[tp_key]
                h_count[h_letter] += 1

                # Compute the canonical H position (fixed point of sop_H) that
                # (R_H, t_H) maps tp to — used to identify the distinct H-orbit.
                x_H_can = tuple(
                    (sum(R_H_int[k][j] * tp[j] for j in range(3))
                     + float(t_H_frac[k])) % 1.0
                    for k in range(3)
                )
                can_key = _pos_key(x_H_can)

                if h_letter not in witnesses:
                    witnesses[h_letter] = {}
                if can_key not in witnesses[h_letter]:
                    # Effective G-translation includes the lattice image shift.
                    # t_G_eff = t_G + P @ img  (P maps H-img back to G-coords)
                    P_img = [sum(Fraction(P_int[k][j]) * img[j] for j in range(3))
                             for k in range(3)]
                    t_G_eff = [t_G_frac[k] + P_img[k] for k in range(3)]
                    witnesses[h_letter][can_key] = (R_G_int, t_G_eff, R_H_int, t_H_frac)

        # Build the list: each H-WP letter appears n_orbits = count // h_mult times,
        # one entry per distinct H-orbit, each with its own affine map.
        result_list = []
        for h_letter in sorted(h_count.keys()):
            n_orbits = h_count[h_letter] // h_mult[h_letter]
            expr = h_first_orbit[h_letter]
            orbit_witnesses = list(witnesses[h_letter].values())
            # Should have exactly n_orbits distinct witnesses; pad/trim defensively
            while len(orbit_witnesses) < n_orbits:
                orbit_witnesses.append(orbit_witnesses[0])
            for i in range(n_orbits):
                R_G_int, t_G_eff, R_H_int, t_H_frac = orbit_witnesses[i]
                affine = _compose_affine_3x4(
                    R_G_int, t_G_eff, R_H_int, t_H_frac, P_adj_frac, det, p)
                result_list.append((h_letter, expr, affine))

        splitting[g_letter] = result_list

    return splitting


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
    """Return a compact set of non-trivial origin shifts to try.

    Covers single-axis, two-axis (including 3/4 values), and three-axis
    shifts with common crystallographic fractions.
    """
    seen = set()
    shifts = []

    def _add(p):
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            shifts.append(list(p))

    vals = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4),
            Fraction(1, 3), Fraction(2, 3)]
    zero = Fraction(0)
    # Single-axis
    for v in vals:
        for perm in [(v, zero, zero), (zero, v, zero), (zero, zero, v)]:
            _add(perm)
    # Two-axis (extended: includes 3/4 values)
    twovals = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
    for a in twovals:
        for b in twovals:
            for perm in [(a, b, zero), (a, zero, b), (zero, a, b)]:
                _add(perm)
    # Three-axis
    for a in twovals:
        for b in twovals:
            for c in twovals:
                _add((a, b, c))
    return shifts



# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def barnighausen_step(from_sg, to_sg):
    """Compute all maximal-subgroup affine transformations (P, p) expressing
    to_sg (H) as a maximal subgroup of from_sg (G) in G's conventional cell.

    Only results at ITA maximal-subgroup indices {2, 3, 4, 5, 7, 9} are
    returned.  Includes t-subgroups (det=1), centering-change k-subgroups,
    and isomorphic subgroups (from_sg == to_sg, det > 1).

    Parameters
    ----------
    from_sg : int
        ITA space group number for G (supergroup).
    to_sg : int
        ITA space group number for H (subgroup).

    Returns
    -------
    list of dict, each with:
        index                : int  — [G:H] = |det(P)| * order_z(G) / order_z(H)
        transformation_matrix: list[list[int]]  — 3×3 integer P
        origin_shift         : list[Fraction]   — p in G fractional coords
        wyckoff_splitting    : dict             — G-letter → [(H-letter, repr)]
    Returns [] if no maximal-subgroup embedding exists.
    """
    sgi_G = sgtbx.space_group_info(number=from_sg)
    sgi_H = sgtbx.space_group_info(number=to_sg)
    sg_G = sgi_G.type().group()
    sg_H = sgi_H.type().group()

    # Precompute once for the fast numpy subgroup check
    g_ops_set = _precompute_g_ops(sg_G)
    h_ops_np = _precompute_h_ops(sg_H)

    order_G = sg_G.order_z()
    order_H = sg_H.order_z()

    cen_G = _centering_vecs(sg_G)
    cen_H = _centering_vecs(sg_H)

    # G's rotation matrices (as flat int tuples) for orbit-based P deduplication.
    # Two P matrices in the same G-rotation orbit yield the same Wyckoff splitting
    # because G's rotations are automorphisms that permute G's WPs.
    g_rot_keys = frozenset(
        tuple(int(round(x)) for x in op.r().as_double())
        for op in sg_G
    )

    def _p_orbit_key(P):
        """Lex-min of {R @ P | R ∈ G_rotations}.  Cheap, O(|G_rotations| * 9)."""
        P_np_local = np.array([[P[i][j] for j in range(3)] for i in range(3)],
                               dtype=np.int64)
        best = None
        for R_tup in g_rot_keys:
            R_np_local = np.array(list(R_tup), dtype=np.int64).reshape(3, 3)
            QP = R_np_local @ P_np_local
            key = tuple(int(x) for x in QP.flatten())
            if best is None or key < best:
                best = key
        return best

    # -----------------------------------------------------------------------
    # Phase 1: collect all valid (P, p) pairs across all searched det levels.
    #
    # Determinants searched: {1, 2, 3, 4, 5, 7, 9}.  This covers:
    #   det=1  — translationengleiche (t-) subgroups
    #   det>1  — klassengleiche (k-) subgroups, including centering-change
    #             and isomorphic (same-SG-number) subgroups
    #
    # Two passes per det level:
    #   Pass 1 (p=0): fast — handles virtually all standard ITA cases.
    #   Pass 2 (small non-trivial p): for P matrices that pass the
    #     rotation+injectivity check but fail the p=0 membership check.
    #
    # _precompute_for_P() combines _rot_and_inject_ok with the per-P setup
    # (det, P_np, P_adj, R_G_n, I-R_G, P*t_H) so that Pass 2 trials with
    # different origin shifts reuse this work instead of recomputing it.
    # Injectivity is provably guaranteed for all p once _precompute_for_P
    # succeeds, so the per-op image_set check is not needed in the inner loops.
    # -----------------------------------------------------------------------
    valid_raw = []   # list of (P, p) — no splitting computed yet

    p0           = _origin_shifts_p0()[0]    # [Fraction(0), Fraction(0), Fraction(0)]
    p_nontrivial = _origin_shifts_nontrivial()
    # Encode all non-trivial shifts as int64 ×12 vectors (done once, not per call).
    p_nontrivial_n = [
        np.array([int(v * 12) for v in p], dtype=np.int64)
        for p in p_nontrivial
    ]

    for n in [1, 2, 3, 4, 5, 7, 9]:
        candidates = _candidate_P_matrices(n)
        compat = [P for P in candidates if _lattice_compat(P, cen_G, cen_H)]

        # Pass 1: p = 0.
        # _precompute_for_P returns None when rotation check or injectivity fails.
        # P matrices that pass rotation+injectivity but fail p=0 are saved for
        # Pass 2.
        trans_fail_cands = []   # list of (P, precomp)
        for P in compat:
            precomp = _precompute_for_P(h_ops_np, P)
            if precomp is None:
                continue                         # rotation or injectivity failed
            if _check_p0_precomp(g_ops_set, precomp):
                valid_raw.append((P, p0))
            else:
                # Rotation and injectivity are fine; only membership failed.
                # A non-trivial origin shift might fix this.
                trans_fail_cands.append((P, precomp))

        # Pass 2: small non-trivial origin shifts.
        # Precomputed P data is reused across all p trials.
        for P, precomp in trans_fail_cands:
            for p, p_n in zip(p_nontrivial, p_nontrivial_n):
                if _check_precomp(g_ops_set, precomp, p_n):
                    valid_raw.append((P, p))
                    break   # one p per P is sufficient

    if not valid_raw:
        return []

    # -----------------------------------------------------------------------
    # Phase 2: orbit-based P deduplication.
    # Keep one representative per G-rotation orbit of P.
    # Prefer P with smallest identity deviation (identity first), then lex.
    # -----------------------------------------------------------------------
    orbit_reps = {}   # orbit_key → (P, p)
    for (P, p) in valid_raw:
        ok = _p_orbit_key(P)
        if ok not in orbit_reps:
            orbit_reps[ok] = (P, p)
        else:
            cur_P, cur_p = orbit_reps[ok]
            # Prefer smallest p-norm, then smallest identity deviation, then lex P
            cur_score = (sum(float(x)**2 for x in cur_p), _p_identity_dev(cur_P),
                         [cur_P[i][j] for i in range(3) for j in range(3)])
            new_score = (sum(float(x)**2 for x in p), _p_identity_dev(P),
                         [P[i][j] for i in range(3) for j in range(3)])
            if new_score < cur_score:
                orbit_reps[ok] = (P, p)

    # -----------------------------------------------------------------------
    # Phase 3: compute Wyckoff splitting for orbit representatives only.
    # Filter to ITA maximal-subgroup indices {2, 3, 4, 5, 7, 9}.
    # -----------------------------------------------------------------------
    _MAXIMAL_INDICES = {2, 3, 4, 5, 7, 9}
    valid_transforms = []
    for (P, p) in orbit_reps.values():
        det_P = abs(_det3(P))
        # [G:H] = |det(P)| * order_z(G) / order_z(H); skip non-integer results.
        if (det_P * order_G) % order_H != 0:
            continue
        idx = det_P * order_G // order_H
        if idx not in _MAXIMAL_INDICES:
            continue
        splitting = _wyckoff_splitting(sgi_G, sg_G, sgi_H, sg_H, P, p)
        valid_transforms.append({
            "index": idx,
            "transformation_matrix": [list(row) for row in P],
            "origin_shift": list(p),
            "wyckoff_splitting": splitting,
        })

    # -----------------------------------------------------------------------
    # Phase 4: final deduplication by Wyckoff splitting signature.
    # (Different orbit keys may still yield the same splitting.)
    # For each unique signature, keep the transform with smallest |p|,
    # then smallest identity deviation, then lex P.
    # -----------------------------------------------------------------------
    sig_map = {}
    for tr in valid_transforms:
        sig = _splitting_signature(tr["wyckoff_splitting"])
        p_norm = sum(float(x)**2 for x in tr["origin_shift"])
        P = tr["transformation_matrix"]
        p_dev = _p_identity_dev(P)
        p_lex = [P[i][j] for i in range(3) for j in range(3)]
        score = (p_norm, p_dev, p_lex)
        if sig not in sig_map or score < sig_map[sig][0]:
            sig_map[sig] = (score, tr)

    result = [v for _, v in sig_map.values()]
    result.sort(key=lambda r: [r["transformation_matrix"][i][j]
                               for i in range(3) for j in range(3)])
    return result


def barnighausen_rotation_compatible(from_sg, to_sg):
    """Fast rotation-only pre-filter for barnighausen_step(from_sg, to_sg).

    Returns True if there exists a candidate P matrix (det ∈ {1,2,3,4,5,7,9})
    such that every H-rotation R_H satisfies:
        P @ R_H @ P⁻¹  is an integer matrix whose rows land in G's rotation
        group, and the mapping over all H-ops is injective.

    If this returns False, barnighausen_step(from_sg, to_sg) is guaranteed
    to return [].  Use this as a cheap pre-filter before the full step.

    Unlike barnighausen_step this function:
      - does NOT search origin shifts (no Pass-2 translation sweep),
      - does NOT compute Wyckoff splittings, and
      - returns a bool rather than a list of transform dicts.

    Always returns True for from_sg == to_sg (isomorphic embedding always
    possible at some index).

    Correctness argument
    --------------------
    barnighausen_step can only find a valid (P, p) if _rot_and_inject_ok(P)
    passes first (it is a p-independent necessary condition, checked before
    Pass 2 begins).  If no P passes _rot_and_inject_ok for any allowed
    determinant, Pass 2 is never entered and the function returns [].
    This pre-filter checks exactly that necessary condition, so it has no
    false negatives.
    """
    if from_sg == to_sg:
        return True

    sgi_G = sgtbx.space_group_info(number=from_sg)
    sgi_H = sgtbx.space_group_info(number=to_sg)
    sg_G  = sgi_G.type().group()
    sg_H  = sgi_H.type().group()

    cen_G    = _centering_vecs(sg_G)
    cen_H    = _centering_vecs(sg_H)
    h_ops_np = _precompute_h_ops(sg_H)

    for n in [1, 2, 3, 4, 5, 7, 9]:
        for P in _candidate_P_matrices(n):
            if _lattice_compat(P, cen_G, cen_H) and _rot_and_inject_ok(h_ops_np, P):
                return True

    return False
