"""baernighausen_hall.py

Hall-setting wrapper around :func:`generators.baernighausen.baernighausen_step`.

``baernighausen.py`` does the expensive subgroup search in the ITA reference
setting for each space group.  This module does *not* redo that search.
Instead, it:

1. resolves the requested Hall keys from ``symmetry_basics.json``
2. obtains the cctbx change-of-basis operator from each Hall setting to the
   ITA reference setting
3. runs ``baernighausen_step(from_ita, to_ita)`` once in the standard setting
4. transports every returned object back into the requested Hall settings:
   - the basis matrix ``P``
   - the origin shift ``p``
   - each stored 3x4 affine map in the Wyckoff splitting
   - the Wyckoff letters and first-orbit strings

The main entry point is :func:`baernighausen_step_hall`.  Its output has the
same shape as ``baernighausen_step()``, but all coordinates and Wyckoff labels
are expressed in the requested Hall settings rather than the ITA reference
setting.

The API itself still allows identical Hall keys as input. The generated
``baernighausen_hall.json`` dataset does not store those exact self-pairs,
because same-Hall equivalences are meant to be covered by the isomorphic
subgroup and Euclidean-normalizer data instead of by Bärnighausen edges.

Exact arithmetic is preserved throughout with ``Fraction`` values.  Even when
the transformed matrices are integral in practice (which they are for the Hall
variants in this dataset), the code keeps the exact rational form so the
transport logic is mathematically explicit and safe.
"""

from fractions import Fraction
from pathlib import Path

from cctbx import sgtbx, uctbx

from .baernighausen import (
    _GEN,
    _frac_mat,
    _mul3,
    _mv3,
    baernighausen_step,
)

# Import from the core baernighausen module (no numpy needed here)
from .json_io import load_symmetry_basics

# ---------------------------------------------------------------------------
# Lazy-loaded symmetry_basics.json
# ---------------------------------------------------------------------------

_SG_DATA = None


def _get_sg_data():
    """Load and cache ``symmetry_basics.json`` from the generators directory.

    The cache allows repeated Hall-key resolution and Wyckoff lookups without
    rereading the JSON file.  ``generate_baernighausen_hall.py`` may also inject
    already-loaded data into ``_SG_DATA`` so worker processes can reuse the same
    object without path-dependent reloads.
    """
    global _SG_DATA
    if _SG_DATA is None:
        candidates = [
            Path(__file__).parent / "symmetry_basics.json.gz",
            Path(__file__).parent / "symmetry_basics.json",
            Path(__file__).resolve().parents[2] / "data" / "symmetry_basics.json.gz",
            Path(__file__).resolve().parents[2] / "data" / "symmetry_basics.json",
        ]
        for data_path in candidates:
            if data_path.exists():
                _SG_DATA = load_symmetry_basics(data_path)
                break
        if _SG_DATA is None:
            raise FileNotFoundError("Could not locate symmetry_basics.json in the package source directory or data/.")
    return _SG_DATA


# ---------------------------------------------------------------------------
# Hall key resolution
# ---------------------------------------------------------------------------


def _resolve_hall_key(hall_key):
    """Resolve a stored Hall key to ``(ita_number, cctbx_hall_symbol)``.

    ``symmetry_basics.json`` stores keys with underscores because they are used
    as JSON object keys and filesystem-friendly identifiers.  cctbx expects the
    Hall symbol with literal spaces, so this helper also performs that
    formatting conversion.
    """
    entry = _get_sg_data()[hall_key]
    ita_number = entry["it_number"]
    hall_symbol = hall_key.replace('_', ' ')
    return ita_number, hall_symbol


# ---------------------------------------------------------------------------
# Change-of-basis operator extraction
# ---------------------------------------------------------------------------


def _cb_op_matrices(hall_symbol):
    """Extract the Hall<->reference change-of-basis operators from cctbx.

    Conventions (cctbx):
        x_ref  = T     @ x_hall + t      (forward:  hall → ref/std)
        x_hall = T_inv @ x_ref  + t_inv  (inverse:  ref/std → hall)

    The values are converted immediately into exact ``Fraction`` objects.  That
    avoids any later ambiguity about whether a transformed subgroup description
    is merely numerically close to an exact rational result.
    """
    sgi = sgtbx.space_group_info(symbol='Hall: ' + hall_symbol)
    cb_op = sgi.change_of_basis_op_to_reference_setting()

    def _extract(c):
        # Use the exact integer numerators and the operator's own denominators
        # rather than re-quantizing floats. Change-of-basis operators do not use
        # the symmetry-operation translation base of 12 (cctbx stores them with a
        # larger base, e.g. 144), so any hardcoded denominator silently corrupts
        # shifts such as 1/8 that are not representable on that grid.
        r_mx = c.r()
        r_num = r_mx.num()
        r_den = r_mx.den()
        T = [[Fraction(int(r_num[3 * i + j]), r_den) for j in range(3)] for i in range(3)]
        t_vec = c.t()
        t_num = t_vec.num()
        t_den = t_vec.den()
        t = [Fraction(int(t_num[i]), t_den) for i in range(3)]
        return T, t

    T, t = _extract(cb_op.c())
    T_inv, t_inv = _extract(cb_op.c_inv())
    return T, t, T_inv, t_inv


# ---------------------------------------------------------------------------
# Coordinate transformation helpers
# ---------------------------------------------------------------------------


def _transform_P(P_std, T_G_inv, T_H):
    """Transport the basis matrix from standard settings to Hall settings.

    If ``P_std`` satisfies ``x_G_std = P_std * x_H_std + p_std`` in the ITA
    reference settings, then after substituting the change-of-basis operators
    the Hall-setting matrix is:

        P_hall = T_G_inv * P_std * T_H

    The result is kept as exact ``Fraction`` entries because the Hall change of
    basis is represented exactly.
    """
    return _mul3(T_G_inv, _mul3(_frac_mat(P_std), T_H))


def _transform_p(p_std, T_G_inv, t_G, P_std, t_H):
    """Transport the origin shift from standard settings to Hall settings.

    Derivation: the subgroup condition x_H = P^{-1}(x_G - p) is preserved
    under the combined change-of-basis; collecting origin-shift terms gives:
        p_hall = T_G^{-1} @ (p_std - t_G + P_std @ t_H)

    p_std   : list[Fraction]             origin shift in std G coords
    T_G_inv : 3×3 list[list[Fraction]]  (rotation part only; no t_G_inv offset)
    t_G     : list[Fraction]            hall_G → std translation
    P_std   : 3×3 list[list[int]]       standard transformation matrix
    t_H     : list[Fraction]            hall_H → std translation

    The final modulo reduction is done componentwise so the returned shift is a
    normalized Hall-setting origin choice in ``[0, 1)``.
    """
    P_t_H = _mv3(_frac_mat(P_std), t_H)
    inner = [p_std[k] - t_G[k] + P_t_H[k] for k in range(3)]
    return [x % 1 for x in _mv3(T_G_inv, inner)]


def _transform_affine(affine_std, T_G, t_G, T_H_inv, t_H_inv):
    """Transport one stored 3x4 affine map into Hall coordinates.

    In standard:   x_H_can_std  = M[:, :3] @ x_G_std  + M[:, 3]
    In Hall:       x_H_can_hall = M_hall[:, :3] @ x_G_hall + M_hall[:, 3]

    Change-of-basis:
        x_G_std   = T_G     @ x_G_hall + t_G
        x_H_hall  = T_H_inv @ x_H_std  + t_H_inv

    Derived formulas:
        M_hall[:, :3] = T_H_inv @ M[:, :3] @ T_G
        M_hall[:, 3]  = T_H_inv @ (M[:, :3] @ t_G + M[:, 3]) + t_H_inv  (mod 1)

    Parameters
    ----------
    affine_std : 3×4 list[list[Fraction]]
    T_G        : 3×3 list[list[Fraction]]   hall_G → std rotation
    t_G        : list[Fraction]             hall_G → std translation
    T_H_inv    : 3×3 list[list[Fraction]]   std → hall_H rotation
    t_H_inv    : list[Fraction]             std → hall_H translation

    This is the affine analogue of ``_transform_P()`` and ``_transform_p()``.
    It preserves the semantic contract of the stored affine map: applying the
    transformed matrix in Hall coordinates lands on the canonical Hall-setting
    representative of the target Wyckoff orbit.
    """
    M_rot = [[affine_std[i][j] for j in range(3)] for i in range(3)]
    M_trans = [affine_std[i][3] for i in range(3)]

    # Rotation part: T_H_inv @ M_rot @ T_G
    new_rot = _mul3(T_H_inv, _mul3(M_rot, T_G))

    # Translation part: T_H_inv @ (M_rot @ t_G + M_trans) + t_H_inv  mod 1
    Mrot_tG = _mv3(M_rot, t_G)
    inner_t = [Mrot_tG[k] + M_trans[k] for k in range(3)]
    Tinv_it = _mv3(T_H_inv, inner_t)
    new_trans = [(Tinv_it[k] + t_H_inv[k]) % 1 for k in range(3)]

    return [[new_rot[i][j] for j in range(3)] + [new_trans[i]] for i in range(3)]


# ---------------------------------------------------------------------------
# Wyckoff label mapping: ITA standard ↔ Hall setting
# ---------------------------------------------------------------------------


def _build_wp_label_map(sgi_hall, sg_hall, T_std_to_hall, t_std_to_hall):
    """Build the exact Wyckoff-letter correspondence from standard to Hall.

    Letter transport is not always a simple permutation known a priori.  The
    safe way to map labels is:
    - evaluate a representative point for each standard-setting Wyckoff
      position using the same generic probe point as the core search
    - transport that point to the Hall setting
    - ask cctbx which Hall-setting Wyckoff position contains it

    This produces a direct ``std_letter -> hall_letter`` mapping that is then
    applied to the computed splitting.

    Parameters
    ----------
    sgi_hall       : sgtbx.space_group_info for the Hall setting
    sg_hall        : sgtbx space group for the Hall setting
    T_std_to_hall  : 3×3 list[list[Fraction]]  std → hall rotation
    t_std_to_hall  : list[Fraction]            std → hall translation

    The mapping is computed separately for the G and H settings because both
    sides of the splitting may relabel under the Hall change of basis.
    """
    ita_number = sgi_hall.type().number()
    sgi_std = sgtbx.space_group_info(number=ita_number)
    wt_std = sgi_std.wyckoff_table()
    wt_hall = sgi_hall.wyckoff_table()

    uc = uctbx.unit_cell('500 500 500 90 90 90')

    # Float versions for the fast numerical WP search
    T_f = [[float(T_std_to_hall[i][j]) for j in range(3)] for i in range(3)]
    t_f = [float(t_std_to_hall[k]) for k in range(3)]

    mapping = {}
    for i in range(wt_std.size()):
        wp_std = wt_std.position(i)
        letter_std = wp_std.letter()
        if letter_std == '@':
            letter_std = 'A'

        # Representative in std coords (apply special_op to generic _GEN point)
        sop = wp_std.special_op()
        r_sop = list(sop.r().as_double())
        t_sop = list(sop.t().as_double())
        x_std = [sum(r_sop[3 * k + j] * _GEN[j] for j in range(3)) + t_sop[k] for k in range(3)]

        # Transform to Hall coords (no % 1.0 — unreduced coords work correctly
        # with cctbx's site_symmetry for WPs with rotational special_ops)
        x_hall = tuple(sum(T_f[k][j] * x_std[j] for j in range(3)) + t_f[k] for k in range(3))

        # Use cctbx native WP identification
        ss = sgtbx.site_symmetry(uc, sg_hall, x_hall)
        wm = wt_hall.mapping(ss)
        letter_hall = wm.position().letter()
        if letter_hall == '@':
            letter_hall = 'A'
        mapping[letter_std] = letter_hall

    return mapping


# ---------------------------------------------------------------------------
# Wyckoff splitting transformation
# ---------------------------------------------------------------------------


def _transform_splitting(splitting_std, g_label_map, h_label_map, hall_wyckoff_H, T_G, t_G, T_H_inv, t_H_inv):
    """Transport a full Wyckoff splitting from standard to Hall coordinates.

    Parameters
    ----------
    splitting_std  : dict
        baernighausen_step output:
        G_std_letter → [(H_std_letter, first_orbit_std, affine_std), ...]
    g_label_map    : dict   std → hall letter mapping for G
    h_label_map    : dict   std → hall letter mapping for H
    hall_wyckoff_H : dict   symmetry_basics.json wyckoff sub-dict for to_hall_key
    T_G, t_G       : 3×3 Fraction, 3-vec Fraction   hall_G → std transform
    T_H_inv, t_H_inv : 3×3 Fraction, 3-vec Fraction   std → hall_H transform

    For each entry the function:
    - remaps the G and H Wyckoff letters through the precomputed label maps
    - replaces the first-orbit string with the one stored for the Hall H
      setting in ``symmetry_basics.json``
    - transports the stored 3x4 affine map with ``_transform_affine()``

    The combinatorics of the split are unchanged.  Only the coordinate system,
    letters, and displayed first-orbit strings are rewritten.
    """
    result = {}
    for g_std_letter, h_list in splitting_std.items():
        g_hall_letter = g_label_map.get(g_std_letter, g_std_letter)
        new_h_list = []
        for h_std_letter, first_orbit_std, affine_std in h_list:
            h_hall_letter = h_label_map.get(h_std_letter, h_std_letter)

            # first_orbit from symmetry_basics.json for the Hall H setting
            if h_hall_letter in hall_wyckoff_H:
                first_orbit_hall = hall_wyckoff_H[h_hall_letter]['first_orbit']
            else:
                first_orbit_hall = first_orbit_std  # fallback (shouldn't happen)

            affine_hall = _transform_affine(affine_std, T_G, t_G, T_H_inv, t_H_inv)
            new_h_list.append((h_hall_letter, first_orbit_hall, affine_hall))

        result[g_hall_letter] = new_h_list
    return result


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------


def baernighausen_step_hall(from_hall_key, to_hall_key):
    """Compute a Bärnighausen step between arbitrary Hall settings.

    Parameters
    ----------
    from_hall_key : str
        Hall key for G (supergroup) as in symmetry_basics.json.
        Underscores represent spaces.  Example: "-i_4_2_3"  (I4/mmm, ref).
    to_hall_key : str
        Hall key for H (subgroup).  Example: "-p_4_2_3"  (P4/mmm, ref).

    Returns
    -------
    list of dict, each with:
        index                 : int
        P                     : list[list[Fraction]]  — may be non-integer for
                                non-standard settings; use float() to display
        p                     : list[Fraction]
        wyckoff_splitting     : dict
            G_hall_letter → [(H_hall_letter, first_orbit_hall, affine_3x4), ...]

    No subgroup search is repeated here.  The expensive work is delegated to
    ``baernighausen_step(from_ita, to_ita)``, and this wrapper only performs the
    exact coordinate transport described in the module docstring.

    Returns an empty list if the standard-setting computation finds no subgroup
    relation. The higher-level Hall generator intentionally omits the exact
    self-pairs ``from_hall_key == to_hall_key`` from its JSON output, but this
    function keeps the full mathematical API available for direct callers.
    """
    sg_data = _get_sg_data()

    from_ita, from_hall_symbol = _resolve_hall_key(from_hall_key)
    to_ita, to_hall_symbol = _resolve_hall_key(to_hall_key)

    # Change-of-basis operators
    #   T_G, t_G         : hall_G → std  (forward)
    #   T_G_inv, t_G_inv : std → hall_G  (inverse)
    T_G, t_G, T_G_inv, t_G_inv = _cb_op_matrices(from_hall_symbol)
    T_H, t_H, T_H_inv, t_H_inv = _cb_op_matrices(to_hall_symbol)

    # Core computation in IT std settings (untouched)
    std_results = baernighausen_step(from_ita, to_ita)
    if not std_results:
        return []

    # Hall-setting space group objects for WP label mapping
    sgi_G_hall = sgtbx.space_group_info(symbol='Hall: ' + from_hall_symbol)
    sgi_H_hall = sgtbx.space_group_info(symbol='Hall: ' + to_hall_symbol)
    sg_G_hall = sgi_G_hall.type().group()
    sg_H_hall = sgi_H_hall.type().group()

    # Build WP label maps: std letter → hall letter
    g_label_map = _build_wp_label_map(sgi_G_hall, sg_G_hall, T_G_inv, t_G_inv)
    h_label_map = _build_wp_label_map(sgi_H_hall, sg_H_hall, T_H_inv, t_H_inv)

    hall_wyckoff_H = sg_data[to_hall_key].get('wyckoff', {})

    results = []
    for r in std_results:
        P_std = r['pmat']
        p_std = [Fraction(x) for x in r['pvec']]

        P_hall = _transform_P(P_std, T_G_inv, T_H)
        p_hall = _transform_p(p_std, T_G_inv, t_G, P_std, t_H)

        splitting_hall = _transform_splitting(
            r['wyckoff_splitting'],
            g_label_map,
            h_label_map,
            hall_wyckoff_H,
            T_G,
            t_G,
            T_H_inv,
            t_H_inv,
        )

        results.append(
            {
                'index': r['index'],
                'subgroup_type': r['subgroup_type'],
                'k_subtype': r['k_subtype'],
                'P': P_hall,
                'p': p_hall,
                'wyckoff_splitting': splitting_hall,
            }
        )

    return results
