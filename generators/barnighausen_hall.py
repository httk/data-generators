"""barnighausen_hall.py

Extends barnighausen_step() to arbitrary Hall symbol settings from
spacegroup_data.json.  The main entry point is barnighausen_step_hall().

Usage
-----
    from barnighausen_hall import barnighausen_step_hall, affine_to_xyz_str

    # SG 139 (I4/mmm) in reference setting → SG 123 (P4/mmm) in reference setting
    results = barnighausen_step_hall("-i_4_2_3", "-p_4_2_3")

    # SG 139 reference → SG 123 reference  (same as above; see barnighausen_step)
    # SG 48 origin-choice-1 (non-reference) → SG 47 reference
    results = barnighausen_step_hall("p_2_2_-1n", "-p_2_2")

The returned structure is the same dict as barnighausen_step(), but with
coordinates expressed in the respective Hall settings:

    {
        "index"               : int,
        "transformation_matrix": list[list[Fraction]],  # may be non-integer!
        "origin_shift"        : list[Fraction],
        "wyckoff_splitting"   : dict,  # Hall G-letter → [(Hall H-letter, first_orbit, affine)]
    }

Note: transformation_matrix entries are exact Fraction values.  For reference
(standard ITA) settings they happen to be integers.  For non-reference settings
(axis permutations, origin choices) they are still integers in practice (the
cb_op rotation is always a signed permutation matrix for this dataset).  The
Fraction type is used throughout for generality.
"""

from fractions import Fraction
import json
from pathlib import Path

from cctbx import sgtbx, uctbx

# Import from the core barnighausen module (no numpy needed here)
from .barnighausen import (
    barnighausen_step,
    affine_to_xyz_str,          # re-exported for convenience
    _det3, _mul3, _mv3, _frac_mat,
    _find_wyckoff,
    _GEN,
)


# ---------------------------------------------------------------------------
# Lazy-loaded spacegroup_data.json
# ---------------------------------------------------------------------------

_SG_DATA = None


def _get_sg_data():
    global _SG_DATA
    if _SG_DATA is None:
        data_path = Path(__file__).parent / "spacegroup_data.json"
        with open(data_path) as f:
            _SG_DATA = json.load(f)
    return _SG_DATA


# ---------------------------------------------------------------------------
# Hall key resolution
# ---------------------------------------------------------------------------

def _resolve_hall_key(hall_key):
    """Return (ita_number, hall_symbol) for a hall_key from spacegroup_data.json.

    hall_symbol has spaces instead of underscores (cctbx convention).
    Raises KeyError if hall_key is not found.
    """
    entry = _get_sg_data()[hall_key]
    ita_number = entry["ita_number"]
    hall_symbol = hall_key.replace('_', ' ')
    return ita_number, hall_symbol


# ---------------------------------------------------------------------------
# Change-of-basis operator extraction
# ---------------------------------------------------------------------------

def _cb_op_matrices(hall_symbol):
    """Extract change-of-basis matrices for Hall → ITA reference setting.

    Conventions (cctbx):
        x_ref  = T     @ x_hall + t      (forward:  hall → ref/std)
        x_hall = T_inv @ x_ref  + t_inv  (inverse:  ref/std → hall)

    Returns
    -------
    T     : 3×3 list[list[Fraction]]   hall → ref rotation
    t     : list[Fraction]             hall → ref translation
    T_inv : 3×3 list[list[Fraction]]   ref → hall rotation
    t_inv : list[Fraction]             ref → hall translation
    """
    sgi = sgtbx.space_group_info(symbol='Hall: ' + hall_symbol)
    cb_op = sgi.change_of_basis_op_to_reference_setting()

    def _extract(c):
        r_mx  = c.r()
        r_den = r_mx.den()
        r_vals = r_mx.as_double()   # already divided by r_den; multiply back for int
        T = [[Fraction(round(r_vals[3*i + j] * r_den), r_den)
              for j in range(3)] for i in range(3)]
        t_vals = c.t().as_double()  # stored with denominator 12 in cctbx
        t = [Fraction(round(x * 12), 12) for x in t_vals]
        return T, t

    T,     t     = _extract(cb_op.c())
    T_inv, t_inv = _extract(cb_op.c_inv())
    return T, t, T_inv, t_inv


# ---------------------------------------------------------------------------
# Coordinate transformation helpers
# ---------------------------------------------------------------------------

def _transform_P(P_std, T_G_inv, T_H):
    """Compute P_hall = T_G_inv @ P_std @ T_H.

    P_std   : 3×3 list[list[int]]              integer std transform matrix
    T_G_inv : 3×3 list[list[Fraction]]         std → hall_G rotation
    T_H     : 3×3 list[list[Fraction]]         hall_H → std rotation

    Returns 3×3 list[list[Fraction]].
    """
    return _mul3(T_G_inv, _mul3(_frac_mat(P_std), T_H))


def _transform_p(p_std, T_G_inv, t_G, P_std, t_H):
    """Compute p_hall = T_G_inv @ (p_std - t_G + P_std @ t_H)  mod 1.

    Derivation: the subgroup condition x_H = P^{-1}(x_G - p) is preserved
    under the combined change-of-basis; collecting origin-shift terms gives:
        p_hall = T_G^{-1} @ (p_std - t_G + P_std @ t_H)

    p_std   : list[Fraction]             origin shift in std G coords
    T_G_inv : 3×3 list[list[Fraction]]  (rotation part only; no t_G_inv offset)
    t_G     : list[Fraction]            hall_G → std translation
    P_std   : 3×3 list[list[int]]       standard transformation matrix
    t_H     : list[Fraction]            hall_H → std translation

    Returns list[Fraction], each entry in [0, 1).
    """
    P_t_H = _mv3(_frac_mat(P_std), t_H)
    inner = [p_std[k] - t_G[k] + P_t_H[k] for k in range(3)]
    return [x % 1 for x in _mv3(T_G_inv, inner)]


def _transform_affine(affine_std, T_G, t_G, T_H_inv, t_H_inv):
    """Transform a 3×4 affine matrix from standard to Hall coordinates.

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

    Returns 3×4 list[list[Fraction]].
    """
    M_rot   = [[affine_std[i][j] for j in range(3)] for i in range(3)]
    M_trans = [affine_std[i][3]                     for i in range(3)]

    # Rotation part: T_H_inv @ M_rot @ T_G
    new_rot = _mul3(T_H_inv, _mul3(M_rot, T_G))

    # Translation part: T_H_inv @ (M_rot @ t_G + M_trans) + t_H_inv  mod 1
    Mrot_tG  = _mv3(M_rot, t_G)
    inner_t  = [Mrot_tG[k] + M_trans[k] for k in range(3)]
    Tinv_it  = _mv3(T_H_inv, inner_t)
    new_trans = [(Tinv_it[k] + t_H_inv[k]) % 1 for k in range(3)]

    return [[new_rot[i][j] for j in range(3)] + [new_trans[i]] for i in range(3)]


# ---------------------------------------------------------------------------
# Wyckoff label mapping: ITA standard ↔ Hall setting
# ---------------------------------------------------------------------------

def _build_wp_label_map(sgi_hall, sg_hall, T_std_to_hall, t_std_to_hall):
    """Build dict: std_WP_letter → hall_WP_letter.

    For each WP in the ITA reference setting, computes a numerical
    representative (using _GEN substitution for free parameters), transforms
    to Hall coordinates, and finds the matching letter in the Hall WP table
    using cctbx's native site_symmetry + wyckoff_table.mapping().

    Parameters
    ----------
    sgi_hall       : sgtbx.space_group_info for the Hall setting
    sg_hall        : sgtbx space group for the Hall setting
    T_std_to_hall  : 3×3 list[list[Fraction]]  std → hall rotation
    t_std_to_hall  : list[Fraction]            std → hall translation

    Returns dict: std_letter (str) → hall_letter (str).
    """
    ita_number = sgi_hall.type().number()
    sgi_std    = sgtbx.space_group_info(number=ita_number)
    wt_std     = sgi_std.wyckoff_table()
    wt_hall    = sgi_hall.wyckoff_table()

    uc = uctbx.unit_cell('500 500 500 90 90 90')

    # Float versions for the fast numerical WP search
    T_f = [[float(T_std_to_hall[i][j]) for j in range(3)] for i in range(3)]
    t_f = [float(t_std_to_hall[k])     for k in range(3)]

    mapping = {}
    for i in range(wt_std.size()):
        wp_std       = wt_std.position(i)
        letter_std   = wp_std.letter()
        if letter_std == '@':
            letter_std = 'A'

        # Representative in std coords (apply special_op to generic _GEN point)
        sop   = wp_std.special_op()
        r_sop = list(sop.r().as_double())
        t_sop = list(sop.t().as_double())
        x_std = [sum(r_sop[3*k + j] * _GEN[j] for j in range(3)) + t_sop[k]
                 for k in range(3)]

        # Transform to Hall coords (no % 1.0 — unreduced coords work correctly
        # with cctbx's site_symmetry for WPs with rotational special_ops)
        x_hall = tuple(
            sum(T_f[k][j] * x_std[j] for j in range(3)) + t_f[k]
            for k in range(3)
        )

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

def _transform_splitting(splitting_std, g_label_map, h_label_map,
                          hall_wyckoff_H,
                          T_G, t_G, T_H_inv, t_H_inv):
    """Transform a wyckoff_splitting dict from standard to Hall coordinates.

    Parameters
    ----------
    splitting_std  : dict
        barnighausen_step output:
        G_std_letter → [(H_std_letter, first_orbit_std, affine_std), ...]
    g_label_map    : dict   std → hall letter mapping for G
    h_label_map    : dict   std → hall letter mapping for H
    hall_wyckoff_H : dict   spacegroup_data.json wyckoff sub-dict for to_hall_key
    T_G, t_G       : 3×3 Fraction, 3-vec Fraction   hall_G → std transform
    T_H_inv, t_H_inv : 3×3 Fraction, 3-vec Fraction   std → hall_H transform

    Returns dict: G_hall_letter → [(H_hall_letter, first_orbit_hall, affine_hall), ...]
    """
    result = {}
    for g_std_letter, h_list in splitting_std.items():
        g_hall_letter = g_label_map.get(g_std_letter, g_std_letter)
        new_h_list = []
        for (h_std_letter, first_orbit_std, affine_std) in h_list:
            h_hall_letter = h_label_map.get(h_std_letter, h_std_letter)

            # first_orbit from spacegroup_data.json for the Hall H setting
            if h_hall_letter in hall_wyckoff_H:
                first_orbit_hall = hall_wyckoff_H[h_hall_letter]['first_orbit']
            else:
                first_orbit_hall = first_orbit_std   # fallback (shouldn't happen)

            affine_hall = _transform_affine(affine_std, T_G, t_G, T_H_inv, t_H_inv)
            new_h_list.append((h_hall_letter, first_orbit_hall, affine_hall))

        result[g_hall_letter] = new_h_list
    return result


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def barnighausen_step_hall(from_hall_key, to_hall_key):
    """Compute a Bärnighausen tree step between two arbitrary Hall settings.

    Parameters
    ----------
    from_hall_key : str
        Hall key for G (supergroup) as in spacegroup_data.json.
        Underscores represent spaces.  Example: "-i_4_2_3"  (I4/mmm, ref).
    to_hall_key : str
        Hall key for H (subgroup).  Example: "-p_4_2_3"  (P4/mmm, ref).

    Returns
    -------
    list of dict, each with:
        index                 : int
        transformation_matrix : list[list[Fraction]]  — may be non-integer for
                                non-standard settings; use float() to display
        origin_shift          : list[Fraction]
        wyckoff_splitting     : dict
            G_hall_letter → [(H_hall_letter, first_orbit_hall, affine_3x4), ...]

    Returns [] if H is not a subgroup of G.

    Notes
    -----
    - For reference settings the result is identical (modulo WP letter order)
      to barnighausen_step(from_ita, to_ita).
    - transformation_matrix entries are exact Fraction values; for the dataset
      in spacegroup_data.json (monoclinic axis choices, orthorhombic axis
      permutations, and origin-choice variants) they are always integers in
      practice.
    - affine_to_xyz_str() from this module (re-exported from barnighausen.py)
      works unchanged on the transformed affine_3x4 entries.
    """
    sg_data = _get_sg_data()

    from_ita, from_hall_symbol = _resolve_hall_key(from_hall_key)
    to_ita,   to_hall_symbol   = _resolve_hall_key(to_hall_key)

    # Change-of-basis operators
    #   T_G, t_G         : hall_G → std  (forward)
    #   T_G_inv, t_G_inv : std → hall_G  (inverse)
    T_G,   t_G,   T_G_inv, t_G_inv = _cb_op_matrices(from_hall_symbol)
    T_H,   t_H,   T_H_inv, t_H_inv = _cb_op_matrices(to_hall_symbol)

    # Core computation in ITA standard settings (untouched)
    std_results = barnighausen_step(from_ita, to_ita)
    if not std_results:
        return []

    # Hall-setting space group objects for WP label mapping
    sgi_G_hall = sgtbx.space_group_info(symbol='Hall: ' + from_hall_symbol)
    sgi_H_hall = sgtbx.space_group_info(symbol='Hall: ' + to_hall_symbol)
    sg_G_hall  = sgi_G_hall.type().group()
    sg_H_hall  = sgi_H_hall.type().group()

    # Build WP label maps: std letter → hall letter
    g_label_map = _build_wp_label_map(sgi_G_hall, sg_G_hall, T_G_inv, t_G_inv)
    h_label_map = _build_wp_label_map(sgi_H_hall, sg_H_hall, T_H_inv, t_H_inv)

    hall_wyckoff_H = sg_data[to_hall_key].get('wyckoff', {})

    results = []
    for r in std_results:
        P_std = r['transformation_matrix']
        p_std = r['origin_shift']

        P_hall = _transform_P(P_std, T_G_inv, T_H)
        p_hall = _transform_p(p_std, T_G_inv, t_G, P_std, t_H)

        splitting_hall = _transform_splitting(
            r['wyckoff_splitting'],
            g_label_map, h_label_map,
            hall_wyckoff_H,
            T_G, t_G, T_H_inv, t_H_inv,
        )

        results.append({
            'index':                r['index'],
            'transformation_matrix': P_hall,
            'origin_shift':          p_hall,
            'wyckoff_splitting':     splitting_hall,
        })

    return results
