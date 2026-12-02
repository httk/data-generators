"""baernighausen_hall.py

Hall-setting wrapper around :func:`data_generators.baernighausen.baernighausen_step`.

``baernighausen.py`` does the expensive subgroup search in the ITA reference
setting for each space group.  This module does *not* redo that search.
Instead, it:

1. resolves the requested Hall keys from ``symmetry_basics.json``
2. obtains the published conventional change-of-basis operator from each
   Hall setting to the ITA reference setting
3. runs ``baernighausen_step(from_ita, to_ita)`` once in the standard setting
4. transports every returned object back into the requested Hall settings:
   - the basis matrix ``P``
   - the origin shift ``p``
5. partitions the symbolic orbits in the requested cells using their published
   first-orbit conventions; no additional subgroup search is performed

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

from cctbx import sgtbx

from .baernighausen import (
    _frac_mat,
    _mul3,
    _mv3,
    _subgroup_classification,
    _wyckoff_splitting,
    baernighausen_step,
)

# Import from the core baernighausen module (no numpy needed here)
from .json_io import load_symmetry_basics
from .setting_conventions import conventional_cb_op_matrices

# Conjugacy-class metadata carried over unchanged from the standard-setting
# record: a change of setting of G and H conjugates the whole configuration, so
# class membership and class sizes are setting independent.
_CLASS_FIELDS = ('conjugacy_class', 'n_conjugate_subgroups')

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
            raise FileNotFoundError(f"Could not locate symmetry_basics.json.gz; expected {candidates[2]}")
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


def _cb_op_matrices(hall_symbol, setting_code=None):
    """Return the Hall<->reference change-of-basis operators of a setting.

    Conventions (same layout as a cctbx change-of-basis operator):
        x_ref  = T     @ x_hall + t      (forward:  hall → ref/std)
        x_hall = T_inv @ x_ref  + t_inv  (inverse:  ref/std → hall)

    The operator is the *published* conventional setting transform
    (``setting_conventions.conventional_cb_op_matrices``), not cctbx's own
    ``change_of_basis_op_to_reference_setting``.  The two differ by a
    normalizer element in some settings.  Using the published one makes every
    Hall record the exact conjugate of the standard-setting record through the
    transform a consumer finds in ``spacegroup_setting_transforms``.  All
    entries are exact ``Fraction`` values.
    """
    return conventional_cb_op_matrices(hall_symbol, setting_code)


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


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------


def baernighausen_step_hall(
    from_hall_key,
    to_hall_key,
    indices=None,
    *,
    from_setting_code=None,
    to_setting_code=None,
):
    """Compute a Bärnighausen step between arbitrary Hall settings.

    Parameters
    ----------
    from_hall_key : str
        Hall key for G (supergroup) as in symmetry_basics.json.
        Underscores represent spaces.  Example: "-i_4_2_3"  (I4/mmm, ref).
    to_hall_key : str
        Hall key for H (subgroup).  Example: "-p_4_2_3"  (P4/mmm, ref).
    indices : iterable of int, optional
        Restrict the standard-setting computation to these subgroup indices
        (see :func:`baernighausen_step`).
    from_setting_code, to_setting_code : str, optional
        ITA setting codes (the part after ``n:``) selecting a specific label of
        a multi-label Hall setting (the three origin-choice-1 settings of space
        group 68); defaults to the primary label.

    Returns
    -------
    list of dict, one per standard-setting record (so one per conjugacy
    class of maximal subgroups and index), each with:
        index                 : int
        conjugacy_class, n_conjugate_subgroups
                              : conjugacy-class metadata, copied from the
                                standard-setting record when present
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
    from_ita, from_hall_symbol = _resolve_hall_key(from_hall_key)
    to_ita, to_hall_symbol = _resolve_hall_key(to_hall_key)

    # Change-of-basis operators
    #   T_G, t_G         : hall_G → std  (forward)
    #   T_G_inv, t_G_inv : std → hall_G  (inverse)
    T_G, t_G, T_G_inv, t_G_inv = _cb_op_matrices(from_hall_symbol, from_setting_code)
    T_H, t_H, T_H_inv, t_H_inv = _cb_op_matrices(to_hall_symbol, to_setting_code)

    # Core computation in IT std settings (untouched)
    if indices is None:
        std_results = baernighausen_step(from_ita, to_ita)
    else:
        std_results = baernighausen_step(from_ita, to_ita, indices=frozenset(indices))
    if not std_results:
        return []

    # Hall-setting space group objects for WP label mapping
    sgi_G_hall = sgtbx.space_group_info(symbol='Hall: ' + from_hall_symbol)
    sgi_H_hall = sgtbx.space_group_info(symbol='Hall: ' + to_hall_symbol)
    sg_G_hall = sgi_G_hall.type().group()
    sg_H_hall = sgi_H_hall.type().group()
    n_ltr_G_hall = int(sg_G_hall.n_ltr())
    n_ltr_H_hall = int(sg_H_hall.n_ltr())
    n_smx_G_hall = int(sg_G_hall.order_z()) // n_ltr_G_hall
    n_smx_H_hall = int(sg_H_hall.order_z()) // n_ltr_H_hall

    results = []
    for r in std_results:
        P_std = r['pmat']
        p_std = [Fraction(x) for x in r['pvec']]

        P_hall = _transform_P(P_std, T_G_inv, T_H)
        p_hall = _transform_p(p_std, T_G_inv, t_G, P_std, t_H)
        subgroup_type, k_subtype = _subgroup_classification(
            n_smx_G_hall, n_smx_H_hall, n_ltr_G_hall, n_ltr_H_hall, P_hall
        )
        if subgroup_type != r.get('subgroup_type'):
            raise RuntimeError(
                f"{from_hall_key} -> {to_hall_key} idx={r['index']}: Hall subgroup_type {subgroup_type!r} "
                f"disagrees with standard {r.get('subgroup_type')!r}"
            )

        # Repartition using the actual Hall representatives. Merely changing
        # basis does not carry the standard canonical branch to the published
        # Hall branch, and may change the conventional-cell multiplicity.
        splitting_hall = _wyckoff_splitting(
            sgi_G_hall,
            sg_G_hall,
            sgi_H_hall,
            sg_H_hall,
            P_hall,
            p_hall,
            g_setting_code=from_setting_code,
            h_setting_code=to_setting_code,
        )

        results.append(
            {
                'index': r['index'],
                **({'subgroup_type': subgroup_type, 'k_subtype': k_subtype} if subgroup_type else {}),
                **{key: r[key] for key in _CLASS_FIELDS if key in r},
                'P': P_hall,
                'p': p_hall,
                'wyckoff_splitting': splitting_hall,
            }
        )

    return results
