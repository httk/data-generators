"""generate_basics_hall.py

Extracts comprehensive space-group and Wyckoff-position data from cctbx for
the Hall settings exposed by sgtbx, writing symmetry_basics.json(.gz).

The setting list is derived from sgtbx.space_group_symbol_iterator(), which
yields 530 iterator rows. The 3 SG 68 origin-choice-1 pairs that share an
identical Hall symbol (Ccca/Cccb, Abaa/Acaa, Bbcb/Bbab) collapse by Hall key,
so the output contains 527 Hall-keyed space-group entries.

HM symbols are primarily sourced from src/data_generators/symbols_source.json, which is
derived from the ITA 1.5.4.4 reference table. Modern e-glide spellings are
handled in the symbol pipeline. Duplicate SG 68 iterator names are still kept
as aliases when cctbx exposes multiple names for the same Hall key; the older
cctbx-derived legacy alias injection path is currently disabled.

The JSON-LD output stores space groups under ``data.spacegroups`` as an ordered
list, with ``indicies.index_hall_entry_to_spacegroups`` mapping Hall entries in
computer notation (e.g. 'p_1', '-p_2y', 'c_-2yc') to list indices.
It also stores IT-number keyed indices for the IT standard reference setting
and the default spglib Hall setting.
It also contains ``data.pointgroups`` as an ordered list.
"""

import argparse
import hashlib
import re
from collections import defaultdict
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path

from cctbx import sgtbx
from cctbx.sgtbx import harker

import numpy as np
import spglib

from data_generators.affine_transformation import make_affine_transformation, wrap_op
from data_generators.asu import extract_bounded_asu
from data_generators.asu_branch_feasibility import first_orbit_index_hitting_asu
from data_generators.euclidean_normalizer import euclidean_normalizer_group
from data_generators.json_io import (
    load_json,
    resolve_output_path,
    write_jsonld_collections,
)
from data_generators.setting_conventions import (
    conventional_setting_transform,
    setting_codes,
    wyckoff_letter_map,
    wyckoff_letter_sort_key,
)
from data_generators.spglib_default_settings import SPGLIB_SETTINGS
from data_generators.symmetry_helpers import centering_offsets as _centering_offsets
from data_generators.symmetry_helpers import rot_type_str as _rot_type_str

_SIGNED_PERMUTATION_CB_OPS = tuple(
    (
        ",".join(f"{sign}{axis}" for sign, axis in zip(signs, perm)),
        sgtbx.change_of_basis_op(",".join(f"{sign}{axis}" for sign, axis in zip(signs, perm))),
    )
    for perm in permutations(("a", "b", "c"))
    for signs in product(("", "-"), repeat=3)
)


# -------
# Helpers
# -------

VARS = ("x", "y", "z")

E_GLIDE_RENAMES = {
    # SG 39
    "Abm2": "Aem2",
    "Ac2m": "Ae2m",
    "Bma2": "Bme2",
    "Cm2a": "Cm2e",
    "B2cm": "B2em",
    "C2mb": "C2me",
    # SG 41
    "Aba2": "Aea2",
    "Ac2a": "Ae2a",
    "Bba2": "Bbe2",
    "Cc2a": "Cc2e",
    "B2cb": "B2eb",
    "C2cb": "C2ce",
    # SG 64
    "Cmca": "Cmce",
    "Ccmb": "Ccme",
    "Bbcm": "Bbem",
    "Bmab": "Bmeb",
    "Abma": "Aema",
    "Acam": "Aeam",
    # SG 67
    "Cmma": "Cmme",
    "Cmmb": "Cmme",
    "Bmam": "Bmem",
    "Bmcm": "Bmem",
    "Abmm": "Aemm",
    "Acmm": "Aemm",
    # SG 68
    "Ccca": "Ccce",
    "Cccb": "Ccce",
    "Bbab": "Bbeb",
    "Bbcb": "Bbeb",
    "Abaa": "Aeaa",
    "Acaa": "Aeaa",
}

# Enantiomorphic pairs: ITA number → ITA number of its mirror-image partner.
# These 11 pairs are the only space groups whose enantiomorph is a distinct
# space group (not related by a symmetry operation within the group itself).
ENANTIOMORPHIC_PARTNER: dict[int, int] = {
    76: 78,
    78: 76,
    91: 95,
    95: 91,
    92: 96,
    96: 92,
    144: 145,
    145: 144,
    151: 153,
    153: 151,
    152: 154,
    154: 152,
    169: 170,
    170: 169,
    171: 172,
    172: 171,
    178: 179,
    179: 178,
    180: 181,
    181: 180,
    212: 213,
    213: 212,
}

SYMMETRY_BASICS_JSONLD_CONTEXT = None


def parse_linear(expr):
    expr = expr.replace(" ", "")
    parts = re.findall(r'[+-]?[^+-]+', expr)
    coeffs = {v: Fraction(0) for v in VARS}
    const = Fraction(0)
    for p in parts:
        if not p or p == "+":
            continue
        # Strip leading '+' sign (e.g. "+y" -> "y", "+1/2*x" -> "1/2*x")
        if p.startswith("+"):
            p = p[1:]
        if "*" in p:
            a, v = p.split("*", 1)
            coeffs[v] += Fraction(a)
        elif p in VARS:
            coeffs[p] += 1
        elif p.startswith("-") and p[1:] in VARS:
            coeffs[p[1:]] -= 1
        else:
            const += Fraction(p)
    coeffs = {v: a for v, a in coeffs.items() if a}
    return coeffs, const


def gauss_solve_rational(A, b):
    m = len(A)
    n = len(A[0]) if m else 0
    M = [A[i][:] + [b[i]] for i in range(m)]
    r = 0
    pivots = [-1] * n
    for c in range(n):
        piv = None
        for i in range(r, m):
            if M[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        pivots[c] = r
        f = M[r][c]
        M[r] = [v / f for v in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [M[i][j] - f * M[r][j] for j in range(n + 1)]
        r += 1
        if r == m:
            break
    for i in range(m):
        if all(M[i][j] == 0 for j in range(n)) and M[i][n] != 0:
            return None
    x = [Fraction(0) for _ in range(n)]
    for c in range(n):
        pr = pivots[c]
        if pr != -1:
            x[c] = M[pr][n]
    return x


def proportional_ratio(v1, v2):
    """If v1 = r * v2 for some Fraction r, return r.  Else None."""
    ratio = None
    for a, b in zip(v1, v2):
        if b == 0:
            if a != 0:
                return None
        else:
            r = Fraction(a, 1) / Fraction(b, 1) if not isinstance(a, Fraction) else a / b
            if ratio is None:
                ratio = r
            elif r != ratio:
                return None
    return ratio


def _canon_const(f):
    """Canonicalize a constant Fraction to [0, 1) range."""
    return f % 1


def fmt_fraction(f):
    f = _canon_const(f)
    if f.denominator == 1:
        return str(f.numerator) if f.numerator != 0 else "0"
    return str(f)


def fmt_param_expr(coeff, name, const):
    const = _canon_const(const)
    pieces = []
    if coeff != 0:
        if coeff == 1:
            pieces.append(name)
        elif coeff == -1:
            pieces.append("-" + name)
        elif coeff.denominator == 1:
            # Integer coefficient: "2x" not "2*x"
            pieces.append(str(coeff.numerator) + name)
        else:
            pieces.append(str(coeff) + "*" + name)
    if const != 0:
        pieces.append(str(const))
    if not pieces:
        return "0"
    return "+".join(pieces).replace("+-", "-")


def _canonicalize_affine(aff):
    """Canonicalize translation components to [0, 1)."""
    a = [row[:] for row in aff]
    for i in range(3):
        a[i][3] = a[i][3] % 1
    return a


def _affine_sort_key(aff):
    """Sort key for exact Fraction-valued affine matrices."""
    return tuple((x.numerator, x.denominator) for row in aff for x in row)


def _serialize_affine(aff):
    return [[_frac_string(value) for value in row] for row in aff]


def _affine_transformation_from_homogeneous(aff, xyz):
    """Convert an exact 4x4 homogeneous affine map to the public 3x3+3-vector shape."""
    serialized = _serialize_affine(aff)
    return make_affine_transformation(
        [row[:3] for row in serialized[:3]],
        [row[3] for row in serialized[:3]],
        xyz=xyz,
    )


def _homogeneous_from_affine_transformation(item):
    matrix = item["matrix"]
    vector = item["vector"]
    return [
        [Fraction(str(matrix[row][col])) for col in range(3)] + [Fraction(str(vector[row]))] for row in range(3)
    ] + [[Fraction(0), Fraction(0), Fraction(0), Fraction(1)]]


def _orbit_xyz(orbit):
    return [item["xyz"] for item in orbit]


def _format_vector(vec):
    return [_frac_string(value) for value in vec]


def _format_cctbx_fraction_vector(value):
    return [part.strip() for part in str(value).split(",")]


def _linear_key(aff):
    return tuple(tuple(aff[i][j] for j in range(3)) for i in range(3))


def _translation_vector(aff):
    return tuple(aff[i][3] % 1 for i in range(3))


def _vector_delta(a, b):
    return tuple((a[i] - b[i]) % 1 for i in range(3))


def _factorize_orbit_by_offsets(wp_entry, offsets):
    """Add orbit data modulo centring offsets to one Wyckoff entry.

    The existing ``orbit`` field contains the full orbit. The factorized field
    keeps one representative for each orbit member modulo the
    centring-translation offsets listed in the parent space-group entry.
    """
    offset_set = set(offsets)
    classes = []
    factorized_orbit = []

    for orbit_item in wp_entry["orbit"]:
        affine = _homogeneous_from_affine_transformation(orbit_item)
        linear = _linear_key(affine)
        translation = _translation_vector(affine)

        for class_linear, class_translation in classes:
            if linear != class_linear:
                continue
            if _vector_delta(translation, class_translation) in offset_set:
                break
        else:
            classes.append((linear, translation))
            factorized_orbit.append(orbit_item)

    wp_entry["orbit_mod_centering"] = factorized_orbit


def _symop_linear_key(op):
    matrix = op["affine_transformation"]["matrix"]
    return tuple(tuple(Fraction(str(matrix[i][j])) for j in range(3)) for i in range(3))


def _symop_translation_vector(op):
    vector = op["affine_transformation"]["vector"]
    return tuple(Fraction(str(vector[i])) % 1 for i in range(3))


def _factorize_symops_by_offsets(ops, offsets):
    """Return one symop representative for each class modulo centring offsets.

    Two symmetry operations are equivalent modulo centring translations when
    they have the same linear part and their translation parts differ by one of
    the space-group centring translations.
    """
    offset_set = set(offsets)
    classes = []

    for op in ops:
        linear = _symop_linear_key(op)
        translation = _symop_translation_vector(op)

        for group in classes:
            class_linear = group["linear"]
            class_translation = group["translation"]
            if linear != class_linear:
                continue
            if _vector_delta(translation, class_translation) in offset_set:
                group["ops"].append(op)
                break
        else:
            classes.append({"linear": linear, "translation": translation, "ops": [op]})

    factorized_ops = [
        min(group["ops"], key=lambda op: (_symop_translation_vector(op), op["affine_transformation"]["xyz"]))
        for group in classes
    ]
    return sorted(factorized_ops, key=lambda op: op["affine_transformation"]["xyz"])


# ---------------------------------------------------------------------------
# Oriented site-symmetry symbols
# ---------------------------------------------------------------------------

# R-trigonal space group numbers (hexagonal axes)
R_TRIGONAL = {146, 148, 155, 160, 161, 166, 167}


def crystal_system(sgn):
    if sgn <= 2:
        return "triclinic"
    if sgn <= 15:
        return "monoclinic"
    if sgn <= 74:
        return "orthorhombic"
    if sgn <= 142:
        return "tetragonal"
    if sgn <= 167:
        return "r-trigonal" if sgn in R_TRIGONAL else "p-trigonal"
    if sgn <= 194:
        return "hexagonal"
    return "cubic"


def _is_parallel(ev, ref):
    """True if integer tuple ev is parallel (or anti-parallel) to ref."""
    a, b, c = ev
    d, e, f = ref
    return b * f - c * e == 0 and c * d - a * f == 0 and a * e - b * d == 0


def _dir_slot_ortho(ev):
    """Return slot index 0=[100], 1=[010], 2=[001] for orthorhombic."""
    if _is_parallel(ev, (1, 0, 0)):
        return 0
    if _is_parallel(ev, (0, 1, 0)):
        return 1
    if _is_parallel(ev, (0, 0, 1)):
        return 2
    return None


def _dir_slot_tetragonal(ev):
    """Return (slot, sub) for tetragonal.
    slot 0 = [001], slot 1 = {100}, slot 2 = {110}.
    sub 0 = first sub-direction, sub 1 = second.
    For slot 0, sub is always 0.
    For slot 1: sub 0 = [100], sub 1 = [010].
    For slot 2: sub 0 = [110], sub 1 = [1-10].
    """
    if _is_parallel(ev, (0, 0, 1)):
        return (0, 0)
    if _is_parallel(ev, (1, 0, 0)):
        return (1, 0)
    if _is_parallel(ev, (0, 1, 0)):
        return (1, 1)
    if _is_parallel(ev, (1, 1, 0)):
        return (2, 0)
    if _is_parallel(ev, (1, -1, 0)):
        return (2, 1)
    return None


# Hexagonal <100> representatives (3-index): ±(1,0,0), ±(0,1,0), ±(1,1,0)
_HEX_100 = [(1, 0, 0), (0, 1, 0), (1, 1, 0)]
# Hexagonal <210> representatives: ±(1,-1,0), ±(2,1,0), ±(1,2,0)
_HEX_210 = [(1, -1, 0), (2, 1, 0), (1, 2, 0)]


def _dir_slot_hex(ev):
    """Return slot index for P-trigonal / hexagonal.
    0 = [001], 1 = <100>, 2 = <210>.
    """
    if _is_parallel(ev, (0, 0, 1)):
        return 0
    for ref in _HEX_100:
        if _is_parallel(ev, ref):
            return 1
    for ref in _HEX_210:
        if _is_parallel(ev, ref):
            return 2
    return None


def _dir_slot_rtrig(ev, rhombohedral_axes=False):
    """Return the principal or transverse slot in hexagonal or rhombohedral axes."""
    principal = (1, 1, 1) if rhombohedral_axes else (0, 0, 1)
    if _is_parallel(ev, principal):
        return 0
    if (sum(ev) if rhombohedral_axes else ev[2]) == 0:
        return 1
    return None


# Cubic <100>, <111>, <110> families
_CUBIC_100 = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
_CUBIC_111 = [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]
_CUBIC_110 = [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]


def _dir_slot_cubic(ev):
    """Return slot index for cubic. 0 = <100>, 1 = <111>, 2 = <110>."""
    for ref in _CUBIC_100:
        if _is_parallel(ev, ref):
            return 0
    for ref in _CUBIC_111:
        if _is_parallel(ev, ref):
            return 1
    for ref in _CUBIC_110:
        if _is_parallel(ev, ref):
            return 2
    return None


def _slot_symbol(rot_types, mirror, abbreviate_2m, abbreviate_all=False):
    """Build symbol for a single direction (or direction family with 1 orbit).
    rot_types: set of rotation types (e.g., {2, -4}, {3, -6})
    mirror: True if mirror perpendicular to this direction
    abbreviate_2m: True if 2/m should be abbreviated to m
    abbreviate_all: True if ANY n/m should be abbreviated to m (e.g., 4/m → m)
    """
    if not rot_types and not mirror:
        return "."

    has_neg6 = -6 in rot_types
    has_neg4 = -4 in rot_types
    has_neg3 = -3 in rot_types
    proper = {t for t in rot_types if t > 0}
    max_proper = max(proper) if proper else 0

    # 6-fold: proper 6 takes priority over -6
    if max_proper >= 6:
        if mirror:
            return "m" if abbreviate_all else "6/m"
        return "6"
    if has_neg6:
        return "-6"

    # 4-fold: proper 4 takes priority over -4
    if max_proper >= 4:
        if mirror:
            return "m" if abbreviate_all else "4/m"
        return "4"
    if has_neg4:
        if mirror:
            return "m" if abbreviate_all else "4/m"
        return "-4"

    if has_neg3:
        return "-3"

    # Proper rotation + optional mirror
    if max_proper > 0:
        if mirror:
            if (abbreviate_2m or abbreviate_all) and max_proper == 2:
                return "m"
            return f"{max_proper}/m"
        return str(max_proper)

    if mirror:
        return "m"

    return "."


def _orbit_sym_sort_key(sym):
    """Sort key for orbit symbols within a family slot.
    Higher-order rotations first, then mirrors, then 2-folds last.
    """
    order = {
        '6/m': 0,
        '-6': 1,
        '6': 2,
        '4/m': 3,
        '-4': 4,
        '4': 5,
        '-3': 6,
        '3': 7,
        '2/m': 8,
        'm': 9,
        '2': 10,
    }
    return order.get(sym, 5)


def _get_site_symmetry(sgn, wp, sg):
    """Get site symmetry object for a Wyckoff position using a generic point."""
    uc = sgtbx.space_group_info(group=sg).any_compatible_unit_cell(volume=500**3)
    sop = wp.special_op()
    r = np.array(sop.r().as_double()).reshape(3, 3)
    t = np.array(sop.t().as_double())
    p = np.array([0.1234, 0.2567, 0.3891])
    site = tuple(r @ p + t)
    symmetry = sgtbx.site_symmetry(uc, sg, site)
    if symmetry.n_matrices() * wp.multiplicity() != sg.order_z():
        raise ValueError("Wyckoff probe has an unexpected stabilizer order")
    return symmetry


def _classify_elements(ss):
    """Classify site symmetry matrices into (elements, has_inv).
    elements: list of (type, ev_tuple) for non-identity, non-inversion.
    """
    elements = []
    has_inv = False
    for s in ss.matrices():
        ri = sgtbx.rot_mx_info(s.r())
        t = ri.type()
        if t == 1:
            continue
        if t == -1:
            has_inv = True
            continue
        elements.append((t, tuple(ri.ev())))
    return elements, has_inv


def _count_mirror_slots(slot_data_list):
    """Count how many slots have at least one mirror."""
    return sum(1 for sd in slot_data_list if sd[1])


def _build_simple_slots(elements, n_slots, dir_slot_fn, has_inv, csys):
    """Build symbols for crystal systems with single-direction slots.
    Used for orthorhombic, P-trigonal, hexagonal, R-trigonal.
    """
    slot_rots = [set() for _ in range(n_slots)]
    slot_mirror = [False] * n_slots
    for t, ev in elements:
        s = dir_slot_fn(ev)
        if s is None:
            continue
        if t == -2:
            slot_mirror[s] = True
        else:
            slot_rots[s].add(t)

    n_mirror_slots = sum(1 for i in range(n_slots) if slot_mirror[i])
    if csys in ("p-trigonal", "r-trigonal", "hexagonal"):
        has_neg3 = any(t == -3 for t, _ in elements)
        abbrev = has_neg3 or n_mirror_slots >= 2
    else:
        abbrev = n_mirror_slots >= 2 and has_inv

    parts = []
    for i in range(n_slots):
        parts.append(_slot_symbol(slot_rots[i], slot_mirror[i], abbrev))

    return "".join(parts)


def oriented_sitesym(sgn, wp, sg):
    """Compute the oriented site-symmetry symbol."""
    csys = crystal_system(sgn)

    # Triclinic / monoclinic: return unoriented symbol directly
    if csys in ("triclinic", "monoclinic"):
        pgt = wp.point_group_type()
        return pgt if pgt else "1"

    ss = _get_site_symmetry(sgn, wp, sg)
    if ss.n_matrices() == 1:
        return "1"

    elements, has_inv = _classify_elements(ss)

    # Handle inversion-only case
    if has_inv and not elements:
        return "-1"

    if csys == "orthorhombic":
        sym = _build_simple_slots(elements, 3, _dir_slot_ortho, has_inv, csys)
    elif csys == "tetragonal":
        sym = _oriented_tetragonal(elements, has_inv, ss)
    elif csys in ("p-trigonal", "hexagonal"):
        sym = _build_simple_slots(elements, 3, _dir_slot_hex, has_inv, csys)
    elif csys == "r-trigonal":
        sym = _build_simple_slots(elements, 2, lambda ev: _dir_slot_rtrig(ev, sg.n_ltr() == 1), has_inv, csys)
    elif csys == "cubic":
        sym = _oriented_cubic(elements, has_inv, ss)
    else:
        return wp.point_group_type()

    return sym if sym != "..." and sym != ".." and sym.replace(".", "") else "1"


def _oriented_tetragonal(elements, has_inv, ss):
    """Build oriented symbol for tetragonal.
    Slots: [001], {100}=[100]+[010], {110}=[110]+[1-10].
    Uses orbit computation to determine sub-direction equivalence.
    """
    slot0_rots = set()
    slot0_mirror = False
    sub_rots = [[set(), set()], [set(), set()]]
    sub_mirror = [[False, False], [False, False]]

    for t, ev in elements:
        slot_sub = _dir_slot_tetragonal(ev)
        if slot_sub is None:
            continue
        slot, sub = slot_sub
        if slot == 0:
            if t == -2:
                slot0_mirror = True
            else:
                slot0_rots.add(t)
        else:
            si = slot - 1
            if t == -2:
                sub_mirror[si][sub] = True
            else:
                sub_rots[si][sub].add(t)

    n_mirror_slots = 0
    if slot0_mirror:
        n_mirror_slots += 1
    for si in range(2):
        if sub_mirror[si][0] or sub_mirror[si][1]:
            n_mirror_slots += 1
    abbrev = n_mirror_slots >= 2 and has_inv

    s0 = _slot_symbol(slot0_rots, slot0_mirror, abbrev)

    # Determine sub-direction equivalence via orbit computation
    ss_matrices = list(ss.matrices())
    families = [[(1, 0, 0), (0, 1, 0)], [(1, 1, 0), (1, -1, 0)]]

    def _build_family_slot(si, orbits):
        if len(orbits) == 1:
            # Sub-dirs equivalent → combine and write once
            rots = sub_rots[si][0] | sub_rots[si][1]
            mir = sub_mirror[si][0] or sub_mirror[si][1]
            return _slot_symbol(rots, mir, abbrev)
        else:
            # Sub-dirs independent
            sym0 = _slot_symbol(sub_rots[si][0], sub_mirror[si][0], abbrev)
            sym1 = _slot_symbol(sub_rots[si][1], sub_mirror[si][1], abbrev)
            if sym0 == "." and sym1 == ".":
                return "."
            if sym0 == ".":
                return sym1  # only one has element → write it once
            if sym1 == ".":
                return sym0

            # Both have elements → sort: 2-fold before mirror (tetragonal convention)
            def _tet_sort(s):
                if s == '2':
                    return 0
                if s == 'm':
                    return 1
                return _orbit_sym_sort_key(s)

            syms = sorted([sym0, sym1], key=_tet_sort)
            return "".join(syms)

    s1 = _build_family_slot(0, _compute_orbits(families[0], ss_matrices))
    s2 = _build_family_slot(1, _compute_orbits(families[1], ss_matrices))

    return s0 + s1 + s2


def _canonical_dir(ev):
    """Canonical form: first nonzero component positive."""
    for i in range(3):
        if ev[i] != 0:
            if ev[i] < 0:
                return tuple(-x for x in ev)
            return ev
    return ev


def _apply_rot_to_dir(rot_matrix_flat, d):
    """Apply a 3x3 rotation (as flat 9-tuple) to direction d, return canonical result."""
    r = rot_matrix_flat
    result = (
        int(round(r[0] * d[0] + r[1] * d[1] + r[2] * d[2])),
        int(round(r[3] * d[0] + r[4] * d[1] + r[5] * d[2])),
        int(round(r[6] * d[0] + r[7] * d[1] + r[8] * d[2])),
    )
    return result


def _compute_orbits(dirs, ss_matrices):
    """Partition directions into orbits under site symmetry.
    Returns list of lists: each sub-list is one orbit of canonical directions.
    """
    # Union-Find
    canon_dirs = [_canonical_dir(d) for d in dirs]
    idx_map = {cd: i for i, cd in enumerate(canon_dirs)}
    parent = list(range(len(dirs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    rot_mats = [s.r().as_double() for s in ss_matrices]
    for r in rot_mats:
        for i, d in enumerate(dirs):
            d_new = _apply_rot_to_dir(r, d)
            cd_new = _canonical_dir(d_new)
            if cd_new in idx_map:
                union(i, idx_map[cd_new])

    # Build orbits
    orbits = {}
    for i in range(len(dirs)):
        ri = find(i)
        orbits.setdefault(ri, []).append(canon_dirs[i])

    # Sort orbits by the canonical index of their first member
    return [orbits[k] for k in sorted(orbits.keys())]


def _dir_element(canon_dir, elements):
    """Determine the symmetry element at a given canonical direction.
    Returns (rot_types: set, has_mirror: bool).
    """
    rots = set()
    mirror = False
    for t, ev in elements:
        if _is_parallel(ev, canon_dir):
            if t == -2:
                mirror = True
            else:
                rots.add(t)
    return rots, mirror


def _oriented_cubic(elements, has_inv, ss):
    """Build oriented symbol for cubic.
    3 slots: <100>, <111>, <110>.
    Uses orbit-based approach with two-pass abbreviation.
    """
    families = [
        [(1, 0, 0), (0, 1, 0), (0, 0, 1)],  # <100>
        [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)],  # <111>
        [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)],  # <110>
    ]

    ss_matrices = list(ss.matrices())

    # First pass: compute orbits and raw elements per orbit, count mirror orbits
    has_neg3 = any(t == -3 for t, _ in elements)
    family_orbit_data = []
    total_mirror_orbits = 0
    for family in families:
        orbits = _compute_orbits(family, ss_matrices)
        orbit_elems = []
        for orbit in orbits:
            rep = orbit[0]
            rots, mir = _dir_element(rep, elements)
            orbit_elems.append((rots, mir))
            if mir:
                total_mirror_orbits += 1
        family_orbit_data.append(orbit_elems)

    # Abbreviation rules for cubic:
    # abbreviate_all: n/m → m for any n (when -3 present, rotations are redundant)
    # abbreviate_2m: 2/m → m (when -3 present OR multiple mirror orbits)
    abbreviate_all = has_neg3
    abbreviate_2m = has_neg3 or total_mirror_orbits >= 2

    # Second pass: compute symbols with correct abbreviation
    slot_syms = []
    for orbit_elems in family_orbit_data:
        orbit_symbols = []
        for rots, mir in orbit_elems:
            sym = _slot_symbol(rots, mir, abbreviate_2m, abbreviate_all)
            orbit_symbols.append(sym)

        # Filter out empty orbits (skip "." within a family)
        non_trivial = [s for s in orbit_symbols if s != "."]
        if not non_trivial:
            slot_syms.append(".")
        else:
            non_trivial.sort(key=_orbit_sym_sort_key)
            slot_syms.append("".join(non_trivial))

    return "".join(slot_syms)


# ---------------------------------------------------------------------------
# Hall symbol entry list (from cctbx iterator)
# ---------------------------------------------------------------------------


def _iterator_n_c(symbol):
    ext = symbol.extension() or ""
    if ext == "\x00":
        ext = ""
    qual = symbol.qualifier() or ""
    suffix = ext + qual
    return f"{symbol.number()}:{suffix}" if suffix else str(symbol.number())


def _build_nc_to_hall_key():
    out = {}
    for symbol in sgtbx.space_group_symbol_iterator():
        out[_iterator_n_c(symbol).lower()] = symbol.hall().strip().replace(" ", "_").lower()
    return out


def build_hall_entries():
    """Build entry list from cctbx space_group_symbol_iterator.

    Returns 527 unique entries (530 iterator entries minus 3 duplicate Hall
    symbols for SG 68 origin-choice-1 settings).

    Each entry is a 5-tuple:
        (n_c, iter_universal_hm, hall_key, n_c_aliases, all_iter_universal_hms)

    For the 527 - 3 = 524 non-duplicate entries:
        n_c_aliases          = []
        all_iter_universal_hms = [single iter_universal_hm]

    For the 3 SG 68 origin-choice-1 entries that share a Hall symbol:
        n_c_aliases            = [n_c of the dropped duplicate entry]
        all_iter_universal_hms = [hm_primary, hm_duplicate]  (old-style, e.g.
                                  ["C c c a :1", "C c c b :1"] for Ccce)

    hall_key uses underscores for spaces and is lowercase, e.g. 'p_2y'.
    n_c follows the ITA labelling convention, e.g. '68:1', '68:1cab'.
    iter_universal_hm is the raw string from s.universal_hermann_mauguin(),
        e.g. 'C c c a :1' — note: old-style (a/b) notation from cctbx.
    """
    # First pass: collect all 530 iterator entries in order
    raw = []
    for s in sgtbx.space_group_symbol_iterator():
        hall_key = s.hall().strip().replace(' ', '_').lower()
        n_c = _iterator_n_c(s)
        raw.append((n_c, s.universal_hermann_mauguin(), hall_key))

    # Second pass: deduplicate, collecting alias info for duplicate Hall keys
    seen = {}  # hall_key → index in result
    result = []
    n_c_alias_map = {}  # hall_key → [n_c of dropped duplicates]
    all_hm_map = {}  # hall_key → [hm of primary, hm of each duplicate]

    for n_c, hm, hall_key in raw:
        if hall_key not in seen:
            seen[hall_key] = len(result)
            result.append((n_c, hm, hall_key))
            n_c_alias_map[hall_key] = []
            all_hm_map[hall_key] = [hm]
        else:
            n_c_alias_map[hall_key].append(n_c)
            all_hm_map[hall_key].append(hm)

    return [(n_c, hm, hall_key, n_c_alias_map[hall_key], all_hm_map[hall_key]) for n_c, hm, hall_key in result]


def _hall_key_from_spglib_symbol(hall_symbol: str) -> str:
    return hall_symbol.strip().replace(" ", "_").lower()


def build_spglib_hall_lookup():
    """Map Hall key -> representative spglib metadata."""
    lookup: dict[str, tuple[list[int], str, str]] = {}
    for hall_number in range(1, 531):
        sg_type = spglib.get_spacegroup_type(hall_number)
        if sg_type is None:
            raise ValueError(f"spglib did not recognize Hall number {hall_number}")
        hall_symbol = str(sg_type.hall_symbol).strip()
        international_full = str(sg_type.international_full).strip()
        hall_key = _hall_key_from_spglib_symbol(hall_symbol)
        existing = lookup.get(hall_key)
        if existing is None:
            lookup[hall_key] = ([int(hall_number)], hall_symbol, international_full)
        else:
            numbers, existing_symbol, existing_full = existing
            numbers.append(int(hall_number))
            if hall_symbol != existing_symbol:
                raise RuntimeError(
                    f"Inconsistent spglib Hall symbol for key {hall_key!r}: " f"{existing_symbol!r} vs {hall_symbol!r}"
                )
            if international_full != existing_full:
                raise RuntimeError(
                    f"Inconsistent spglib international_full for key {hall_key!r}: "
                    f"{existing_full!r} vs {international_full!r}"
                )
            lookup[hall_key] = (numbers, existing_symbol, existing_full)
    for hall_key, (numbers, hall_symbol, international_full) in list(lookup.items()):
        lookup[hall_key] = (sorted(set(numbers)), hall_symbol, international_full)
    return lookup


def _short_hm_from_universal(universal_hm, ita):
    """Derive a compact HM symbol from an iterator universal_hm string.

    Like setting_hm_symbol() but operates on the iterator string rather than
    sgi, and does NOT apply E_GLIDE_RENAMES — giving the old-style a/b name.

    Example: 'C c c b :1' + ita=68 → 'C c c b'
    """
    raw = universal_hm
    if ":" in raw:
        raw = raw[: raw.index(":")]
    parts = raw.split()
    if not (ita <= 2 or 143 <= ita <= 167):
        parts = [p for p in parts if p != "1"]
    return " ".join(parts)


def _rename_universal_hm(old_short, new_short, old_universal):
    """Apply the e-glide rename (known from old_short → new_short) to a
    universal HM string.

    Works token-by-token: the i-th space-separated token of the universal HM
    corresponds to the i-th character of the short HM.  The single character
    that differs between old_short and new_short is replaced in the matching
    token (e.g. "2_1/a" → "2_1/e", or "b" → "e").

    A trailing origin-choice suffix (" :1", " :2", …) is preserved unchanged.
    """
    # Preserve any trailing " :N" suffix
    suffix = ""
    uhm = old_universal.strip()
    colon_idx = uhm.rfind(" :")
    if colon_idx != -1:
        suffix = uhm[colon_idx:]
        uhm = uhm[:colon_idx]

    tokens = uhm.split()
    for pos, (old_c, new_c) in enumerate(zip(old_short, new_short)):
        if old_c != new_c:
            if pos < len(tokens):
                tokens[pos] = tokens[pos].replace(old_c, new_c, 1)
            break  # exactly one character changes per e-glide rename

    return " ".join(tokens) + suffix


def _hall_symbol_to_key(hall_symbol):
    return hall_symbol.strip().replace(" ", "_").lower()


def _string_markup(*, latex=None, unicode=None, html=None):
    markup = {}
    if html is not None:
        markup["html"] = html
    if latex is not None:
        markup["latex"] = latex
    if unicode is not None:
        markup["unicode"] = unicode
    return markup


def _triplet_markup(latex_text, unicode_text, html_text):
    return _string_markup(latex=latex_text, unicode=unicode_text, html=html_text)


def _triplets_markup_list(triplets):
    return [_triplet_markup(latex_text, unicode_text, html_text) for _, latex_text, unicode_text, html_text in triplets]


def _hm_entry_markup(text, stack_fractions=True):
    suffix = ""
    hm_text = str(text)
    if re.search(r":[0-9]+$", hm_text):
        hm_text, suffix = hm_text.rsplit(":", 1)
        suffix = ":" + suffix
    latex_text = _hm_text_to_latex(hm_text, stack_fractions=stack_fractions) + suffix
    unicode_text = _hm_text_to_unicode(hm_text, stack_fractions=stack_fractions) + suffix
    html_text = _hm_text_to_html(hm_text, stack_fractions=stack_fractions) + suffix
    return _triplet_markup(latex_text, unicode_text, html_text)


def _unique_alias_triplets(triplets):
    seen = set()
    out = []
    for text, latex, unicode_text, html_text in triplets:
        key = _canonical_hm_text(text)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append((str(text).strip(), latex, unicode_text, html_text))
    return out


def _alias_triplets_from_entry(entry, text_key, markup_key):
    texts = list(entry.get(text_key) or [])
    if not texts:
        return []
    markup_values = list(entry.get(markup_key) or [])
    out = []
    for i, text in enumerate(texts):
        markup = markup_values[i] if i < len(markup_values) and isinstance(markup_values[i], dict) else {}
        latex = markup.get("latex")
        unicode_text = markup.get("unicode")
        html_text = markup.get("html")
        out.append((text, latex, unicode_text, html_text))
    return out


def _enumerate_conventional_setting_hall_keys(sgi, current_hall_key):
    ita = int(sgi.type().number())
    seen = set()
    out = []
    for _spec, cb_op in _SIGNED_PERMUTATION_CB_OPS:
        try:
            transformed = sgi.change_basis(cb_op)
            matched = transformed.group().match_tabulated_settings()
        except Exception:
            continue
        if int(matched.number()) != ita:
            continue
        hall_key = _hall_symbol_to_key(matched.hall())
        if not hall_key or hall_key == current_hall_key or hall_key in seen:
            continue
        seen.add(hall_key)
        out.append(hall_key)
    return out


# ---------------------------------------------------------------------------
# HM entry/symbol normalization and LaTeX
# ---------------------------------------------------------------------------


def _hm_entry_to_ascii(hm_entry):
    """Normalize iterator HM text to underscore-separated ASCII.

    Examples:
      "P 1 21/m 1 :1"   -> "P_1_21/m_1"
      "C c c b"         -> "C_c_c_b"
    """
    raw = hm_entry.strip()
    # Drop origin-choice suffix (":1", ":2", ...) and setting transform suffix.
    raw = re.sub(r"\s*:\s*\d+\s*$", "", raw)
    raw = re.sub(r"\s*\([^)]+\)\s*$", "", raw)
    return re.sub(r"\s+", "_", raw)


def _hm_spaced_to_ascii_tokens(hm_spaced):
    """Convert spaced HM tokens to underscore-separated ASCII for hm_to_latex.

    Example:
      "P 2_1/b 2_1/a 2/m" -> "P_21/b_21/a_2/m"
    """
    parts = hm_spaced.split()
    if not parts:
        return hm_spaced

    def normalize_token(tok):
        return re.sub(r"([2346])_([1-5])", r"\1\2", tok)

    return "_".join([parts[0]] + [normalize_token(tok) for tok in parts[1:]])


def _normalize_hm_ascii(raw, apply_e_glide_rename=True):
    """Normalize an HM symbol string to underscore-separated ASCII."""
    text = raw.strip()
    text = re.sub(r"\s*:\s*\d+\s*$", "", text)
    text = re.sub(r"\s*\([^)]+\)\s*$", "", text)
    if " " in text:
        ascii_text = _hm_spaced_to_ascii_tokens(text)
    else:
        ascii_text = text
    if apply_e_glide_rename:
        ascii_text = _apply_e_glide_rename_to_ascii(ascii_text)
    return ascii_text


def _normalize_hm_text(raw, apply_e_glide_rename=True):
    """Normalize single- or multi-line HM text while preserving line breaks."""
    lines = []
    for raw_line in str(raw).splitlines():
        if not raw_line.strip():
            continue
        indent = re.match(r"\s*", raw_line).group(0)
        content = raw_line[len(indent) :].strip()
        ascii_line = _normalize_hm_ascii(content, apply_e_glide_rename=apply_e_glide_rename)
        lines.append(indent + ascii_line.replace("_", " "))
    return "\n".join(lines).strip()


def _hm_text_first_line_ascii(text, apply_e_glide_rename=True):
    """First non-empty HM line as underscore-separated ASCII."""
    for raw_line in str(text).splitlines():
        if raw_line.strip():
            return _normalize_hm_ascii(
                raw_line.strip(),
                apply_e_glide_rename=apply_e_glide_rename,
            )
    return ""


def _canonical_hm_text(text):
    normalized_lines = []
    for raw_line in str(text).splitlines():
        if not raw_line.strip():
            continue
        indent = re.match(r"\s*", raw_line).group(0)
        content = re.sub(r"\s+", " ", raw_line[len(indent) :].strip())
        normalized_lines.append(indent + content)
    return "\n".join(normalized_lines).strip()


def _build_hm_symbols_for_setting(hall_key, sgi, hm_entry_ascii):
    """Build short/full/extended HM symbols for one Hall setting.

    Returns:
      hm_short, hm_short_ascii,
      hm_full, hm_full_ascii, hm_extended, hm_extended_ascii
    """
    del hall_key, hm_entry_ascii

    # cctbx setting symbol in spaced form for the active Hall setting.
    cctbx_setting_ascii = _normalize_hm_ascii(sgi.type().lookup_symbol())

    # Use cctbx setting symbol as source of full nonstandard HM.
    hm_full = sgi.type().lookup_symbol()
    hm_full_ascii = _normalize_hm_ascii(hm_full)
    hm_full = hm_full_ascii.replace("_", " ")

    # cctbx-derived short symbol from the setting symbol.
    hm_short_ascii = hm_extended_to_short_ascii(cctbx_setting_ascii, ita=sgi.type().number())
    special_full_ascii = _special_full_from_short_ascii(hm_short_ascii, sgi.type().number())
    if special_full_ascii is not None:
        hm_full_ascii = special_full_ascii
        hm_full = hm_full_ascii.replace("_", " ")
    # Keep single spaces between generator tokens in hm_short (OPTIMADE style),
    # while retaining compact/no-space variants for LaTeX/Unicode fields.
    hm_short = hm_short_ascii.replace("_", " ")

    # True IUCr extended HM requires explicit enumeration of coexisting symmetry
    # operations per direction. As an accuracy-first default, use the full symbol.
    hm_extended_ascii = cctbx_setting_ascii
    hm_extended = hm_extended_ascii.replace("_", " ")
    return (
        hm_short,
        hm_short_ascii,
        hm_full,
        hm_full_ascii,
        hm_extended,
        hm_extended_ascii,
    )


def _build_hm_std_for_ita(ita):
    """Build ITA-standard full and short HM symbols (independent of Hall setting)."""
    std_sgi = sgtbx.space_group_info(number=int(ita))
    # Use cctbx ITA-standard setting symbol as source of full standard HM.
    hm_std_full_ascii = _normalize_hm_ascii(std_sgi.type().lookup_symbol())
    # For ITA-standard HM, do not carry rhombohedral setting tags (:H/:R).
    hm_std_full_ascii = re.sub(r"_:[HR]$", "", hm_std_full_ascii)
    hm_std_short_source_ascii = _normalize_hm_ascii(std_sgi.type().lookup_symbol())
    hm_std_short_source_ascii = re.sub(r"_:[HR]$", "", hm_std_short_source_ascii)
    hm_std_short_ascii = hm_extended_to_short_ascii(hm_std_short_source_ascii, ita=int(ita))
    special_full_ascii = _special_full_from_short_ascii(hm_std_short_ascii, ita)
    if special_full_ascii is not None:
        hm_std_full_ascii = special_full_ascii
    hm_std_full = hm_std_full_ascii.replace("_", " ")
    hm_std_short = hm_std_short_ascii.replace("_", " ")
    return hm_std_full, hm_std_full_ascii, hm_std_short, hm_std_short_ascii


def hm_extended_to_short_ascii(hm, ita=None):
    """Convert extended underscore HM entry to short underscore HM symbol.

    Example: "P_1_21_1" -> "P_21"

    For triclinic (1-2) and trigonal (143-167), standalone "1" tokens are
    preserved, matching ITA short-symbol conventions.
    """
    parts = hm.split("_")
    if not parts:
        return hm
    head = parts[0]
    rest = parts[1:]
    if ita is None or not (ita <= 2 or 143 <= ita <= 167):
        rest = [p for p in rest if p != "1"]
    return "_".join([head] + rest)


def _special_full_from_short_ascii(short_ascii, ita):
    """Return a full HM override for special ITA-standard cases, if needed."""
    if int(ita) not in {73, 74}:
        return None
    parts = short_ascii.split("_")
    if not parts or parts[0] != "I":
        return None
    if any(not token or "/" in token for token in parts[1:]):
        return None
    return "_".join([parts[0]] + [f"21/{token}" for token in parts[1:]])


def _apply_e_glide_rename_to_ascii(hm_ascii):
    """Apply E_GLIDE_RENAMES to underscore HM ASCII (best effort)."""
    compact_old = hm_ascii.replace("_", "")
    compact_new = E_GLIDE_RENAMES.get(compact_old)
    if not compact_new:
        return hm_ascii

    # Exactly one character changes in current e-glide renames.
    old_char = new_char = None
    for oc, nc in zip(compact_old, compact_new):
        if oc != nc:
            old_char, new_char = oc, nc
            break
    if old_char is None:
        return hm_ascii
    return hm_ascii.replace(old_char, new_char, 1)


def hm_to_latex(hm):
    """Convert underscore HM ASCII to LaTeX math content (no delimiters).

    Examples:
      "P_1_21/m_1" -> "\\mathit{P}\\,1\\,2_{1}/m\\,1"
      "P_21/c"     -> "\\mathit{P}\\,2_{1}/c"
    """
    parts = hm.split("_")
    if not parts:
        return hm

    def overbar_if_needed(tok):
        m = re.fullmatch(r"-([0-9]+)", tok)
        if m:
            return r"\bar{" + m.group(1) + "}"
        return tok

    def is_screw(tok):
        return re.fullmatch(r"(2[1]|3[12]|4[123]|6[1-5])", tok) is not None

    def screwify(tok):
        if is_screw(tok):
            return tok[0] + r"_{" + tok[1:] + r"}"
        m = re.fullmatch(r"([0-9])([0-9]+,[0-9]+)", tok)
        if m:
            return m.group(1) + r"_{" + m.group(2) + r"}"
        m = re.fullmatch(r"(\\bar\{\d+\})(\d+)", tok)
        if m:
            return m.group(1) + r"_{" + m.group(2) + r"}"
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", tok)
        if m:
            return m.group(1) + r"_{" + m.group(2) + r"}"
        return tok

    def token_to_latex(tok):
        tok = tok.strip()
        if not tok:
            return ""

        if "/" in tok:
            left, right = tok.split("/", 1)
            left = overbar_if_needed(left)
            right = overbar_if_needed(right)
            if left and right:
                return r"\displaystyle{" + screwify(left) + r" \over " + screwify(right) + "}"
            return (screwify(left) if left else "") + "/" + (screwify(right) if right else "")
        return screwify(overbar_if_needed(tok))

    has_lattice = bool(re.fullmatch(r"[A-Za-z]", parts[0]))
    out = []
    if has_lattice:
        out.append(r"\mathit{" + parts[0] + r"}")
        rest = parts[1:]
    else:
        rest = parts

    for tok in rest:
        rendered = token_to_latex(tok)
        if rendered:
            out.append(rendered)

    return r"\,".join(out)


def universal_hm_to_latex(universal_hm):
    """Convert cctbx universal HM text to LaTeX math content (no delimiters).

    This keeps any setting-transform suffix "(c,a,b)" and origin-choice suffix
    ":1" inside the same math expression.
    """
    if not universal_hm:
        return universal_hm

    raw = universal_hm.strip()

    transform_suffix = ""
    m = re.search(r"\s*(\([^)]+\))\s*$", raw)
    if m:
        transform_suffix = m.group(1)
        raw = raw[: m.start()].strip()

    origin_suffix = ""
    m = re.search(r"\s*:\s*(\d+)\s*$", raw)
    if m:
        origin_suffix = m.group(1)
        raw = raw[: m.start()].strip()

    hm_ascii = re.sub(r"\s+", "_", raw)
    latex = hm_to_latex(hm_ascii)

    if transform_suffix:
        spec = transform_suffix[1:-1].replace(" ", "")
        spec_tex = re.sub(
            r"([A-Za-z]+)",
            lambda mm: r"\mathrm{" + mm.group(1) + r"}",
            spec,
        )
        latex += r"\,\left(" + spec_tex + r"\right)"

    if origin_suffix:
        latex += r"\,:\," + origin_suffix

    return latex


# ---------------------------------------------------------------------------
# LaTeX -> Unicode helpers
# ---------------------------------------------------------------------------

_SUBSCRIPT_MAP: dict[str, str] = {
    "0": "₀",
    "1": "₁",
    "2": "₂",
    "3": "₃",
    "4": "₄",
    "5": "₅",
    "6": "₆",
    "7": "₇",
    "8": "₈",
    "9": "₉",
    "+": "₊",
    "-": "₋",
    "=": "₌",
    "(": "₍",
    ")": "₎",
    "a": "ₐ",
    "b": "ᵦ",
    "c": "꜀",
    "d": "ₔ",
    "e": "ₑ",
    "h": "ₕ",
    "i": "ᵢ",
    "j": "ⱼ",
    "k": "ₖ",
    "l": "ₗ",
    "m": "ₘ",
    "n": "ₙ",
    "o": "ₒ",
    "p": "ₚ",
    "r": "ᵣ",
    "s": "ₛ",
    "t": "ₜ",
    "u": "ᵤ",
    "v": "ᵥ",
    "w": "ᵩ",
    "x": "ₓ",
}

_SUPERSCRIPT_MAP: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "=": "⁼",
    "(": "⁽",
    ")": "⁾",
    "a": "ᵃ",
    "b": "ᵇ",
    "c": "ᶜ",
    "i": "ⁱ",
    "n": "ⁿ",
    "x": "ˣ",
    "y": "ʸ",
    "z": "ᶻ",
}


def _to_subscript(text):
    return "".join(_SUBSCRIPT_MAP.get(ch, ch) for ch in text)


def _to_superscript(text):
    return "".join(_SUPERSCRIPT_MAP.get(ch, ch) for ch in text)


def _overbar_text(text):
    return "".join(ch + "\u0305" if not ch.isspace() else ch for ch in text)


def latex_to_unicode(s):
    """Best-effort conversion of generated LaTeX symbol strings to Unicode."""
    if not s:
        return s

    out = s.strip()
    if out.startswith(r"\(") and out.endswith(r"\)"):
        out = out[2:-2]
    elif out.startswith("$") and out.endswith("$"):
        out = out[1:-1]
        if out.startswith("{") and out.endswith("}"):
            out = out[1:-1]

    out = out.replace(r"\left", "").replace(r"\right", "")
    out = out.replace(r"\displaystyle", "")
    out = _replace_tex_over_fractions(out)
    out = re.sub(r"\\over\b", "/", out)
    out = re.sub(r"\\begin\{matrix\}", "", out)
    out = re.sub(r"\\end\{matrix\}", "", out)
    out = out.replace(r"\\", "\n")
    out = out.replace(r"\,", " ").replace(r"\ ", " ")

    # Flatten common wrappers used by this generator.
    out = re.sub(r"\\(?:mathrm|mathit)\{([^{}]*)\}", r"\1", out)
    while True:
        nxt = re.sub(r"\\(?:overline|bar)\{([^{}]*)\}", lambda m: _overbar_text(m.group(1)), out)
        if nxt == out:
            break
        out = nxt

    out = out.replace(r"^{\prime\prime}", "″")
    out = out.replace(r"^{\prime}", "′")
    out = out.replace(r"^{*}", "*")

    while True:
        nxt = re.sub(r"\^\{([^{}]*)\}", lambda m: _to_superscript(m.group(1)), out)
        if nxt == out:
            break
        out = nxt

    while True:
        nxt = re.sub(r"_\{([^{}]*)\}", lambda m: _to_subscript(m.group(1)), out)
        if nxt == out:
            break
        out = nxt

    # Clean up any remaining TeX braces/backslashes from generated patterns.
    out = out.replace("{", "").replace("}", "").replace("\\", "")
    return out


def _latex_strip_math_delims(s):
    out = str(s).strip()
    if out.startswith(r"\(") and out.endswith(r"\)"):
        return out[2:-2]
    if out.startswith("$") and out.endswith("$"):
        out = out[1:-1]
        if out.startswith("{") and out.endswith("}"):
            out = out[1:-1]
    return out


def _latex_unwrap_fonts(s):
    out = str(s)
    prev = None
    while out != prev:
        prev = out
        out = re.sub(r"\\(?:mathrm|mathit)\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"\\(?:rm|it|bf)\b", "", out)
    return out


def _latex_overline_to_html(s):
    out = str(s)
    prev = None
    while out != prev:
        prev = out
        out = re.sub(
            r"\\(?:overline|bar)\{([^{}]*)\}",
            lambda m: ('<span style="text-decoration: overline;">' + m.group(1) + "</span>"),
            out,
        )
    return out


def _latex_script_text(s):
    text = _latex_unwrap_fonts(str(s))
    text = text.replace(r"\prime\prime", "''")
    text = text.replace(r"\prime", "'")
    text = text.replace(r"^{\prime\prime}", "''")
    text = text.replace(r"^{\prime}", "'")
    text = text.replace(r"\,", " ").replace(r"\ ", " ")
    text = text.replace("{", "").replace("}", "").replace("\\", "")
    return text.strip()


def _replace_tex_over_fractions(s):
    """Convert TeX ``{a \\over b}`` fragments to ``a/b``."""
    out = str(s)
    pattern = re.compile(r"(?:\\displaystyle\s*)*\{\s*([^{}]+?)\s*\\over\s*([^{}]+?)\s*\}")
    prev = None
    while out != prev:
        prev = out
        out = pattern.sub(lambda m: f"{m.group(1).strip()}/{m.group(2).strip()}", out)
    return out


def _strip_displaystyle_wrappers(s):
    out = str(s)
    token = r"\displaystyle{"
    while True:
        start = out.find(token)
        if start < 0:
            break
        i = start + len(token)
        depth = 1
        while i < len(out) and depth > 0:
            ch = out[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break
        inner = out[start + len(token) : i - 1]
        out = out[:start] + inner + out[i:]
    return out


def _latex_token_to_html(token, stack_fractions=True):
    tok = str(token).strip()
    if not tok:
        return tok
    if tok.startswith("{") and tok.endswith("}") and "/" in tok:
        tok = tok[1:-1].strip()
    tok = _latex_unwrap_fonts(tok)
    frac_match = re.fullmatch(r"([^/]+)/([^/]+)", tok)
    if frac_match:
        if not stack_fractions:
            left = _latex_token_to_html(frac_match.group(1), stack_fractions=False)
            right = _latex_token_to_html(frac_match.group(2), stack_fractions=False)
            return f"{left}/{right}"
        num = _latex_token_to_html(frac_match.group(1), stack_fractions=stack_fractions)
        den = _latex_token_to_html(frac_match.group(2), stack_fractions=stack_fractions)
        return (
            '<span style="display:inline-block; vertical-align:middle; '
            'text-align:center; line-height:1;">'
            f'<span style="display:block; border-bottom:1px solid currentColor;">{num}</span>'
            f"<span style=\"display:block;\">{den}</span>"
            "</span>"
        )
    tok = _latex_overline_to_html(tok)

    script_re = re.compile(r"(_\{[^{}]*\}|\^\{[^{}]*\})")
    if not script_re.search(tok):
        return tok
    out_parts = []
    pos = 0
    for m in script_re.finditer(tok):
        out_parts.append(tok[pos : m.start()])
        grp = m.group(0)
        content = _latex_script_text(grp[2:-1])
        if grp.startswith("_"):
            out_parts.append(f"<sub>{content}</sub>")
        else:
            out_parts.append(f"<sup>{content}</sup>")
        pos = m.end()
    out_parts.append(tok[pos:])
    base_html = "".join(out_parts)
    # For mixed sub+sup on same token, align superscript horizontally with subscript.
    sub_sup_match = re.fullmatch(r"(.*)<sub>(.*?)</sub><sup>(.*?)</sup>", base_html)
    if sub_sup_match:
        return (
            sub_sup_match.group(1)
            + f"<sub>{sub_sup_match.group(2)}</sub>"
            + '<sup style="position: relative; left: -0.5em; top: -0.4em;">'
            + sub_sup_match.group(3)
            + "</sup>"
        )
    return base_html


def latex_to_html(s, stack_fractions=True):
    """Best-effort conversion of generated LaTeX symbol strings to HTML."""
    if not s:
        return s
    out = _latex_strip_math_delims(s)
    out = _replace_tex_over_fractions(out)
    out = re.sub(r"\{\s*([^{}]*/[^{}]*)\s*\}", r"\1", out)
    out = re.sub(r"\\over\b", "/", out)
    out = out.replace(r"\left", "").replace(r"\right", "")
    out = out.replace(r"\displaystyle", "")
    out = out.replace(r"\,", " ").replace(r"\ ", " ")
    out = out.replace("&", " ")
    out = out.replace(r"\!", "")
    out = out.replace(r"\hfill", " ")
    out = _latex_unwrap_fonts(out)
    out = re.sub(
        r"_\{\s*([^{}]*?)\s*\}",
        lambda m: "_{" + re.sub(r"\s+", "", re.sub(r"\\rm\s*", "", m.group(1))) + "}",
        out,
    )
    out = re.sub(
        r"\^\{\s*([^{}]*?)\s*\}",
        lambda m: "^{" + re.sub(r"\s+", "", re.sub(r"\\rm\s*", "", m.group(1))) + "}",
        out,
    )
    out = re.sub(r"\\(?:overline|bar)\{\s*([^{}]*?)\s*\}", r"\\overline{\1}", out)
    # Slashes in symbol tokens should render tight in HTML.
    out = re.sub(r"\s*/\s*", "/", out)
    out = re.sub(r"\}(?=[A-Za-z0-9\\])", "} ", out)

    parts = re.split(r"(\s+)", out)
    converted = []
    for part in parts:
        if not part:
            continue
        if part.isspace():
            converted.append(part)
        else:
            converted.append(_latex_token_to_html(part, stack_fractions=stack_fractions))
    return "".join(converted).strip()


def _italicize_symbol_html(s):
    """Italicize alphabetic characters in HTML text nodes (digits unchanged)."""
    parts = re.split(r"(<[^>]+>)", str(s))
    out = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<") and part.endswith(">"):
            out.append(part)
            continue
        out.append(re.sub(r"([A-Za-z])", r"<i>\1</i>", part))
    return "".join(out)


def _hm_latex_to_html(s, stack_fractions=True):
    return _italicize_symbol_html(latex_to_html(s, stack_fractions=stack_fractions)).replace("{", "").replace("}", "")


def _compact_unicode(s):
    """Remove spaces from unicode HM renderings."""
    return s.replace(" ", "") if s else s


def _split_hm_compound_fraction_token(token):
    """Split compact chained HM fractions into individual tokens.

    Examples:
      2/m2/m2/m -> [2/m, 2/m, 2/m]
      42/b21/g1 -> [42/b, 21/g1]
    """
    tok = str(token).strip()
    if "/" not in tok:
        return [tok]

    pieces = []
    rem = tok
    while "/" in rem:
        i = rem.find("/")
        left = rem[:i]
        right = rem[i + 1 :]
        if not left or not right:
            break

        j = 0
        if right[0].isalpha():
            has_more_slash = "/" in right
            j = 1
            while j < len(right) and right[j].isalpha():
                j += 1
            # If this is the final fraction in the token, keep numeric suffixes
            # on the denominator (e.g. m1, c1, g1). If more fractions follow,
            # digits start the next numerator (e.g. 2/m2/m -> 2/m 2/m).
            while j < len(right) and right[j].isdigit() and not has_more_slash:
                j += 1
        else:
            while j < len(right) and (right[j].isdigit() or right[j] == "-"):
                j += 1
            if j == 0:
                j = 1

        denom = right[:j]
        pieces.append(f"{left}/{denom}")
        rem = right[j:]
        if not rem:
            return pieces

    if rem:
        pieces.append(rem)
    return [tok] if not pieces else pieces


def _hm_text_to_latex(text, stack_fractions=True):
    """Convert single- or multi-line spaced HM text to LaTeX."""
    raw_lines = [ln for ln in str(text).splitlines() if ln.strip()]
    multiline = len(raw_lines) > 1
    if not raw_lines:
        return ""
    if not multiline:
        content = re.sub(r"\s*/\s*", "/", raw_lines[0].strip())
        parts = re.split(r"(\s+)", content)
        rendered_parts = []
        for part in parts:
            if not part:
                continue
            if part.isspace():
                rendered_parts.append(r"\,\ \," if len(part) >= 2 else r"\,")
                continue
            rendered_parts.append(_hm_token_to_latex(part, stack_fractions=stack_fractions))
        return "".join(rendered_parts).strip()

    placed_rows, max_col = _layout_hm_rows(raw_lines)
    latex_rows = []
    for row in placed_rows:
        cells = []
        for col in range(1, max_col + 1):
            token = row.get(col)
            cells.append(_hm_token_to_latex(token, stack_fractions=stack_fractions) if token else "")
        latex_rows.append(" & ".join(cells))
    return r"\begin{matrix}" + r" \\ ".join(latex_rows) + r"\end{matrix}"


def _hm_text_to_unicode(text, stack_fractions=True):
    """Convert single- or multi-line spaced HM text to unicode."""
    unicode_lines = []
    for raw_line in str(text).splitlines():
        if not raw_line.strip():
            continue
        indent = re.match(r"\s*", raw_line).group(0)
        content = raw_line[len(indent) :].strip()
        unicode_lines.append(
            indent + _compact_unicode(latex_to_unicode(_hm_text_to_latex(content, stack_fractions=stack_fractions)))
        )
    return "\n".join(unicode_lines).strip()


def _hm_text_to_html(text, stack_fractions=True):
    """Convert single- or multi-line spaced HM text to HTML."""
    raw_lines = [ln for ln in str(text).splitlines() if ln.strip()]
    multiline = len(raw_lines) > 1
    if not raw_lines:
        return ""
    if not multiline:
        content = re.sub(r"\s*/\s*", "/", raw_lines[0].strip())
        parts = re.split(r"(\s+)", content)
        rendered_parts = []
        for part in parts:
            if not part:
                continue
            if part.isspace():
                rendered_parts.append(" &nbsp; " if len(part) >= 2 else " ")
                continue
            rendered_parts.append(_hm_token_to_html(part, stack_fractions=stack_fractions))
        return "".join(rendered_parts).strip()

    placed_rows, max_col = _layout_hm_rows(raw_lines)
    html_rows = []
    for row in placed_rows:
        tds = []
        for col in range(1, max_col + 1):
            token = row.get(col)
            if token is None:
                tds.append('<td style="padding:0 0.25em 0 0;vertical-align:top;"></td>')
            else:
                token_html = _hm_token_to_html(token, stack_fractions=stack_fractions)
                tds.append('<td style="padding:0 0.25em 0 0;vertical-align:top;">' + token_html + "</td>")
        html_rows.append("<tr>" + "".join(tds) + "</tr>")
    return '<table style="border-collapse:collapse;border-spacing:0;">' + "".join(html_rows) + "</table>"


def _hm_token_to_latex(token, stack_fractions=True):
    sub_tokens = _split_hm_compound_fraction_token(token)
    sub_rendered = []
    for sub_tok in sub_tokens:
        ascii_tok = _normalize_hm_ascii(sub_tok, apply_e_glide_rename=False)
        tok_latex = hm_to_latex(ascii_tok)
        if not stack_fractions:
            tok_latex = _replace_tex_over_fractions(tok_latex)
            tok_latex = re.sub(r"\\over\b", "/", tok_latex)
            tok_latex = _strip_displaystyle_wrappers(tok_latex)
        sub_rendered.append(tok_latex)
    return r"\,".join(sub_rendered)


def _hm_token_to_html(token, stack_fractions=True):
    sub_tokens = _split_hm_compound_fraction_token(token)
    sub_rendered = []
    for sub_tok in sub_tokens:
        ascii_tok = _normalize_hm_ascii(sub_tok, apply_e_glide_rename=False)
        tok_latex = hm_to_latex(ascii_tok)
        if not stack_fractions:
            tok_latex = _replace_tex_over_fractions(tok_latex)
            tok_latex = re.sub(r"\\over\b", "/", tok_latex)
            tok_latex = _strip_displaystyle_wrappers(tok_latex)
        tok_latex = re.sub(r"\s*/\s*", "/", tok_latex)
        sub_rendered.append(_hm_latex_to_html(tok_latex, stack_fractions=stack_fractions))
    return " ".join(sub_rendered)


def _split_hm_tokens_and_gaps(content):
    tokens = []
    gaps = []
    i = 0
    n = len(content)
    while i < n:
        while i < n and content[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and not content[i].isspace():
            i += 1
        tokens.append(content[start:i])
        if i >= n:
            break
        gap_start = i
        while i < n and content[i].isspace():
            i += 1
        gaps.append(i - gap_start)
    return tokens, gaps


def _layout_hm_rows(raw_lines):
    placed_rows = []
    max_col = 1
    for idx, raw_line in enumerate(raw_lines):
        leading_spaces = len(re.match(r"\s*", raw_line).group(0))
        content = raw_line[leading_spaces:].rstrip()
        content = re.sub(r"\s*/\s*", "/", content)
        tokens, gaps = _split_hm_tokens_and_gaps(content)
        if not tokens:
            placed_rows.append({})
            continue

        # Row 1 starts at col 1 (lattice symbol only in col 1).
        # Rows 2+ start at col 2 by default. A single leading space is treated
        # as baseline multiline indent; only additional leading spaces shift
        # the first symbol further right.
        start_col = 1 if idx == 0 else 2 + max(0, leading_spaces - 1)
        col = start_col
        row_cells = {}
        for tok_i, token in enumerate(tokens):
            row_cells[col] = token
            if tok_i < len(gaps):
                sep = gaps[tok_i]
                col += 1 + max(0, sep - 1)
        max_col = max(max_col, max(row_cells.keys()))
        placed_rows.append(row_cells)
    return placed_rows, max_col


def _set_hm_text_triplet(entry, prefix, text, stack_fractions=True):
    latex_text = _hm_text_to_latex(text, stack_fractions=stack_fractions)
    unicode_text = _hm_text_to_unicode(text, stack_fractions=stack_fractions)
    html_text = _hm_text_to_html(text, stack_fractions=stack_fractions)
    entry[prefix] = text
    entry[f"{prefix}_markup"] = _triplet_markup(latex_text, unicode_text, html_text)


def _hm_symbol_triplet(text, stack_fractions=True, apply_e_glide_rename=False):
    normalized = _normalize_hm_text(text, apply_e_glide_rename=apply_e_glide_rename)
    latex_text = _hm_text_to_latex(normalized, stack_fractions=stack_fractions)
    unicode_text = _hm_text_to_unicode(normalized, stack_fractions=stack_fractions)
    html_text = _hm_text_to_html(normalized, stack_fractions=stack_fractions)
    return normalized, latex_text, unicode_text, html_text


def _load_hm_symbols(path):
    payload = load_json(path)
    if not isinstance(payload, list):
        raise TypeError(f"HM symbols payload must be a JSON list: {path}")

    nc_to_hall_key = _build_nc_to_hall_key()
    by_nc = {}
    by_hall = defaultdict(list)
    by_ita = defaultdict(list)
    for row in payload:
        if not isinstance(row, dict):
            raise TypeError(f"HM symbols rows must be JSON objects: {row!r}")
        nc = str(row.get("n:c", "")).strip().lower()
        if not nc:
            raise ValueError(f"HM symbols row missing n:c: {row!r}")
        hall_key = nc_to_hall_key.get(nc)
        if not hall_key:
            raise ValueError(f"No Hall setting found for HM symbols row n:c={nc!r}")
        hm_short = row.get("hm_symbol_short", row.get("hm_short"))
        hm_full = row.get("hm_symbol_full", row.get("hm_full"))
        hm_extended = row.get("hm_symbol_extended", row.get("hm_extended"))
        hm_extended_old = row.get("hm_symbol_extended_old", row.get("hm_extended_old"))
        if hm_short is None or hm_full is None or hm_extended is None:
            raise ValueError(f"HM symbols row missing HM symbol fields: {row!r}")
        normalized_row = {
            "n:c": nc,
            "hall_entry": hall_key,
            # Keep raw text exactly as provided in symbols_source.json.
            "hm_short": str(hm_short),
            "hm_full": str(hm_full),
            "hm_extended": str(hm_extended),
        }
        hm_entry = row.get("hm_entry")
        if hm_entry is not None:
            normalized_row["hm_entry"] = str(hm_entry)
        hm_entry_aliases = row.get("hm_entry_aliases")
        if hm_entry_aliases is not None:
            if not isinstance(hm_entry_aliases, list):
                raise TypeError(f"hm_entry_aliases must be a list in HM symbols row: {row!r}")
            normalized_row["hm_entry_aliases"] = [str(alias) for alias in hm_entry_aliases]
        if hm_extended_old is not None:
            normalized_row["hm_extended_old"] = str(hm_extended_old)
        by_nc[nc] = normalized_row
        by_hall[normalized_row["hall_entry"]].append(normalized_row)
        by_ita[int(nc.split(":", 1)[0])].append(normalized_row)
    return by_nc, dict(by_hall), dict(by_ita)


def _ordered_spacegroup_keys(output, entries, hm_symbols_by_ita):
    """Return Hall keys in public table order.

    The primary order follows symbols_source.json, which is the same order used
    by spacegroup_symbols.json.gz. A few cctbx Hall settings are not represented there
    because several conventional ITA settings collapse in the source table; keep
    those settings in their IT-number block using cctbx iterator order.
    """
    iterator_order = [hall_key for _n_c, _hm, hall_key, _aliases, _all_hms in entries]
    iterator_index = {hall_key: index for index, hall_key in enumerate(iterator_order)}
    ita_order = sorted({int(entry["it_number"]) for entry in output.values()})
    ordered = []
    seen = set()

    for ita in ita_order:
        for row in hm_symbols_by_ita.get(ita, []):
            hall_key = row["hall_entry"]
            if hall_key in output and hall_key not in seen:
                ordered.append(hall_key)
                seen.add(hall_key)
        extras = [
            hall_key for hall_key, entry in output.items() if int(entry["it_number"]) == ita and hall_key not in seen
        ]
        for hall_key in sorted(extras, key=lambda key: iterator_index.get(key, 10**9)):
            ordered.append(hall_key)
            seen.add(hall_key)

    ordered.extend(hall_key for hall_key in iterator_order if hall_key in output and hall_key not in seen)
    return ordered


# ---------------------------------------------------------------------------
# Hall symbol → LaTeX
# ---------------------------------------------------------------------------


def _hall_generator_latex(token):
    """LaTeX for one Hall generator token (not the lattice letter).

    Converts:
      - Leading '-' before digit N    →  \\overline{N}       (improper rotation)
      - Digit N followed by digit k   →  N_{k}               (screw: '3_1', '6_1', etc.)
      - '"' in codes                  →  ^{\\prime\\prime}   (superscript double-prime)
      - '*' in codes                  →  ^{*}                (superscript star)
      - x/y/z in codes                →  ^{\\mathrm{xyz}}    (superscript axis in roman)
      - Remaining letter codes        →  _{\\mathrm{codes}}  (subscript translation in roman)
    """
    improper = token.startswith('-')
    s = token[1:] if improper else token

    if not s or not s[0].isdigit():
        return token  # shouldn't occur in standard Hall symbols

    n = s[0]
    rest = s[1:]

    # A digit immediately following the rotation order is the screw index
    # (e.g. 31, 32, 61, 65); render as a subscript.
    if rest and rest[0].isdigit():
        screw_digit = rest[0]
        codes = rest[1:]
    else:
        screw_digit = ''
        codes = rest

    # Direction markers and axis letters become superscripts;
    # translation letters become a subscript.
    superscript = ''
    superscript_axis = ''
    subscript_chars = ''
    for ch in codes:
        if ch == '"':
            superscript += '^{\\prime\\prime}'
        elif ch == '*':
            superscript += '^{*}'
        elif ch in {'x', 'y', 'z'}:
            superscript_axis += ch
        else:
            subscript_chars += ch

    result = ('\\overline{' + n + '}') if improper else n
    if screw_digit:
        result += '_{' + screw_digit + '}'
    if subscript_chars and len(subscript_chars) == 1:
        result += '_{\\mathrm{' + subscript_chars + '}}'
        if superscript_axis:
            result += '^{\\mathrm{' + superscript_axis + '}}'
    else:
        if superscript_axis:
            result += '^{\\mathrm{' + superscript_axis + '}}'
        if subscript_chars:
            result += '_{\\mathrm{' + subscript_chars + '}}'
    result += superscript
    return result


def hall_key_to_ascii(hall_key):
    """Convert a hall_key to a readable ASCII Hall symbol.

    Uppercases the lattice letter and replaces underscores with spaces.

    Examples
    --------
    'p_1'              → 'P 1'
    '-p_1'             → '-P 1'
    'p_31_2_(0_0_4)'   → 'P 31 2 (0 0 4)'
    'r_3_-2"'          → 'R 3 -2"'
    """
    tokens = hall_key.replace('_', ' ').split()
    if not tokens:
        return hall_key
    first = tokens[0]
    if first.startswith('-'):
        tokens[0] = '-' + first[1:].upper()
    else:
        tokens[0] = first.upper()
    # Reassemble, collapsing origin-shift parenthetical tokens
    parts = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith('('):
            inner = [token.lstrip('(')]
            while not inner[-1].endswith(')'):
                i += 1
                inner.append(tokens[i])
            inner[-1] = inner[-1].rstrip(')')
            parts.append('(' + ' '.join(inner) + ')')
        else:
            parts.append(token)
        i += 1
    return ' '.join(parts)


def hall_key_to_latex(hall_key):
    """Return LaTeX math content for the Hall symbol (no delimiters).

    Conventions
    -----------
    - Lattice letter        : L                         (plain roman)
    - Inverted lattice -L   : \\overline{\\mathrm{L}}
    - Improper rotation -N  : \\overline{N}
    - Screw axis Nk         : N_{k} (e.g. '3_1', '6_1')
    - Axis codes x/y/z      : ^{\\mathrm{xyz}}         (superscript in roman)
    - Translation codes     : _{\\mathrm{codes}}       (subscript in roman)
    - Direction marker '"'  : ^{\\prime\\prime}        (superscript double-prime)
    - Direction marker '*'  : ^{*}                     (superscript star)
    - Origin-shift vector   : (a b c)                  (space-separated integers)
    - Token separator       : plain spaces

    Examples
    --------
    'p_1'              → '\\(P 1\\)'
    '-p_1'             → '\\(\\overline{\\mathrm{P}} 1\\)'
    'p_-2y'            → '\\(P \\overline{2}_{\\mathrm{y}}\\)'
    'p_31_2_(0_0_4)'   → '\\(P 3_{1} 2 (0 0 4)\\)'
    'r_3_-2"'          → '\\(R 3 \\overline{2}^{\\prime\\prime}\\)'
    'c_2_2_-1ac'       → '\\(C 2 2 \\overline{1}_{\\mathrm{ac}}\\)'
    """
    tokens = hall_key.replace('_', ' ').split()
    parts = []
    i = 0

    while i < len(tokens):
        token = tokens[i]

        if i == 0:
            # Lattice symbol: [-]L
            if token.startswith('-'):
                parts.append('\\overline{\\mathrm{' + token[1:].upper() + '}}')
            else:
                parts.append('\\mathrm{' + token.upper() + '}')

        elif token.startswith('('):
            # Explicit origin-shift vector spanning 1–3 tokens.
            inner = [token.lstrip('(')]
            while not inner[-1].endswith(')'):
                i += 1
                inner.append(tokens[i])
            inner[-1] = inner[-1].rstrip(')')
            parts.append('(' + ' '.join(inner) + ')')

        else:
            parts.append(_hall_generator_latex(token))

        i += 1

    return ' '.join(parts)


def spacegroup_symbol_to_latex(s: str) -> str:
    """
    Format BNS or international space-group symbols into math-mode LaTeX.
    Examples: Pnma, R-3c, P4_2/mnm, Cmcm, I4_1cd, P-42_1m, P6_3mc, P4/nbm,
              and BNS variants with primes or left subscripts (_P, _I, ...).
    """
    if not s:
        return s
    s = s.strip()

    # Trailing parenthetical (e.g., " (194.268)") kept INSIDE math
    m = re.search(r'\s*(\([^)]+\))\s*$', s)
    suffix = ""
    if m:
        suffix = " " + m.group(1)
        s = s[: m.start()].strip()

    # Normalize any stray TeX
    s = s.replace("$", "").replace(r"\_", "_")

    # Outer star marker once
    has_star = "ˣ" in s
    s = s.replace("ˣ", "")

    # Collapse runs of primes to ^{\prime...}
    s = s.replace("′", "'").replace("’", "'")

    def primes_repl(m):
        n = len(m.group(0))
        return "^{\\prime" + ("\\prime" * (n - 1)) + "}"

    s = re.sub(r"'+", primes_repl, s)

    # Rotoinversions: -<digit> -> \overline{<digit>}
    s = re.sub(r'-(\d)', r'\\overline{\1}', s)

    # --- FIXED UNDERSCORE HANDLING ---
    # 1) Screw axes: subscript exactly ONE digit after '_' (e.g., 4_2 -> 4_{2})
    s = re.sub(r'_(\d)', r'_{\1}', s)
    # 2) BNS left subscripts like _P, _I, _C ... (single letter only)
    s = re.sub(r'_(?=[A-Za-z])([A-Za-z])', r'_{\1}', s)
    # ----------------------------------

    # Wrap bare letter runs in \mathrm{...}, skipping LaTeX macros
    def add_mathrm(expr: str) -> str:
        out = []
        i = 0
        while i < len(expr):
            if expr[i] == '\\':  # copy \macro name intact
                j = i + 1
                while j < len(expr) and expr[j].isalpha():
                    j += 1
                out.append(expr[i:j])
                i = j
            elif expr[i].isalpha():
                j = i
                while j < len(expr) and expr[j].isalpha():
                    j += 1
                out.append(r'\mathrm{' + expr[i:j] + '}')
                i = j
            else:
                out.append(expr[i])
                i += 1
        return ''.join(out)

    body = add_mathrm(s)

    # Build final (no math delimiters)
    latex = f"{body}" if not has_star else f"{body}^{{*}}"
    if suffix:
        latex += r"\," + suffix
    return latex


def schoenflies_to_latex(s: str) -> str:
    """Convert a Schoenflies symbol to LaTeX math content (no delimiters).

    Examples:
      "C2h^1" -> "\\mathit{C}_{2h}^{1}"
      "T^5"   -> "\\mathit{T}^{5}"
    """
    if not s:
        return s
    s = s.strip().replace(" ", "")
    if not s:
        return s

    if "^" in s:
        base, sup = s.split("^", 1)
    else:
        base, sup = s, ""

    if not base:
        return s

    head = base[0]
    tail = base[1:]
    latex = r"\mathit{" + head + r"}"
    if tail:
        latex += r"_{" + tail + r"}"
    if sup:
        latex += r"^{" + sup + r"}"
    return latex


def schoenflies_to_html(s: str) -> str:
    """Convert a Schoenflies symbol to HTML with italic main symbol."""
    if not s:
        return s
    s = s.strip().replace(" ", "")
    if not s:
        return s

    if "^" in s:
        base, sup = s.split("^", 1)
    else:
        base, sup = s, ""
    if not base:
        return s

    head = base[0]
    tail = base[1:]
    html = f"<i>{head}</i>"
    if tail:
        html += f"<sub><i>{tail}</i></sub>"
    if sup:
        html += '<sup style="position: relative; left: -0.5em; top: -0.4em;">' + sup + "</sup>"
    return html


def schoenflies_to_cif_ascii(s: str) -> str:
    """Convert cctbx Schoenflies form (e.g. C2h^5) to CIF form (C2h.5)."""
    text = str(s or "").strip().replace(" ", "")
    if not text:
        return text
    if "^" not in text:
        return text
    base, sup = text.split("^", 1)
    return f"{base}.{sup}"


# ---------------------------------------------------------------------------
# Short HM symbol for the specific setting loaded
# ---------------------------------------------------------------------------


def setting_hm_symbol(sgi):
    """Short Hermann-Mauguin symbol for the given space_group_info.

    Same stripping logic as the legacy short_hm_symbol(), but operates on the
    setting-specific sgi rather than always loading the standard ITA setting.
    """
    raw = sgi.type().lookup_symbol()
    if ":" in raw:
        raw = raw[: raw.index(":")]
    ita = sgi.type().number()
    parts = raw.split()
    # For non-triclinic / non-trigonal groups, strip standalone "1" entries
    if not (ita <= 2 or 143 <= ita <= 167):
        parts = [p for p in parts if p != "1"]
    symbol = "".join(parts)
    return E_GLIDE_RENAMES.get(symbol, symbol)


# ---------------------------------------------------------------------------
# Orbit expression formatting
# ---------------------------------------------------------------------------


def fmt_orbit_row(sol, forms, k):
    """Format one coordinate of an orbit position as an algebraic string.

    sol   : list of Fraction coefficients, one per form (may be empty)
    forms : list of (cvec, const, name) from simplify_wyckoff
    k     : Fraction constant from the raw symmetry-op expression
    """
    if not forms:
        # No free parameters: coordinate is purely a constant
        return fmt_fraction(k)

    const_correction = sum(sol[j] * forms[j][1] for j in range(len(sol)))
    display_const = _canon_const(k - const_correction)

    pieces = []
    for j in range(len(sol)):
        coeff = sol[j]
        if coeff == 0:
            continue
        name = forms[j][2]  # parameter name: 'x', 'y', or 'z'
        if coeff == 1:
            pieces.append(name)
        elif coeff == -1:
            pieces.append("-" + name)
        elif coeff.denominator == 1:
            pieces.append(str(coeff.numerator) + name)
        else:
            pieces.append(str(coeff) + "*" + name)

    if display_const != 0:
        pieces.append(str(display_const))

    if not pieces:
        return "0"

    return "+".join(pieces).replace("+-", "-")


# ---------------------------------------------------------------------------
# Extended Wyckoff extraction: affine maps + full orbit xyz strings
# ---------------------------------------------------------------------------


def simplify_wyckoff(wp, sg):
    """Compute Wyckoff data for one position.

    Returns
    -------
    first_orbit_ita : str
        Algebraic expression for the representative site in the legacy ITA /
        special_op convention.
    orbit_affine : list of 4×4 Fraction lists
        Affine matrices for each orbit position, canonicalized and sorted.
        The generator serializes these as `orbit` affine_transformation items;
        orbit_affine[0] corresponds to first_orbit_ita.
    hasfreedom : list of bool, length 3
        True for each of (x, y, z) that introduces a new free parameter.
    orbit_xyz : list of str
        Full orbit as algebraic strings, same order as orbit_affine.
        orbit_xyz[0] == first_orbit_ita.
    """
    ops = wp.unique_ops(sg)
    sop_xyz = str(wp.special_op()).split(",")

    # --- Identify free parameter forms from special_op ---
    sop_parsed = []
    for expr in sop_xyz:
        c, k = parse_linear(expr)
        sop_parsed.append((c, k))

    forms = []  # list of (cvec_tuple, const_Fraction, param_name)
    param_names_list = ["x", "y", "z"]
    hasfreedom = [False, False, False]
    component_map = []  # parallel to sop_parsed

    for i, (c, k) in enumerate(sop_parsed):
        if not c:
            component_map.append(None)
            continue
        cvec = tuple(c.get(v, Fraction(0)) for v in VARS)
        found = False
        for fi, (fvec, _fconst, _fname) in enumerate(forms):
            ratio = proportional_ratio(cvec, fvec)
            if ratio is not None:
                component_map.append((fi, ratio))
                found = True
                break
        if not found:
            fi = len(forms)
            name = param_names_list[i]
            forms.append((cvec, k, name))
            component_map.append((fi, Fraction(1)))
            hasfreedom[i] = True

    n_forms = len(forms)

    # --- Build first_orbit from special_op (same as legacy script) ---
    first_orbit_parts = []
    for i, (c, k) in enumerate(sop_parsed):
        mapping = component_map[i]
        if mapping is None:
            first_orbit_parts.append(fmt_fraction(k))
        else:
            fi, ratio = mapping
            _fvec, fconst, fname = forms[fi]
            display_const = k - ratio * fconst
            first_orbit_parts.append(fmt_param_expr(ratio, fname, display_const))
    first_orbit_ita = ",".join(first_orbit_parts)

    # Pre-build the coefficient matrix once (used for all ops)
    A_mat = [[forms[j][0][vi] for j in range(n_forms)] for vi in range(3)] if n_forms else []

    # --- Build (affine, orbit_xyz_string) pairs for each op ---
    pairs = []
    for op in ops:
        affine = [[Fraction(0)] * 4 for _ in range(4)]
        affine[3][3] = Fraction(1)
        orbit_parts = []

        for row_idx, expr in enumerate(op.as_xyz().split(",")):
            c, k = parse_linear(expr)
            coeff_vec = [c.get(v, Fraction(0)) for v in VARS]

            if n_forms > 0:
                sol = gauss_solve_rational(A_mat, coeff_vec)
                if sol is None:
                    # Fallback: shouldn't happen for valid crystallographic data
                    sol = [Fraction(0)] * n_forms
            else:
                sol = []

            # Orbit expression for this coordinate
            orbit_parts.append(fmt_orbit_row(sol, forms, k))

            # Affine coefficients
            const_correction = Fraction(0)
            for j in range(n_forms):
                coeff = sol[j]
                col = param_names_list.index(forms[j][2])
                affine[row_idx][col] = coeff
                const_correction += coeff * forms[j][1]
            affine[row_idx][3] = k - const_correction

        pairs.append((affine, ",".join(orbit_parts)))

    # --- Canonicalize translations and sort pairs together ---
    canon_pairs = [(_canonicalize_affine(a), xyz) for a, xyz in pairs]
    canon_pairs.sort(key=lambda p: _affine_sort_key(p[0]))

    # Ensure first_orbit_ita is orbit_xyz[0] (rotate if needed)
    idx = next(
        (i for i, (_, xyz) in enumerate(canon_pairs) if xyz == first_orbit_ita),
        None,
    )
    if idx is None:
        # first_orbit_ita not found verbatim; leave sorted order as-is
        pass
    elif idx != 0:
        canon_pairs = [canon_pairs[idx]] + canon_pairs[:idx] + canon_pairs[idx + 1 :]

    orbit_affine = [a for a, _ in canon_pairs]
    orbit_xyz = [xyz for _, xyz in canon_pairs]

    return first_orbit_ita, orbit_affine, hasfreedom, orbit_xyz


# ---------------------------------------------------------------------------
# Per-space-group extraction (one Hall symbol)
# ---------------------------------------------------------------------------


def _tabulated_hall_key(hall_key, sgi):
    """Hall key of the tabulated setting with the operations of ``sgi``."""
    try:
        setting_codes(hall_key)
    except KeyError:
        matched = _hall_symbol_to_key(sgi.group().match_tabulated_settings().hall())
        setting_codes(matched)  # raises KeyError if the group is not a tabulated setting
        return matched
    return hall_key


def wyckoff_for_hall(hall_key, sgi, setting_code=None):
    """Extract all Wyckoff data for the space group given by its Hall key.

    Parameters
    ----------
    hall_key : str
        Key from the ITA table (underscores for spaces).
    sgi : sgtbx.space_group_info
        Already-loaded space group info for this hall_key.
    setting_code : str, optional
        ITA setting label (the part after ``n:``) for the three SG 68 Hall
        settings that carry two labels; default is the primary label.

    Returns
    -------
    dict mapping Wyckoff letter → WyckoffObject, highest letter (general
    position) first.

    The letters are not taken from cctbx's Wyckoff table of this setting
    directly: they are the ITA letters of the reference setting transported
    through the conventional setting transformation (see
    ``setting_conventions``), which differs from cctbx's own transport in a few
    orthorhombic and origin-choice-1 settings.
    """
    sg = sgi.type().group()
    ita = sgi.type().number()
    wt = sgi.wyckoff_table()
    direct_space_asu = extract_bounded_asu(sgi)
    centering_offsets = _centering_offsets(sg)
    letter_map = wyckoff_letter_map(_tabulated_hall_key(hall_key, sgi), setting_code)

    by_letter = {}
    for i in range(wt.size()):
        wp = wt.position(i)
        letter = letter_map[_cctbx_letter(wp)]

        first_orbit_ita, orbit_affine, hasfreedom, orbit_xyz = simplify_wyckoff(wp, sg)
        sitesym = oriented_sitesym(ita, wp, sg)

        by_letter[letter] = {
            "multiplicity": wp.multiplicity(),
            "sitesym": sitesym,
            "hasfreedom": hasfreedom,
            "first_orbit_ita": first_orbit_ita,
            "first_orbit": first_orbit_ita,
            "orbit": [_affine_transformation_from_homogeneous(aff, xyz) for aff, xyz in zip(orbit_affine, orbit_xyz)],
        }
    wyckoff = {letter: by_letter[letter] for letter in sorted(by_letter, key=wyckoff_letter_sort_key, reverse=True)}
    multiplicities = [entry["multiplicity"] for entry in wyckoff.values()]
    if multiplicities != sorted(multiplicities, reverse=True):
        raise ValueError(f"Wyckoff letters of {hall_key!r} are not ordered by multiplicity: {list(wyckoff)}")

    # --- Special case: SG 98 (i_4bw_2bw), WP e ---
    # old_data uses the sign convention -x,x,0 rather than cctbx's x,-x,0.
    # Flip the x parameter sign throughout WP e to match.
    if hall_key == "i_4bw_2bw" and "e" in wyckoff:
        _flip_sg98_wp_e(wyckoff["e"])

    for wp_entry in wyckoff.values():
        _choose_asu_first_orbit(wp_entry, direct_space_asu)
        _factorize_orbit_by_offsets(wp_entry, centering_offsets)

    return wyckoff


def _wyckoff_map_to_list(wyckoff: dict) -> list[dict]:
    """Convert a Wyckoff-letter map to list records with explicit letters."""
    return [{"letter": str(letter), **entry} for letter, entry in wyckoff.items()]


def _flip_x_sign(coord_str):
    """Flip the sign of 'x' in a single coordinate expression (e.g. 'x+1/2' → '-x+1/2')."""
    if coord_str.startswith("-x"):
        return "x" + coord_str[2:]
    if coord_str.startswith("x"):
        return "-x" + coord_str[1:]
    return coord_str


def _flip_sg98_wp_e(wp_e):
    """In-place: flip x-parameter sign in WP e of SG 98 to match old_data."""
    wp_e["first_orbit_ita"] = "-x,x,0"
    wp_e["first_orbit"] = "-x,x,0"

    # Flip x-column (column 0) in all affine matrices
    for item in wp_e["orbit"]:
        aff = _homogeneous_from_affine_transformation(item)
        for row in range(3):
            aff[row][0] = -aff[row][0]
        item["matrix"] = [row[:3] for row in _serialize_affine(aff)[:3]]

    # Sort affines while tracking the permutation so xyz strings can be reordered to match
    frac_affines = [_homogeneous_from_affine_transformation(item) for item in wp_e["orbit"]]
    canon_affines = [_canonicalize_affine(a) for a in frac_affines]
    sorted_pairs = sorted(enumerate(canon_affines), key=lambda p: _affine_sort_key(p[1]))

    # Flip x ↔ -x in xyz strings, then apply the same permutation as the affine sort
    flipped_xyz = [",".join(_flip_x_sign(c) for c in item["xyz"].split(",")) for item in wp_e["orbit"]]
    wp_e["orbit"] = [
        _affine_transformation_from_homogeneous(affine, flipped_xyz[orig_idx]) for orig_idx, affine in sorted_pairs
    ]

    # Move "-x,x,0" to position 0 to preserve first_orbit_ita convention
    idx = next((i for i, item in enumerate(wp_e["orbit"]) if item["xyz"] == "-x,x,0"), None)
    if idx is not None and idx != 0:
        wp_e["orbit"] = [wp_e["orbit"][idx]] + [item for i, item in enumerate(wp_e["orbit"]) if i != idx]


def _choose_asu_first_orbit(wp_entry, direct_space_asu):
    idx = first_orbit_index_hitting_asu(_orbit_xyz(wp_entry["orbit"]), direct_space_asu)
    if idx is None:
        raise ValueError(f"No orbit member for {wp_entry['first_orbit_ita']!r} intersects the canonical ASU")
    if idx != 0:
        wp_entry["orbit"] = [wp_entry["orbit"][idx]] + wp_entry["orbit"][:idx] + wp_entry["orbit"][idx + 1 :]
    wp_entry["first_orbit"] = wp_entry["orbit"][0]["xyz"]


# ---------------------------------------------------------------------------
# Wyckoff sets
#
# Two Wyckoff positions α and β belong to the same Wyckoff set iff there
# exists an operation in the Euclidean normalizer N_E(G) that maps a site in
# α to a site in β.  Sets are computed by union-find over all operations of
# the generic-metric Euclidean normalizer, which is built by
# ``euclidean_normalizer_group`` from cctbx's additional generators *and* the
# normalizer translations (permissible origin shifts).  The additional
# generators alone are not the normalizer: for P-1 or Pm-3m they add nothing.
#

_WP_GEN = (Fraction(12345678, 10**8), Fraction(23456789, 10**8), Fraction(34567891, 10**8))


def _cctbx_letter(wp):
    letter = wp.letter()
    return "α" if letter == "@" else letter


def _rt_mx_exact(op):
    """Exact (rotation rows, translation) of a cctbx rt_mx as Fractions."""
    r = op.r().as_rational()
    t = op.t().as_rational()
    rot = [
        [Fraction(int(r[3 * i + j].numerator()), int(r[3 * i + j].denominator())) for j in range(3)] for i in range(3)
    ]
    trans = [Fraction(int(t[i].numerator()), int(t[i].denominator())) for i in range(3)]
    return rot, trans


def _apply_exact(rot, trans, x):
    return [sum(rot[k][j] * x[j] for j in range(3)) + trans[k] for k in range(3)]


def _wp_find_wyckoff(wt, sg, x, unit_cell=None):
    """Identify the Wyckoff position (cctbx letter) of the point ``x``."""
    if unit_cell is None:
        unit_cell = sgtbx.space_group_info(group=sg).any_compatible_unit_cell(volume=500**3)
    site = sgtbx.site_symmetry(unit_cell, sg, tuple(float(v % 1) for v in x))
    return _cctbx_letter(wt.mapping(site).position())


def wyckoff_sets_for_sg(sgi, letter_map=None):
    """Compute Wyckoff sets for the space group given by sgi.

    Returns a list of lists of WP letters.  Each inner list is one Wyckoff
    set (WPs related by the Euclidean normalizer); singletons are included.
    Letters within a set are sorted alphabetically (α, the alias for cctbx's
    '@', last); the sets are listed like the Wyckoff positions themselves,
    the set containing the general position first.

    ``letter_map`` maps the letters of cctbx's Wyckoff table for this setting
    to the published letters (see ``wyckoff_letter_map``); identity if None.

    Algorithm
    ---------
    1. Build an exact generic representative point for each WP by applying
       its special_op projector to _WP_GEN.
    2. Apply every operation of the Euclidean normalizer (cctbx additional
       generators plus the discrete normalizer translations from the
       structure seminvariants) to each representative.
    3. Determine which WP the image belongs to via _wp_find_wyckoff.
    4. Union the source and target WPs; return the connected components.
    """
    sg = sgi.type().group()
    wt = sgi.wyckoff_table()
    n = wt.size()

    letters = []
    reps = {}
    properties = {}
    for i in range(n):
        wp = wt.position(i)
        letter = _cctbx_letter(wp)
        letters.append(letter)
        reps[letter] = _apply_exact(*_rt_mx_exact(wp.special_op()), _WP_GEN)
        properties[letter] = (wp.multiplicity(), wp.point_group_type())

    unit_cell = sgi.any_compatible_unit_cell(volume=500**3)
    eucl_sg = euclidean_normalizer_group(sgi)

    # Union-Find
    parent = {letter: letter for letter in letters}

    def find(letter):
        while parent[letter] != letter:
            parent[letter] = parent[parent[letter]]
            letter = parent[letter]
        return letter

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Apply each normalizer operation to every WP representative
    for op in eucl_sg:
        rot, trans = _rt_mx_exact(op)
        for letter, x in reps.items():
            target = _wp_find_wyckoff(wt, sg, _apply_exact(rot, trans, x), unit_cell)
            if properties[target] != properties[letter]:
                raise ValueError(f"Normalizer changes Wyckoff multiplicity/site symmetry: {letter} -> {target}")
            if target != letter:
                union(letter, target)

    groups: dict = {}
    for letter in letters:
        published = letter if letter_map is None else letter_map[letter]
        groups.setdefault(find(letter), []).append(published)

    sets = [sorted(group, key=wyckoff_letter_sort_key) for group in groups.values()]
    sets.sort(key=lambda group: wyckoff_letter_sort_key(group[-1]), reverse=True)
    return sets


# ---------------------------------------------------------------------------
# Space-group property extraction
# ---------------------------------------------------------------------------

LAUE_CLASS_TO_CRYSTAL_SYSTEM = {
    "-1": "triclinic",
    "2/m": "monoclinic",
    "mmm": "orthorhombic",
    "4/m": "tetragonal",
    "4/mmm": "tetragonal",
    "-3": "trigonal",
    "-3m": "trigonal",
    "6/m": "hexagonal",
    "6/mmm": "hexagonal",
    "m-3": "cubic",
    "m-3m": "cubic",
}


def _symop_affine_matrix(s):
    rotation = s.r()
    denominator = int(rotation.den())
    if denominator != 1:
        raise ValueError(f"Symmetry-operation rotation matrix is not integral: denominator={denominator}")
    numerators = list(rotation.num())
    return [[str(numerators[3 * i + j]) for j in range(3)] for i in range(3)]


def _symop_affine_vector(s):
    return _format_cctbx_fraction_vector(s.t())


def _extract_symops(sg):
    """Full symmetry operations (n_symops operations via full group iteration).

    Returns list of dicts with keys: xyz, rot_type, sense, axis,
    screw_glide, origin_shift.
    """
    ops = []
    for s in sg:
        ri = sgtbx.rot_mx_info(s.r())
        ti = sgtbx.translation_part_info(s)
        ops.append(
            wrap_op(
                {
                    "xyz": s.as_xyz(),
                    "matrix": _symop_affine_matrix(s),
                    "vector": _symop_affine_vector(s),
                    "det": int(s.r().determinant()),
                    "is_orthogonal": True,
                    "rot_type": _rot_type_str(ri.type()),
                    "sense": ri.sense(),
                    "axis": list(ri.ev()),
                    "screw_glide": _format_cctbx_fraction_vector(ti.intrinsic_part()),
                    "origin_shift": _format_cctbx_fraction_vector(ti.origin_shift()),
                }
            )
        )
    ops.sort(key=lambda op: op["affine_transformation"]["xyz"])
    return ops


def _extract_symops_representative(sg):
    """Return one full-group operation per coset of centring translations."""
    return _factorize_symops_by_offsets(_extract_symops(sg), _centering_offsets(sg))


_GENERATOR_DEN = 12


def _compute_generator_indices(sorted_ops) -> list[int]:
    """Return indices of a minimal generating subset of *sorted_ops*.

    *sorted_ops* is a list of cctbx rt_mx objects already sorted by xyz.
    The identity is never included in the result.
    Uses exact integer arithmetic (rotations are integers, translations have
    denominator 12) to avoid floating-point closure issues.
    """
    n = len(sorted_ops)
    if n <= 1:
        return []

    DEN = _GENERATOR_DEN

    def _to_int(s):
        r_int = tuple(s.r().num())  # denominator 1
        t_int = tuple(int(v) % DEN for v in s.t().num())  # denominator 12
        return r_int, t_int

    def _compose(a, b):
        aW, aw = a
        bW, bw = b
        cW = tuple(sum(aW[i * 3 + k] * bW[k * 3 + j] for k in range(3)) for i in range(3) for j in range(3))
        cw = tuple((sum(aW[i * 3 + k] * bw[k] for k in range(3)) + aw[i]) % DEN for i in range(3))
        return cW, cw

    int_ops = [_to_int(s) for s in sorted_ops]
    target_size = len(set(int_ops))

    identity = ((1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0))
    generated: set = {identity}
    gen_int_ops: list = []
    generator_indices: list[int] = []

    for i, iop in enumerate(int_ops):
        if iop in generated:
            continue
        generator_indices.append(i)
        gen_int_ops.append(iop)
        generated.add(iop)
        frontier = [iop]
        while frontier:
            new_frontier = []
            for elem in frontier:
                for g in gen_int_ops:
                    for candidate in (_compose(elem, g), _compose(g, elem)):
                        if candidate not in generated:
                            generated.add(candidate)
                            new_frontier.append(candidate)
            frontier = new_frontier
            if len(generated) >= target_size:
                break
        if len(generated) >= target_size:
            break

    return generator_indices


def _extract_symops_generators(sg):
    """Minimal generating subset of the full symmetry operations.

    Returns a list of dicts with the same keys as *symops*, containing only
    the operations that form a generating set for the full group (including
    centering translations).  The identity is never included.
    """
    ops_data = []
    for s in sg:
        ri = sgtbx.rot_mx_info(s.r())
        ti = sgtbx.translation_part_info(s)
        ops_data.append(
            (
                s,
                wrap_op(
                    {
                        "xyz": s.as_xyz(),
                        "matrix": _symop_affine_matrix(s),
                        "vector": _symop_affine_vector(s),
                        "det": int(s.r().determinant()),
                        "is_orthogonal": True,
                        "rot_type": _rot_type_str(ri.type()),
                        "sense": ri.sense(),
                        "axis": list(ri.ev()),
                        "screw_glide": _format_cctbx_fraction_vector(ti.intrinsic_part()),
                        "origin_shift": _format_cctbx_fraction_vector(ti.origin_shift()),
                    }
                ),
            )
        )
    ops_data.sort(key=lambda item: item[1]["affine_transformation"]["xyz"])
    gen_indices = set(_compute_generator_indices([s for s, _ in ops_data]))
    return [d for i, (_, d) in enumerate(ops_data) if i in gen_indices]


def _symop_set_key(symops):
    """Return the v1 cross-repo symmetry-operation-set key used by httk.

    Cross-repo contract with httk, recipe version v1 (verbatim):
    For one setting, over its FULL operation list (the published ``symops``
    field — centering translations folded in):
    1. Each operation contributes its ``affine_transformation`` rotation matrix
       (3×3, exact integers — raise if any entry is non-integer) and translation
       vector (3 exact rationals).
    2. Reduce each translation component modulo 1 into [0, 1), exactly.
    3. Serialize the operation as
       ``m00,m01,m02,m10,m11,m12,m20,m21,m22;t0,t1,t2`` — matrix entries as
       canonical decimal integers (``-1``, ``0``, ``1``, ...), translation
       components via Python ``str(Fraction(...))`` canonical lowest-terms form
       (``0``, ``1/2``, ``2/3`` — never ``0/1``).
    4. Deduplicate the serialized strings (a set), sort lexicographically
       (plain str ordering), join with ``|``.
    5. The key is the SHA-256 hex digest of the UTF-8 encoding of that joined
       string.
    """
    serialized = set()
    for operation in symops:
        affine = operation["affine_transformation"]
        matrix = []
        for row in affine["matrix"]:
            for value in row:
                fraction = Fraction(str(value))
                if fraction.denominator != 1:
                    raise ValueError(f"Symmetry-operation matrix entry is not an integer: {value!r}")
                matrix.append(str(fraction.numerator))
        translation = [str(Fraction(str(value)) % 1) for value in affine["vector"]]
        serialized.add(",".join(matrix) + ";" + ",".join(translation))
    joined = "|".join(sorted(serialized))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _extract_harker_planes(sg):
    """Harker planes in fractional Patterson coordinates.

    Returns list of dicts with keys: algebraic, normal, point.
    """
    hp = harker.planes_fractional(sg)
    return [
        {
            "algebraic": plane.algebraic(),
            "normal": list(plane.n),
            "point": _format_cctbx_fraction_vector(plane.p),
        }
        for plane in hp.list
    ]


def _frac_string(value):
    frac = value if isinstance(value, Fraction) else Fraction(str(value))
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _asu_cuts_ascii(cuts):
    return "; ".join(cut.as_xyz() for cut in cuts)


_ORTHO_PERMS = {"bca", "cab", "-cba", "a-cb", "ba-c"}


def _n_c_to_setting_plaintext(n_c: str, crystal_system: str) -> str:
    """Derive a human-readable ITA-style setting description from the n_c suffix."""
    suffix = n_c.split(":", 1)[1] if ":" in n_c else ""
    if not suffix:
        return ""

    # Pure origin choice (no axis/permutation component)
    if suffix in ("1", "2"):
        return f"origin choice {suffix}"

    # Trigonal hexagonal/rhombohedral axes
    if suffix == "H":
        return "hexagonal axes"
    if suffix == "R":
        return "rhombohedral axes"

    # Orthorhombic axis permutations, optionally prefixed with an origin choice digit
    origin_prefix = ""
    perm_part = suffix
    if suffix[0].isdigit():
        origin_prefix = f"origin choice {suffix[0]}, "
        perm_part = suffix[1:]
    if perm_part in _ORTHO_PERMS:
        return f"{origin_prefix}{perm_part}"

    # Monoclinic: [-]<axis><cell_choice_digit>
    if crystal_system == "monoclinic":
        reverse = suffix.startswith("-")
        s = suffix.lstrip("-")
        axis_letter = s[0] if s else ""
        cell_digit = s[1:] if len(s) > 1 else ""
        if axis_letter in ("a", "b", "c"):
            parts = [f"unique axis {axis_letter}"]
            if cell_digit:
                parts.append(f"cell choice {cell_digit}")
            if reverse:
                parts.append("reverse orientation")
            return ", ".join(parts)

    return suffix  # fallback: return raw suffix if unrecognised


def _asu_str_to_latex(text):
    # Convert numeric fractions before operator replacement.
    out = re.sub(
        r"(?<![A-Za-z0-9_])(-?\d+)/(\d+)",
        lambda m: rf"\frac{{{m.group(1)}}}{{{m.group(2)}}}",
        text,
    )
    out = out.replace(">=", r" \ge ")
    out = out.replace("<=", r" \le ")
    out = out.replace("==", r" = ")
    out = out.replace(">", " > ")
    out = out.replace("<", " < ")
    out = re.sub(r"\s*&\s*", "; ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _asu_str_to_unicode(text):
    out = text.replace(">=", " ≥ ")
    out = out.replace("<=", " ≤ ")
    out = out.replace("==", " = ")
    out = out.replace(">", " > ")
    out = out.replace("<", " < ")
    out = re.sub(r"\s*&\s*", "; ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _extract_setting_from_universal_hm(universal_hm: str) -> str:
    text = str(universal_hm or "").strip()
    if not text:
        return ""
    if ":" in text:
        return text.split(":", 1)[1].strip()
    # Preserve trailing parenthesized setting qualifiers even without ":".
    m = re.search(r"((?:\([^()]*\)\s*)+)$", text)
    return m.group(1).strip() if m else ""


def _bravais_type(crystal_system: str, hall_key: str, it_number: int) -> str:
    if it_number in R_TRIGONAL:
        return "hR"
    cs = str(crystal_system or "").strip().lower()
    system_map = {
        "triclinic": "a",
        "monoclinic": "m",
        "orthorhombic": "o",
        "tetragonal": "t",
        "trigonal": "h",
        "p-trigonal": "h",
        "r-trigonal": "h",
        "hexagonal": "h",
        "cubic": "c",
    }
    sys_letter = system_map.get(cs, "")
    if not sys_letter:
        return ""
    first_token = str(hall_key or "").strip().split("_", 1)[0]
    cent = first_token.lstrip("-").upper()[:1]
    if not cent:
        return ""
    if sys_letter in {"m", "o"} and cent in {"A", "B", "C"}:
        cent = "S"
    return f"{sys_letter}{cent}"


def _centring_type(hall_key: str) -> str:
    first_token = str(hall_key or "").strip().split("_", 1)[0]
    cent = first_token.lstrip("-").upper()
    if cent.startswith("RREV"):
        return "Rrev"
    if not cent:
        return ""
    c = cent[0]
    return c if c in {"P", "A", "B", "C", "F", "I", "R", "H"} else ""


# Values of the symCIF item _space_group.IT_coordinate_system_code.
IT_COORDINATE_SYSTEM_CODES = frozenset(
    [f"{sign}{axis}{cell}" for sign in ("", "-") for axis in "abc" for cell in "123"]
    + [f"{origin}{perm}" for origin in ("", "1", "2") for perm in ("abc", *sorted(_ORTHO_PERMS))]
    + ["1", "2", "h", "r"]
)


def _it_coordinate_system_code(n_c: str, crystal_system: str) -> str:
    """symCIF ``_space_group.IT_coordinate_system_code`` for an ITB A1.4.2.7 ``n:c`` label.

    The ``c`` part of ``n:c`` is almost the symCIF code, except that Table
    A1.4.2.7 leaves out what is implied: the cell choice for monoclinic groups
    with a single cell choice (``b`` -> ``b1``) and the standard axis setting of
    orthorhombic groups (empty -> ``abc``, ``1`` -> ``1abc``).  Settings for
    which the item does not apply (no choice of axes or origin) give "".
    """
    code = str(n_c or "").split(":", 1)[1].strip().lower() if ":" in str(n_c or "") else ""
    system = str(crystal_system).strip().lower()
    if system == "monoclinic":
        if code in ("a", "b", "c"):
            code += "1"
    elif system == "orthorhombic":
        if code in ("", "1", "2"):
            code += "abc"
    if code and code not in IT_COORDINATE_SYSTEM_CODES:
        raise ValueError(f"Unexpected IT coordinate system code {code!r} for {n_c!r}")
    return code


def extract_sg_properties(sgi):
    """All space-group-level properties for one setting.

    Returns a dict meant to be merged into the per-Hall-symbol output entry.
    """
    sg = sgi.type().group()
    sg_type = sgi.type()

    match = sg.match_tabulated_settings()
    laue_class = sg.laue_group_type()

    # Structure seminvariants (shared object needed for grid factors)
    ss = sgtbx.structure_seminvariants(sg)
    eucl_sg = sg_type.expand_addl_generators_of_euclidean_normalizer(True, True)
    centering_offsets = _centering_offsets(sg)
    symops = _extract_symops(sg)
    symops_mod_centering = _factorize_symops_by_offsets(symops, centering_offsets)
    symops_representative = symops_mod_centering
    symops_generators = _extract_symops_generators(sg)

    universal_hm = sg_type.universal_hermann_mauguin_symbol()
    setting = _extract_setting_from_universal_hm(universal_hm)
    asu = sgi.direct_space_asu()
    asu_shape_only = asu.shape_only()
    asu_str = _asu_cuts_ascii(asu.cuts)
    asu_shape_only_str = _asu_cuts_ascii(asu_shape_only.cuts)

    schoenflies_raw = match.schoenflies()
    schoenflies = schoenflies_to_cif_ascii(schoenflies_raw)
    schoenflies_latex = schoenflies_to_latex(schoenflies_raw)
    schoenflies_html = schoenflies_to_html(schoenflies_raw)

    return {
        # Labels and classification
        "schoenflies": schoenflies,
        "schoenflies_markup": _string_markup(
            latex=schoenflies_latex,
            unicode=latex_to_unicode(schoenflies_latex),
            html=schoenflies_html,
        ),
        "setting": setting,
        "hm_cctbx_universal": universal_hm,
        "point_group": sg.point_group_type(),
        "laue_class": laue_class,
        "crystal_system": LAUE_CLASS_TO_CRYSTAL_SYSTEM.get(laue_class, "unknown"),
        # Counts
        "n_centering_translations": sg.n_ltr(),
        "n_pointgroup_symops": sg.order_z() // sg.n_ltr(),
        "n_symops": sg.order_z(),
        # Flags
        "is_centric": bool(sg.is_centric()),
        "is_chiral": bool(sg.is_chiral()),
        "is_enantiomorphic": bool(sg_type.is_enantiomorphic()),
        "is_reference_setting": bool(sgi.is_reference_setting()),
        # Asymmetric unit
        "asu": extract_bounded_asu(sgi),
        "asu_str": asu_str,
        "asu_markup": _string_markup(
            latex=_asu_str_to_latex(asu_str),
            unicode=_asu_str_to_unicode(asu_str),
        ),
        "asu_shape_only_str": asu_shape_only_str,
        "asu_shape_only_markup": _string_markup(
            latex=_asu_str_to_latex(asu_shape_only_str),
            unicode=_asu_str_to_unicode(asu_shape_only_str),
        ),
        # Full symmetry operations
        "symops": symops,
        # Centring offsets used to factorize Wyckoff orbits
        "centering_translations": [_format_vector(vec) for vec in centering_offsets],
        # Symmetry operations modulo centring translations
        "symops_mod_centering": symops_mod_centering,
        # Representative symmetry operations (one per coset of centering translations)
        "symops_representative": symops_representative,
        # Minimal generating subset of the full symmetry operations
        "symops_generators": symops_generators,
        # Harker planes (Patterson map)
        "harker_planes": _extract_harker_planes(sg),
        # Structure seminvariants
        "structure_seminvariants": [{"vector": list(vm.v), "modulus": int(vm.m)} for vm in ss.vectors_and_moduli()],
        # Grid factors for the space group, ss-vectors, and Euclidean normalizer
        "cctbx_fft_grid_factors": {
            "space_group": list(sg.gridding()),
            "seminvariant": list(ss.gridding()),
            "euclidean": list(eucl_sg.refine_gridding(ss.gridding())),
        },
    }


def _setting_alias_wyckoff_letters(hall_key, n_c, n_c_aliases, hm_entry_aliases):
    """Wyckoff letters under the alias setting labels of a Hall setting.

    Three SG 68 origin-choice-1 Hall settings carry two ITA setting labels
    each.  The operations are the same, but the conventional transformation to
    the reference setting differs between the two labels, and so do the
    letters of some positions.  The record itself uses the letters of the
    primary label ``n_c``; this lists, for each alias label, the letter every
    position carries under that label.
    """
    if len(n_c_aliases) != len(hm_entry_aliases):
        raise ValueError(f"Alias labels of {n_c!r} do not pair up: {n_c_aliases!r} vs {hm_entry_aliases!r}")
    primary = wyckoff_letter_map(hall_key)
    out = []
    for alias_n_c, alias_hm_entry in zip(n_c_aliases, hm_entry_aliases):
        alias_code = alias_n_c.split(":", 1)[1]
        alias = wyckoff_letter_map(hall_key, alias_code)
        pairs = sorted(
            ((primary[cctbx_letter], alias[cctbx_letter]) for cctbx_letter in primary),
            key=lambda pair: wyckoff_letter_sort_key(pair[0]),
            reverse=True,
        )
        out.append(
            {
                "setting_it_nc": alias_n_c,
                "hm_entry": alias_hm_entry,
                "transform_convention": conventional_setting_transform(hall_key, alias_code).convention,
                "letters": [{"letter": letter, "alias_letter": alias_letter} for letter, alias_letter in pairs],
            }
        )
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hall-aliases",
        type=Path,
        default=Path(__file__).with_name("hall_aliases.json"),
        help="Path to hall_aliases.json(.gz).",
    )
    parser.add_argument(
        "--hm-symbols",
        type=Path,
        default=Path(__file__).with_name("symbols_source.json"),
        help="Path to HM symbols JSON.",
    )
    parser.add_argument(
        "--point-group-basics",
        dest="point_group_basics",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "build-data/point_group_basics.json.gz",
        help="Path to point_group_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("Output path (default: symmetry_basics.json.gz, " "or symmetry_basics.json with --pretty)"),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Write indented, uncompressed JSON.",
    )
    args = parser.parse_args()

    entries = build_hall_entries()
    hall_alias_map = load_json(args.hall_aliases)
    hm_symbols_by_nc, hm_symbols_by_hall, hm_symbols_by_ita = _load_hm_symbols(args.hm_symbols)
    pointgroups = load_json(args.point_group_basics)
    spglib_default_settings = {str(i): SPGLIB_SETTINGS[str(i)] for i in range(1, 231)}
    if not isinstance(hall_alias_map, dict):
        raise TypeError("hall_aliases payload must be a JSON object mapping hall keys")

    normalized_hall_alias_map: dict[str, list[str]] = {}
    for src, dst in hall_alias_map.items():
        src_key = str(src)
        if isinstance(dst, str):
            dst_values = [dst]
        elif isinstance(dst, list):
            dst_values = [str(v) for v in dst]
        else:
            raise TypeError("hall_aliases values must be a string or list of strings: " f"{src_key!r} -> {dst!r}")
        normalized_hall_alias_map[src_key] = dst_values

    reverse_hall_aliases: dict[str, list[str]] = {}
    for src, dst_values in normalized_hall_alias_map.items():
        for dst in dst_values:
            reverse_hall_aliases.setdefault(str(dst), []).append(src)

    spglib_hall_lookup = build_spglib_hall_lookup()
    total = len(entries)
    output = {}
    hm_std_cache: dict[int, tuple[str, str, str, str]] = {}
    conventional_alias_hall_keys: dict[str, list[str]] = {}

    for idx, (n_c, hm_entry, hall_key, n_c_aliases, all_iter_hms) in enumerate(entries, 1):
        hall_sym = hall_key.replace("_", " ")
        sgi = sgtbx.space_group_info(symbol=f"Hall: {hall_sym}")
        ita = sgi.type().number()
        hm_symbol_row = hm_symbols_by_nc.get(str(n_c).strip().lower())
        spglib_hall_numbers, spglib_hall, _spglib_international_full = spglib_hall_lookup[hall_key]
        hm_entry_ascii = _hm_entry_to_ascii(hm_entry)
        (
            hm_short,
            hm_short_ascii,
            hm_full,
            hm_full_ascii,
            hm_extended,
            hm_extended_ascii,
        ) = _build_hm_symbols_for_setting(
            hall_key,
            sgi,
            hm_entry_ascii,
        )
        if hm_symbol_row is not None:
            hm_full = hm_symbol_row["hm_full"]
            hm_extended = hm_symbol_row["hm_extended"]
        hm_entry_table = (
            str(hm_symbol_row["hm_entry"])
            if hm_symbol_row is not None and hm_symbol_row.get("hm_entry") is not None
            else hm_entry_ascii
        )
        (
            hm_full_std,
            hm_full_std_ascii,
            hm_short_std,
            hm_short_std_ascii,
        ) = hm_std_cache.setdefault(int(ita), _build_hm_std_for_ita(ita))

        print(f"[{idx:3d}/{total}] {hall_key:<32s} ITA {ita:3d}  {hm_short}", flush=True)

        wyckoff = wyckoff_for_hall(hall_key, sgi)
        wsets = wyckoff_sets_for_sg(sgi, letter_map=wyckoff_letter_map(hall_key))
        props = extract_sg_properties(sgi)
        crystal_system = str(props.get("crystal_system", "")).strip().lower()
        short_stack = False
        # Full HM uses stacked fractions only for SG 3-74 (monoclinic + orthorhombic).
        full_stack = 3 <= int(ita) <= 74
        extended_stack = crystal_system == "monoclinic"
        conventional_alias_hall_keys[hall_key] = _enumerate_conventional_setting_hall_keys(sgi, hall_key)

        raw_setting_ascii = _normalize_hm_ascii(sgi.type().lookup_symbol(), apply_e_glide_rename=False)
        raw_short_ascii = hm_extended_to_short_ascii(raw_setting_ascii, ita=ita)
        legacy_short_changed = raw_short_ascii != hm_short_ascii

        # Apply the same rename to the universal HM when needed, recording
        # the old form for the aliases list.
        old_universal_hm = props["hm_cctbx_universal"]
        if legacy_short_changed:
            new_universal_hm = _rename_universal_hm(
                raw_short_ascii.replace("_", ""),
                hm_short_ascii.replace("_", ""),
                old_universal_hm,
            )
            props["hm_cctbx_universal"] = new_universal_hm

        hm_short_latex = _hm_text_to_latex(hm_short, stack_fractions=short_stack)
        hm_short_std_latex = _hm_text_to_latex(hm_short_std, stack_fractions=short_stack)
        hm_full_latex = _hm_text_to_latex(hm_full, stack_fractions=full_stack)
        hm_full_std_latex = _hm_text_to_latex(hm_full_std, stack_fractions=full_stack)
        hm_extended_latex = _hm_text_to_latex(hm_extended, stack_fractions=extended_stack)
        hall_latex = hall_key_to_latex(hall_key)
        hm_short_unicode = _hm_text_to_unicode(hm_short, stack_fractions=short_stack)
        hm_short_std_unicode = _hm_text_to_unicode(hm_short_std, stack_fractions=short_stack)
        hm_full_unicode = _hm_text_to_unicode(hm_full, stack_fractions=full_stack)
        hm_full_std_unicode = _hm_text_to_unicode(hm_full_std, stack_fractions=full_stack)
        hm_extended_unicode = _hm_text_to_unicode(hm_extended, stack_fractions=extended_stack)
        hm_short_html = _hm_text_to_html(hm_short, stack_fractions=short_stack)
        hm_short_std_html = _hm_text_to_html(hm_short_std, stack_fractions=short_stack)
        hm_full_html = _hm_text_to_html(hm_full, stack_fractions=full_stack)
        hm_full_std_html = _hm_text_to_html(hm_full_std, stack_fractions=full_stack)
        hm_extended_html = _hm_text_to_html(hm_extended, stack_fractions=extended_stack)
        hall_ascii = hall_key_to_ascii(hall_key)
        hall_html = latex_to_html(hall_latex)

        entry = {
            "setting_it_nc": n_c,
            "it_coordinate_system_code": _it_coordinate_system_code(n_c, props["crystal_system"]),
            "setting_plaintext": _n_c_to_setting_plaintext(n_c, props["crystal_system"]),
            "it_number": ita,
            "it_number_enantiomorphic": ENANTIOMORPHIC_PARTNER.get(ita),
            "bravais_type": _bravais_type(props["crystal_system"], hall_key, sgi.type().number()),
            "centring_type": _centring_type(hall_key),
            "hall_entry": hall_key,
            "hall": hall_ascii,
            "hm_entry": hm_entry_table,
            "hm_entry_markup": _hm_entry_markup(hm_entry_table, stack_fractions=full_stack),
            "spglib_hall_numbers": spglib_hall_numbers,
            "spglib_hall": spglib_hall,
            "hm_extended": hm_extended,
            "hm_extended_markup": _triplet_markup(hm_extended_latex, hm_extended_unicode, hm_extended_html),
            "hm_full": hm_full,
            "hm_full_markup": _triplet_markup(hm_full_latex, hm_full_unicode, hm_full_html),
            "hm_full_std": hm_full_std,
            "hm_full_std_markup": _triplet_markup(hm_full_std_latex, hm_full_std_unicode, hm_full_std_html),
            "hm_short": hm_short,
            "hm_short_markup": _triplet_markup(hm_short_latex, hm_short_unicode, hm_short_html),
            "hm_short_std": hm_short_std,
            "hm_short_std_markup": _triplet_markup(hm_short_std_latex, hm_short_std_unicode, hm_short_std_html),
            "hall_markup": _string_markup(
                latex=hall_latex,
                unicode=latex_to_unicode(hall_latex),
                html=hall_html,
            ),
            **props,
            "wyckoff": _wyckoff_map_to_list(wyckoff),
            "wyckoff_sets": wsets,
        }

        # Build legacy-alias lists.
        #
        # Two sources of legacy names, not mutually exclusive:
        #
        # 1. e-glide rename (ITA 5th ed. 2002): applies to SG 39, 41, 64, 67,
        #    68 (all settings).  We derive the per-entry legacy form from the
        #    raw cctbx/spglib strings before the rename is applied.
        #
        # 2. Duplicate Hall symbol (SG 68 origin-choice-1 only): the iterator
        #    produces two HM names for the same Hall symbol (e.g. Ccca/Cccb).
        #    all_iter_hms holds both raw iterator strings.
        #
        # For SG 68 primary settings both sources apply; the iterator strings
        # already include the e-glide old name, so we use them as the complete
        # alias list and avoid duplicating it.

        if n_c_aliases:
            # SG 68 duplicate-Hall entries: iterator gives us all old names.
            entry["setting_it_nc_aliases"] = n_c_aliases
            short_aliases = [_short_hm_from_universal(h, ita) for h in all_iter_hms]
            universal_aliases = list(all_iter_hms)
        else:
            short_aliases = []
            universal_aliases = []
        full_aliases = []
        if hm_symbol_row is not None and hm_symbol_row.get("hm_entry_aliases"):
            entry["hm_entry_aliases"] = list(hm_symbol_row["hm_entry_aliases"])

        # Temporarily disable legacy cctbx-derived alias injection.
        # Keep aliases sourced from table-driven/inferred paths only.
        # if legacy_short_changed:
        #     short_aliases.append(raw_short_ascii.replace("_", " "))
        #     universal_aliases.append(old_universal_hm)
        # if legacy_full_changed:
        #     full_aliases.append(raw_full_ascii.replace("_", " "))
        # elif legacy_short_changed and hm_full_ascii == hm_short_ascii:
        #     full_aliases.append(raw_short_ascii.replace("_", " "))
        if n_c_aliases:
            entry["setting_alias_wyckoff_letters"] = _setting_alias_wyckoff_letters(
                hall_key, n_c, n_c_aliases, entry.get("hm_entry_aliases", [])
            )

        if short_aliases:
            entry["hm_short_aliases"] = short_aliases
            short_alias_triplets = [_hm_symbol_triplet(s, stack_fractions=False) for s in short_aliases]
            entry["hm_short_aliases_markup"] = _triplets_markup_list(short_alias_triplets)
        if full_aliases:
            entry["hm_full_aliases"] = full_aliases
            full_alias_triplets = [_hm_symbol_triplet(s, stack_fractions=full_stack) for s in full_aliases]
            entry["hm_full_aliases_markup"] = _triplets_markup_list(full_alias_triplets)
        if universal_aliases:
            entry["hm_extended_aliases"] = universal_aliases
            entry["hm_extended_aliases_markup"] = _triplets_markup_list(
                [
                    (
                        h,
                        universal_hm_to_latex(h),
                        _compact_unicode(latex_to_unicode(universal_hm_to_latex(h))),
                        _hm_latex_to_html(universal_hm_to_latex(h)),
                    )
                    for h in universal_aliases
                ]
            )
        hall_aliases = set()
        for mapped in normalized_hall_alias_map.get(hall_key, []):
            if mapped != hall_key:
                hall_aliases.add(str(mapped))
        for alias in reverse_hall_aliases.get(hall_key, []):
            if alias != hall_key:
                hall_aliases.add(alias)
        if hall_aliases:
            sorted_aliases = sorted(hall_aliases)
            entry["hall_aliases"] = [hall_key_to_ascii(a) for a in sorted_aliases]
            entry["hall_aliases_markup"] = [
                _string_markup(
                    latex=hall_key_to_latex(a),
                    unicode=latex_to_unicode(hall_key_to_latex(a)),
                    html=latex_to_html(hall_key_to_latex(a)),
                )
                for a in sorted_aliases
            ]

        output[hall_key] = entry

    tabulated_std_by_ita = {}
    for entry in output.values():
        if not entry.get("is_reference_setting"):
            continue
        ita = int(entry["it_number"])
        ita_rows = hm_symbols_by_ita.get(ita, [])
        if not ita_rows:
            continue
        tabulated_std_by_ita[ita] = {
            "hm_short": ita_rows[0]["hm_short"],
            "hm_full": ita_rows[0]["hm_full"],
        }

    for entry in output.values():
        tabulated_std = tabulated_std_by_ita.get(int(entry["it_number"]))
        if tabulated_std is None:
            continue
        crystal_system = str(entry.get("crystal_system", "")).strip().lower()
        _set_hm_text_triplet(
            entry,
            "hm_short_std",
            tabulated_std["hm_short"],
            stack_fractions=False,
        )
        _set_hm_text_triplet(
            entry,
            "hm_full_std",
            tabulated_std["hm_full"],
            stack_fractions=crystal_system in {"monoclinic", "orthorhombic"},
        )

    for hall_key, entry in output.items():
        crystal_system = str(entry.get("crystal_system", "")).strip().lower()
        full_stack = 3 <= int(entry["it_number"]) <= 74
        extended_stack = crystal_system == "monoclinic"

        short_alias_triplets = _alias_triplets_from_entry(entry, "hm_short_aliases", "hm_short_aliases_markup")
        full_alias_triplets = _alias_triplets_from_entry(entry, "hm_full_aliases", "hm_full_aliases_markup")
        universal_alias_triplets = _alias_triplets_from_entry(
            entry, "hm_extended_aliases", "hm_extended_aliases_markup"
        )
        for tabulated_row in hm_symbols_by_hall.get(hall_key, []):
            short_alias_triplets.append(_hm_symbol_triplet(tabulated_row["hm_short"], stack_fractions=False))
            full_alias_triplets.append(_hm_symbol_triplet(tabulated_row["hm_full"], stack_fractions=full_stack))
            universal_alias_triplets.append(
                _hm_symbol_triplet(tabulated_row["hm_extended"], stack_fractions=extended_stack)
            )
            if tabulated_row.get("hm_extended_old"):
                universal_alias_triplets.append(
                    _hm_symbol_triplet(
                        tabulated_row["hm_extended_old"],
                        stack_fractions=extended_stack,
                    )
                )

            extended_first_line = tabulated_row["hm_extended"].splitlines()[0].strip()
            if extended_first_line:
                # Only orthorhombic ITA settings (16-74) use the extended
                # first line as an expected short-symbol alias.
                if 16 <= int(entry["it_number"]) <= 74:
                    short_alias_triplets.append(_hm_symbol_triplet(extended_first_line, stack_fractions=False))
                full_alias_triplets.append(_hm_symbol_triplet(extended_first_line, stack_fractions=full_stack))

        primary_short = _canonical_hm_text(entry["hm_short"])
        primary_full = _canonical_hm_text(entry["hm_full"])
        primary_universal = _canonical_hm_text(entry["hm_extended"])

        short_alias_triplets = [
            triplet
            for triplet in _unique_alias_triplets(short_alias_triplets)
            if _canonical_hm_text(triplet[0]) != primary_short
        ]
        full_alias_triplets = [
            triplet
            for triplet in _unique_alias_triplets(full_alias_triplets)
            if _canonical_hm_text(triplet[0]) != primary_full
        ]
        universal_alias_triplets = [
            triplet
            for triplet in _unique_alias_triplets(universal_alias_triplets)
            if _canonical_hm_text(triplet[0]) != primary_universal
        ]

        if short_alias_triplets:
            entry["hm_short_aliases"] = [t for t, _, _, _ in short_alias_triplets]
            entry["hm_short_aliases_markup"] = _triplets_markup_list(short_alias_triplets)

        if full_alias_triplets:
            entry["hm_full_aliases"] = [t for t, _, _, _ in full_alias_triplets]
            entry["hm_full_aliases_markup"] = _triplets_markup_list(full_alias_triplets)

        if universal_alias_triplets:
            entry["hm_extended_aliases"] = [t for t, _, _, _ in universal_alias_triplets]
            entry["hm_extended_aliases_markup"] = _triplets_markup_list(universal_alias_triplets)

    ordered_spacegroup_keys = _ordered_spacegroup_keys(output, entries, hm_symbols_by_ita)
    spacegroups = [output[hall_key] for hall_key in ordered_spacegroup_keys]
    index_hall_entry_to_spacegroups = {entry["hall_entry"]: index for index, entry in enumerate(spacegroups)}
    index_symop_key_to_spacegroups = {_symop_set_key(entry["symops"]): index for index, entry in enumerate(spacegroups)}
    assert len(spacegroups) == 527
    assert len(index_symop_key_to_spacegroups) == 527, "Symmetry-operation-set key collision"
    index_hm_entry_to_spacegroups = {}
    for index, entry in enumerate(spacegroups):
        for hm_entry in [entry["hm_entry"], *entry.get("hm_entry_aliases", [])]:
            previous = index_hm_entry_to_spacegroups.setdefault(hm_entry, index)
            if previous != index:
                raise RuntimeError(f"Conflicting spacegroup index for hm_entry {hm_entry!r}: " f"{previous} vs {index}")
    index_setting_it_nc_to_spacegroups = {}
    for index, entry in enumerate(spacegroups):
        for setting_it_nc in [entry["setting_it_nc"], *entry.get("setting_it_nc_aliases", [])]:
            previous = index_setting_it_nc_to_spacegroups.setdefault(setting_it_nc, index)
            if previous != index:
                raise RuntimeError(
                    f"Conflicting spacegroup index for setting_it_nc {setting_it_nc!r}: " f"{previous} vs {index}"
                )
    index_it_number_to_std_spacegroups = {}
    for index, entry in enumerate(spacegroups):
        if entry.get("is_reference_setting"):
            it_number = str(int(entry["it_number"]))
            index_it_number_to_std_spacegroups[it_number] = index
    missing_std = [str(i) for i in range(1, 231) if str(i) not in index_it_number_to_std_spacegroups]
    if missing_std:
        raise RuntimeError(
            "Missing IT standard setting index for IT numbers: "
            + ", ".join(missing_std[:20])
            + (" ..." if len(missing_std) > 20 else "")
        )
    index_it_number_to_spglib_default_spacegroups = {}
    for it_number, hall_key in spglib_default_settings.items():
        if hall_key not in index_hall_entry_to_spacegroups:
            raise RuntimeError(
                f"spglib default Hall entry {hall_key!r} for IT {it_number} " "is not present in spacegroups"
            )
        index_it_number_to_spglib_default_spacegroups[str(int(it_number))] = index_hall_entry_to_spacegroups[hall_key]
    missing_spglib = [str(i) for i in range(1, 231) if str(i) not in index_it_number_to_spglib_default_spacegroups]
    if missing_spglib:
        raise RuntimeError(
            "Missing spglib default setting index for IT numbers: "
            + ", ".join(missing_spglib[:20])
            + (" ..." if len(missing_spglib) > 20 else "")
        )
    pointgroup_list = list(pointgroups.values())

    out_path = resolve_output_path(args.output, "symmetry_basics", args.pretty)
    write_jsonld_collections(
        out_path,
        {
            "spacegroups": spacegroups,
            "pointgroups": pointgroup_list,
            "index_hall_entry_to_spacegroups": index_hall_entry_to_spacegroups,
            "index_symop_key_to_spacegroups": index_symop_key_to_spacegroups,
            "index_hm_entry_to_spacegroups": index_hm_entry_to_spacegroups,
            "index_setting_it_nc_to_spacegroups": index_setting_it_nc_to_spacegroups,
            "index_it_number_to_std_spacegroups": index_it_number_to_std_spacegroups,
            "index_it_number_to_spglib_default_spacegroups": (index_it_number_to_spglib_default_spacegroups),
        },
        pretty=args.pretty,
        ensure_ascii=False,
        context=SYMMETRY_BASICS_JSONLD_CONTEXT,
    )

    alias_count = sum(1 for v in output.values() if "hm_short_aliases" in v)
    print(f"\nWrote {out_path}  ({len(output)} Hall symbol entries, " f"{alias_count} with legacy HM alias fields)")


if __name__ == "__main__":
    main()
