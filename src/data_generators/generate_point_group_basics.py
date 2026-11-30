"""generate_point_group_basics.py

Extracts comprehensive point group data for all 32 crystallographic point
groups, including symmetry operations, conjugacy classes, and character tables
with Mulliken labels.

Data sources:
  - cctbx (sgtbx): symmetry operations, crystal system, Laue class
  - spgrep: irreducible representations (character tables)

Note: cctbx and spgrep segfault when imported together, so cctbx is run
in a subprocess and its output is passed to the main process via JSON.

Keys in point_group_basics.json are the Hermann-Mauguin point group symbols
as returned by cctbx (e.g. '1', '-1', '2/m', '4mm', 'm-3m').

Orientation of the stored matrices
----------------------------------
A point-group record is an abstract point-group type, but its ``symops``,
class members, ``op_axis`` values and the primed/v/d class labels need one
concrete orientation.  The matrices are the rotation parts of a symmorphic
space group in its reference setting, chosen so that the orientation is the
one named by the Hermann-Mauguin point-group symbol and so that the records
nest (``3m`` < ``-3m`` < ``6/mmm``, ``32`` < ``-3m``, ``32`` < ``622``,
``32`` < ``-62m`` < ``6/mmm``, ``3m`` < ``6mm``, ``-42m`` < ``4/mmm``):

  ``32`` = 321 (P321), ``3m`` = 3m1 (P3m1), ``-3m`` = -3m1 (P-3m1),
  ``-62m`` (P-62m), ``-42m`` (P-42m); monoclinic groups have unique axis b.

Space groups of the other orientation of the same point-group type (P312,
P31m, P-31m, P-6m2, P-4m2, R-centred and rhombohedral-axes settings, ...)
have a rotation set that is conjugate to, not equal to, the stored one.

"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import spgrep

from data_generators.affine_transformation import wrap_op
from data_generators.json_io import resolve_output_path, write_jsonld_entries
from data_generators.symmetry_helpers import rot_type_str as _rot_type_str

# ---------------------------------------------------------------------------
# Point group metadata
# ---------------------------------------------------------------------------

# (HM symbol, representative SG number, Schoenflies, crystal system)
_PG_TABLE = [
    ("1", 1, "C1", "triclinic"),
    ("-1", 2, "Ci", "triclinic"),
    ("2", 3, "C2", "monoclinic"),
    ("m", 6, "Cs", "monoclinic"),
    ("2/m", 10, "C2h", "monoclinic"),
    ("222", 16, "D2", "orthorhombic"),
    ("mm2", 25, "C2v", "orthorhombic"),
    ("mmm", 47, "D2h", "orthorhombic"),
    ("4", 75, "C4", "tetragonal"),
    ("-4", 81, "S4", "tetragonal"),
    ("4/m", 83, "C4h", "tetragonal"),
    ("422", 89, "D4", "tetragonal"),
    ("4mm", 99, "C4v", "tetragonal"),
    ("-42m", 111, "D2d", "tetragonal"),
    ("4/mmm", 123, "D4h", "tetragonal"),
    ("3", 143, "C3", "trigonal"),
    ("-3", 147, "S6", "trigonal"),
    ("32", 150, "D3", "trigonal"),
    ("3m", 156, "C3v", "trigonal"),
    ("-3m", 164, "D3d", "trigonal"),
    ("6", 168, "C6", "hexagonal"),
    ("-6", 174, "C3h", "hexagonal"),
    ("6/m", 175, "C6h", "hexagonal"),
    ("622", 177, "D6", "hexagonal"),
    ("6mm", 183, "C6v", "hexagonal"),
    ("-62m", 189, "D3h", "hexagonal"),
    ("6/mmm", 191, "D6h", "hexagonal"),
    ("23", 195, "T", "cubic"),
    ("m-3", 200, "Th", "cubic"),
    ("432", 207, "O", "cubic"),
    ("-43m", 215, "Td", "cubic"),
    ("m-3m", 221, "Oh", "cubic"),
]

# Schoenflies LaTeX/Unicode
_SCHOENFLIES_LATEX = {
    "C1": r"\mathit{C}_{1}",
    "Ci": r"\mathit{C}_{i}",
    "C2": r"\mathit{C}_{2}",
    "Cs": r"\mathit{C}_{s}",
    "C2h": r"\mathit{C}_{2h}",
    "D2": r"\mathit{D}_{2}",
    "C2v": r"\mathit{C}_{2v}",
    "D2h": r"\mathit{D}_{2h}",
    "C4": r"\mathit{C}_{4}",
    "S4": r"\mathit{S}_{4}",
    "C4h": r"\mathit{C}_{4h}",
    "D4": r"\mathit{D}_{4}",
    "C4v": r"\mathit{C}_{4v}",
    "D2d": r"\mathit{D}_{2d}",
    "D4h": r"\mathit{D}_{4h}",
    "C3": r"\mathit{C}_{3}",
    "S6": r"\mathit{S}_{6}",
    "D3": r"\mathit{D}_{3}",
    "C3v": r"\mathit{C}_{3v}",
    "D3d": r"\mathit{D}_{3d}",
    "C6": r"\mathit{C}_{6}",
    "C3h": r"\mathit{C}_{3h}",
    "C6h": r"\mathit{C}_{6h}",
    "D6": r"\mathit{D}_{6}",
    "C6v": r"\mathit{C}_{6v}",
    "D3h": r"\mathit{D}_{3h}",
    "D6h": r"\mathit{D}_{6h}",
    "T": r"\mathit{T}",
    "Th": r"\mathit{T}_{h}",
    "O": r"\mathit{O}",
    "Td": r"\mathit{T}_{d}",
    "Oh": r"\mathit{O}_{h}",
}

_SCHOENFLIES_UNICODE = {
    "C1": "C\u2081",
    "Ci": "C\u1d62",
    "C2": "C\u2082",
    "Cs": "C\u209b",
    "C2h": "C\u2082\u2095",
    "D2": "D\u2082",
    "C2v": "C\u2082\u1d65",
    "D2h": "D\u2082\u2095",
    "C4": "C\u2084",
    "S4": "S\u2084",
    "C4h": "C\u2084\u2095",
    "D4": "D\u2084",
    "C4v": "C\u2084\u1d65",
    "D2d": "D\u2082\u1d48",
    "D4h": "D\u2084\u2095",
    "C3": "C\u2083",
    "S6": "S\u2086",
    "D3": "D\u2083",
    "C3v": "C\u2083\u1d65",
    "D3d": "D\u2083\u1d48",
    "C6": "C\u2086",
    "C3h": "C\u2083\u2095",
    "C6h": "C\u2086\u2095",
    "D6": "D\u2086",
    "C6v": "C\u2086\u1d65",
    "D3h": "D\u2083\u2095",
    "D6h": "D\u2086\u2095",
    "T": "T",
    "Th": "T\u2095",
    "O": "O",
    "Td": "T\u1d48",
    "Oh": "O\u2095",
}


def _schoenflies_latex_to_html(s: str) -> str:
    text = str(s or "")
    text = re.sub(r"\\mathit\{([^{}]*)\}", r"<i>\1</i>", text)
    text = re.sub(
        r"_\{([^{}]*)\}",
        lambda m: "<sub>" + m.group(1) + "</sub>",
        text,
    )
    text = re.sub(
        r"\^\{([^{}]*)\}",
        lambda m: "<sup>" + m.group(1) + "</sup>",
        text,
    )
    return text


def _string_markup(*, latex=None, unicode=None, html=None):
    markup = {}
    if html is not None:
        markup["html"] = html
    if latex is not None:
        markup["latex"] = latex
    if unicode is not None:
        markup["unicode"] = unicode
    return markup


# ---------------------------------------------------------------------------
# cctbx data extraction (runs in subprocess to avoid segfault with spgrep)
# ---------------------------------------------------------------------------

_CCTBX_SCRIPT = r'''
import json, sys
from cctbx import sgtbx
import numpy as np

pg_reps = json.loads(sys.argv[1])
result = {}
for hm, sg_num in pg_reps.items():
    sg = sgtbx.space_group_info(int(sg_num))
    g = sg.group()
    dpg = g.build_derived_point_group()
    rotations = []
    op_infos = []
    for op in dpg:
        r = op.r()
        nums = list(r.num())
        den = r.den()
        mat = (np.array(nums).reshape(3, 3) // den).tolist()
        rotations.append(mat)
        info = r.info()
        op_infos.append({
            "rot_type": info.type(),
            "ev": list(info.ev()),
            "sense": info.sense(),
        })
    result[hm] = {
        "rotations": rotations,
        "op_infos": op_infos,
        "crystal_system": g.crystal_system(),
        "laue_class": g.laue_group_type(),
        "is_centric": dpg.is_centric(),
        "order": dpg.order_z(),
    }
print(json.dumps(result))
'''


def _extract_cctbx_data(pg_reps: dict[str, int]) -> dict:
    """Run cctbx in a subprocess and return extracted point group data."""
    arg = json.dumps({k: str(v) for k, v in pg_reps.items()})
    proc = subprocess.run(
        [sys.executable, "-c", _CCTBX_SCRIPT, arg],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cctbx subprocess failed:\n{proc.stderr}")
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Unicode helpers
# ---------------------------------------------------------------------------


def _sub(s: str) -> str:
    """Convert chars to Unicode subscripts."""
    # Only safe for digits
    return s.translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))


def _sup(s: str) -> str:
    """Convert digits to Unicode superscripts."""
    return s.translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


# ---------------------------------------------------------------------------
# Conjugacy classes
# ---------------------------------------------------------------------------


def _compute_conjugacy_classes(rotations: np.ndarray) -> list[list[int]]:
    """Return list of conjugacy classes (each a sorted list of op indices)."""
    order = len(rotations)
    mat_to_idx = {tuple(rotations[i].flatten()): i for i in range(order)}

    assigned: set[int] = set()
    classes: list[list[int]] = []

    for i in range(order):
        if i in assigned:
            continue
        cls: set[int] = set()
        for j in range(order):
            inv_j = np.round(np.linalg.inv(rotations[j])).astype(int)
            conj = rotations[j] @ rotations[i] @ inv_j
            key = tuple(conj.flatten())
            idx = mat_to_idx.get(key)
            if idx is not None:
                cls.add(idx)
        member_list = sorted(cls)
        classes.append(member_list)
        assigned.update(cls)

    return classes


def _classify_class(
    members: list[int],
    rotations: np.ndarray,
    op_infos: list[dict],
    principal_axis: np.ndarray,
) -> dict:
    """Classify a conjugacy class and generate its label."""
    rep = members[0]
    info = op_infos[rep]
    size = len(members)
    prefix = str(size) if size > 1 else ""
    op_type = info["rot_type"]
    ev = np.array(info["ev"], dtype=float)
    norm_ev = np.linalg.norm(ev)
    ev_n = ev / norm_ev if norm_ev > 0 else ev

    result = {
        "members": members,
        "size": size,
        "representative": rep,
        "op_type": op_type,
        "op_axis": info["ev"],
        "op_sense": info["sense"],
    }

    if op_type == 1:
        result["label_ascii"] = "E"
        result["label_unicode"] = "E"
        result["label_latex"] = "E"
        result["class_kind"] = "identity"
        return result

    if op_type == -1:
        result["label_ascii"] = f"{prefix}i"
        result["label_unicode"] = f"{prefix}i"
        result["label_latex"] = f"{prefix}i"
        result["class_kind"] = "inversion"
        return result

    pa_norm = np.linalg.norm(principal_axis)
    pa = principal_axis / pa_norm if pa_norm > 0 else principal_axis
    dot = abs(float(np.dot(ev_n, pa))) if pa_norm > 0 else 0.0

    if op_type == -2:
        # Mirror: classify by normal direction
        if dot > 0.99:
            sub = "h"
        else:
            # v vs d: axis along coordinate axis → v, diagonal → d
            ev_int = [abs(int(round(x))) for x in ev]
            n_nonzero = sum(1 for x in ev_int if x != 0)
            sub = "d" if n_nonzero >= 2 else "v"
        result["label_ascii"] = f"{prefix}sigma_{sub}"
        result["label_unicode"] = f"{prefix}\u03c3{_sub(sub)}"
        result["label_latex"] = f"{prefix}\\sigma_{{{sub}}}"
        result["class_kind"] = f"sigma_{sub}"
        return result

    if op_type > 0:
        # Proper rotation
        n = op_type
        # Check if axis is along principal or perpendicular
        if n == 2 and dot < 0.5:
            ev_int = [abs(int(round(x))) for x in ev]
            n_nonzero = sum(1 for x in ev_int if x != 0)
            prime = "''" if n_nonzero >= 2 else "'"
            result["label_ascii"] = f"{prefix}C2{prime}"
            result["label_unicode"] = f"{prefix}C\u2082{prime}"
            result["label_latex"] = f"{prefix}C_{{2}}{prime}"
            result["class_kind"] = f"C2{prime}"
        else:
            # Determine the power
            sense_vals = {op_infos[m]["sense"] for m in members}
            if n > 2 and sense_vals == {-1}:
                power = n - 1
                p_str = f"^{power}"
                result["label_ascii"] = f"{prefix}C{n}{p_str}"
                result["label_unicode"] = f"{prefix}C{_sub(str(n))}{_sup(str(power))}"
                result["label_latex"] = f"{prefix}C_{{{n}}}^{{{power}}}"
            else:
                result["label_ascii"] = f"{prefix}C{n}"
                result["label_unicode"] = f"{prefix}C{_sub(str(n))}"
                result["label_latex"] = f"{prefix}C_{{{n}}}"
            result["class_kind"] = f"C{n}"
        return result

    # Improper rotation (type < -2)
    n = abs(op_type)
    # ITA rotoinversion to Schoenflies Sn mapping
    sn_map: dict[int, int] = {3: 6, 4: 4, 6: 3}
    sn = sn_map.get(n, n)

    sense_vals = {op_infos[m]["sense"] for m in members}
    # Roto-inversion sense is opposite to rotation-reflection sense.
    # Odd S_n has order 2n, so its inverse is S_n^(2n-1).
    if sn > 2 and sense_vals == {1}:
        power = (sn if sn % 2 == 0 else 2 * sn) - 1
        result["label_ascii"] = f"{prefix}S{sn}^{power}"
        result["label_unicode"] = f"{prefix}S{_sub(str(sn))}{_sup(str(power))}"
        result["label_latex"] = f"{prefix}S_{{{sn}}}^{{{power}}}"
    else:
        result["label_ascii"] = f"{prefix}S{sn}"
        result["label_unicode"] = f"{prefix}S{_sub(str(sn))}"
        result["label_latex"] = f"{prefix}S_{{{sn}}}"
    result["class_kind"] = f"S{sn}"
    return result


def _find_principal_axis(op_infos: list[dict]) -> np.ndarray:
    """Find the principal rotation axis (highest-order proper rotation).

    For groups where all rotations have the same order (like D2 with three C2),
    prefer the z-axis by convention.
    """
    best_order = 0
    best_ev = np.array([0.0, 0.0, 1.0])
    for info in op_infos:
        t = info["rot_type"]
        if t > best_order:
            best_order = t
            best_ev = np.array(info["ev"], dtype=float)
        elif t == best_order and t > 1:
            # Prefer z-axis when tied
            ev = np.array(info["ev"], dtype=float)
            if abs(ev[2]) > abs(best_ev[2]):
                best_ev = ev
    return best_ev


# ---------------------------------------------------------------------------
# Irrep matching via sorting
# ---------------------------------------------------------------------------


def _irrep_sort_key(
    chi: list[complex],
    dim: int,
    fs: int,
    class_infos: list[dict],
    op_infos: list[dict],
    rotations: np.ndarray,
) -> tuple:
    """Generate a sort key for an irrep that matches Mulliken ordering.

    Sort priority:
    1. Dimension: 1D < 2D < 3D
    2. For centrosymmetric: g (χ(i)=+dim) before u (χ(i)=-dim)
    3. For groups with σh but no i: ' before ''
    4. A (χ(Cn)>0) before B (χ(Cn)<0)
    5. For 1D: sort by Frobenius-Schur (real=1 before complex=0)
    6. Sub 1 (χ(C2')>0 or χ(σv)>0) before sub 2
    7. For B1/B2/B3: which axis gives +1
    8. For E1/E2: signed Re χ(Cn) descending (2 cos(2πm/n))
    9. For T1/T2: χ(C2') or χ(σv)
    """
    # Find key class indices
    inv_idx = None
    sigma_h_idx = None
    principal_cn_idx = None
    principal_order = 0
    c2_prime_idx = None  # C2' (single-component axis)
    sigma_v_idx = None

    # Also track all C2 classes by their axis for D2-type matching
    c2_z_idx = None
    c2_y_idx = None
    c2_x_idx = None

    for ci, cl in enumerate(class_infos):
        kind = cl.get("class_kind", "")
        if kind == "inversion":
            inv_idx = ci
        elif kind == "sigma_h":
            sigma_h_idx = ci
        elif kind == "sigma_v":
            sigma_v_idx = ci
        elif kind == "sigma_d":
            pass
        elif kind == "identity":
            pass
        elif kind.startswith("C") and kind != "C2'" and kind != "C2''":
            # Principal rotation
            m = kind[1:]
            try:
                n = int(m.split("^")[0]) if "^" not in m else int(m.split("^")[0])
            except ValueError:
                n = 0
            if n > principal_order:
                principal_order = n
                principal_cn_idx = ci
        elif kind == "C2'":
            c2_prime_idx = ci
        elif kind == "C2''":
            pass

        # Track C2 axes specifically for D2-type groups
        if cl["op_type"] == 2:
            ev = cl["op_axis"]
            if ev == [0, 0, 1] or ev == [0, 0, -1]:
                c2_z_idx = ci
            elif ev == [0, 1, 0] or ev == [0, -1, 0]:
                c2_y_idx = ci
            elif ev == [1, 0, 0] or ev == [-1, 0, 0]:
                c2_x_idx = ci

    # If principal is C2 along z and we also have C2' along y and C2'' along x,
    # treat C2z as principal_cn_idx
    if principal_order <= 2 and c2_z_idx is not None:
        principal_cn_idx = c2_z_idx

    # Build sort key components
    k_dim = dim

    # g/u distinction
    k_gu = 0
    if inv_idx is not None:
        chi_i = chi[inv_idx].real
        k_gu = 0 if chi_i > 0 else 1  # g=0, u=1

    # '/'' distinction
    k_prime = 0
    if sigma_h_idx is not None and inv_idx is None:
        chi_sh = chi[sigma_h_idx].real
        k_prime = 0 if chi_sh > 0 else 1

    # Real vs complex: real (FS=1) irreps come before complex pairs (FS=0)
    # This ensures A, B sort before E_a, E_b in cyclic groups
    k_real = 0 if (fs != 0 or dim > 1) else 1

    # A/B distinction (only meaningful for real 1D irreps)
    k_ab: float = 0
    if principal_cn_idx is not None and dim == 1 and fs != 0:
        chi_cn = chi[principal_cn_idx].real
        k_ab = 0 if chi_cn > 0.5 else (1 if chi_cn < -0.5 else 0.5)
    elif dim == 1:
        k_ab = 0  # All 1D in C1/Ci are A

    # Complex pair: E sub-number (E1 vs E2) then a/b within pair
    k_e_complex: float = 0  # E1 before E2 for complex pairs
    k_fs = 0  # a before b within pair
    if dim == 1 and fs == 0:
        # Complex pair member — use signed Re χ(Cn) to distinguish E1 vs E2
        if principal_cn_idx is not None:
            k_e_complex = -round(chi[principal_cn_idx].real, 8)  # first harmonic first
            k_fs = 0 if chi[principal_cn_idx].imag >= 0 else 1
        else:
            k_fs = 0

    # Sub 1/2 distinction
    k_sub = 0
    ref_idx = c2_prime_idx if c2_prime_idx is not None else sigma_v_idx
    if ref_idx is not None and dim <= 2:
        chi_ref = chi[ref_idx].real
        k_sub = 0 if chi_ref > 1e-8 else 1

    # For D2-type: B1/B2/B3 by which axis gives +1
    k_b_axis = 0
    if dim == 1 and k_ab >= 0.5:
        # This is a B irrep — which C2 axis gives +1?
        if c2_z_idx is not None and chi[c2_z_idx].real > 0.5:
            k_b_axis = 0  # B1: symmetric under C2z
        elif c2_y_idx is not None and chi[c2_y_idx].real > 0.5:
            k_b_axis = 1  # B2: symmetric under C2y
        elif c2_x_idx is not None and chi[c2_x_idx].real > 0.5:
            k_b_axis = 2  # B3: symmetric under C2x
        else:
            k_b_axis = 3

    # For E1/E2 distinction (real irreps with dim=2)
    k_e: float = 0
    if dim == 2 and principal_cn_idx is not None:
        # E_m has χ(Cn) = 2 cos(2πm/n); C6 distinguishes +1 from -1.
        k_e = -round(chi[principal_cn_idx].real, 8)

    # For T1/T2 distinction (cubic groups)
    # Convention: T1 has χ(C4)=+1 (or χ(S4)=+1), T2 has χ(C4)=-1 (or χ(S4)=-1)
    k_t = 0
    if dim == 3:
        # Find C4 or S4 class for cubic T1/T2 distinction
        c4_idx = None
        s4_idx = None
        for ci, cl in enumerate(class_infos):
            if cl["op_type"] == 4:
                c4_idx = ci
            elif cl["op_type"] == -4:
                s4_idx = ci
        t_ref_idx = c4_idx if c4_idx is not None else s4_idx
        if t_ref_idx is None:
            t_ref_idx = c2_prime_idx if c2_prime_idx is not None else sigma_v_idx
        if t_ref_idx is not None:
            k_t = 0 if chi[t_ref_idx].real > 0 else 1

    return (k_gu, k_prime, k_dim, k_real, k_ab, k_e_complex, k_fs, k_b_axis, k_sub, k_e, k_t)


def _sort_and_label_irreps(
    irreps_complex: list,
    classes: list[dict],
    op_infos: list[dict],
    rotations: np.ndarray,
    mulliken_labels: list[str],
    hm: str,
) -> list[dict]:
    """Sort complex irreps into Mulliken order and assign labels."""
    order = len(rotations)
    n_irreps = len(irreps_complex)

    # Compute characters per class
    chars_per_class = []
    for irrep in irreps_complex:
        chars = []
        for cls in classes:
            rep = cls["representative"]
            chars.append(complex(np.trace(irrep[rep])))
        chars_per_class.append(chars)

    # Frobenius-Schur indicators
    mat_to_idx = {tuple(rotations[i].flatten()): i for i in range(order)}
    mult_sq = []
    for i in range(order):
        prod = rotations[i] @ rotations[i]
        mult_sq.append(mat_to_idx[tuple(prod.flatten())])

    fs_indicators = []
    for irrep in irreps_complex:
        chi_all = [complex(np.trace(irrep[j])) for j in range(order)]
        fs = sum(chi_all[mult_sq[i]] for i in range(order)) / order
        fs_indicators.append(int(round(fs.real)))

    # Compute sort keys
    dims = [irrep.shape[1] for irrep in irreps_complex]
    sort_keys = []
    for ii in range(n_irreps):
        key = _irrep_sort_key(
            chars_per_class[ii],
            dims[ii],
            fs_indicators[ii],
            classes,
            op_infos,
            rotations,
        )
        sort_keys.append((key, ii))

    # Sort
    sort_keys.sort()
    sorted_indices = [idx for _, idx in sort_keys]

    assert len(mulliken_labels) == n_irreps, f"Label count mismatch for {hm}: {len(mulliken_labels)} vs {n_irreps}"

    result = []
    for li, ii in enumerate(sorted_indices):
        chi_list = _format_characters(chars_per_class[ii])
        result.append(
            {
                "label": mulliken_labels[li],
                "dimension": dims[ii],
                "characters": chi_list,
                "frobenius_schur_indicator": fs_indicators[ii],
            }
        )

    return result


def _sort_and_label_real_irreps(
    irreps_real: list,
    classes: list[dict],
    op_infos: list[dict],
    rotations: np.ndarray,
    real_labels: list[str],
    hm: str,
) -> list[dict]:
    """Sort real irreps into Mulliken order and assign labels."""
    n_irreps = len(irreps_real)

    chars_per_class = []
    for irrep in irreps_real:
        chars = []
        for cls in classes:
            rep = cls["representative"]
            chars.append(complex(np.trace(irrep[rep]).real))
        chars_per_class.append(chars)

    dims = [irrep.shape[1] for irrep in irreps_real]
    sort_keys = []
    for ii in range(n_irreps):
        key = _irrep_sort_key(
            chars_per_class[ii],
            dims[ii],
            1,  # fs=1 for real
            classes,
            op_infos,
            rotations,
        )
        sort_keys.append((key, ii))

    sort_keys.sort()
    sorted_indices = [idx for _, idx in sort_keys]

    assert len(real_labels) == n_irreps, f"Real label count mismatch for {hm}: {len(real_labels)} vs {n_irreps}"

    result = []
    for li, ii in enumerate(sorted_indices):
        chi_list = [_format_real(c.real) for c in chars_per_class[ii]]
        result.append(
            {
                "label": real_labels[li],
                "dimension": dims[ii],
                "characters": chi_list,
            }
        )

    return result


# ---------------------------------------------------------------------------
# Mulliken labels
# ---------------------------------------------------------------------------

_MULLIKEN_LABELS = {
    "1": ["A"],
    "-1": ["Ag", "Au"],
    "2": ["A", "B"],
    "m": ["A'", "A''"],
    "2/m": ["Ag", "Bg", "Au", "Bu"],
    "222": ["A", "B1", "B2", "B3"],
    "mm2": ["A1", "A2", "B1", "B2"],
    "mmm": ["Ag", "B1g", "B2g", "B3g", "Au", "B1u", "B2u", "B3u"],
    "4": ["A", "B", "E_a", "E_b"],
    "-4": ["A", "B", "E_a", "E_b"],
    "4/m": ["Ag", "Bg", "E_ag", "E_bg", "Au", "Bu", "E_au", "E_bu"],
    "422": ["A1", "A2", "B1", "B2", "E"],
    "4mm": ["A1", "A2", "B1", "B2", "E"],
    "-42m": ["A1", "A2", "B1", "B2", "E"],
    "4/mmm": ["A1g", "A2g", "B1g", "B2g", "Eg", "A1u", "A2u", "B1u", "B2u", "Eu"],
    "3": ["A", "E_a", "E_b"],
    "-3": ["Ag", "E_ag", "E_bg", "Au", "E_au", "E_bu"],
    "32": ["A1", "A2", "E"],
    "3m": ["A1", "A2", "E"],
    "-3m": ["A1g", "A2g", "Eg", "A1u", "A2u", "Eu"],
    "6": ["A", "B", "E1_a", "E1_b", "E2_a", "E2_b"],
    "-6": ["A'", "E'_a", "E'_b", "A''", "E''_a", "E''_b"],
    "6/m": ["Ag", "Bg", "E1_ag", "E1_bg", "E2_ag", "E2_bg", "Au", "Bu", "E1_au", "E1_bu", "E2_au", "E2_bu"],
    "622": ["A1", "A2", "B1", "B2", "E1", "E2"],
    "6mm": ["A1", "A2", "B1", "B2", "E1", "E2"],
    "-62m": ["A1'", "A2'", "E'", "A1''", "A2''", "E''"],
    "6/mmm": ["A1g", "A2g", "B1g", "B2g", "E1g", "E2g", "A1u", "A2u", "B1u", "B2u", "E1u", "E2u"],
    "23": ["A", "E_a", "E_b", "T"],
    "m-3": ["Ag", "E_ag", "E_bg", "Tg", "Au", "E_au", "E_bu", "Tu"],
    "432": ["A1", "A2", "E", "T1", "T2"],
    "-43m": ["A1", "A2", "E", "T1", "T2"],
    "m-3m": ["A1g", "A2g", "Eg", "T1g", "T2g", "A1u", "A2u", "Eu", "T1u", "T2u"],
}


def _real_mulliken_labels(complex_labels: list[str]) -> list[str]:
    """Derive real Mulliken labels from complex ones by collapsing pairs.

    Complex pair markers (_a, _b) can appear before trailing g/u or '/''
    suffixes, e.g. E_ag → Eg, E'_a → E', E1_au → E1u.
    """
    result = []
    seen: set[str] = set()
    for label in complex_labels:
        # Remove _a or _b pair markers (which may appear before g/u/'/'' suffix)
        base = re.sub(r"_[ab](?=[gu']*$)", "", label)
        if base not in seen:
            seen.add(base)
            result.append(base)
    return result


# ---------------------------------------------------------------------------
# Character formatting
# ---------------------------------------------------------------------------


def _format_characters(chars: list[complex]) -> list:
    """Format complex characters as exact real/imaginary components."""
    result = []
    for c in chars:
        re = _format_real(c.real)
        im = "0" if abs(c.imag) < 1e-10 else _format_irrational(c.imag)
        result.append({"re": str(re), "im": str(im)})
    return result


def _format_real(x: float) -> int | str | float:
    """Format a real number as int or fraction string."""
    rounded = round(x)
    if abs(x - rounded) < 1e-10:
        return int(rounded)
    for denom in [2, 3, 4, 6]:
        numer = x * denom
        if abs(numer - round(numer)) < 1e-8:
            return str(Fraction(int(round(numer)), denom))
    return round(x, 10)


_SQRT3_2 = math.sqrt(3) / 2
_SQRT2_2 = math.sqrt(2) / 2
_PHI_2 = (1 + math.sqrt(5)) / 4  # golden ratio / 2


def _format_irrational(x: float) -> str:
    """Format a potentially irrational number, recognizing sqrt(3)/2 etc."""
    # Try integer or simple fraction first
    result = _format_real(x)
    if isinstance(result, int):
        return str(result)
    if isinstance(result, str) and "/" in result:
        return result

    # Try sqrt(3)/2 and sqrt(2)/2
    for val, rep in [(_SQRT3_2, "sqrt(3)/2"), (_SQRT2_2, "sqrt(2)/2")]:
        if abs(abs(x) - val) < 1e-10:
            return rep if x > 0 else f"-{rep}"

    return str(round(x, 10))


# ---------------------------------------------------------------------------
# Mulliken label formatting
# ---------------------------------------------------------------------------


def _mulliken_latex(label: str) -> str:
    """Convert Mulliken label to LaTeX."""
    # Remove complex pair markers for display
    base = label.replace("_a", "").replace("_b", "")

    # Build LaTeX from the label structure
    result = ""
    i = 0
    subscript_parts = []
    superscript_parts = []

    # Extract the main symbol (A, B, E, T)
    main = base[0]
    result = main
    i = 1

    # Collect subscript digits and g/u
    while i < len(base):
        ch = base[i]
        if ch in "123":
            subscript_parts.append(ch)
            i += 1
        elif ch in "gu":
            subscript_parts.append(ch)
            i += 1
        elif ch == "'":
            # Count primes
            n_primes = 0
            while i < len(base) and base[i] == "'":
                n_primes += 1
                i += 1
            superscript_parts.append("\\prime" * n_primes)
        else:
            result += ch
            i += 1

    if subscript_parts:
        result += "_{" + "".join(subscript_parts) + "}"
    if superscript_parts:
        result += "^{" + "".join(superscript_parts) + "}"

    return result


def _mulliken_unicode(label: str) -> str:
    """Convert Mulliken label to Unicode."""
    base = label.replace("_a", "").replace("_b", "")

    result = ""
    i = 0
    while i < len(base):
        ch = base[i]
        if ch in "0123456789" and i > 0:
            result += _sub(ch)
            i += 1
        elif ch in "gu" and (i == len(base) - 1 or base[i + 1] == "'"):
            result += _sub(ch)
            i += 1
        elif ch == "g" and i == len(base) - 1:
            result += _sub(ch)
            i += 1
        elif ch == "u" and i == len(base) - 1:
            result += _sub(ch)
            i += 1
        else:
            result += ch
            i += 1

    return result


# ---------------------------------------------------------------------------
# Basis function analysis
# ---------------------------------------------------------------------------


def _sym2_rep_matrix(r: np.ndarray) -> np.ndarray:
    """6x6 representation matrix for symmetric rank-2 tensors.
    Basis: xx, yy, zz, xy, xz, yz.
    """
    m = np.zeros((6, 6))
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for row, (i, j) in enumerate(pairs):
        for col, (a, b) in enumerate(pairs):
            if a == b:
                m[row, col] = r[i, a] * r[j, b]
            else:
                m[row, col] = r[i, a] * r[j, b] + r[i, b] * r[j, a]
    return m


def _cartesian_rotations(rotations, crystal_system):
    """Use orthonormal axes, with x along a and z along c for hexagonal axes."""
    if crystal_system not in ("trigonal", "hexagonal"):
        return rotations.astype(float)
    basis = np.array([[1, -0.5, 0], [0, math.sqrt(3) / 2, 0], [0, 0, 1]])
    return np.array([basis @ rotation @ np.linalg.inv(basis) for rotation in rotations])


def _polynomial_string(coefficients, names):
    """Format a projected coefficient vector, certifying its rational recovery."""
    terms = []
    for value, name in zip(coefficients, names):
        coefficient = Fraction(float(value)).limit_denominator(1000)
        if abs(float(coefficient) - value) > 1e-8:
            raise ValueError("Projected polynomial coefficient is not a certified rational")
        if coefficient:
            term = name if abs(coefficient) == 1 else f"{abs(coefficient)}*{name}"
            terms.append(("+" if coefficient > 0 else "-") + term)
    return "".join(terms).lstrip("+")


def _build_basis_functions(
    rotations: np.ndarray,
    classes: list[dict],
    real_irreps: list[dict],
    order: int,
    crystal_system: str,
) -> dict[str, dict]:
    """Return independent projected polynomials in an orthonormal coordinate frame.

    These span each isotypic component; repeated copies of an irrep need not be
    separated into preferred textbook multiplets. Quadratic representations act
    on polynomial coefficients (the dual of the monomial-value representation).
    """
    cartesian = _cartesian_rotations(rotations, crystal_system)
    representations = {
        "linear": (cartesian, ["x", "y", "z"]),
        "rotation": ([round(np.linalg.det(r)) * r for r in cartesian], ["Rx", "Ry", "Rz"]),
        "quadratic": ([_sym2_rep_matrix(r).T for r in cartesian], ["x^2", "y^2", "z^2", "xy", "xz", "yz"]),
    }
    basis = {}
    for irrep in real_irreps:
        characters = [float(Fraction(c["re"] if isinstance(c, dict) else c)) for c in irrep["characters"]]
        # A real irrep obtained from a complex-conjugate pair has character
        # norm two. Dividing by that norm gives an idempotent real projector.
        character_norm = sum(cls["size"] * chi**2 for cls, chi in zip(classes, characters)) / order
        factor = irrep["dimension"] / (order * character_norm)
        components = {}
        for kind, (reps, names) in representations.items():
            projector = np.zeros((len(names), len(names)))
            for cls, chi in zip(classes, characters):
                for member in cls["members"]:
                    projector += factor * chi * reps[member]
            if not np.allclose(projector @ projector, projector, atol=1e-8, rtol=0):
                raise ValueError("Character projection is not idempotent")
            vectors: list[np.ndarray] = []
            polynomials = []
            for column in projector.T:
                nonzero = np.flatnonzero(abs(column) > 1e-8)
                if not len(nonzero):
                    continue
                vector = column / column[nonzero[0]]
                if np.linalg.matrix_rank(np.array(vectors + [vector]), tol=1e-8) <= len(vectors):
                    continue
                vectors.append(vector)
                polynomials.append(_polynomial_string(vector, names))
            components[kind] = polynomials
        basis[irrep["label"]] = components
    return basis


# ---------------------------------------------------------------------------
# Symop formatting
# ---------------------------------------------------------------------------


def _format_symops(rotations: np.ndarray, op_infos: list[dict]) -> list[dict]:
    """Format symmetry operations for JSON output."""
    result = []
    for i in range(len(rotations)):
        mat = rotations[i].tolist()
        info = op_infos[i]
        det = int(round(float(np.linalg.det(rotations[i]))))

        # Build xyz notation
        xyz_parts = []
        for row in range(3):
            terms = []
            for col in range(3):
                v = mat[row][col]
                if v == 0:
                    continue
                var = "xyz"[col]
                if v == 1:
                    terms.append(f"+{var}")
                elif v == -1:
                    terms.append(f"-{var}")
                else:
                    terms.append(f"{v:+d}*{var}")
            xyz_parts.append("".join(terms).lstrip("+") or "0")
        xyz = ",".join(xyz_parts)

        result.append(
            wrap_op(
                {
                    "matrix": [[str(value) for value in row] for row in mat],
                    "vector": ["0", "0", "0"],
                    "xyz": xyz,
                    "det": det,
                    "is_orthogonal": True,
                    "rot_type": _rot_type_str(info["rot_type"]),
                    "axis": info["ev"],
                    "sense": info["sense"],
                }
            )
        )

    return result


# ---------------------------------------------------------------------------
# Main entry builder
# ---------------------------------------------------------------------------


def _sort_classes(classes: list[dict]) -> list[dict]:
    """Sort conjugacy classes into conventional order.

    Order: E, proper rotations (highest order first, then C2', C2''),
    inversion, improper rotations (Sn), mirrors (σh, σv, σd).
    """

    def sort_key(cls):
        kind = cls.get("class_kind", "")
        op_type = cls["op_type"]

        if op_type == 1:
            return (0,)  # Identity first
        elif op_type > 1:
            # Proper rotations: higher order first, principal before secondary
            if kind.startswith("C2'"):
                return (2, 0 if kind == "C2'" else 1)
            return (1, -op_type, cls["op_sense"])
        elif op_type == -1:
            return (3,)  # Inversion
        elif op_type == -2:
            # Mirrors: σh first, then σv, then σd
            if kind == "sigma_h":
                return (5, 0)
            elif kind == "sigma_v":
                return (5, 1)
            else:
                return (5, 2)
        else:
            # Improper rotations Sn
            sn_map: dict[int, int] = {3: 6, 4: 4, 6: 3}
            sn = sn_map.get(abs(op_type), abs(op_type))
            return (4, -sn)

    return sorted(classes, key=sort_key)


def _build_entry(
    hm: str,
    schoenflies: str,
    crystal_system: str,
    cctbx: dict,
) -> dict:
    """Build the complete JSON entry for one point group."""
    rotations = np.array(cctbx["rotations"], dtype=int)
    op_infos = cctbx["op_infos"]
    order = cctbx["order"]

    principal_axis = _find_principal_axis(op_infos)

    # Conjugacy classes
    raw_classes = _compute_conjugacy_classes(rotations)
    classes = []
    for members in raw_classes:
        cls = _classify_class(members, rotations, op_infos, principal_axis)
        classes.append(cls)
    classes = _sort_classes(classes)

    # Character tables
    mulliken = _MULLIKEN_LABELS[hm]
    complex_table = _sort_and_label_irreps(
        spgrep.get_crystallographic_pointgroup_irreps_from_symmetry(rotations, real=False),
        classes,
        op_infos,
        rotations,
        mulliken,
        hm,
    )

    real_labels = _real_mulliken_labels(mulliken)
    real_table = _sort_and_label_real_irreps(
        spgrep.get_crystallographic_pointgroup_irreps_from_symmetry(rotations, real=True),
        classes,
        op_infos,
        rotations,
        real_labels,
        hm,
    )

    # Basis functions
    basis_fns = _build_basis_functions(rotations, classes, real_table, order, crystal_system)
    for irrep_entry in real_table:
        label = irrep_entry["label"]
        bf = basis_fns.get(label, {})
        if bf.get("linear"):
            irrep_entry["basis_linear"] = bf["linear"]
        if bf.get("rotation"):
            irrep_entry["basis_rotation"] = bf["rotation"]
        if bf.get("quadratic"):
            irrep_entry["basis_quadratic"] = bf["quadratic"]

    # Format class info for output
    classes_out = []
    for cls in classes:
        classes_out.append(
            {
                "label": {
                    "ascii": cls["label_ascii"],
                    "unicode": cls["label_unicode"],
                    "latex": cls["label_latex"],
                },
                "size": cls["size"],
                "members": cls["members"],
                "representative": cls["representative"],
                "op_type": cls["op_type"],
                "op_axis": cls["op_axis"],
            }
        )

    # Format character table entries with LaTeX/Unicode
    for entry in complex_table:
        entry["label_markup"] = _string_markup(
            latex=_mulliken_latex(entry["label"]),
            unicode=_mulliken_unicode(entry["label"]),
        )

    for entry in real_table:
        entry["label_markup"] = _string_markup(
            latex=_mulliken_latex(entry["label"]),
            unicode=_mulliken_unicode(entry["label"]),
        )

    return {
        "hm_symbol": hm,
        "schoenflies": schoenflies,
        "schoenflies_markup": _string_markup(
            latex=_SCHOENFLIES_LATEX[schoenflies],
            unicode=_SCHOENFLIES_UNICODE[schoenflies],
            html=_schoenflies_latex_to_html(_SCHOENFLIES_LATEX[schoenflies]),
        ),
        "crystal_system": crystal_system,
        "laue_class": cctbx["laue_class"],
        "order": order,
        "is_centrosymmetric": cctbx["is_centric"],
        "n_conjugacy_classes": len(classes),
        "symops": _format_symops(rotations, op_infos),
        "conjugacy_classes": classes_out,
        "character_table_complex": complex_table,
        "character_table_real": real_table,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args():
    parser = argparse.ArgumentParser(description="Generate point_group_basics.json.gz with character tables.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: build-data/point_group_basics.json.gz)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    pg_reps = {hm: sg_num for hm, sg_num, _, _ in _PG_TABLE}

    print("Extracting symmetry operations from cctbx (subprocess)...")
    cctbx_data = _extract_cctbx_data(pg_reps)

    print("Computing character tables and basis functions...")
    result = {}
    for hm, sg_num, schoenflies, crystal_system in _PG_TABLE:
        print(f"  {hm:8s} ({schoenflies})")
        entry = _build_entry(hm, schoenflies, crystal_system, cctbx_data[hm])
        result[hm] = entry

    out_path = resolve_output_path(
        args.output, str(Path(__file__).resolve().parents[2] / "build-data/point_group_basics"), args.pretty
    )
    write_jsonld_entries(
        out_path,
        result,
        pretty=args.pretty,
        ensure_ascii=False,
        dataset_type="pointgroups",
    )
    print(f"Wrote {out_path} ({len(result)} point groups)")


if __name__ == "__main__":
    main()
