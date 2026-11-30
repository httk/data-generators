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

Labelling conventions
---------------------
Class labels and Mulliken symbols are derived by explicit rules from
class-invariant geometry and from characters (see ``_classify_classes`` and
``_mulliken_label``); they do not depend on the order in which cctbx lists the
operations or spgrep lists the irreps.

Complex-conjugate pairs
-----------------------
Members of a complex-conjugate pair of one-dimensional irreps carry the
markers ``_a`` and ``_b`` in their label (``E_a``, ``E1_bg``, ``E'_a``).  The
assignment is decided on one reference operation per group:

* the counter-clockwise generator ``C_n^+`` of the principal axis (rotation by
  +360/n degrees about +c; n = 3, 4 or 6; ``C3^+`` in ``-6``);
* ``S4 = sigma_h C4^+`` in ``-4``, which has no proper generator of order > 2;
* the counter-clockwise threefold rotation about [111] in ``23`` and ``m-3``.

``_a`` is the member whose character on that operation has a negative
imaginary part, ``chi_a = exp(-2 pi i m/n)``; this is the row of the function
``(x + i y)^m``.  ``_b`` is its complex conjugate.  The rule reproduces the
assignment of the tables published before the labels were rule-based for every
group except ``-4``, where the earlier assignment was an unresolved tie.

In the formatted labels (``label_markup``) the marker is rendered as a left
superscript on the E: ``_a`` is ``¹E`` (LaTeX ``{}^{1}E``) and ``_b`` is ``²E``
(``{}^{2}E``), so ``E1_ag`` is ``¹E₁g`` / ``{}^{1}E_{1g}``.  The real table
merges each pair into one two-dimensional ``E`` without marker.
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
from data_generators.unicode_glyphs import (
    SUBSCRIPT_GLYPHS,
    to_subscript,
    to_superscript,
)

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
    """Render digits and letters as Unicode subscripts.

    Uses the shared glyph table of the Unicode markup (``unicode_glyphs``),
    including its fallback glyphs: the ``h``, ``v`` and ``d`` of the mirror
    classes become ``σₕ``, ``σᵥ`` and ``σₔ`` (``ₔ`` is the fallback glyph for a
    subscript d).
    """
    return to_subscript(s)


def _sup(s: str) -> str:
    """Render digits as Unicode superscripts."""
    return to_superscript(s)


# The parity letters g and u of Mulliken symbols are subscripted only as a
# pair.  Unicode has a subscript u but no subscript g, and the glyph table
# defines no fallback for g, so both stay plain letters ("A₁g", "A₁u") rather
# than rendering the two members of a g/u pair differently.
_PARITY_UNICODE = (
    {ch: SUBSCRIPT_GLYPHS[ch] for ch in "gu"} if all(ch in SUBSCRIPT_GLYPHS for ch in "gu") else {"g": "g", "u": "u"}
)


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


_TOL = 1e-6
_X = np.array([1.0, 0.0, 0.0])
_Y = np.array([0.0, 1.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])
_ORDER_FROM_TRACE = {3: 1, -1: 2, 0: 3, 1: 4, 2: 6}
# Rotation by +120 degrees about [111] (x -> y -> z -> x); the matrix of "z,x,y".
_C3_111 = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)


def _op_geometry(cart: np.ndarray) -> dict:
    """Describe one Cartesian point operation without reference to any operation order.

    Every point operation is ``det * P`` with ``P`` a proper rotation.  The
    returned ``axis`` is the unit rotation axis of ``P``, oriented so that
    ``P`` is the counter-clockwise rotation by ``360/order`` degrees about it
    (the orientation is arbitrary for twofold rotations).
    """
    det = int(round(float(np.linalg.det(cart))))
    proper = det * cart
    order = _ORDER_FROM_TRACE[int(round(float(np.trace(proper))))]
    if order == 1:
        axis = None
    elif order == 2:
        projector = (proper + np.eye(3)) / 2  # = u u^T
        column = projector[:, int(np.argmax(np.linalg.norm(projector, axis=0)))]
        axis = column / np.linalg.norm(column)
    else:
        vector = np.array([proper[2, 1] - proper[1, 2], proper[0, 2] - proper[2, 0], proper[1, 0] - proper[0, 1]])
        axis = vector / np.linalg.norm(vector)
    return {"det": det, "order": order, "axis": axis}


def _parallel(u: np.ndarray, v: np.ndarray) -> bool:
    return abs(abs(float(np.dot(u, v))) - 1.0) < _TOL


def _perpendicular(u: np.ndarray, v: np.ndarray) -> bool:
    return abs(float(np.dot(u, v))) < _TOL


def _principal_angle(geometry: dict, principal: np.ndarray) -> int:
    """Counter-clockwise rotation angle in degrees of the proper part about +principal."""
    angle = 360 // geometry["order"]
    return angle if float(np.dot(geometry["axis"], principal)) > 0 else 360 - angle


def _principal_axis(geometries: list[dict], crystal_system: str) -> np.ndarray | None:
    """Principal axis of the stored orientation, or None (triclinic, cubic)."""
    if crystal_system in ("triclinic", "cubic"):
        return None
    if crystal_system == "orthorhombic":
        return _Z
    if crystal_system == "monoclinic":
        axes = [g["axis"] for g in geometries if g["axis"] is not None]
    else:
        axes = [g["axis"] for g in geometries if g["order"] > 2]
    if not axes or not all(_parallel(axis, axes[0]) for axis in axes):
        raise ValueError(f"No unique principal axis for a {crystal_system} point group")
    axis = axes[0]
    reference = _Y if crystal_system == "monoclinic" else _Z
    if not _parallel(axis, reference):
        raise ValueError(f"Unexpected principal-axis orientation for a {crystal_system} point group")
    return reference


_AXIS_NAME = {0: "x", 1: "y", 2: "z"}
_PLANE_NAME = {0: "yz", 1: "xz", 2: "xy"}


def _coordinate_axis_index(axis: np.ndarray) -> int | None:
    for index, unit in enumerate((_X, _Y, _Z)):
        if _parallel(axis, unit):
            return index
    return None


def _labels(prefix: str, ascii_body: str, unicode_body: str, latex_body: str) -> dict:
    return {
        "label_ascii": prefix + ascii_body,
        "label_unicode": prefix + unicode_body,
        "label_latex": prefix + latex_body,
    }


def _rotation_labels(prefix: str, symbol: str, n: int, power: int) -> dict:
    """Labels for C_n^power or S_n^power (power 1 is not written)."""
    if power == 1:
        return _labels(prefix, f"{symbol}{n}", f"{symbol}{_sub(str(n))}", f"{symbol}_{{{n}}}")
    return _labels(
        prefix,
        f"{symbol}{n}^{power}",
        f"{symbol}{_sub(str(n))}{_sup(str(power))}",
        f"{symbol}_{{{n}}}^{{{power}}}",
    )


# Rotation-reflection S_n^k = sigma_h^k C_n^k expressed by the total rotation angle
# psi (degrees) that accompanies the horizontal reflection: psi -> (n, k).
_S_FROM_ANGLE = {60: (6, 1), 300: (6, 5), 90: (4, 1), 270: (4, 3), 120: (3, 1), 240: (3, 5)}


def _classify_classes(rotations: np.ndarray, op_infos: list[dict], crystal_system: str) -> list[dict]:
    """Compute, classify, label and order the conjugacy classes.

    Every decision uses class-invariant geometry of the Cartesian operation
    matrices (orientation relative to the principal axis, to the Cartesian
    x axis and to the other symmetry elements), so the result does not depend
    on the order of the operation list.  Conventions (Cotton; Altmann-Herzig):

    * ``C_n^k`` is the counter-clockwise rotation by ``360*k/n`` degrees about
      the positive principal axis (+z; +y for monoclinic groups);
      ``S_n^k = sigma_h^k C_n^k``.
    * ``C2'`` axes are perpendicular to the principal axis; when there are two
      such classes ``C2'`` is the one with an axis along Cartesian x (the
      crystallographic a axis) and ``C2''`` the other.
    * ``sigma_h`` is perpendicular to the principal axis.  A vertical mirror
      plane is ``sigma_v`` if it contains a ``C2'`` axis and ``sigma_d``
      otherwise; in groups without perpendicular twofold axes a single
      vertical class is ``sigma_v`` and, of two, ``sigma_v`` is the one whose
      planes contain the Cartesian x axis.
    * Orthorhombic groups name the elements by axis: ``C2(z)``, ``sigma(xy)``;
      ``mm2`` has ``sigma_v(xz)`` and ``sigma_v'(yz)``.
    * Cubic groups: ``3C2`` are the coordinate-axis twofolds (``C4^2``) and
      ``6C2'`` the face-diagonal ones; ``3sigma_h`` are the coordinate mirror
      planes and ``6sigma_d`` the diagonal ones.  In ``23`` and ``m-3`` the
      class ``4C3`` contains the counter-clockwise rotation by 120 degrees
      about [111] (``z,x,y``) and ``4S6`` contains ``S6 = i C3^2`` about [111].
    """
    cart = _cartesian_rotations(rotations, crystal_system)
    geometries = [_op_geometry(matrix) for matrix in cart]
    for geometry, info in zip(geometries, op_infos):
        expected = geometry["order"] if geometry["det"] == 1 else -geometry["order"]
        if info["rot_type"] != expected:
            raise ValueError("Operation geometry disagrees with the cctbx rotation type")
    principal = _principal_axis(geometries, crystal_system)
    cubic = crystal_system == "cubic"
    orthorhombic = crystal_system == "orthorhombic"

    def contains(members: list[int], matrix: np.ndarray) -> bool:
        return any(np.allclose(cart[m], matrix, atol=_TOL) for m in members)

    classes = []
    for members in _compute_conjugacy_classes(rotations):
        geo = geometries[members[0]]
        det, order = geo["det"], geo["order"]
        if any(geometries[m]["det"] != det or geometries[m]["order"] != order for m in members):
            raise ValueError("Conjugacy class mixes operation types")
        axes = [geometries[m]["axis"] for m in members]
        cls: dict = {"members": members, "size": len(members), "det": det, "order": order, "axes": axes}
        if order == 1:
            cls["kind"] = "identity" if det == 1 else "inversion"
        elif cubic:
            on_axis = [_coordinate_axis_index(axis) is not None for axis in axes]
            if order == 2 and len(set(on_axis)) != 1:
                raise ValueError("Cubic twofold class mixes axis families")
            if det == 1:
                cls["kind"] = {2: "C2" if on_axis[0] else "C2'", 3: "C3", 4: "C4"}[order]
            else:
                cls["kind"] = {2: "sigma_h" if on_axis[0] else "sigma_d", 3: "S6", 4: "S4"}[order]
        else:
            assert principal is not None
            along = [_parallel(axis, principal) for axis in axes]
            across = [_perpendicular(axis, principal) for axis in axes]
            if all(along):
                cls["along"] = True
                if det == 1:
                    cls["kind"] = f"C{order}"
                    cls["member_angle"] = {m: _principal_angle(geometries[m], principal) for m in members}
                elif order == 2:
                    cls["kind"] = "sigma_h"
                else:
                    # i * C(phi) = sigma_h * C(phi + 180 degrees)
                    cls["member_angle"] = {m: (_principal_angle(geometries[m], principal) + 180) % 360 for m in members}
                    cls["kind"] = f"S{_S_FROM_ANGLE[min(cls['member_angle'].values())][0]}"
            elif all(across) and order == 2:
                cls["along"] = False
                cls["kind"] = "C2_perpendicular" if det == 1 else "sigma_vertical"
            else:
                raise ValueError("Operation axis is neither along nor perpendicular to the principal axis")
        classes.append(cls)

    if cubic:
        n_c3 = sum(1 for cls in classes if cls["kind"] == "C3")
        for cls in classes:
            if cls["kind"] == "C3" and n_c3 == 2 and not contains(cls["members"], _C3_111):
                cls["kind"] = "C3^2"
            if cls["kind"] == "S6" and n_c3 == 2 and not contains(cls["members"], -_C3_111.T):
                cls["kind"] = "S6^5"
    elif orthorhombic:
        for cls in classes:
            if cls["kind"] in ("C2", "C2_perpendicular", "sigma_h", "sigma_vertical"):
                index = _coordinate_axis_index(cls["axes"][0])
                if index is None or cls["size"] != 1:
                    raise ValueError("Orthorhombic symmetry element is not along a coordinate axis")
                cls["axis_index"] = index
        n_twofold = sum(1 for cls in classes if cls["det"] == 1 and cls["order"] == 2)
        for cls in classes:
            if "axis_index" not in cls:
                continue
            if cls["det"] == 1:
                # mm2 has a single twofold axis: the plain principal C2.
                cls["kind"] = "C2" if n_twofold == 1 else f"C2({_AXIS_NAME[cls['axis_index']]})"
            elif n_twofold == 1:
                if cls["axis_index"] == 2:
                    raise ValueError("mm2 is expected with its twofold axis along z")
                cls["kind"] = "sigma_v" if cls["axis_index"] == 1 else "sigma_v'"
            else:
                cls["kind"] = f"sigma({_PLANE_NAME[cls['axis_index']]})"
    else:
        perpendicular = [cls for cls in classes if cls["kind"] == "C2_perpendicular"]
        if len(perpendicular) == 1:
            perpendicular[0]["kind"] = "C2'"
        elif len(perpendicular) == 2:
            on_x = [any(_parallel(axis, _X) for axis in cls["axes"]) for cls in perpendicular]
            if sorted(on_x) != [False, True]:
                raise ValueError("Cannot distinguish C2' from C2'' by the Cartesian x axis")
            for cls, flag in zip(perpendicular, on_x):
                cls["kind"] = "C2'" if flag else "C2''"
        elif perpendicular:
            raise ValueError("More than two classes of perpendicular twofold axes")
        primary_axes = [axis for cls in perpendicular if cls["kind"] == "C2'" for axis in cls["axes"]]
        vertical = [cls for cls in classes if cls["kind"] == "sigma_vertical"]
        if primary_axes:
            for cls in vertical:
                contains_axis = any(_perpendicular(normal, axis) for normal in cls["axes"] for axis in primary_axes)
                cls["kind"] = "sigma_v" if contains_axis else "sigma_d"
        elif len(vertical) == 1:
            vertical[0]["kind"] = "sigma_v"
        elif len(vertical) == 2:
            contains_x = [any(_perpendicular(normal, _X) for normal in cls["axes"]) for cls in vertical]
            if sorted(contains_x) != [False, True]:
                raise ValueError("Cannot distinguish sigma_v from sigma_d by the Cartesian x axis")
            for cls, flag in zip(vertical, contains_x):
                cls["kind"] = "sigma_v" if flag else "sigma_d"
        elif vertical:
            raise ValueError("More than two classes of vertical mirror planes")

    for cls in classes:
        _finish_class(cls, rotations, op_infos, cubic)
    classes.sort(key=lambda cls: cls["sort_key"])
    labels = [cls["label_ascii"] for cls in classes]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Conjugacy-class labels are not unique: {labels}")
    return classes


_CUBIC_CLASS_ORDER = ["C4", "C3", "C3^2", "C2", "C2'", "inversion", "S6", "S6^5", "S4", "sigma_h", "sigma_d"]


def _finish_class(cls: dict, rotations: np.ndarray, op_infos: list[dict], cubic: bool) -> None:
    """Attach labels, a sort key and an order-independent representative to a class."""
    kind = cls["kind"]
    members = cls["members"]
    prefix = str(cls["size"]) if cls["size"] > 1 else ""
    angles = sorted(cls.get("member_angle", {}).values())

    if kind == "identity":
        cls.update(_labels("", "E", "E", "E"))
        key: tuple = (0,)
    elif kind == "inversion":
        cls.update(_labels(prefix, "i", "i", "i"))
        key = (3,)
    elif cubic:
        symbol, _, power = kind.partition("^")
        if symbol in ("sigma_h", "sigma_d"):
            sub = symbol[-1]
            cls.update(_labels(prefix, f"sigma_{sub}", f"σ{_sub(sub)}", f"\\sigma_{{{sub}}}"))
        elif symbol == "C2'":
            cls.update(_labels(prefix, "C2'", "C₂'", "C_{2}'"))
        else:
            cls.update(_rotation_labels(prefix, symbol[0], int(symbol[1:]), int(power or 1)))
        key = (1, _CUBIC_CLASS_ORDER.index(kind))
        if kind in ("S6", "S6^5", "S4"):
            key = (4, _CUBIC_CLASS_ORDER.index(kind))
        elif kind in ("sigma_h", "sigma_d"):
            key = (5, _CUBIC_CLASS_ORDER.index(kind))
    elif kind.startswith("sigma"):
        if kind in ("sigma_h", "sigma_v", "sigma_d"):
            sub = kind[-1]
            if "axis_index" in cls:  # mm2: sigma_v(xz)
                plane = _PLANE_NAME[cls["axis_index"]]
                cls.update(_labels(prefix, f"sigma_v({plane})", f"σ{_sub('v')}({plane})", f"\\sigma_{{v}}({plane})"))
            else:
                cls.update(_labels(prefix, f"sigma_{sub}", f"σ{_sub(sub)}", f"\\sigma_{{{sub}}}"))
            key = (5, "hvd".index(sub))
        elif kind == "sigma_v'":
            plane = _PLANE_NAME[cls["axis_index"]]
            cls.update(_labels(prefix, f"sigma_v'({plane})", f"σ{_sub('v')}'({plane})", f"\\sigma_{{v}}'({plane})"))
            key = (5, 2)
        else:  # sigma(xy), sigma(xz), sigma(yz)
            plane = _PLANE_NAME[cls["axis_index"]]
            cls.update(_labels(prefix, f"sigma({plane})", f"σ({plane})", f"\\sigma({plane})"))
            key = (5, ["xy", "xz", "yz"].index(plane))
    elif kind in ("C2'", "C2''"):
        primes = kind[2:]
        cls.update(_labels(prefix, f"C2{primes}", f"C₂{primes}", f"C_{{2}}{primes}"))
        key = (2, len(primes))
    elif kind.startswith("C2("):
        axis = kind[3]
        cls.update(_labels(prefix, f"C2({axis})", f"C₂({axis})", f"C_{{2}}({axis})"))
        key = (1, "zyx".index(axis))
    elif kind[0] == "C":
        n = cls["order"]
        power = angles[0] * n // 360 if cls["size"] == 1 else 1
        cls.update(_rotation_labels(prefix, "C", n, power))
        key = (1, angles[0])
    elif kind[0] == "S":
        n, power = _S_FROM_ANGLE[angles[0]]
        cls.update(_rotation_labels(prefix, "S", n, power if cls["size"] == 1 else 1))
        key = (4, angles[0])
    else:
        raise ValueError(f"Unhandled class kind {kind}")

    # Order-independent representative: the smallest rotation angle about the
    # principal axis first (the "+" rotation), then the lexicographically
    # largest matrix.
    member_angle = cls.get("member_angle", {})
    rep = min(members, key=lambda m: (member_angle.get(m, 0), tuple(-int(v) for v in rotations[m].flatten())))
    info = op_infos[rep]
    cls["representative"] = rep
    cls["op_type"] = info["rot_type"]
    cls["op_axis"] = info["ev"]
    cls["sort_key"] = key


# ---------------------------------------------------------------------------
# Rule-based Mulliken labelling
# ---------------------------------------------------------------------------


def _class_index(classes: list[dict], kind: str) -> int | None:
    found = [i for i, cls in enumerate(classes) if cls["kind"] == kind]
    if len(found) > 1:
        raise ValueError(f"Class kind {kind} is not unique")
    return found[0] if found else None


def _class_with_angle(classes: list[dict], symbol: str, angle: int) -> int | None:
    """Index of the principal-axis class of the given symbol (C or S) holding the given angle."""
    for i, cls in enumerate(classes):
        if cls.get("along") and cls["kind"][0] == symbol and angle in cls.get("member_angle", {}).values():
            return i
    return None


def _labelling_context(classes: list[dict], crystal_system: str) -> dict:
    """Reference classes for the Mulliken rules; depends only on class kinds."""
    ctx: dict = {
        "cubic": crystal_system == "cubic",
        "inversion": _class_index(classes, "inversion"),
        "ab_ref": None,
        "sub_ref": None,
        "e_ref": None,
        "t_ref": None,
        "prime_ref": None,
        "pair_ref": None,
        "d2_axes": None,
    }
    if ctx["cubic"]:
        fourfold = _class_index(classes, "C4")
        if fourfold is None:
            fourfold = _class_index(classes, "S4")
        ctx["sub_ref"] = ctx["t_ref"] = fourfold  # None for T and Th
        ctx["pair_ref"] = _class_index(classes, "C3") if fourfold is None else None
        return ctx

    d2_axes = [_class_index(classes, f"C2({axis})") for axis in "zyx"]
    if all(index is not None for index in d2_axes):
        ctx["d2_axes"] = d2_axes
        return ctx

    proper_orders = [cls["order"] for cls in classes if cls.get("along") and cls["det"] == 1]
    n = max(proper_orders, default=1)
    s4 = _class_with_angle(classes, "S", 90)
    if n == 2 and s4 is not None and classes[s4]["kind"] == "S4":
        ctx["ab_ref"] = s4  # S4 and D2d: the principal operation is S4
    elif n % 2 == 0:
        ctx["ab_ref"] = _class_with_angle(classes, "C", 360 // n)
    sub_ref = _class_index(classes, "C2'")
    if sub_ref is None:
        sub_ref = _class_index(classes, "sigma_v")
    ctx["sub_ref"] = sub_ref
    if n == 6:
        ctx["e_ref"] = _class_with_angle(classes, "C", 60)
    sigma_h = _class_index(classes, "sigma_h")
    if sigma_h is not None and ctx["inversion"] is None and n % 2 == 1:
        ctx["prime_ref"] = sigma_h
    # Reference operation of the E_a/E_b convention: the generator C_n^+ of
    # the principal axis, or S4 where no proper generator of order > 2 exists.
    if n > 2:
        candidate = _class_with_angle(classes, "C", 360 // n)
    else:
        candidate = s4
    if candidate is not None and classes[candidate]["size"] == 1:
        ctx["pair_ref"] = candidate
    return ctx


def _sign(value: complex, what: str) -> int:
    if abs(value.imag) > 1e-6 or abs(value.real) < 0.25:
        raise ValueError(f"Character {value} cannot decide {what}")
    return 1 if value.real > 0 else -1


def _mulliken_label(chi: list[complex], dim: int, is_pair_member: bool, ctx: dict) -> str:
    """Mulliken symbol of one irrep from its characters on the reference classes.

    Rules (Mulliken 1955; Cotton; Altmann-Herzig):

    * ``A``/``B``: one-dimensional, symmetric/antisymmetric under the principal
      operation ``C_n`` (``S4`` in ``-4`` and ``-42m``); always ``A`` when the
      principal proper axis has odd order and in cubic groups.  ``222`` and
      ``mmm``: ``A`` is symmetric under all three twofold axes and ``B1``,
      ``B2``, ``B3`` are symmetric under ``C2(z)``, ``C2(y)``, ``C2(x)``.
    * ``E``: two-dimensional, or a member of a complex-conjugate pair of
      one-dimensional irreps; ``T``: three-dimensional.
    * Subscript 1/2 of ``A``/``B``: symmetric/antisymmetric under ``C2'`` or,
      in groups without perpendicular twofold axes, under ``sigma_v``
      (``sigma_v(xz)`` in ``mm2``).  Cubic ``A``/``T``: under ``C4``
      (``S4`` in ``-43m``).
    * ``E1``/``E2`` in groups with a sixfold proper axis: ``Re chi(C6) > 0``
      for ``E1``.
    * ``g``/``u`` under inversion; ``'``/``''`` under ``sigma_h`` when there
      is no inversion and the principal proper axis has odd order.
    * Pair members: ``_a`` has ``Im chi < 0`` on the reference operation
      (``C_n^+`` of the principal axis, ``S4`` in ``-4``, ``C3^+`` about [111]
      in ``23`` and ``m-3``), i.e. ``chi_a(C_n^+) = exp(-2 pi i m/n)``; this is
      the row of the function ``(x + i y)^m``.  ``_b`` is its conjugate.
    """
    sub = ""
    if dim == 3:
        letter = "T"
        if ctx["t_ref"] is not None:
            sub = "1" if _sign(chi[ctx["t_ref"]], "T1/T2") > 0 else "2"
    elif dim == 2 or is_pair_member:
        letter = "E"
        if ctx["e_ref"] is not None:
            sub = "1" if chi[ctx["e_ref"]].real > 0 else "2"
    elif ctx["d2_axes"] is not None:
        signs = [_sign(chi[index], "B1/B2/B3") for index in ctx["d2_axes"]]
        letter = "A" if all(s > 0 for s in signs) else "B"
        if letter == "B":
            if signs.count(1) != 1:
                raise ValueError("Unexpected characters for a D2-type B irrep")
            sub = str(signs.index(1) + 1)
    else:
        letter = "A"
        if ctx["ab_ref"] is not None and _sign(chi[ctx["ab_ref"]], "A/B") < 0:
            letter = "B"
        if ctx["sub_ref"] is not None:
            sub = "1" if _sign(chi[ctx["sub_ref"]], "subscript 1/2") > 0 else "2"
    prime = ""
    if ctx["prime_ref"] is not None:
        prime = "'" if chi[ctx["prime_ref"]].real > 0 else "''"
    marker = ""
    if is_pair_member:
        if ctx["pair_ref"] is None:
            raise ValueError("No reference operation for a complex-conjugate pair")
        imaginary = chi[ctx["pair_ref"]].imag
        if abs(imaginary) < 0.25:
            raise ValueError("Reference character of a complex-conjugate pair is real")
        marker = "_a" if imaginary < 0 else "_b"
    gu = ""
    if ctx["inversion"] is not None:
        gu = "g" if chi[ctx["inversion"]].real > 0 else "u"
    return letter + sub + prime + marker + gu


def _frobenius_schur(irrep: np.ndarray, rotations: np.ndarray) -> int:
    order = len(rotations)
    index = {tuple(rotations[i].flatten()): i for i in range(order)}
    total = sum(complex(np.trace(irrep[index[tuple((rotations[i] @ rotations[i]).flatten())]])) for i in range(order))
    return int(round((total / order).real))


def _label_irreps(
    irreps: list,
    classes: list[dict],
    rotations: np.ndarray,
    expected_labels: list[str],
    crystal_system: str,
    hm: str,
    real: bool,
) -> list[dict]:
    """Label irreps by the Mulliken rules and return them in the conventional row order.

    The label of each irrep is computed from its characters alone, so the
    result does not depend on the order in which spgrep returns the irreps.
    ``expected_labels`` fixes the row order and is checked against the
    computed labels as a completeness test.
    """
    ctx = _labelling_context(classes, crystal_system)
    rows = {}
    for irrep in irreps:
        chi = [complex(np.trace(irrep[cls["representative"]])) for cls in classes]
        for cls, value in zip(classes, chi):
            if any(abs(complex(np.trace(irrep[m])) - value) > 1e-6 for m in cls["members"]):
                raise ValueError(f"Character is not a class function for {hm}")
        dim = int(irrep.shape[1])
        if real:
            chi = [complex(value.real) for value in chi]
            label = _mulliken_label(chi, dim, False, ctx)
            row = {"label": label, "dimension": dim, "characters": [_format_real(value.real) for value in chi]}
        else:
            fs = _frobenius_schur(irrep, rotations)
            label = _mulliken_label(chi, dim, dim == 1 and fs == 0, ctx)
            row = {
                "label": label,
                "dimension": dim,
                "characters": _format_characters(chi),
                "frobenius_schur_indicator": fs,
            }
        if label in rows:
            raise ValueError(f"Mulliken label {label} assigned twice for {hm}")
        rows[label] = row
    if sorted(rows) != sorted(expected_labels):
        raise ValueError(f"Mulliken labels for {hm} are {sorted(rows)}, expected {sorted(expected_labels)}")
    return [rows[label] for label in expected_labels]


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


# Left superscript that renders the pair marker in formatted labels.
_PAIR_MEMBER_INDEX = {"a": "1", "b": "2"}
_PAIR_MARKER_RE = re.compile(r"_([ab])(?=[gu]?$)")


def _split_pair_marker(label: str) -> tuple[str, str]:
    """Split a Mulliken label into the label without pair marker and the marker.

    The marker (``_a`` or ``_b``) stands directly before a trailing ``g``/``u``
    or at the end: ``E_ag`` -> (``Eg``, ``a``), ``E'_b`` -> (``E'``, ``b``),
    ``E1_au`` -> (``E1u``, ``a``), ``A1g`` -> (``A1g``, ``""``).
    """
    match = _PAIR_MARKER_RE.search(label)
    if match is None:
        if "_" in label:
            raise ValueError(f"Unexpected pair marker in Mulliken label {label!r}")
        return label, ""
    return label[: match.start()] + label[match.end() :], match.group(1)


def _real_mulliken_labels(complex_labels: list[str]) -> list[str]:
    """Derive real Mulliken labels from complex ones by collapsing pairs.

    Complex pair markers (_a, _b) can appear before a trailing g/u suffix,
    e.g. E_ag → Eg, E'_a → E', E1_au → E1u.
    """
    result = []
    seen: set[str] = set()
    for label in complex_labels:
        base, _ = _split_pair_marker(label)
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


def _exact_rational(x: float) -> Fraction | None:
    """The integer or simple fraction (denominator 2, 3, 4 or 6) that ``x`` equals, if any."""
    rounded = round(x)
    if abs(x - rounded) < 1e-10:
        return Fraction(int(rounded))
    for denom in [2, 3, 4, 6]:
        numer = x * denom
        if abs(numer - round(numer)) < 1e-8:
            return Fraction(int(round(numer)), denom)
    return None


def _format_real(x: float) -> int | str:
    """Format a rational character value as int or fraction string.

    Raises ValueError for any other value: the tables hold exact values only,
    never a rounded float.
    """
    value = _exact_rational(x)
    if value is None:
        raise ValueError(f"Character value {x!r} is not a recognized exact rational")
    return int(value) if value.denominator == 1 else str(value)


_SQRT3_2 = math.sqrt(3) / 2
_SQRT2_2 = math.sqrt(2) / 2


def _format_irrational(x: float) -> str:
    """Format an exact character component: a rational, ±sqrt(3)/2 or ±sqrt(2)/2.

    Raises ValueError for any other value instead of emitting a float.
    """
    value = _exact_rational(x)
    if value is not None:
        return str(value)
    for val, rep in [(_SQRT3_2, "sqrt(3)/2"), (_SQRT2_2, "sqrt(2)/2")]:
        if abs(abs(x) - val) < 1e-10:
            return rep if x > 0 else f"-{rep}"
    raise ValueError(f"Character value {x!r} is not a recognized exact value")


# ---------------------------------------------------------------------------
# Mulliken label formatting
# ---------------------------------------------------------------------------


def _mulliken_latex(label: str) -> str:
    """Convert Mulliken label to LaTeX.

    The members of a complex-conjugate pair are told apart by a left
    superscript: ``E_a`` -> ``{}^{1}E``, ``E_b`` -> ``{}^{2}E``.
    """
    base, marker = _split_pair_marker(label)

    # Build LaTeX from the label structure
    result = ""
    i = 0
    subscript_parts = []
    superscript_parts = []

    # Extract the main symbol (A, B, E, T)
    main = base[0]
    result = (f"{{}}^{{{_PAIR_MEMBER_INDEX[marker]}}}" if marker else "") + main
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
    """Convert Mulliken label to Unicode.

    The members of a complex-conjugate pair are told apart by a left
    superscript: ``E_a`` -> ``¹E``, ``E_b`` -> ``²E``.
    """
    base, marker = _split_pair_marker(label)

    result = _sup(_PAIR_MEMBER_INDEX[marker]) if marker else ""
    i = 0
    while i < len(base):
        ch = base[i]
        if ch in "0123456789" and i > 0:
            result += _sub(ch)
            i += 1
        elif ch in "gu" and (i == len(base) - 1 or base[i + 1] == "'"):
            result += _PARITY_UNICODE[ch]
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

    classes = _classify_classes(rotations, op_infos, crystal_system)

    # Character tables.  spgrep supplies the irreps; every label is derived
    # from the characters by the Mulliken rules, never from spgrep's order.
    mulliken = _MULLIKEN_LABELS[hm]
    complex_table = _label_irreps(
        spgrep.get_crystallographic_pointgroup_irreps_from_symmetry(rotations, real=False),
        classes,
        rotations,
        mulliken,
        crystal_system,
        hm,
        real=False,
    )
    real_table = _label_irreps(
        spgrep.get_crystallographic_pointgroup_irreps_from_symmetry(rotations, real=True),
        classes,
        rotations,
        _real_mulliken_labels(mulliken),
        crystal_system,
        hm,
        real=True,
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
