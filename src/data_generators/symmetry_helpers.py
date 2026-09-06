"""Shared cctbx-derived symmetry helpers used by several generators.

These small helpers operate on cctbx space-group objects and rotation types but
do not import cctbx themselves, so they are cheap to share across the generator
modules without affecting the cctbx-before-numpy import ordering.
"""

from __future__ import annotations

from fractions import Fraction

# Map cctbx ``rot_mx_info.type()`` values to Hermann-Mauguin-style operation
# labels (e.g. -2 -> "m").
ROT_TYPE_LABELS = {
    1: "1",
    -1: "-1",
    2: "2",
    -2: "m",
    3: "3",
    -3: "-3",
    4: "4",
    -4: "-4",
    6: "6",
    -6: "-6",
}


def rot_type_str(r_type: int) -> str:
    """Return the HM-style label for a cctbx rotation type, or its string form."""
    return ROT_TYPE_LABELS.get(r_type, str(r_type))


def centering_offsets(sg) -> list[tuple[Fraction, Fraction, Fraction]]:
    """Return centring translations as exact vectors, keeping cctbx order.

    The zero vector ``(0, 0, 0)`` is always placed first.
    """
    offsets: list[tuple[Fraction, Fraction, Fraction]] = []
    seen = set()
    for tr in sg.ltr():
        den = tr.den()
        nx, ny, nz = tr.num()
        vec = (Fraction(nx, den) % 1, Fraction(ny, den) % 1, Fraction(nz, den) % 1)
        if vec not in seen:
            seen.add(vec)
            offsets.append(vec)
    zero = (Fraction(0), Fraction(0), Fraction(0))
    if zero in seen and offsets[0] != zero:
        offsets = [zero] + [vec for vec in offsets if vec != zero]
    return offsets
