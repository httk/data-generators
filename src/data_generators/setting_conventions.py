"""Conventional setting transformations and setting-consistent Wyckoff letters.

A non-reference setting of a space group is related to the reference setting by
a change of basis.  That change of basis is only defined up to an element of
the normalizer of the reference group, and normalizer elements can permute
Wyckoff letters within a Wyckoff set.  Which transformation is used therefore
decides which letter a position carries in the non-reference setting.

cctbx computes *a* change-of-basis operator algorithmically; it is always valid
but it is not always the transformation used by International Tables A (ITA).
This module fixes one documented choice per setting, and both the published
setting transforms and the published Wyckoff letters are derived from it, so
that letters are invariant under the published transform in every setting:

``identity``
    The reference setting itself.

``ita_axis_permutation``
    Orthorhombic settings (IT 16-74) named by an axis permutation
    (``ba-c``, ``cab``, ``-cba``, ``bca``, ``a-cb``): the pure signed axis
    permutation named by the setting code, with no origin shift.

``ita_origin_shift``
    Origin choice 1 of the 24 space-group types with two origin choices (the
    reference setting is origin choice 2): the pure translation that moves the
    origin to the inversion centre.  The vectors in
    ``ORIGIN_CHOICE_2_ORIGIN_IN_CHOICE_1`` are the positions of the
    origin-choice-2 origin in origin-choice-1 coordinates.  Each is determined
    only up to normalizer translations by the operations alone; the listed
    representative is the one for which the transported letters agree with
    the ITA tabulation of the origin-choice-1 setting (as transcribed in the
    spglib database, e.g. 4a of I4_1/amd, 2a of P4_2/nmc and 2a of Pn-3m at
    0,0,0).

``ita_origin_shift_and_axis_permutation``
    Orthorhombic origin-choice-1 settings in a permuted axis setting: the
    origin shift above followed by the axis permutation.

``cctbx``
    All remaining settings (monoclinic cell choices and unique axes,
    rhombohedral axes): the change-of-basis operator computed by cctbx.  ITA
    tabulates Wyckoff letters for monoclinic settings only for unique axis b
    and unique axis c, cell choice 1, where this choice agrees with ITA.  For
    the other monoclinic settings no tabulation exists and other software can
    differ (spglib differs in 16 of them).

Conventions: a transform is returned as ``(P, p)`` with

    x_setting = P * x_reference + p

which is the convention of the published ``affine_transformation`` of the
setting transforms.  All arithmetic is exact (``fractions.Fraction``).

Three Hall symbols of space group 68 (origin choice 1) carry two ITA setting
labels each (``68:1``/``68:1ba-c``, ``68:1cab``/``68:1-cba``,
``68:1bca``/``68:1a-cb``).  The operations are identical but the conventional
transformations, and with them the Wyckoff letters, differ between the two
labels.  The first label in cctbx iterator order is the primary one; the other
is available through the ``setting_code`` argument.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from fractions import Fraction

from cctbx import sgtbx

Matrix = list[list[Fraction]]
Vector = list[Fraction]

_IDENTITY: Matrix = [[Fraction(int(i == j)) for j in range(3)] for i in range(3)]
_ZERO: Vector = [Fraction(0), Fraction(0), Fraction(0)]

_ORTHORHOMBIC_PERMUTATIONS = ("abc", "ba-c", "cab", "-cba", "bca", "a-cb")

# Position of the origin of origin choice 2 (an inversion centre; the reference
# setting) expressed in the coordinates of origin choice 1, in the standard
# (abc) axes:  x_choice1 = x_choice2 + shift.
ORIGIN_CHOICE_2_ORIGIN_IN_CHOICE_1: dict[int, tuple[str, str, str]] = {
    48: ("-1/4", "-1/4", "-1/4"),
    50: ("1/4", "1/4", "0"),
    59: ("1/4", "1/4", "0"),
    68: ("0", "-1/4", "-1/4"),
    70: ("1/8", "1/8", "1/8"),
    85: ("-1/4", "1/4", "0"),
    86: ("1/4", "1/4", "1/4"),
    88: ("0", "1/4", "1/8"),
    125: ("1/4", "1/4", "0"),
    126: ("1/4", "1/4", "1/4"),
    129: ("-1/4", "1/4", "0"),
    130: ("-1/4", "1/4", "0"),
    133: ("-1/4", "1/4", "1/4"),
    134: ("1/4", "-1/4", "1/4"),
    137: ("1/4", "-1/4", "1/4"),
    138: ("1/4", "-1/4", "1/4"),
    141: ("0", "-1/4", "1/8"),
    142: ("0", "-1/4", "1/8"),
    201: ("1/4", "1/4", "1/4"),
    203: ("1/8", "1/8", "1/8"),
    222: ("1/4", "1/4", "1/4"),
    224: ("1/4", "1/4", "1/4"),
    227: ("1/8", "1/8", "1/8"),
    228: ("3/8", "3/8", "3/8"),
}

# Corrections of cctbx's Wyckoff-letter table for the reference setting against
# ITA (validated against the ITA transcription for the 230 standard settings).
_REFERENCE_LETTER_CORRECTIONS: dict[int, dict[str, str]] = {
    224: {"i": "j", "j": "i"},
}

# Generic rational point used to pick one representative per Wyckoff position.
_GENERIC_POINT = (Fraction(12345678, 10**8), Fraction(23456789, 10**8), Fraction(34567891, 10**8))


@dataclass(frozen=True)
class SettingTransform:
    """Conventional transform of a setting: ``x_setting = matrix * x_reference + vector``."""

    it_number: int
    setting_code: str
    convention: str
    matrix: tuple[tuple[Fraction, ...], ...]
    vector: tuple[Fraction, ...]


# ---------------------------------------------------------------------------
# Exact 3x3 helpers
# ---------------------------------------------------------------------------


def _mul(a: Matrix, b: Matrix) -> Matrix:
    return [[sum((a[i][k] * b[k][j] for k in range(3)), Fraction(0)) for j in range(3)] for i in range(3)]


def _apply(a: Matrix, v: Vector) -> Vector:
    return [sum((a[i][k] * v[k] for k in range(3)), Fraction(0)) for i in range(3)]


def _inverse(a: Matrix) -> Matrix:
    det = (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )
    if det == 0:
        raise ValueError("Singular matrix")
    return [
        [
            (a[(j + 1) % 3][(i + 1) % 3] * a[(j + 2) % 3][(i + 2) % 3]
             - a[(j + 1) % 3][(i + 2) % 3] * a[(j + 2) % 3][(i + 1) % 3]) / det
            for j in range(3)
        ]
        for i in range(3)
    ]  # fmt: skip


def _fraction(value) -> Fraction:
    return Fraction(int(value.numerator()), int(value.denominator()))


def _rt_mx_exact(op) -> tuple[Matrix, Vector]:
    r = op.r().as_rational()
    t = op.t().as_rational()
    return [[_fraction(r[3 * i + j]) for j in range(3)] for i in range(3)], [_fraction(t[i]) for i in range(3)]


def _operation_set(space_group) -> frozenset:
    """All operations of a cctbx space group, translations reduced modulo 1."""
    out = set()
    for op in space_group:
        rot, trans = _rt_mx_exact(op)
        out.add((tuple(v for row in rot for v in row), tuple(v % 1 for v in trans)))
    return frozenset(out)


def _conjugated_operation_set(operations, matrix: Matrix, vector: Vector) -> frozenset:
    """Operations T g T^-1 for T: x -> matrix x + vector."""
    inverse = _inverse(matrix)
    out = set()
    for rot_flat, trans in operations:
        rot = [list(rot_flat[0:3]), list(rot_flat[3:6]), list(rot_flat[6:9])]
        new_rot = _mul(_mul(matrix, rot), inverse)
        moved = _apply(matrix, list(trans))
        back = _apply(new_rot, vector)
        new_trans = [moved[i] + vector[i] - back[i] for i in range(3)]
        out.add((tuple(v for row in new_rot for v in row), tuple(v % 1 for v in new_trans)))
    return frozenset(out)


# ---------------------------------------------------------------------------
# Setting codes
# ---------------------------------------------------------------------------


def _normalize_hall(hall: str) -> str:
    """Accept a Hall key ('-p_2a_2a') or a Hall symbol ('-P 2a 2a')."""
    return " ".join(str(hall).replace("_", " ").split()).lower()


def _iterator_setting_code(symbol) -> str:
    extension = symbol.extension() or ""
    if extension == "\x00":
        extension = ""
    return extension + (symbol.qualifier() or "")


@functools.lru_cache(maxsize=None)
def _setting_codes_by_hall() -> dict[str, tuple[int, tuple[str, ...]]]:
    out: dict[str, tuple[int, tuple[str, ...]]] = {}
    for symbol in sgtbx.space_group_symbol_iterator():
        hall = _normalize_hall(symbol.hall())
        number, codes = out.get(hall, (int(symbol.number()), ()))
        out[hall] = (number, (*codes, _iterator_setting_code(symbol)))
    return out


def setting_codes(hall: str) -> tuple[str, ...]:
    """ITA setting codes (the part after ``n:``) of a tabulated Hall setting, primary first."""
    try:
        return _setting_codes_by_hall()[_normalize_hall(hall)][1]
    except KeyError as exc:
        raise KeyError(f"Not a tabulated Hall setting: {hall!r}") from exc


def _permutation_matrix(spec: str) -> Matrix:
    """Columns are the new basis vectors in the old basis, e.g. 'ba-c' -> a'=b, b'=a, c'=-c."""
    columns = []
    sign = 1
    for char in spec:
        if char == "-":
            sign = -1
            continue
        column = [0, 0, 0]
        column["abc".index(char)] = sign
        columns.append(column)
        sign = 1
    if len(columns) != 3:
        raise ValueError(f"Not an axis permutation: {spec!r}")
    return [[Fraction(columns[j][i]) for j in range(3)] for i in range(3)]


def _split_orthorhombic_code(code: str) -> tuple[str, str]:
    origin = code[0] if code[:1].isdigit() else ""
    permutation = code[len(origin) :] or "abc"
    if permutation not in _ORTHORHOMBIC_PERMUTATIONS:
        raise ValueError(f"Unexpected orthorhombic setting code {code!r}")
    return origin, permutation


# ---------------------------------------------------------------------------
# Conventional transform
# ---------------------------------------------------------------------------


def _cctbx_transform(sgi) -> tuple[Matrix, Vector]:
    return _rt_mx_exact(sgi.change_of_basis_op_to_reference_setting().c_inv())


def _rule_transform(it_number: int, code: str, sgi) -> tuple[str, Matrix, Vector]:
    if sgi.is_reference_setting():
        return "identity", _IDENTITY, _ZERO
    if 16 <= it_number <= 74:
        origin, permutation = _split_orthorhombic_code(code)
        shifted = origin == "1" and it_number in ORIGIN_CHOICE_2_ORIGIN_IN_CHOICE_1
        shift = [Fraction(v) for v in ORIGIN_CHOICE_2_ORIGIN_IN_CHOICE_1[it_number]] if shifted else _ZERO
        to_setting = _inverse(_permutation_matrix(permutation))
        if shifted and permutation != "abc":
            name = "ita_origin_shift_and_axis_permutation"
        elif shifted:
            name = "ita_origin_shift"
        else:
            name = "ita_axis_permutation"
        return name, to_setting, _apply(to_setting, shift)
    if code == "1" and it_number in ORIGIN_CHOICE_2_ORIGIN_IN_CHOICE_1:
        return "ita_origin_shift", _IDENTITY, [Fraction(v) for v in ORIGIN_CHOICE_2_ORIGIN_IN_CHOICE_1[it_number]]
    matrix, vector = _cctbx_transform(sgi)
    return "cctbx", matrix, vector


@functools.lru_cache(maxsize=None)
def _conventional_setting_transform(hall: str, setting_code: str | None) -> SettingTransform:
    it_number, codes = _setting_codes_by_hall()[hall]
    code = codes[0] if setting_code is None else setting_code
    if code not in codes:
        raise ValueError(f"Setting code {code!r} does not belong to Hall setting {hall!r} (has {codes})")
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall}")
    if len(codes) > 1 and sgi.is_reference_setting():
        raise ValueError(f"Reference setting {hall!r} unexpectedly has several setting labels")
    convention, matrix, vector = _rule_transform(it_number, code, sgi)
    vector = [v % 1 for v in vector]

    reference = sgtbx.space_group_info(number=it_number)
    expected = _operation_set(sgi.group())
    if _conjugated_operation_set(_operation_set(reference.group()), matrix, vector) != expected:
        raise ValueError(
            f"Conventional transform ({convention}) for {it_number}:{code} ({hall!r}) "
            "does not map the reference setting onto this setting"
        )
    return SettingTransform(
        it_number=it_number,
        setting_code=code,
        convention=convention,
        matrix=tuple(tuple(row) for row in matrix),
        vector=tuple(vector),
    )


def conventional_setting_transform(hall: str, setting_code: str | None = None) -> SettingTransform:
    """Conventional transform from the reference setting to the Hall setting.

    ``hall`` is a Hall key or Hall symbol.  ``setting_code`` selects one of the
    ITA labels of the Hall setting (see :func:`setting_codes`); the default is
    the primary label.  The result is verified: conjugating the reference
    group reproduces the operations of the Hall setting exactly.
    """
    return _conventional_setting_transform(_normalize_hall(hall), setting_code)


def conventional_cb_op_matrices(hall: str, setting_code: str | None = None):
    """Return ``(T, t, T_inv, t_inv)`` in the cctbx change-of-basis layout.

        x_ref  = T     @ x_hall + t
        x_hall = T_inv @ x_ref  + t_inv

    This has the same contract as ``baernighausen_hall._cb_op_matrices`` but
    uses the conventional transform instead of cctbx's operator.
    """
    transform = conventional_setting_transform(hall, setting_code)
    to_hall = [list(row) for row in transform.matrix]
    shift = list(transform.vector)
    to_reference = _inverse(to_hall)
    return to_reference, [-v for v in _apply(to_reference, shift)], to_hall, shift


# ---------------------------------------------------------------------------
# Wyckoff letters
# ---------------------------------------------------------------------------


def cctbx_wyckoff_letter(position) -> str:
    """cctbx Wyckoff letter with the 27th letter '@' written as 'α'."""
    letter = position.letter()
    return "α" if letter == "@" else letter


@functools.lru_cache(maxsize=None)
def _reference_context(it_number: int):
    sgi = sgtbx.space_group_info(number=it_number)
    return sgi, sgi.group(), sgi.wyckoff_table(), sgi.any_compatible_unit_cell(volume=500**3)


def reference_wyckoff_letter(it_number: int, point) -> str:
    """ITA Wyckoff letter of ``point`` (fractional, reference setting of ``it_number``)."""
    _sgi, group, table, unit_cell = _reference_context(it_number)
    site = sgtbx.site_symmetry(unit_cell, group, tuple(float(v % 1) for v in point))
    letter = cctbx_wyckoff_letter(table.mapping(site).position())
    return _REFERENCE_LETTER_CORRECTIONS.get(it_number, {}).get(letter, letter)


def wyckoff_letter_sort_key(letter: str) -> tuple[int, int]:
    """Alphabetical order with the 27th letter (α) last."""
    return (1, 0) if letter == "α" else (0, ord(letter))


@functools.lru_cache(maxsize=None)
def _wyckoff_letter_map(hall: str, setting_code: str | None) -> tuple[tuple[str, str], ...]:
    transform = _conventional_setting_transform(hall, setting_code)
    to_reference = _inverse([list(row) for row in transform.matrix])
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall}")
    table = sgi.wyckoff_table()
    reference_table = _reference_context(transform.it_number)[2]
    reference_multiplicity = {}
    for index in range(reference_table.size()):
        position = reference_table.position(index)
        letter = cctbx_wyckoff_letter(position)
        letter = _REFERENCE_LETTER_CORRECTIONS.get(transform.it_number, {}).get(letter, letter)
        reference_multiplicity[letter] = position.multiplicity()
    # Multiplicities are counted per conventional cell; cells of different
    # volume (rhombohedral vs hexagonal axes) scale them by a common factor.
    cell_ratio = Fraction(sgi.group().order_z(), _reference_context(transform.it_number)[1].order_z())

    pairs = []
    for index in range(table.size()):
        position = table.position(index)
        rot, trans = _rt_mx_exact(position.special_op())
        point = [a + b for a, b in zip(_apply(rot, list(_GENERIC_POINT)), trans)]
        in_reference = _apply(to_reference, [a - b for a, b in zip(point, transform.vector)])
        letter = reference_wyckoff_letter(transform.it_number, in_reference)
        if reference_multiplicity[letter] * cell_ratio != position.multiplicity():
            raise ValueError(
                f"Wyckoff transport changes multiplicity in {hall!r}: {cctbx_wyckoff_letter(position)} -> {letter}"
            )
        pairs.append((cctbx_wyckoff_letter(position), letter))
    if len({b for _a, b in pairs}) != len(pairs) or len(pairs) != reference_table.size():
        raise ValueError(f"Wyckoff transport is not a bijection in {hall!r}: {pairs}")
    return tuple(pairs)


def wyckoff_letter_map(hall: str, setting_code: str | None = None) -> dict[str, str]:
    """Map the letters of cctbx's Wyckoff table of a Hall setting to the conventional letters.

    The conventional letter of a position is the ITA letter, in the reference
    setting, of its image under the inverse of
    :func:`conventional_setting_transform`.  For most settings the map is the
    identity.
    """
    return dict(_wyckoff_letter_map(_normalize_hall(hall), setting_code))
