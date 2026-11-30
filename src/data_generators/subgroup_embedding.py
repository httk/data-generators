"""Explicit subgroups of space groups: enumeration, classification and embedding.

This module constructs subgroups of a space group ``G`` explicitly and relates
them to the standard setting of their space-group type.  It is shared by the
maximal-subgroup relation generator, the Bärnighausen engine and the
isomorphic-subgroup generators, so that none of them has to *search* for a
subgroup that can be *constructed*.

Conventions
-----------
* All public objects are expressed in the coordinates of the setting in which
  the parent group ``G`` was given (normally its standard setting).  The
  primitive basis is an internal device of the enumeration only.
* An :class:`ExplicitSubgroup` is a pair ``(lattice, operations)``.  ``lattice``
  is the canonical row-Hermite basis of the full translation lattice of the
  subgroup (rows are basis vectors).  ``operations`` holds one ``(R, t)`` per
  point-group element with ``t`` reduced modulo that lattice.  Two explicit
  subgroups are the same group exactly when they compare equal.
* A setting transformation ``(P, p)`` follows the project convention
  ``x_G = P x_H + p``: the columns of ``P`` are the basis vectors of the
  standard setting of ``H`` expressed in the basis of ``G`` and ``p`` is the
  origin of ``H`` in the coordinates of ``G``.  The explicit subgroup is then
  ``(P, p) H_std (P, p)^-1``.
* Arithmetic is exact (``int`` / ``fractions.Fraction``) throughout.

Space-group types are distinguished up to orientation-preserving affine
equivalence, so the two members of an enantiomorphic pair are different types
and every returned ``P`` has a positive determinant.

What is enumerated
------------------
* translationengleiche subgroups: point-group subgroups lifted by preimage;
* klassengleiche subgroups: for a sublattice ``T'`` that is invariant under the
  point group, all complements of ``T/T'`` in ``G/T'`` (every choice of
  translation cosets that closes to a group with the full point group).

Hermann's theorem makes these two families exhaustive for maximal subgroups.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import lcm

from cctbx import sgtbx

from data_generators.integer_lattice import rational_lattice_basis, reduce_mod_lattice

#: Indices at which maximal klassengleiche subgroups are enumerated by default.
MAXIMAL_K_INDICES = (2, 3, 4, 5, 7, 9)

_I9 = (1, 0, 0, 0, 1, 0, 0, 0, 1)
_ZERO3 = (Fraction(0), Fraction(0), Fraction(0))


class SubgroupClassificationError(RuntimeError):
    """An explicitly constructed subgroup could not be assigned a space-group type."""


# ---------------------------------------------------------------------------
# Exact 3x3 helpers.  Matrices are nested tuples (rows); "flat" matrices are
# row-major 9-tuples of ints and are used for rotation parts.
# ---------------------------------------------------------------------------


def _mat(rows):
    return tuple(tuple(Fraction(v) for v in row) for row in rows)


def _unflat(flat):
    return (tuple(flat[0:3]), tuple(flat[3:6]), tuple(flat[6:9]))


def _flat_int(rows):
    out = []
    for row in rows:
        for value in row:
            value = Fraction(value)
            if value.denominator != 1:
                raise ValueError("rotation part is not integral in this basis")
            out.append(int(value))
    return tuple(out)


def _mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _mv(a, v):
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))


def _det(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _inv(m):
    det = Fraction(_det(m))
    if det == 0:
        raise ValueError("singular matrix")
    cof = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ]
    return tuple(tuple(Fraction(value) / det for value in row) for row in cof)


def _transpose(m):
    return tuple(tuple(m[j][i] for j in range(3)) for i in range(3))


_IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def _rt_exact(op):
    """Return ``(R, t)`` of a cctbx ``rt_mx`` as exact nested tuples."""
    r = op.r()
    t = op.t()
    rot = tuple(tuple(Fraction(r.num()[3 * i + j], r.den()) for j in range(3)) for i in range(3))
    return rot, tuple(Fraction(v, t.den()) for v in t.num())


def _centring_vectors(group):
    return [tuple(Fraction(v, ltr.den()) for v in ltr.num()) for ltr in group.ltr()]


# ---------------------------------------------------------------------------
# Explicit subgroups
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExplicitSubgroup:
    """A space group given by its translation lattice and coset representatives.

    Attributes
    ----------
    lattice:
        Canonical row-Hermite basis of the translation lattice; rows are basis
        vectors in the coordinates of the parent setting.
    operations:
        ``frozenset`` of ``(R, t)`` with ``R`` a row-major 9-tuple of integers
        and ``t`` a 3-tuple of ``Fraction`` reduced modulo ``lattice``.  There
        is exactly one entry per point-group element.
    """

    lattice: tuple
    operations: frozenset

    @property
    def point_group_order(self) -> int:
        return len(self.operations)

    def sorted_operations(self) -> list:
        """Operations in a deterministic order."""
        return sorted(self.operations)

    def sort_key(self) -> tuple:
        """Deterministic total-order key."""
        return (self.lattice, tuple(self.sorted_operations()))

    def translations_by_rotation(self) -> dict:
        return dict(self.operations)


def make_subgroup(lattice_generators, operations) -> ExplicitSubgroup:
    """Canonicalise ``(lattice generators, operations)`` into an :class:`ExplicitSubgroup`.

    ``lattice_generators`` is any generating set of the translation lattice
    (rational 3-vectors).  ``operations`` is an iterable of ``(R, t)`` with
    ``R`` either a nested 3x3 or a flat 9-sequence of integers.  Operations
    that agree modulo the lattice are merged; two different translations for
    the same rotation raise ``ValueError`` (the set would not be a group with
    that lattice).
    """
    lattice = rational_lattice_basis([tuple(Fraction(v) for v in row) for row in lattice_generators])
    by_rotation: dict = {}
    for rotation, translation in operations:
        flat = _flat_int(rotation) if len(rotation) == 3 else tuple(int(v) for v in rotation)
        reduced = tuple(reduce_mod_lattice([Fraction(v) for v in translation], lattice))
        previous = by_rotation.setdefault(flat, reduced)
        if previous != reduced:
            raise ValueError("two operations with the same rotation differ by a non-lattice translation")
    return ExplicitSubgroup(lattice=lattice, operations=frozenset(by_rotation.items()))


def lattice_index(lattice, sublattice) -> int:
    """Index of ``sublattice`` in ``lattice`` (both row bases); raises if it is not a sublattice."""
    coords = _mul(_mat(sublattice), _inv(_mat(lattice)))
    if any(Fraction(v).denominator != 1 for row in coords for v in row):
        raise ValueError("not a sublattice")
    return abs(int(_det(coords)))


def is_sublattice(lattice, sublattice) -> bool:
    coords = _mul(_mat(sublattice), _inv(_mat(lattice)))
    return all(Fraction(v).denominator == 1 for row in coords for v in row)


def is_subgroup(group: ExplicitSubgroup, candidate: ExplicitSubgroup) -> bool:
    """Exact test that ``candidate`` is a subgroup of ``group`` (infinite groups, not coset lists)."""
    if not is_sublattice(group.lattice, candidate.lattice):
        return False
    translations = group.translations_by_rotation()
    for rotation, translation in candidate.operations:
        reference = translations.get(rotation)
        if reference is None:
            return False
        if tuple(reduce_mod_lattice(list(translation), group.lattice)) != reference:
            return False
    return True


def subgroup_index(group: ExplicitSubgroup, subgroup: ExplicitSubgroup) -> int:
    """Index of ``subgroup`` in ``group``."""
    point_index, remainder = divmod(group.point_group_order, subgroup.point_group_order)
    if remainder:
        raise ValueError("point-group orders are incompatible")
    return point_index * lattice_index(group.lattice, subgroup.lattice)


def subgroup_kind(group: ExplicitSubgroup, subgroup: ExplicitSubgroup) -> str:
    """``'t'`` (same translations), ``'k'`` (same point group) or ``'general'``."""
    if subgroup.lattice == group.lattice:
        return "t"
    if subgroup.point_group_order == group.point_group_order:
        return "k"
    return "general"


def conjugate_subgroup(subgroup: ExplicitSubgroup, matrix, vector) -> ExplicitSubgroup:
    """Return ``(W, w) H (W, w)^-1`` for the affine map ``x -> W x + w``."""
    w_mat = _mat(matrix)
    w_vec = tuple(Fraction(v) for v in vector)
    return _conjugate_prepared(subgroup, w_mat, _inv(w_mat), w_vec, {})


def _conjugate_prepared(subgroup, w_mat, w_inv, w_vec, rotation_cache):
    operations = []
    for rotation, translation in subgroup.operations:
        image = rotation_cache.get(rotation)
        if image is None:
            image = _flat_int(_mul(_mul(w_mat, _unflat(rotation)), w_inv))
            rotation_cache[rotation] = image
        moved = _mv(w_mat, translation)
        back = _mv(_unflat(image), w_vec)
        operations.append((image, tuple(moved[i] + w_vec[i] - back[i] for i in range(3))))
    lattice = [_mv(w_mat, row) for row in subgroup.lattice]
    return make_subgroup(lattice, operations)


def conjugation_orbits(subgroups, generators, *, closed: bool = True) -> list[int]:
    """Partition ``subgroups`` into orbits under conjugation by ``generators``.

    Parameters
    ----------
    subgroups:
        Sequence of distinct :class:`ExplicitSubgroup`.
    generators:
        Iterable of affine maps ``(W, w)``.  The orbits are those of the group
        they generate (only the forward action is applied; on a finite set
        closed under the action this already yields the group orbits).
    closed:
        When true (default), a conjugate that is not in ``subgroups`` raises
        ``ValueError``.  When false such images are ignored.

    Returns
    -------
    list[int]
        Orbit label per subgroup; labels are 0, 1, ... in order of first
        appearance in ``subgroups``.
    """
    subgroups = list(subgroups)
    position = {subgroup: index for index, subgroup in enumerate(subgroups)}
    prepared: list = []
    for matrix, vector in generators:
        w_mat = _mat(matrix)
        prepared.append((w_mat, _inv(w_mat), tuple(Fraction(v) for v in vector), {}))
    labels = [-1] * len(subgroups)
    count = 0
    for start, subgroup in enumerate(subgroups):
        if labels[start] >= 0:
            continue
        labels[start] = count
        stack = [subgroup]
        while stack:
            current = stack.pop()
            for w_mat, w_inv, w_vec, cache in prepared:
                image = _conjugate_prepared(current, w_mat, w_inv, w_vec, cache)
                target = position.get(image)
                if target is None:
                    if closed:
                        raise ValueError("conjugation leaves the given set of subgroups")
                    continue
                if labels[target] < 0:
                    labels[target] = count
                    stack.append(image)
        count += 1
    return labels


# ---------------------------------------------------------------------------
# Finite point-group machinery in the primitive basis (cached per point group)
# ---------------------------------------------------------------------------


def _flat_mul(a, b):
    return (
        a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
        a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
        a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
        a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
        a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
        a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
        a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
        a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
        a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
    )


def _flat_mv(a, v):
    return (
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    )


def _flat_det(a):
    return a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6])


def _flat_adj(a):
    return (
        a[4] * a[8] - a[5] * a[7],
        a[2] * a[7] - a[1] * a[8],
        a[1] * a[5] - a[2] * a[4],
        a[5] * a[6] - a[3] * a[8],
        a[0] * a[8] - a[2] * a[6],
        a[2] * a[3] - a[0] * a[5],
        a[3] * a[7] - a[4] * a[6],
        a[1] * a[6] - a[0] * a[7],
        a[0] * a[4] - a[1] * a[3],
    )


def _flat_inv_unimodular(a):
    det = _flat_det(a)
    if det not in (1, -1):
        raise ValueError(f"matrix is not unimodular: det={det}")
    return tuple(det * value for value in _flat_adj(a))


def _rotation_closure(generators, mul):
    """Subgroup of a finite matrix group generated by ``generators``."""
    elements = {_I9}
    frontier = [_I9]
    generators = list(generators)
    while frontier:
        current = frontier.pop()
        for generator in generators:
            product = mul[(current, generator)]
            if product not in elements:
                elements.add(product)
                frontier.append(product)
    return frozenset(elements)


@lru_cache(maxsize=None)
def _point_group_tables(rotations):
    """Multiplication table, all subgroups, maximal subgroups and generators of a point group."""
    rotation_set = set(rotations)
    mul = {}
    for a in rotations:
        for b in rotations:
            product = _flat_mul(a, b)
            if product not in rotation_set:
                raise RuntimeError("rotation product left the point group")
            mul[(a, b)] = product

    full = frozenset(rotations)
    seen = {frozenset([_I9])}
    queue = [frozenset([_I9])]
    while queue:
        current = queue.pop()
        for rotation in rotations:
            if rotation in current:
                continue
            bigger = _rotation_closure(set(current) | {rotation}, mul)
            if bigger not in seen:
                seen.add(bigger)
                queue.append(bigger)
    proper = [subgroup for subgroup in seen if subgroup != full]
    maximal = [h for h in proper if not any(h < k for k in proper)]
    maximal.sort(key=lambda h: (len(h), sorted(h)))

    generators = []
    current = frozenset([_I9])
    while current != full:
        best = None
        for rotation in rotations:
            if rotation in current:
                continue
            candidate = _rotation_closure(set(current) | {rotation}, mul)
            if best is None or len(candidate) > len(best[1]):
                best = (rotation, candidate)
        assert best is not None
        generators.append(best[0])
        current = best[1]
    all_subgroups = sorted(seen, key=lambda h: (len(h), sorted(h)))
    return mul, tuple(all_subgroups), tuple(maximal), tuple(generators)


def _hnf_matrices(index):
    """All column-Hermite forms of determinant ``index``: one per sublattice of Z^3 of that index."""
    out = []
    for a in range(1, index + 1):
        if index % a:
            continue
        rest = index // a
        for d in range(1, rest + 1):
            if rest % d:
                continue
            f = rest // d
            for b in range(a):
                for c in range(a):
                    for e in range(d):
                        out.append((a, b, c, 0, d, e, 0, 0, f))
    return out


def _is_invariant_hnf(h, rotations):
    det = _flat_det(h)
    adj = _flat_adj(h)
    for rotation in rotations:
        numerators = _flat_mul(_flat_mul(adj, rotation), h)
        if any(value % det for value in numerators):
            return False
    return True


def _hnf_subset(inner, outer):
    """True iff the lattice of ``inner`` is contained in that of ``outer``."""
    det = _flat_det(outer)
    numerators = _flat_mul(_flat_adj(outer), inner)
    return not any(value % det for value in numerators)


@lru_cache(maxsize=None)
def _invariant_hnfs(rotations, index):
    return tuple(h for h in _hnf_matrices(index) if _is_invariant_hnf(h, rotations))


@lru_cache(maxsize=None)
def _maximal_invariant_hnfs(rotations, indices):
    invariant = [h for index in indices for h in _invariant_hnfs(rotations, index)]
    maximal = []
    for h in invariant:
        det = _flat_det(h)
        if not any(1 < _flat_det(k) < det and _hnf_subset(h, k) for k in invariant):
            maximal.append(h)
    return tuple(maximal)


# ---------------------------------------------------------------------------
# Parent group
# ---------------------------------------------------------------------------


class ParentGroup:
    """A space group ``G`` prepared for explicit subgroup enumeration.

    Parameters
    ----------
    space_group_info:
        ``cctbx.sgtbx.space_group_info`` of ``G`` in any setting.  All explicit
        subgroups returned for this parent are expressed in that setting.

    Attributes
    ----------
    as_subgroup:
        ``G`` itself as an :class:`ExplicitSubgroup`.
    primitive_basis:
        3x3 matrix whose columns are the primitive basis vectors used
        internally, in setting coordinates.
    """

    def __init__(self, space_group_info: sgtbx.space_group_info):
        self.info = space_group_info
        self.group = space_group_info.group()
        z2p = self.group.z2p_op()
        to_prim, shift = _rt_exact(z2p.c())
        if any(shift):
            raise RuntimeError("cctbx z2p operator has an unexpected origin shift")
        self._to_primitive = to_prim
        self.primitive_basis = _inv(to_prim)

        primitive_group = self.group.change_basis(z2p)
        if primitive_group.n_ltr() != 1:
            raise RuntimeError("primitive setting still has centring translations")
        ops = []
        denominators = [1]
        for op in primitive_group:
            rotation, translation = _rt_exact(op)
            ops.append((_flat_int(rotation), translation))
            denominators.extend(value.denominator for value in translation)
        #: common denominator of the primitive translation parts
        self._den = lcm(*denominators)
        self._prim_ops = tuple(
            sorted((rotation, tuple(int(value * self._den) for value in translation)) for rotation, translation in ops)
        )
        self._rotations = tuple(sorted({rotation for rotation, _ in self._prim_ops}))
        if len(self._rotations) != len(self._prim_ops):
            raise RuntimeError("primitive operations are not unique per rotation")
        self.as_subgroup = self._from_primitive(_I9, self._prim_ops)

    @classmethod
    def from_it_number(cls, number: int) -> "ParentGroup":
        """Parent in the cctbx reference setting (the project's standard setting)."""
        return cls(sgtbx.space_group_info(number=int(number)))

    @property
    def point_group_order(self) -> int:
        return len(self._rotations)

    # -- coordinate conversion -------------------------------------------------

    def _from_primitive(self, hnf, operations) -> ExplicitSubgroup:
        """Explicit subgroup from a primitive-basis HNF and integer-numerator operations."""
        basis = self.primitive_basis
        to_prim = self._to_primitive
        lattice_columns = _mul(basis, _unflat(hnf))
        converted = []
        for rotation, numerators in operations:
            rot = _mul(_mul(basis, _unflat(rotation)), to_prim)
            translation = _mv(basis, tuple(Fraction(value, self._den) for value in numerators))
            converted.append((rot, translation))
        return make_subgroup(_transpose(lattice_columns), converted)

    def conjugation_generators(self) -> list:
        """Generators of ``G`` as affine maps: coset representatives plus lattice basis translations."""
        generators = [
            (_unflat(rotation), translation) for rotation, translation in self.as_subgroup.sorted_operations()
        ]
        generators.extend((_IDENTITY, tuple(row)) for row in self.as_subgroup.lattice)
        return generators

    # -- enumeration -------------------------------------------------------------

    def invariant_sublattices(self, index: int) -> list:
        """Sublattices of index ``index`` of the translation lattice that are invariant under the point group.

        Returned as opaque handles (primitive-basis Hermite forms) to pass to
        :meth:`klassengleiche_subgroups`; use :meth:`sublattice_basis` for the
        basis vectors in setting coordinates.
        """
        return list(_invariant_hnfs(self._rotations, int(index)))

    def maximal_invariant_sublattices(self, indices=MAXIMAL_K_INDICES) -> list:
        """Invariant sublattices with an index in ``indices`` that have no invariant lattice in between."""
        return list(_maximal_invariant_hnfs(self._rotations, tuple(int(i) for i in indices)))

    def sublattice_basis(self, sublattice) -> tuple:
        """Canonical row basis, in setting coordinates, of a sublattice handle."""
        return rational_lattice_basis(_transpose(_mul(self.primitive_basis, _unflat(sublattice))))

    @staticmethod
    def sublattice_index(sublattice) -> int:
        return int(_flat_det(sublattice))

    def translationengleiche_subgroups(self, *, maximal_only: bool = True) -> list[ExplicitSubgroup]:
        """Proper t-subgroups: one per (maximal) proper subgroup of the point group."""
        _mul_table, all_subgroups, maximal, _generators = _point_group_tables(self._rotations)
        chosen = maximal if maximal_only else [h for h in all_subgroups if len(h) != len(self._rotations)]
        out = []
        for point_subgroup in chosen:
            operations = [
                (rotation, numerators) for rotation, numerators in self._prim_ops if rotation in point_subgroup
            ]
            out.append(self._from_primitive(_I9, operations))
        return out

    def klassengleiche_subgroups(self, sublattice) -> list[ExplicitSubgroup]:
        """All subgroups with translation lattice ``sublattice`` and the full point group of ``G``.

        ``sublattice`` is a handle from :meth:`invariant_sublattices`.  The
        result lists every complement of ``T/T'`` in ``G/T'``, i.e. every choice
        of translation cosets that closes to a group; it may be empty.
        """
        hnf = tuple(int(v) for v in sublattice)
        complements = self._complements(hnf)
        return [self._from_primitive(hnf, complement) for complement in complements]

    def klassengleiche_is_maximal(self, subgroup: ExplicitSubgroup) -> bool:
        """Whether a subgroup with the full point group of ``G`` is a maximal subgroup of ``G``.

        A subgroup ``H`` with the point group of ``G`` is maximal exactly when it
        is proper and no lattice that is invariant under the point group lies
        strictly between the translation lattices ``T(H)`` and ``T(G)``: for
        such a lattice ``L`` the group generated by ``H`` and ``L`` is a proper
        intermediate subgroup with translation lattice ``L``, and every
        intermediate subgroup has the full point group and an invariant
        translation lattice.  The test therefore depends on the lattice only,
        not on the index: a subgroup of index 4 or 9 can be maximal or not.
        ``G`` itself (index 1) is not a maximal subgroup.
        """
        if subgroup.point_group_order != self.point_group_order:
            raise ValueError("not a klassengleiche subgroup: the point group is not the full point group")
        index = lattice_index(self.as_subgroup.lattice, subgroup.lattice)
        if index == 1:
            return False
        for divisor in range(2, index):
            if index % divisor:
                continue
            for handle in self.invariant_sublattices(divisor):
                if is_sublattice(self.sublattice_basis(handle), subgroup.lattice):
                    return False
        return True

    def maximal_subgroups(self, k_indices=MAXIMAL_K_INDICES) -> list[ExplicitSubgroup]:
        """All maximal subgroups: maximal t-subgroups and maximal k-subgroups of index in ``k_indices``."""
        out = self.translationengleiche_subgroups(maximal_only=True)
        for sublattice in self.maximal_invariant_sublattices(k_indices):
            out.extend(self.klassengleiche_subgroups(sublattice))
        if len(set(out)) != len(out):
            raise RuntimeError("duplicate explicit subgroups in maximal-subgroup enumeration")
        return out

    # -- complement search in G/T' ---------------------------------------------------

    def _complements(self, hnf):
        den = self._den
        u00, u01, u02 = den * hnf[0], den * hnf[1], den * hnf[2]
        u11, u12 = den * hnf[4], den * hnf[5]
        u22 = den * hnf[8]

        def reduce(x0, x1, x2):
            q = x2 // u22
            x0 -= q * u02
            x1 -= q * u12
            x2 -= q * u22
            q = x1 // u11
            x0 -= q * u01
            x1 -= q * u11
            x0 -= (x0 // u00) * u00
            return (x0, x1, x2)

        mul_rot, _all, _maximal, rot_generators = _point_group_tables(self._rotations)

        def mul(e1, e2):
            r1, t1 = e1
            r2, t2 = e2
            moved = _flat_mv(r1, t2)
            return (mul_rot[(r1, r2)], reduce(moved[0] + t1[0], moved[1] + t1[1], moved[2] + t1[2]))

        # Lifts of each generator rotation: the reference operation times T/T'.
        cosets = [
            reduce(i * den, j * den, k * den) for i in range(hnf[0]) for j in range(hnf[4]) for k in range(hnf[8])
        ]
        if len(set(cosets)) != _flat_det(hnf):
            raise RuntimeError("translation coset enumeration is inconsistent")
        reference = dict(self._prim_ops)
        domains = []
        for rotation in rot_generators:
            base = reference[rotation]
            domains.append(
                [(rotation, reduce(base[0] + c[0], base[1] + c[1], base[2] + c[2])) for c in sorted(set(cosets))]
            )

        order = len(self._rotations)
        identity = (_I9, (0, 0, 0))
        found = {}
        for choice in itertools.product(*domains):
            elements = {identity}
            frontier = [identity]
            ok = True
            while frontier and ok:
                current = frontier.pop()
                for generator in choice:
                    product = mul(current, generator)
                    if product not in elements:
                        if len(elements) == order:
                            ok = False
                            break
                        elements.add(product)
                        frontier.append(product)
            if not ok or len(elements) != order:
                continue
            key = frozenset(elements)
            if key not in found:
                found[key] = sorted(elements)
        return [found[key] for key in sorted(found, key=sorted)]


# ---------------------------------------------------------------------------
# Standard-setting data per space-group type
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def standard_group(it_number: int) -> ExplicitSubgroup:
    """The standard (cctbx reference) setting of a space-group type as an explicit group."""
    group = sgtbx.space_group_info(number=int(it_number)).group()
    lattice = [(1, 0, 0), (0, 1, 0), (0, 0, 1)] + _centring_vectors(group)
    return make_subgroup(lattice, [_rt_exact(op) for op in group])


def _symmorphic_group(rotations, centring):
    group = sgtbx.space_group()
    for rotation in rotations:
        group.expand_smx(sgtbx.rt_mx(sgtbx.rot_mx(list(rotation), 1), sgtbx.tr_vec((0, 0, 0), 12)))
    for vector in centring:
        scaled = [Fraction(v) * 12 for v in vector]
        if any(v.denominator != 1 for v in scaled):
            raise ValueError("centring vector is not representable with denominator 12")
        group.expand_ltr(sgtbx.tr_vec(tuple(int(v) for v in scaled), 12))
    return group


def _symmorphic_type(rotations, centring):
    """IT number of the symmorphic group and the linear part of its change of basis to the reference setting."""
    info = sgtbx.space_group_info(group=_symmorphic_group(rotations, centring))
    space_group_type = info.type()
    linear, _shift = _rt_exact(space_group_type.cb_op().c())
    return int(space_group_type.number()), linear


@lru_cache(maxsize=None)
def _standard_symmorphic(it_number):
    group = sgtbx.space_group_info(number=int(it_number)).group()
    rotations = sorted({_flat_int(_rt_exact(op)[0]) for op in group})
    centring = [v for v in _centring_vectors(group) if any(v)]
    return _symmorphic_type(tuple(rotations), centring)


@lru_cache(maxsize=None)
def _arithmetic_class_members():
    """Map: IT number of a symmorphic type -> IT numbers of all types in its arithmetic class."""
    members: dict = {}
    for number in range(1, 231):
        members.setdefault(_standard_symmorphic(number)[0], []).append(number)
    return {key: tuple(value) for key, value in members.items()}


@lru_cache(maxsize=None)
def _lattice_normalizer_cosets(symmorphic_number):
    """Linear maps that normalise a symmorphic group, as right-coset representatives modulo its point group.

    Candidates are the unimodular matrices with entries in {-1, 0, 1} in the
    conventional basis of the symmorphic reference setting.  For the finite
    normalizers (orthorhombic and higher) this is every element.  For
    monoclinic and triclinic groups, whose normalizers are infinite, it
    contains a representative of every class modulo 2, which is what is
    needed to move glide and screw vectors into the standard position.

    Returns ``(proper, improper)``: for each coset the smallest representative
    with determinant +1 and the smallest with determinant -1 (``None`` when the
    coset has no such element).
    """
    group = sgtbx.space_group_info(number=int(symmorphic_number)).group()
    rotations = sorted({_flat_int(_rt_exact(op)[0]) for op in group})
    rotation_set = set(rotations)
    centring = [v for v in _centring_vectors(group) if any(v)]
    lattice = rational_lattice_basis([(1, 0, 0), (0, 1, 0), (0, 0, 1)] + centring)
    _mul_table, _all, _maximal, generators = _point_group_tables(tuple(rotations))

    normalizer = []
    for entries in itertools.product((-1, 0, 1), repeat=9):
        det = _flat_det(entries)
        if det not in (1, -1):
            continue
        inverse = tuple(det * value for value in _flat_adj(entries))
        if any(_flat_mul(_flat_mul(entries, rotation), inverse) not in rotation_set for rotation in generators):
            continue
        if any(any(reduce_mod_lattice(list(_flat_mv(entries, vector)), lattice)) for vector in centring):
            continue
        normalizer.append(entries)

    remaining = set(normalizer)
    proper = []
    improper = []
    for entries in sorted(normalizer, key=lambda k: (sum(abs(v) for v in k), [-v for v in k])):
        if entries not in remaining:
            continue
        coset = {_flat_mul(entries, rotation) for rotation in rotations}
        remaining -= coset
        ordered = sorted(coset, key=lambda k: (k != _I9, sum(abs(v) for v in k), [-v for v in k]))
        proper.append(next((k for k in ordered if _flat_det(k) == 1), None))
        improper.append(next((k for k in ordered if _flat_det(k) == -1), None))
    return tuple(proper), tuple(improper)


# ---------------------------------------------------------------------------
# Classification and embedding
# ---------------------------------------------------------------------------


def _solve_congruences(rows, targets):
    """Solve ``rows @ y = targets (mod 1)`` for rational ``y``; return ``None`` if unsolvable.

    ``rows`` are integer 3-vectors.  Integer row operations preserve the
    solution set, so the system is brought to echelon form together with its
    right-hand side; all-zero rows then require an integral right-hand side.
    """
    work = [[int(a), int(b), int(c), Fraction(t)] for (a, b, c), t in zip(rows, targets)]
    pivots = []
    start = 0
    for column in range(3):
        while True:
            active = [i for i in range(start, len(work)) if work[i][column]]
            if len(active) <= 1:
                break
            pivot = min(active, key=lambda i: abs(work[i][column]))
            lead = work[pivot]
            for i in active:
                if i == pivot:
                    continue
                factor = work[i][column] // lead[column]
                if factor:
                    row = work[i]
                    row[0] -= factor * lead[0]
                    row[1] -= factor * lead[1]
                    row[2] -= factor * lead[2]
                    row[3] -= factor * lead[3]
        active = [i for i in range(start, len(work)) if work[i][column]]
        if active:
            work[start], work[active[0]] = work[active[0]], work[start]
            pivots.append((start, column))
            start += 1
    for row in work[start:]:
        if row[3].denominator != 1:
            return None
    solution = [Fraction(0)] * 3
    for row_index, column in reversed(pivots):
        row = work[row_index]
        rest = sum(row[k] * solution[k] for k in range(column + 1, 3))
        solution[column] = (row[3] - rest) / row[column]
    return tuple(solution)


def _in_own_basis(subgroup: ExplicitSubgroup):
    """Operations of ``subgroup`` in the basis of its own lattice: ``{R': t'}`` plus the column basis ``L``."""
    columns = _transpose(_mat(subgroup.lattice))
    inverse = _inv(columns)
    table = {}
    for rotation, translation in subgroup.operations:
        local = _flat_int(_mul(_mul(inverse, _unflat(rotation)), columns))
        shifted = _mv(inverse, translation)
        table[local] = tuple(value - (value.numerator // value.denominator) for value in shifted)
    return columns, table


def _cctbx_type_number(own_basis_table):
    """Fast path: IT number from cctbx, or ``None`` when cctbx cannot handle the group as given.

    cctbx fails (internal error) when the origin of the group lies off the
    grid it searches, which happens for enlarged cells with screw axes along
    the enlarged direction.  Such groups are classified by exact matching.
    """
    denominator = lcm(12, *(value.denominator for translation in own_basis_table.values() for value in translation))
    group = sgtbx.space_group(hall_symbol="P1", t_den=denominator)
    try:
        for rotation, translation in sorted(own_basis_table.items()):
            numerators = tuple(int(value * denominator) for value in translation)
            group.expand_smx(sgtbx.rt_mx(sgtbx.rot_mx(list(rotation), 1), sgtbx.tr_vec(numerators, denominator)))
        group.make_tidy()
        return int(sgtbx.space_group_info(group=group).type().number())
    except RuntimeError:
        return None


def _match_standard(columns, own_basis_table, own_symmorphic, it_number):
    """Yield ``(P, p)`` that map the standard setting of ``it_number`` onto the given group.

    ``own_symmorphic`` is ``(number, linear)``: the symmorphic type of the
    group and the linear change of basis from the group's own lattice basis to
    the reference setting of that type.  One transformation is produced per
    coset of the lattice normalizer for which the translation parts can be
    matched by an origin shift, simplest normalizer element first.
    """
    own_number, own_to_reference = own_symmorphic
    symmorphic_number, standard_to_reference = _standard_symmorphic(it_number)
    if symmorphic_number != own_number:
        return
    standard = standard_group(it_number)
    reference_to_own = _inv(own_to_reference)
    orientation = _det(columns) * _det(reference_to_own) * _det(standard_to_reference)
    proper, improper = _lattice_normalizer_cosets(symmorphic_number)
    candidates = proper if orientation > 0 else improper
    standard_ops = standard.sorted_operations()

    for normalizer in candidates:
        if normalizer is None:
            continue
        matrix = _mul(_mul(reference_to_own, _unflat(normalizer)), standard_to_reference)
        inverse = _inv(matrix)
        rows = []
        targets = []
        consistent = True
        for rotation, translation in standard_ops:
            try:
                image = _flat_int(_mul(_mul(matrix, _unflat(rotation)), inverse))
            except ValueError:
                consistent = False
                break
            local = own_basis_table.get(image)
            if local is None:
                consistent = False
                break
            moved = _mv(matrix, translation)
            for i in range(3):
                rows.append(tuple(int(i == j) - image[3 * i + j] for j in range(3)))
                targets.append(local[i] - moved[i])
        if not consistent:
            continue
        origin = _solve_congruences(rows, targets)
        if origin is None:
            continue
        yield _mul(columns, matrix), _mv(columns, origin)


def _symmorphic_of(own_basis_table):
    return _symmorphic_type(tuple(sorted(own_basis_table)), [])


def classify_subgroup(subgroup: ExplicitSubgroup) -> int:
    """IT number of the space-group type of an explicit group.

    cctbx is tried first.  When it cannot classify the group as given, the
    type is determined by exact matching against every space-group type of
    the same arithmetic crystal class.  Enantiomorphic partners are
    distinguished (only orientation-preserving equivalences are accepted).

    Raises
    ------
    SubgroupClassificationError
        If no type matches.  This never returns ``None``.
    """
    columns, table = _in_own_basis(subgroup)
    number = _cctbx_type_number(table)
    if number is not None:
        return number
    return _classify_by_matching(columns, table)


def _classify_by_matching(columns, table) -> int:
    symmorphic = _symmorphic_of(table)
    matches = [
        candidate
        for candidate in _arithmetic_class_members()[symmorphic[0]]
        if next(_match_standard(columns, table, symmorphic, candidate), None) is not None
    ]
    if len(matches) != 1:
        raise SubgroupClassificationError(
            f"explicit subgroup matches {len(matches)} space-group types {matches} "
            f"in the arithmetic class of No. {symmorphic[0]}"
        )
    return matches[0]


def subgroup_from_transform(it_number: int, matrix, vector) -> ExplicitSubgroup:
    """The group ``(P, p) H_std (P, p)^-1`` for the standard setting ``H_std`` of ``it_number``."""
    return conjugate_subgroup(standard_group(int(it_number)), matrix, vector)


def embedding_transforms(subgroup: ExplicitSubgroup, it_number: int | None = None, *, limit: int | None = None) -> list:
    """Transformations ``(P, p)`` with ``(P, p) H_std (P, p)^-1 == subgroup``.

    One transformation per coset of the lattice normalizer of ``H`` that can
    be completed by an origin shift, in a deterministic order (simplest
    normalizer element first); at most ``limit`` of them when ``limit`` is
    given.  Every ``P`` has positive determinant and ``p`` is reduced modulo
    the lattice of the subgroup.  Each result is verified exactly before it
    is returned.  The list is never empty: a subgroup that cannot be matched
    raises ``SubgroupClassificationError``.

    For triclinic and monoclinic ``H`` the lattice normalizer is infinite and
    only its elements with entries in {-1, 0, 1} are used, so the list is a
    finite selection there; use ``limit`` to keep it short.
    """
    if it_number is None:
        it_number = classify_subgroup(subgroup)
    it_number = int(it_number)
    columns, table = _in_own_basis(subgroup)
    out = []
    for matrix, origin in _match_standard(columns, table, _symmorphic_of(table), it_number):
        origin = tuple(reduce_mod_lattice(list(origin), subgroup.lattice))
        if _det(matrix) <= 0:
            raise RuntimeError("embedding transformation is not orientation preserving")
        if subgroup_from_transform(it_number, matrix, origin) != subgroup:
            raise RuntimeError("embedding transformation failed exact verification")
        out.append((matrix, origin))
        if limit is not None and len(out) >= limit:
            break
    if not out:
        raise SubgroupClassificationError(f"explicit subgroup is not of space-group type No. {it_number}")
    return out


def embedding_transform(subgroup: ExplicitSubgroup, it_number: int | None = None) -> tuple:
    """Return ``(it_number, P, p)`` for the first transformation of :func:`embedding_transforms`."""
    if it_number is None:
        it_number = classify_subgroup(subgroup)
    matrix, origin = embedding_transforms(subgroup, it_number, limit=1)[0]
    return int(it_number), matrix, origin
