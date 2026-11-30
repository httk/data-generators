"""Euclidean normalizer of a space group, as a cctbx space group.

cctbx splits the Euclidean normalizer over two interfaces:

* ``space_group_type.expand_addl_generators_of_euclidean_normalizer(True, True)``
  adds the "inversion through a centre" (K2L) and "further generators" (L2N)
  columns of the ITA normalizer tables;
* ``structure_seminvariants`` holds the translation subgroup of the normalizer,
  i.e. the permissible origin shifts.

Using only the first one gives a group that is missing every normalizer
translation (for P-1 or Pm-3m it is just the space group itself).  The helpers
here combine both.

The result is the Euclidean normalizer for a *generic* metric of the lattice
type.  Continuous translation directions (seminvariant modulus 0) are not part
of the returned group; they are published separately as the continuous
normalizer.  The returned group is therefore a set of representatives of
N_E(G) modulo its continuous translations, closed under composition modulo
the lattice of G.
"""

from __future__ import annotations

from fractions import Fraction

from cctbx import sgtbx


def discrete_normalizer_translations(space_group: sgtbx.space_group) -> list[tuple[Fraction, Fraction, Fraction]]:
    """Generators of the discrete normalizer translations (permissible origin shifts).

    One vector ``v/m`` per structure-seminvariant entry with modulus ``m > 0``.
    Entries with ``m == 0`` are continuous directions and are skipped.
    """
    out = []
    for vm in sgtbx.structure_seminvariants(space_group).vectors_and_moduli():
        if vm.m > 0:
            x, y, z = (Fraction(int(c), int(vm.m)) for c in vm.v)
            out.append((x, y, z))
    return out


def euclidean_normalizer_group(sgi: sgtbx.space_group_info) -> sgtbx.space_group:
    """Return the generic-metric Euclidean normalizer of ``sgi`` modulo continuous translations.

    The group is expressed in the setting of ``sgi``.  Normalizer translations
    appear as additional lattice ("centring") translations of the result.

    The result is closed modulo the integer lattice, not reduced modulo the
    continuous translations: where a discrete seminvariant shift equals a
    centring translation of G times a continuous shift (``I 41``: 1/2,1/2,0 is
    1/2,1/2,1/2 times a shift along c), the group contains operations that are
    equivalent modulo the continuous normalizer.  Callers that count cosets
    must quotient by the continuous translations themselves.
    """
    group = sgi.type().group()
    normalizer = sgi.type().expand_addl_generators_of_euclidean_normalizer(True, True)
    t_den = normalizer.t_den()
    for vec in discrete_normalizer_translations(group):
        scaled = [c * t_den for c in vec]
        if any(c.denominator != 1 for c in scaled):
            raise ValueError(f"Normalizer translation {vec} is not representable with denominator {t_den}")
        normalizer.expand_ltr(sgtbx.tr_vec(tuple(int(c) for c in scaled), t_den))
    return normalizer

