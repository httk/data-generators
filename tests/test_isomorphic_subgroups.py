"""Isomorphic-subgroup classes: complete, deduplicated under the Euclidean normalizer, setting independent."""

from collections import Counter
from fractions import Fraction

from cctbx import sgtbx

from data_generators import subgroup_embedding as se
from data_generators.generate_isomorphic_subgroups_hall import transport_items
from data_generators.generate_isomorphic_subgroups_std import (
    class_is_same_type,
    class_representatives,
    euclidean_normalizer_generators,
    isomorphic_subgroup_classes,
)


def _info(number):
    return sgtbx.space_group_info(number=number)


def _counts(number, indices):
    return {index: len(class_representatives(_info(number), index)) for index in indices}


def test_duplicates_under_lattice_translations_are_merged():
    # P2_12_12_1, index 5: three classes (one per axis).  Conjugation by a unit
    # translation of G moves a subgroup with a coarser lattice; without it the
    # table listed six entries.
    reps = class_representatives(_info(19), 5)
    assert len(reps) == 3
    assert sorted(tuple(P[i][i] for i in range(3)) for _s, P, _p, _n, _pool in reps) == [
        (1, 1, 5),
        (1, 5, 1),
        (5, 1, 1),
    ]


def test_non_maximal_classes_are_present():
    # P2_1/c index 4 has four classes; P4_1 has a class at index 8; P4 index 6 has two.
    assert _counts(14, [2, 3, 4]) == {2: 2, 3: 5, 4: 4}
    assert _counts(76, [2, 4, 8]) == {2: 1, 4: 1, 8: 1}
    reps = class_representatives(_info(75), 6)
    assert len(reps) == 2
    lattices = {se.subgroup_from_transform(75, P, p).lattice for _s, P, p, _n, _pool in reps}
    expected = se.subgroup_from_transform(75, [[1, -1, 0], [1, 1, 0], [0, 0, 3]], [0, 0, 0]).lattice
    assert expected in lattices


def test_enantiomorphic_subgroups_are_not_listed():
    # P4_1 with c' = 3c is P4_3: a klassengleiche subgroup of index 3, but not isomorphic.
    info = _info(76)
    classes, _class_of = isomorphic_subgroup_classes(info, 3)
    assert classes, "the index-3 subgroups exist"
    assert not any(class_is_same_type(members, 76) for members in classes)
    assert class_representatives(info, 3) == []


def test_representatives_are_one_per_normalizer_class():
    for number, index in ((14, 4), (19, 3), (5, 2), (146, 4)):
        info = _info(number)
        classes, class_of = isomorphic_subgroup_classes(info, index)
        same_type = {label for label, members in enumerate(classes) if class_is_same_type(members, number)}
        hit = Counter(
            class_of[se.subgroup_from_transform(number, P, p)]
            for _s, P, p, _n, _pool in class_representatives(info, index)
        )
        assert set(hit) == same_type, (number, index)
        assert set(hit.values()) == {1}, (number, index)
        # Class sizes are reported with the representatives.
        assert sum(n for _s, _P, _p, n, _pool in class_representatives(info, index)) == sum(
            len(classes[label]) for label in same_type
        )


def test_normalizer_generators_include_translations():
    generators = euclidean_normalizer_generators(_info(221))
    pure = {tuple(v) for matrix, v in generators if [list(r) for r in matrix] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    half = Fraction(1, 2)
    # Lattice translations of G and the body-centring shift of the normalizer of Pm-3m.
    assert {(1, 0, 0), (0, 1, 0), (0, 0, 1), (half, half, half)} <= pure


def test_hall_settings_are_transports_of_the_standard_table():
    std = []
    for index in range(1, 6):
        for _s, P, p, _n, _pool in class_representatives(_info(146), index):
            std.append((index, [[Fraction(v) for v in row] for row in P], [Fraction(v) for v in p]))
    assert Counter(index for index, _P, _p in std) == {1: 1, 2: 1, 4: 2, 5: 1}
    for hall_key in ("r_3", "p_3*"):
        items = transport_items(hall_key, std)["items"]
        assert [item["index"] for item in items] == [index for index, _P, _p in std]
        for item in items:
            matrix = item["affine_transformation"]["matrix"]
            rows = [[Fraction(v) for v in row] for row in matrix]
            det = (
                rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
                - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
                + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0])
            )
            assert det == item["index"]
            assert item["wyckoff_splitting"]
    # In the standard (hexagonal) setting the transport is the identity.
    hexagonal = transport_items("r_3", std)["items"]
    assert [[int(v) for v in row] for row in hexagonal[1]["affine_transformation"]["matrix"]] == [
        [int(v) for v in row] for row in std[1][1]
    ]
