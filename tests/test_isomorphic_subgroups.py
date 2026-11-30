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
    transform_is_maximal,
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
            std.append(
                (
                    index,
                    [[Fraction(v) for v in row] for row in P],
                    [Fraction(v) for v in p],
                    transform_is_maximal(_info(146), P, p),
                )
            )
    assert Counter(index for index, _P, _p, _m in std) == {1: 1, 2: 1, 4: 2, 5: 1}
    for hall_key in ("r_3", "p_3*"):
        items = transport_items(hall_key, std)["items"]
        assert [item["index"] for item in items] == [index for index, _P, _p, _m in std]
        assert [item["is_maximal"] for item in items] == [flag for _i, _P, _p, flag in std]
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


def _maximal_flags(number, index):
    info = _info(number)
    return sorted(transform_is_maximal(info, P, p) for _s, P, p, _n, _pool in class_representatives(info, index))


def test_identity_is_not_a_maximal_subgroup():
    for number in (1, 14, 75, 146, 221):
        assert _maximal_flags(number, 1) == [False]


def test_prime_index_subgroups_are_maximal_and_index_six_and_eight_never_are():
    for number in (4, 14, 19, 75, 143):
        for index in (2, 3, 5, 7):
            assert all(_maximal_flags(number, index)), (number, index)
        for index in (6, 8):
            assert not any(_maximal_flags(number, index)), (number, index)
    # Pm-3m: the only isomorphic subgroup up to index 9 is 2a,2b,2c (index 8),
    # which contains the F and I sublattices in between and is not maximal.
    assert _maximal_flags(221, 8) == [False]


def test_composite_index_is_decided_by_the_lattice_not_by_the_index():
    # P4, index 4: 2a,2b has the centred lattice (a+b, a-b) in between, the
    # (a+b, a-b, 2c) cell has (a+b, a-b, c), and c' = 4c has c' = 2c: none is
    # maximal.  Index 9: 3a,3b is maximal (no invariant lattice of index 3 in
    # the tetragonal plane), c' = 9c is not.
    assert _maximal_flags(75, 4) == [False, False, False]
    assert _maximal_flags(75, 9) == [False, True]
    # P3 and P6 the other way round: 2a,2b (index 4) is maximal because the
    # threefold axis leaves no lattice of index 2 in the plane invariant, while
    # 3a,3b (index 9) contains the sqrt3 x sqrt3 lattice of index 3.
    for number in (143, 168):
        assert _maximal_flags(number, 4) == [False, True]
        assert not any(_maximal_flags(number, 9))
    # Orthorhombic and lower: every index-4 or index-9 sublattice has an
    # invariant lattice in between.
    for number in (14, 16):
        assert not any(_maximal_flags(number, 4))
        assert not any(_maximal_flags(number, 9))


def test_maximality_survives_the_transport_and_a_wrong_flag_is_rejected():
    info = _info(146)
    std = [
        (4, [[Fraction(v) for v in row] for row in P], [Fraction(v) for v in p], transform_is_maximal(info, P, p))
        for _s, P, p, _n, _pool in class_representatives(info, 4)
    ]
    # Rhombohedral axes: a different basis and a different cell multiplicity.
    items = transport_items("p_3*", std)["items"]
    assert sorted(item["is_maximal"] for item in items) == [False, True]
    flipped = [(index, P, p, not flag) for index, P, p, flag in std]
    try:
        transport_items("p_3*", flipped)
    except RuntimeError as exc:
        assert "is_maximal" in str(exc)
    else:
        raise AssertionError("a wrong is_maximal flag was transported without complaint")


def test_klassengleiche_is_maximal_agrees_with_the_maximal_sublattice_enumeration():
    # The lattice criterion and the maximal-subgroup enumeration used for the
    # relations table are two routes to the same answer.
    for number in (5, 15, 75, 143, 168, 195):
        parent = se.ParentGroup(_info(number))
        maximal_handles = set(parent.maximal_invariant_sublattices(range(2, 10)))
        for index in range(2, 10):
            for handle in parent.invariant_sublattices(index):
                for subgroup in parent.klassengleiche_subgroups(handle)[:1]:
                    assert parent.klassengleiche_is_maximal(subgroup) == (handle in maximal_handles)


def test_is_maximal_reaches_the_public_and_composed_records():
    # The per-concern file and both composed files pass the build records
    # through normalize_affine_tree; the flag must survive it unchanged.
    from data_generators.affine_transformation import normalize_affine_tree
    from data_generators.generate_isomorphic_subgroups_std import (
        _valid_transforms_for_group,
    )

    built = _valid_transforms_for_group(_info(143), 4)
    flags = [(item["index"], item["is_maximal"]) for item in built["items"]]
    assert flags == [(1, False), (2, True), (3, True), (3, True), (4, True), (4, False)]
    public = normalize_affine_tree(built)
    assert [(item["index"], item["is_maximal"]) for item in public["items"]] == flags
    assert all(isinstance(item["is_maximal"], bool) for item in public["items"])
