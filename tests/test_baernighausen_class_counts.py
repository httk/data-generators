"""The Baernighausen drivers must emit exactly the conjugacy classes the relations state."""

import pytest

import data_generators.generate_baernighausen_hall as hall_driver
import data_generators.generate_baernighausen_std as std_driver
from data_generators.baernighausen import expected_class_counts, require_class_ordinals


def _records(*pairs):
    return [{"index": index, "conjugacy_class": ordinal} for index, ordinal in pairs]


def test_expected_class_counts_reads_every_relation():
    relations = {
        "47": [
            {"it_number": 25, "index": 2, "n_subgroup_conjugacy_classes": 3},
            {"it_number": 47, "index": 2, "n_subgroup_conjugacy_classes": 7},
            {"it_number": 47, "index": 3, "n_subgroup_conjugacy_classes": 3},
        ]
    }
    assert expected_class_counts(relations) == {(47, 25): {2: 3}, (47, 47): {2: 7, 3: 3}}


def test_expected_class_counts_requires_the_count_and_unique_relations():
    with pytest.raises(RuntimeError, match="SG47→SG25 index 2"):
        expected_class_counts({"47": [{"it_number": 25, "index": 2}]})
    relation = {"it_number": 25, "index": 2, "n_subgroup_conjugacy_classes": 3}
    with pytest.raises(RuntimeError, match="Duplicate"):
        expected_class_counts({"47": [relation, dict(relation)]})


def test_class_ordinals_must_be_one_to_n_for_every_index():
    require_class_ordinals("SG47→SG25", {2: 3}, _records((2, 1), (2, 2), (2, 3)))
    require_class_ordinals("SG47→SG47", {2: 2, 3: 1}, _records((2, 1), (2, 2), (3, 1)))
    # A class is missing, the stated count is too large, or too small.
    with pytest.raises(RuntimeError, match=r"SG47→SG25 at index 2 .*\[1\].* 3 class"):
        require_class_ordinals("SG47→SG25", {2: 3}, _records((2, 1)))
    with pytest.raises(RuntimeError, match="state 4 class"):
        require_class_ordinals("SG47→SG25", {2: 4}, _records((2, 1), (2, 2), (2, 3)))
    with pytest.raises(RuntimeError, match="state 2 class"):
        require_class_ordinals("SG47→SG25", {2: 2}, _records((2, 1), (2, 2), (2, 3)))
    # Wrong numbering, wrong order, a whole index missing, an index without a relation.
    with pytest.raises(RuntimeError, match=r"\[1, 3\]"):
        require_class_ordinals("SG47→SG25", {2: 2}, _records((2, 1), (2, 3)))
    with pytest.raises(RuntimeError, match=r"\[2, 1\]"):
        require_class_ordinals("SG47→SG25", {2: 2}, _records((2, 2), (2, 1)))
    with pytest.raises(RuntimeError, match="at index 3"):
        require_class_ordinals("SG47→SG47", {2: 1, 3: 1}, _records((2, 1)))
    with pytest.raises(RuntimeError, match="no maximal subgroup relation"):
        require_class_ordinals("SG47→SG25", {2: 1}, _records((2, 1), (4, 1)))


def test_ordinals_and_counts_must_be_positive_integers():
    # Values that int() would silently turn into 1, 2, 3 are not class ordinals.
    for ordinals in ((True, 2, 3), (1, 2.9, 3), (1, 2, "3"), (1, 2, 3.0), (0, 1, 2)):
        with pytest.raises(RuntimeError, match="must be positive integers"):
            require_class_ordinals("SG47→SG25", {2: 3}, _records(*((2, ordinal) for ordinal in ordinals)))
    with pytest.raises(RuntimeError, match="must be positive integers"):
        require_class_ordinals("SG47→SG25", {2: 1}, [{"index": "2", "conjugacy_class": 1}])
    with pytest.raises(RuntimeError, match="must be positive integers"):
        require_class_ordinals("SG47→SG25", {2: 1}, [{"index": 2}])
    for stated in (3.9, 3.0, "3", True, 0):
        with pytest.raises(RuntimeError, match="not a positive integer"):
            require_class_ordinals("SG47→SG25", {2: stated}, _records((2, 1), (2, 2), (2, 3)))
        with pytest.raises(RuntimeError, match="not a positive integer"):
            expected_class_counts({"47": [{"it_number": 25, "index": 2, "n_subgroup_conjugacy_classes": stated}]})


def test_standard_driver_checks_the_stated_class_count():
    # Pmmm has three classes of index-2 subgroups of type Pmm2.
    from_it, row = std_driver._process_from_it((47, {25: {2: 3}}))
    assert from_it == 47
    assert [record["conjugacy_class"] for record in row["25"]] == [1, 2, 3]
    with pytest.raises(RuntimeError, match="SG47→SG25 at index 2"):
        std_driver._process_from_it((47, {25: {2: 4}}))


def test_standard_driver_rejects_a_missing_class(monkeypatch):
    def only_first_class(from_it, to_it, indices=None):
        return [{"index": 2, "conjugacy_class": 1}]

    monkeypatch.setattr(std_driver, "baernighausen_step", only_first_class)
    with pytest.raises(RuntimeError, match=r"conjugacy classes \[1\]"):
        std_driver._process_from_it((47, {25: {2: 3}}))


def test_standard_work_list_keeps_the_class_counts():
    relations = {
        "47": [
            {"it_number": 47, "index": 2, "n_subgroup_conjugacy_classes": 7},
            {"it_number": 25, "index": 2, "n_subgroup_conjugacy_classes": 3},
        ],
        "25": [{"it_number": 6, "index": 2, "n_subgroup_conjugacy_classes": 4}],
    }
    assert std_driver._ordered_pair_work(relations, set()) == [(25, {6: {2: 4}}), (47, {25: {2: 3}, 47: {2: 7}})]
    assert std_driver._ordered_pair_work(relations, {47}) == [(47, {25: {2: 3}, 47: {2: 7}})]


def test_hall_driver_checks_the_stated_class_count(monkeypatch):
    emitted = {"records": _records((2, 1), (2, 2), (2, 3))}

    def fake_step(from_hall, to_hall, indices):
        return [dict(record) for record in emitted["records"]]

    monkeypatch.setattr(hall_driver, "baernighausen_step_hall", fake_step)
    monkeypatch.setattr(hall_driver, "_G_from_halls_by_ita", {47: ["-p_2_2"]})
    monkeypatch.setattr(hall_driver, "_G_to_halls_by_ita", {25: ["p_2_-2"]})
    monkeypatch.setattr(hall_driver, "_G_valid_to_itas_by_from_ita", {47: [25]})
    monkeypatch.setattr(hall_driver, "_G_ita_for", {"-p_2_2": 47, "p_2_-2": 25})

    monkeypatch.setattr(hall_driver, "_G_valid_ita_indices", {(47, 25): {2: 3}})
    from_ita, rows = hall_driver._process_from_ita(47)
    assert from_ita == 47
    assert [record["conjugacy_class"] for record in rows[0][1]["p_2_-2"]] == [1, 2, 3]

    monkeypatch.setattr(hall_driver, "_G_valid_ita_indices", {(47, 25): {2: 4}})
    with pytest.raises(RuntimeError, match=r"-p_2_2 → p_2_-2 at index 2"):
        hall_driver._process_from_ita(47)

    monkeypatch.setattr(hall_driver, "_G_valid_ita_indices", {(47, 25): {2: 3}})
    emitted["records"] = _records((2, 1))
    with pytest.raises(RuntimeError, match=r"conjugacy classes \[1\]"):
        hall_driver._process_from_ita(47)
