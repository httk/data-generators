"""Public list form of parent-keyed maps does not depend on the enclosing record."""

from data_generators.affine_transformation import (
    normalize_affine_tree,
    target_transform_groups,
)

_ROW = {"roles": [["a", 0]], "coeffs": [[["1", "0", "0"]]], "target": ["0"]}
_SPLIT = ["a", "x,y,z", [["1", "0", "0", "0"], ["0", "1", "0", "0"], ["0", "0", "1", "0"]]]


def test_parent_maps_are_listed_inside_affine_records():
    record = {
        "index": 2,
        "matrix": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
        "vector": ["0", "0", "0"],
        "criteria": {"a": [_ROW]},
        "wyckoff_splitting": {"a": [_SPLIT]},
    }
    out = normalize_affine_tree(record)
    assert out["criteria"] == [{"parent": "a", "constraints": [{**_ROW, "roles": [{"letter": "a", "index": 0}]}]}]
    assert out["wyckoff_splitting"][0]["parent"] == "a"
    assert out["wyckoff_splitting"][0]["splits"][0]["letter"] == "a"


def test_parent_maps_are_listed_without_an_affine_core():
    # A record that carries no matrix/vector must not leak the internal map form.
    record = {"index": 2, "criteria": {"a": [_ROW]}, "wyckoff_splitting": {"b": [_SPLIT], "a": [_SPLIT]}}
    out = normalize_affine_tree(record)
    assert isinstance(out["criteria"], list)
    assert out["criteria"][0]["constraints"][0]["roles"] == [{"letter": "a", "index": 0}]
    assert [group["parent"] for group in out["wyckoff_splitting"]] == ["a", "b"]
    assert out["wyckoff_splitting"][0]["splits"][0] == {"letter": "a", "xyz": "x,y,z", "affine": _SPLIT[2]}

    grouped = target_transform_groups({"3": [record]}, "target_it_number")
    assert isinstance(grouped[0]["transforms"][0]["criteria"], list)


def test_normalization_is_idempotent():
    record = {"criteria": {"a": [_ROW]}, "wyckoff_splitting": {"a": [_SPLIT]}}
    once = normalize_affine_tree(record)
    assert normalize_affine_tree(once) == once
