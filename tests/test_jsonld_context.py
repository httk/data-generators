"""The JSON-LD header and context must describe the payload that is actually written."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pyld import jsonld

from conftest import SCHEMA_DEFS_DIR
from data_generators import dataset_shapes, json_io
from data_generators.json_io import write_jsonld_collections
from data_generators.jsonld_to_schema import build_schema_with_data_wrapper

HTTK = "https://schemas.httk.org/defs/v0.1/"
RDFS_MEMBER = "http://www.w3.org/2000/01/rdf-schema#member"
SPACEGROUPS_DATASET = f"{HTTK}datasets/spacegroups"
POINTGROUPS_DATASET = f"{HTTK}datasets/pointgroups"
TRANSFORMATIONS_DATASET = f"{HTTK}datasets/transformations"
IT_NUMBER = f"{HTTK}properties/spacegroups/it_number"
SCHOENFLIES = f"{HTTK}properties/pointgroups/schoenflies"
SYMOPS = f"{HTTK}properties/spacegroups/symops"
CENTERING = f"{HTTK}properties/spacegroups/centering_translations"
AFFINE = f"{HTTK}properties/symmetry/affine_transformation"

# Emitted fields (dotted paths below a collection record) for which the
# checked-out httk-schemas has no definition, so they are absent from the
# JSON-LD context and vanish on expansion. Keep this as small as possible:
# every entry is a property definition that still has to be added to
# httk-schemas (the fields below were added on the fable_52_fixes branch).
FIELDS_WITHOUT_HTTK_DEFINITION: dict[str, set[str]] = {
    "affine_normalizer_coset_data": {
        "affine_normalizer_cosets.coset_id",
        "candidate_sets.affine_normalizer_cosets.bounds.basis",
        "candidate_sets.affine_normalizer_cosets.metric_filter",
        "candidate_sets.affine_normalizer_cosets.search_hall_entry",
        "candidate_sets.orthogonal_affine_normalizer_cosets.metric_filter",
        "candidate_sets.orthogonal_affine_normalizer_cosets.search_hall_entry",
        "n_distinct_cosets",
        "n_distinct_orthogonal_cosets",
        "orthogonal_affine_normalizer_cosets.coset_id",
    },
    "backward_lift_criteria_std": {
        "backward_lift_criteria.transforms.conjugacy_class",
    },
    "baernighausen_std": {
        "baernighausen.transforms.conjugacy_class",
        "baernighausen.transforms.n_conjugate_subgroups",
    },
    "isomorphic_subgroups_std": {
        "isomorphic_subgroups.items.is_maximal",
    },
    "maximal_subgroup_relations": {
        "relations.n_subgroup_conjugacy_classes",
    },
    "spacegroup_setting_transforms": {
        "aliases",
        "transform_convention",
    },
    "spacegroup_symbols": {
        "inferred",
    },
    "spacegroups": {
        "setting_alias_wyckoff_letters",
    },
    "transformations_per_hm_entry": {
        "affine_normalizer.bounds.basis",
        "affine_normalizer.metric_filter",
        "affine_normalizer.n_coset_representatives_before_metric_filter",
        "affine_normalizer.n_distinct_cosets",
        "affine_normalizer.search_hall_entry",
        "affine_normalizer.symops.coset_id",
        "baernighausen.transforms.conjugacy_class",
        "baernighausen.transforms.n_conjugate_subgroups",
        "euclidean_normalizer.index_in_normalizer",
        "euclidean_normalizer.n_space_group_centering_translations",
        "euclidean_normalizer.normalizer_translations",
        "hall_to_it_std_transform.transform_convention",
        "isomorphic_subgroups.items.is_maximal",
        "orthogonal_affine_normalizer.bounds.basis",
        "orthogonal_affine_normalizer.metric_filter",
        "orthogonal_affine_normalizer.n_coset_representatives_before_metric_filter",
        "orthogonal_affine_normalizer.n_distinct_cosets",
        "orthogonal_affine_normalizer.search_hall_entry",
        "orthogonal_affine_normalizer.symops.coset_id",
    },
    "transformations_per_it_number": {
        "affine_normalizer.bounds.basis",
        "affine_normalizer.metric_filter",
        "affine_normalizer.n_coset_representatives_before_metric_filter",
        "affine_normalizer.n_distinct_cosets",
        "affine_normalizer.search_hall_entry",
        "affine_normalizer.symops.coset_id",
        "backward_lift_criteria.transforms.conjugacy_class",
        "baernighausen.transforms.conjugacy_class",
        "baernighausen.transforms.n_conjugate_subgroups",
        "isomorphic_subgroups.items.is_maximal",
        "orthogonal_affine_normalizer.bounds.basis",
        "orthogonal_affine_normalizer.metric_filter",
        "orthogonal_affine_normalizer.n_coset_representatives_before_metric_filter",
        "orthogonal_affine_normalizer.n_distinct_cosets",
        "orthogonal_affine_normalizer.search_hall_entry",
        "orthogonal_affine_normalizer.symops.coset_id",
    },
}


def test_data_context_expands_collection_keys_as_rdf_types(tmp_path) -> None:
    output = tmp_path / "symmetry_basics.json"
    write_jsonld_collections(
        output,
        {
            "spacegroups": [{"it_number": 1}],
            "pointgroups": [{"schoenflies": "C1"}],
            "index_it_number_to_std_spacegroups": {"1": 0},
        },
        pretty=True,
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    context = payload["@context"]
    assert context["@version"] == 1.1
    assert "spacegroups" not in context
    assert "pointgroups" not in context

    data_term = context["data"]
    assert data_term["@id"] == "rdfs:member"
    assert data_term["@container"] == ["@type", "@set"]
    assert data_term["@context"]["spacegroups"]["@id"] == SPACEGROUPS_DATASET
    assert data_term["@context"]["pointgroups"]["@id"] == POINTGROUPS_DATASET

    expanded = jsonld.expand(payload)
    assert len(expanded) == 1
    members = expanded[0][RDFS_MEMBER]
    members_by_type = {member["@type"][0]: member for member in members}
    assert members_by_type[SPACEGROUPS_DATASET][IT_NUMBER][0]["@value"] == 1
    assert members_by_type[POINTGROUPS_DATASET][SCHOENFLIES][0]["@value"] == "C1"

    schema = build_schema_with_data_wrapper(
        dataset=payload,
        schema_id="urn:test:symmetry-basics-schema",
        schema_base="https://schemas.httk.org/defs/v0.1",
        allow_unknown_top_level_properties=False,
        allow_unknown_payload_properties=False,
    )
    data_properties = schema["properties"]["data"]["properties"]
    assert data_properties["spacegroups"]["$ref"] == f"{SPACEGROUPS_DATASET}.json"
    assert data_properties["pointgroups"]["$ref"] == f"{POINTGROUPS_DATASET}.json"


def _symop(matrix, vector, xyz):
    return {
        "rot_type": "2",
        "sense": 0,
        "axis": [0, 1, 0],
        "screw_glide": ["0", "0", "0"],
        "origin_shift": ["0", "0", "0"],
        "affine_transformation": {"matrix": matrix, "vector": vector, "xyz": xyz, "det": 1, "is_orthogonal": True},
    }


def test_nested_records_and_matrices_survive_expansion(tmp_path) -> None:
    identity = [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]
    twofold = [["-1", "0", "0"], ["0", "1", "0"], ["0", "0", "-1"]]
    output = tmp_path / "symmetry_basics.json"
    write_jsonld_collections(
        output,
        {
            "spacegroups": [
                {
                    "it_number": 5,
                    "symops": [_symop(identity, ["0", "0", "0"], "x,y,z"), _symop(twofold, ["0", "0", "0"], "-x,y,-z")],
                    "centering_translations": [["0", "0", "0"], ["1/2", "1/2", "0"]],
                }
            ]
        },
        pretty=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    (member,) = jsonld.expand(payload)[0][RDFS_MEMBER]

    # Arrays of arrays are kept verbatim; as plain values they would collapse to the set {"0", "1/2"}.
    (centering,) = member[CENTERING]
    assert centering == {"@type": "@json", "@value": [["0", "0", "0"], ["1/2", "1/2", "0"]]}

    # Operations are an ordered list of nodes whose fields are expanded, not dropped.
    (symops,) = member[SYMOPS]
    operations = symops["@list"]
    assert len(operations) == 2
    second = operations[1]
    assert second[f"{HTTK}properties/symmetry/op#/properties/rot_type"] == [{"@value": "2"}]
    (affine,) = second[AFFINE]
    assert affine[f"{AFFINE}#/properties/matrix"] == [{"@type": "@json", "@value": twofold}]
    assert affine[f"{AFFINE}#/properties/xyz"] == [{"@value": "-x,y,-z"}]
    # A vector with repeated entries keeps its three components in order.
    assert affine[f"{AFFINE}#/properties/vector"] == [{"@list": [{"@value": "0"}] * 3}]


def test_header_values_are_typed(tmp_path) -> None:
    output = tmp_path / "pointgroups.json"
    write_jsonld_collections(output, {"pointgroups": [{"schoenflies": "C1"}]}, pretty=True)
    payload = json.loads(output.read_text(encoding="utf-8"))
    (expanded,) = jsonld.expand(payload)

    (license_value,) = expanded["http://purl.org/dc/terms/license"]
    assert license_value == {"@id": "https://creativecommons.org/licenses/by/4.0/"}
    (created,) = expanded["http://purl.org/dc/terms/created"]
    assert created["@type"] == "http://www.w3.org/2001/XMLSchema#dateTime"
    (issued,) = expanded["http://purl.org/dc/terms/issued"]
    assert issued["@type"] == "http://www.w3.org/2001/XMLSchema#date"

    # PROV: the entity is attributed to a software agent and generated by an activity.
    (agent,) = expanded["http://www.w3.org/ns/prov#wasAttributedTo"]
    assert agent["@type"] == ["http://www.w3.org/ns/prov#SoftwareAgent"]
    assert agent["@id"] == "https://github.com/httk/data-generators"
    (activity,) = expanded["http://www.w3.org/ns/prov#wasGeneratedBy"]
    assert activity["@type"] == ["http://www.w3.org/ns/prov#Activity"]
    assert activity["http://www.w3.org/ns/prov#wasAssociatedWith"] == [{"@id": agent["@id"]}]


def _collection_context(collection: str) -> dict[str, Any]:
    """The collection term the writer emits for records with every registered field."""
    shape, _ = dataset_shapes.COLLECTION_SHAPES[collection]
    context = json_io._inject_collection_terms({}, {collection: [dict.fromkeys(shape["properties"])]})
    return context["data"]["@context"][collection]


def _unmapped_fields(shape: dict, context: Any, prefix: str, out: set[str]) -> set[str]:
    """Collect record fields of ``shape`` that ``context`` gives no IRI."""
    for name, subshape in shape["properties"].items():
        path = f"{prefix}.{name}" if prefix else name
        term = context.get(name) if isinstance(context, dict) else None
        if term is None:
            out.add(path)
            continue
        if isinstance(term, dict) and term.get("@type") == "@json":
            continue  # kept whole as a JSON literal
        while "anyOf" in subshape or subshape.get("type") == "array":
            if "anyOf" in subshape:
                subshape = next(option for option in subshape["anyOf"] if option.get("type") != "null")
            else:
                subshape = subshape["items"]
        if "properties" in subshape:
            nested = term.get("@context") if isinstance(term, dict) else None
            if nested is None:
                out.add(f"{path}.*")
            else:
                _unmapped_fields(subshape, nested, path, out)
    return out


@pytest.mark.parametrize("collection", sorted(dataset_shapes.COLLECTION_SHAPES))
def test_every_emitted_field_has_a_context_term(collection) -> None:
    shape, _ = dataset_shapes.COLLECTION_SHAPES[collection]
    term = _collection_context(collection)
    unmapped = _unmapped_fields(shape, term.get("@context", {}), "", set())
    assert unmapped == FIELDS_WITHOUT_HTTK_DEFINITION.get(collection, set())


def _iris(value: Any, out: set[str]) -> set[str]:
    if isinstance(value, str):
        if value.startswith(HTTK):
            out.add(value)
    elif isinstance(value, dict):
        for item in value.values():
            _iris(item, out)
    elif isinstance(value, list):
        for item in value:
            _iris(item, out)
    return out


@pytest.mark.parametrize("collection", sorted(dataset_shapes.COLLECTION_SHAPES))
def test_every_emitted_iri_resolves_in_httk_schemas(collection) -> None:
    """Type and property IRIs must name definitions that exist in the bundled httk-schemas."""
    term = _collection_context(collection)
    iris = _iris(term, set())
    assert term["@id"] in iris
    for iri in sorted(iris):
        document_iri, _, pointer = iri.partition("#")
        path = SCHEMA_DEFS_DIR / (document_iri.removeprefix(HTTK) + ".json")
        assert path.is_file(), f"{collection}: no httk-schemas definition for {iri}"
        node = json.loads(path.read_text(encoding="utf-8"))
        for part in filter(None, pointer.split("/")):
            assert isinstance(node, dict) and part in node, f"{collection}: {iri} does not resolve"
            node = node[part]


def test_collection_named_dataset_types_fall_back_to_existing_definitions(tmp_path) -> None:
    """``dataset_types={name: name}`` must not invent a dataset IRI that httk-schemas lacks."""
    for stem in ("baernighausen_std", "spacegroup_setting_transforms"):
        output = tmp_path / f"{stem}.json"
        write_jsonld_collections(output, {stem: [{"it_number": 1}]}, pretty=True, dataset_types={stem: stem})
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert payload["@context"]["data"]["@context"][stem]["@id"] == TRANSFORMATIONS_DATASET

    with pytest.raises(KeyError, match="no dataset definition 'no_such_type'"):
        write_jsonld_collections(
            tmp_path / "x.json",
            {"baernighausen_std": []},
            pretty=True,
            dataset_types={"baernighausen_std": "no_such_type"},
        )
    with pytest.raises(KeyError, match="No httk dataset type configured"):
        write_jsonld_collections(tmp_path / "y.json", {"unheard_of_collection": []}, pretty=True)
