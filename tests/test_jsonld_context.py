from __future__ import annotations

import json

from pyld import jsonld

from data_generators.json_io import write_jsonld_collections
from data_generators.jsonld_to_schema import build_schema_with_data_wrapper

RDFS_MEMBER = "http://www.w3.org/2000/01/rdf-schema#member"
SPACEGROUPS_DATASET = "https://schemas.anyterial.se/defs/v0.1/datasets/spacegroups"
POINTGROUPS_DATASET = "https://schemas.anyterial.se/defs/v0.1/datasets/pointgroups"
IT_NUMBER = "https://schemas.anyterial.se/defs/v0.1/properties/spacegroups/it_number"
SCHOENFLIES = "https://schemas.anyterial.se/defs/v0.1/properties/pointgroups/schoenflies"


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
        schema_base="https://schemas.anyterial.se/defs/v0.1",
        allow_unknown_top_level_properties=False,
        allow_unknown_payload_properties=False,
    )
    data_properties = schema["properties"]["data"]["properties"]
    assert data_properties["spacegroups"]["$ref"] == f"{SPACEGROUPS_DATASET}.json"
    assert data_properties["pointgroups"]["$ref"] == f"{POINTGROUPS_DATASET}.json"
