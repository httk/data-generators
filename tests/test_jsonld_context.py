"""The JSON-LD header and context must describe the payload that is actually written.

The central property is the round trip: expanding a written document and
compacting the result with the document's own context gives the document back
(``validate_jsonld_roundtrip``). The contexts are derived from the declared
record shapes, so the tests below are parametrised over those shapes and need
no change when a field is added to ``dataset_shapes``.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest
from pyld import jsonld

from conftest import SCHEMA_DEFS_DIR
from data_generators import dataset_shapes, json_io
from data_generators.json_io import (
    PROVISIONAL_TERM_BASE,
    write_jsonld_collections,
    write_jsonld_entries,
)
from data_generators.jsonld_to_schema import build_schema_with_data_wrapper
from data_generators.validate_jsonld_roundtrip import (
    check_document,
    differences,
    roundtrip,
    sample_positions,
)

ROOT = Path(__file__).resolve().parents[1]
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

# Terms for which the checked-out httk-schemas has no property definition are
# listed, one per line, in this file. The writer gives such a field an IRI under
# ``PROVISIONAL_TERM_BASE``, so its value is kept on expansion; the field is
# only not described by the vocabulary yet. A field that is added to
# ``dataset_shapes`` without an httk-schemas definition makes
# ``test_provisional_terms_are_the_listed_ones`` fail with the line to add to
# the file; nothing else is needed for JSON-LD.
TERMS_WITHOUT_HTTK_DEFINITION_FILE = Path(__file__).with_name("terms_without_httk_definition.txt")


def _terms_without_httk_definition() -> set[str]:
    lines = TERMS_WITHOUT_HTTK_DEFINITION_FILE.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def _read(path: Path) -> dict:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _collection_term(collection: str) -> dict[str, Any]:
    """The term the writer emits for one declared collection."""
    context = json_io._inject_collection_terms({}, {collection: []})
    return context["data"]["@context"][collection]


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
    # The lookup index is one JSON literal, not a set of dropped keys.
    (index,) = expanded[0][f"{PROVISIONAL_TERM_BASE}indicies"]
    assert index == {"@type": "@json", "@value": {"index_it_number_to_std_spacegroups": {"1": 0}}}
    assert check_document(payload) == []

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


def _values(*items):
    return [{"@value": item} for item in items]


def test_operations_stay_nodes_and_arrays_keep_their_shape(tmp_path) -> None:
    identity = [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]
    twofold = [["-1", "0", "0"], ["0", "1", "0"], ["0", "0", "-1"]]
    output = tmp_path / "symmetry_basics.json"
    row = {
        "it_number": 5,
        "it_number_enantiomorphic": None,
        "symops": [_symop(identity, ["0", "0", "0"], "x,y,z"), _symop(twofold, ["0", "0", "0"], "-x,y,-z")],
        # The same operation list under a second field: both must expand alike.
        "symops_mod_centering": [_symop(identity, ["0", "0", "0"], "x,y,z")],
        "centering_translations": [["0", "0", "0"], ["1/2", "1/2", "0"]],
    }
    write_jsonld_collections(output, {"spacegroups": [row]}, pretty=True)
    payload = json.loads(output.read_text(encoding="utf-8"))
    (member,) = jsonld.expand(payload)[0][RDFS_MEMBER]

    # A list of vectors is a list of lists; as plain values it would collapse to the set {"0", "1/2"}.
    assert member[CENTERING] == [{"@list": [{"@list": _values("0", "0", "0")}, {"@list": _values("1/2", "1/2", "0")}]}]

    # Operations are an ordered list of nodes whose fields are addressable.
    (symops,) = member[SYMOPS]
    operations = symops["@list"]
    assert len(operations) == 2
    second = operations[1]
    assert second[f"{HTTK}properties/symmetry/op#/properties/rot_type"] == [{"@value": "2"}]
    (affine,) = second[AFFINE]
    assert affine[f"{AFFINE}#/properties/matrix"] == [
        {"@list": [{"@list": _values(*matrix_row)} for matrix_row in twofold]}
    ]
    assert affine[f"{AFFINE}#/properties/xyz"] == [{"@value": "-x,y,-z"}]
    # A vector with repeated entries keeps its three components in order.
    assert affine[f"{AFFINE}#/properties/vector"] == [{"@list": _values("0", "0", "0")}]

    # A single-entry list of operations is still a list of one node with the same fields.
    (reduced,) = member[f"{HTTK}properties/spacegroups/symops_mod_centering"]
    assert reduced["@list"] == operations[:1]

    # ``null`` cannot be an RDF value; it is kept as a JSON literal.
    assert member[f"{HTTK}properties/spacegroups/it_number_enantiomorphic"] == [{"@type": "@json", "@value": None}]

    assert roundtrip(payload)["data"] == {"spacegroups": [row]}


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


# ---------------------------------------------------------------------------
# Round trip over the declared shapes
# ---------------------------------------------------------------------------


def _synthetic(shape: dict, variant: str) -> Any:
    """A value of the declared ``shape``.

    ``minimal``: required fields only, arrays as short as allowed (empty where
    permitted), ``null`` where permitted. ``single``: every field, arrays of one
    entry. ``repeated``: every field, arrays of three equal entries.
    """
    if "anyOf" in shape:
        options = [option for option in shape["anyOf"] if option.get("type") != "null"]
        return None if variant == "minimal" and len(options) < len(shape["anyOf"]) else _synthetic(options[0], variant)
    if "enum" in shape:
        values = shape["enum"]
        if variant == "minimal" and None in values:
            return None
        return next(value for value in (reversed(values) if variant == "repeated" else values) if value is not None)
    kind = shape.get("type")
    if kind == "object":
        if not isinstance(shape.get("properties"), dict):
            return {} if variant == "minimal" else {"some key": [[1, None], []], "-p 1": "x"}
        names = shape.get("required", []) if variant == "minimal" else list(shape["properties"])
        return {name: _synthetic(shape["properties"][name], variant) for name in names}
    if kind == "array":
        wanted = {"minimal": 0, "single": 1, "repeated": 3}[variant]
        count = max(wanted, shape.get("minItems", 0))
        count = min(count, shape.get("maxItems", count))
        return [_synthetic(shape["items"], variant) for _ in range(count)]
    if kind == "integer":
        return max({"minimal": 0, "single": 1, "repeated": 7}[variant], shape.get("minimum", 0))
    if kind == "boolean":
        return variant != "minimal"
    if kind == "string":
        # Values a careless context would misread: fractions, keyword-like and IRI-like text.
        return {"minimal": "-1/2", "single": "@type", "repeated": "urn:x:y z"}[variant]
    raise AssertionError(f"shape without a synthetic value: {shape}")


def _scalars(value: Any) -> int:
    if isinstance(value, dict):
        return sum(_scalars(item) for item in value.values())
    if isinstance(value, list):
        return sum(_scalars(item) for item in value)
    return 1


def _expanded_scalars(value: Any) -> int:
    """Number of scalar values that an expanded JSON-LD value still holds."""
    if isinstance(value, list):
        return sum(_expanded_scalars(item) for item in value)
    if isinstance(value, dict):
        if "@value" in value:
            return _scalars(value["@value"]) if value.get("@type") == "@json" else 1
        return sum(_expanded_scalars(item) for key, item in value.items() if key != "@type")
    return 0


def _synthetic_document(stem: str, tmp_path: Path) -> tuple[dict, dict[str, list]]:
    collections, indices = dataset_shapes.DATASET_SHAPES[stem]
    rows: dict[str, list] = {}
    for name in collections:
        shape, _ = dataset_shapes.COLLECTION_SHAPES[name]
        records = [_synthetic(shape, variant) for variant in ("minimal", "single", "repeated")]
        # Two identical records must stay two records, and the row order must hold.
        rows[name] = [records[2], records[0], records[1], records[1]]
    index_tables = {name: {f"key {position} /x": position for position in (3, 0, 2)} for name in indices}
    output = tmp_path / f"{stem}.json"
    json_io.reset_input_provenance()
    write_jsonld_collections(output, {**rows, **index_tables}, pretty=False)
    return _read(output), rows


@pytest.mark.parametrize("stem", sorted(dataset_shapes.DATASET_SHAPES))
def test_synthetic_records_of_every_declared_shape_round_trip(stem, tmp_path) -> None:
    document, rows = _synthetic_document(stem, tmp_path)
    assert document["data"] == rows
    assert set(document["indicies"]) == set(dataset_shapes.DATASET_SHAPES[stem][1])

    # Expansion keeps every scalar of every record (including ``null``), typed by its collection.
    (expanded,) = jsonld.expand(document)
    members = expanded[RDFS_MEMBER]
    assert len(members) == sum(len(records) for records in rows.values())
    assert {member["@type"][0] for member in members} == {
        f"{json_io.HTTK_DATASET_BASE}{json_io.HTTK_COLLECTION_ENTRYTYPES[name]}" for name in rows
    }
    assert _expanded_scalars(members) == _scalars(rows)

    # Compaction with the document's own context restores the document: header,
    # ``indicies``, every record in its position, every array level, empty and
    # single-entry arrays, and ``null``.
    assert differences(document, roundtrip(document)) == []


def _expanded_values(document: dict, field: str) -> list:
    """Values that the expanded ``document`` holds under terms named ``field`` outside the httk vocabulary."""
    found: list = []

    def visit(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key.startswith(PROVISIONAL_TERM_BASE) and key.endswith(f"/{field}"):
                    found.extend(entry["@value"] for entry in item)
                visit(item)

    visit(jsonld.expand(document))
    return found


def _values_at(value: Any, field: str) -> list:
    """Every value stored under the key ``field`` anywhere in a JSON document."""
    found: list = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == field:
                found.append(item)
            found.extend(_values_at(item, field))
    elif isinstance(value, list):
        for item in value:
            found.extend(_values_at(item, field))
    return found


# Fields that were added to the generators after the checked-out vocabulary was
# written: (dataset, field). None of them may disappear when a file is read as JSON-LD.
FIELDS_ADDED_AFTER_THE_VOCABULARY = [
    ("maximal_subgroup_relations", "n_subgroup_conjugacy_classes"),
    ("affine_normalizer_cosets", "coset_id"),
    ("affine_normalizer_cosets", "n_distinct_cosets"),
    ("affine_normalizer_cosets", "n_distinct_orthogonal_cosets"),
    ("baernighausen_std", "conjugacy_class"),
    ("baernighausen_std", "n_conjugate_subgroups"),
    ("backward_lift_criteria_std", "conjugacy_class"),
    ("isomorphic_subgroups_std", "is_maximal"),
    ("spacegroup_symbols", "inferred"),
    ("transformations_hm_entry", "coset_id"),
    ("transformations_hm_entry", "conjugacy_class"),
    ("transformations_hm_entry", "is_maximal"),
    ("transformations_std", "conjugacy_class"),
    ("transformations_std", "n_conjugate_subgroups"),
    ("transformations_std", "is_maximal"),
]


@pytest.mark.parametrize(("stem", "field"), FIELDS_ADDED_AFTER_THE_VOCABULARY)
def test_fields_added_after_the_vocabulary_keep_their_values(stem, field, tmp_path) -> None:
    """Fields without an httk-schemas definition are kept by expansion and restored by compaction."""
    document, _ = _synthetic_document(stem, tmp_path)
    written = _values_at(document["data"], field)
    assert written, f"{stem}: the declared shapes no longer have a field {field!r}; update this list"
    assert {type(value) for value in written} <= {int, bool}

    # Present after expansion, each occurrence with its value ...
    assert sorted(_expanded_values(document, field), key=repr) == sorted(written, key=repr)
    # ... and back in the same places after compaction.
    assert _values_at(roundtrip(document)["data"], field) == written


@pytest.mark.parametrize("stem", ["same_space_group_affine_images_std", "same_space_group_affine_images_triclinic_std"])
def test_affine_image_datasets_keep_every_image(stem, tmp_path) -> None:
    """The two image files: every transformation of every record survives, in order."""
    document, rows = _synthetic_document(stem, tmp_path)
    (collection,) = rows
    images = _values_at(document["data"], "affine_images")
    assert [len(entry) for entry in images] == [3, 1, 1, 1]  # repeated, minimal, single, single
    compacted = roundtrip(document)
    assert _values_at(compacted["data"], "affine_images") == images
    assert compacted["data"][collection] == rows[collection]
    assert compacted["indicies"] == document["indicies"]


def test_keyed_intermediate_payload_round_trips_as_one_literal(tmp_path) -> None:
    """``build-data`` files hold maps keyed by Hall entry or IT number, with no declared record shape."""
    entries = {
        "-p_2ac_2ab": {"vectors": [["0", "1/2"], []], "optional": None, "items": [{"index": 1}]},
        "p 1": [],
        "230": {"nested": {"a b": [1]}},
    }
    output = tmp_path / "baernighausen_hall.json"
    write_jsonld_entries(output, entries, pretty=False, dataset_type="transformations")
    document = _read(output)
    assert document["@context"]["data"] == {"@id": "rdfs:member", "@type": "@json"}
    (expanded,) = jsonld.expand(document)
    assert expanded[RDFS_MEMBER] == [{"@type": "@json", "@value": {"entries": entries}}]
    assert differences(document, roundtrip(document)) == []


def test_single_derivation_source_stays_an_array(tmp_path) -> None:
    source = tmp_path / "input.json"
    source.write_text("{}", encoding="utf-8")
    json_io.reset_input_provenance()
    json_io.load_json(source)
    output = tmp_path / "pointgroups.json"
    write_jsonld_collections(output, {"pointgroups": [{"schoenflies": "C1"}]}, pretty=False)
    document = _read(output)
    assert len(document["prov:wasDerivedFrom"]) == 1
    assert set(document["prov:wasDerivedFrom"][0]) == {"@id", "schema:name"}
    assert differences(document, roundtrip(document)) == []


def test_round_trip_check_reports_what_is_lost() -> None:
    """Negative control: a field that the context does not define is reported."""
    document = {"@context": {"@version": 1.1, "kept": "urn:x:kept"}, "kept": 1, "dropped": [1, 2]}
    assert check_document(document) == ["$.dropped: lost (was [1, 2])"]
    flattened = {"@context": {"@version": 1.1, "m": "urn:x:m"}, "m": [["1", "0"], ["0", "1"]]}
    assert check_document(flattened) != []
    assert check_document({"no": "context"}) == ["not a JSON-LD document (no '@context')"]
    assert differences({"a": [1, True]}, {"a": [1, 1]}) == ["$.a[1]: true became 1"]


def test_a_term_with_a_wrong_iri_is_reported_although_it_round_trips(tmp_path) -> None:
    """Compaction with the same context restores the key; only the comparison of contexts sees it."""
    output = tmp_path / "maximal_subgroup_relations.json"
    row = {
        "supergroup_it_number": 47,
        "relations": [
            {
                "index": 2,
                "subgroup_type": "t",
                "k_subtype": None,
                "n_subgroup_conjugacy_classes": 3,
                "subgroup_it_number": 25,
            }
        ],
    }
    write_jsonld_collections(output, {"maximal_subgroup_relations": [row]}, pretty=False)
    document = _read(output)
    assert check_document(document) == []

    records = document["@context"]["data"]["@context"]["maximal_subgroup_relations"]["@context"]
    fields = records["relations"]["@context"]
    term = fields["n_subgroup_conjugacy_classes"]
    wrong = "urn:unrelated:atom_mass"
    if isinstance(term, dict):
        term["@id"] = wrong
    else:
        fields["n_subgroup_conjugacy_classes"] = wrong
    assert differences(document, roundtrip(document)) == []
    problems = check_document(document)
    assert len(problems) == 1
    assert "n_subgroup_conjugacy_classes" in problems[0] and wrong in problems[0]

    # The class of a collection, a metadata term, a removed and an added term are compared too.
    document = _read(output)
    document["@context"]["data"]["@context"]["maximal_subgroup_relations"]["@id"] = f"{HTTK}datasets/spacegroups"
    assert any("maximal_subgroup_relations.@id" in line for line in check_document(document))
    document = _read(output)
    document["@context"]["creator"] = "urn:unrelated:creator"
    assert any("$.@context.creator" in line for line in check_document(document))
    document = _read(output)
    document["@context"]["extra_term"] = "urn:unrelated:extra"
    assert any("extra_term: appeared" in line for line in check_document(document))
    document = _read(output)
    del document["@context"]["versionNotes"]
    assert any("versionNotes: lost" in line for line in check_document(document))


def test_a_document_with_the_identifier_of_another_file_is_reported(tmp_path, monkeypatch, capsys) -> None:
    """Expansion and compaction keep any @id; the identifier is compared with the file's own."""
    from data_generators import validate_jsonld_roundtrip as gate

    def write(stem: str, field: str) -> Path:
        row = {"it_number": 1, field: {"dimension": 0, "coordinate_system": "fractional", "basis_vectors": []}}
        path = tmp_path / f"{stem}.json"
        write_jsonld_collections(path, {stem: [row]}, pretty=False)
        return path

    first = write("continuous_euclidean_normalizer_std", "continuous_normalizer")
    document = _read(first)
    assert gate.identifier_problems(document, first) == []
    assert gate.duplicate_identifier_problems({"a": "urn:x:1", "b": "urn:x:2", "c": None}) == {}
    assert gate.duplicate_identifier_problems({"a": "urn:x:1", "b": "urn:x:1", "c": "urn:x:2"}) == {
        "a": ["$.@id: 'urn:x:1' is also the identifier of b"],
        "b": ["$.@id: 'urn:x:1' is also the identifier of a"],
    }

    # A second file that claims the identifier of the first one round-trips,
    # and is reported for the wrong identifier and for the duplicate.
    second = tmp_path / "copy" / "isomorphic_subgroups_std.json"
    second.parent.mkdir()
    claimed = dict(document)
    assert differences(claimed, roundtrip(claimed)) == []
    second.write_text(json.dumps(claimed), encoding="utf-8")
    assert len(gate.identifier_problems(claimed, second)) == 1

    monkeypatch.setattr("sys.argv", ["validate_jsonld_roundtrip", str(first), "--workers", "1"])
    assert gate.main() == 0
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["validate_jsonld_roundtrip", str(first), str(second), "--workers", "1"])
    assert gate.main() == 1
    output = capsys.readouterr().out
    assert "is also the identifier of" in output
    assert f"FAIL {first}" in output and f"FAIL {second}" in output


def test_one_file_named_through_two_paths_is_checked_once(tmp_path, monkeypatch, capsys) -> None:
    """A file reached through a symbolic link is the same file, not a second one with its @id."""
    from data_generators import validate_jsonld_roundtrip as gate

    row = {
        "it_number": 1,
        "continuous_normalizer": {"dimension": 0, "coordinate_system": "fractional", "basis_vectors": []},
    }
    path = tmp_path / "data" / "continuous_euclidean_normalizer_std.json"
    path.parent.mkdir()
    write_jsonld_collections(path, {"continuous_euclidean_normalizer_std": [row]}, pretty=False)
    link = tmp_path / "link"
    link.symlink_to(path.parent, target_is_directory=True)
    through_link = link / path.name
    dotted = tmp_path / "data" / "." / path.name

    assert gate.distinct_files([path, through_link, dotted]) == ([path], [(through_link, path), (dotted, path)])
    missing = tmp_path / "missing.json"
    assert gate.distinct_files([missing, path, missing]) == ([missing, path, missing], [])

    monkeypatch.setattr("sys.argv", ["validate_jsonld_roundtrip", str(path), str(through_link), "--workers", "1"])
    assert gate.main() == 0
    output = capsys.readouterr().out
    assert f"SAME {through_link} is the file {path}, checked once" in output
    assert "is also the identifier of" not in output
    assert "1 of 1 files pass" in output

    # A copy is a distinct file: its shared identifier is still reported.
    copy = tmp_path / "copy" / path.name
    copy.parent.mkdir()
    copy.write_bytes(path.read_bytes())
    monkeypatch.setattr("sys.argv", ["validate_jsonld_roundtrip", str(path), str(copy), "--workers", "1"])
    assert gate.main() == 1
    assert "is also the identifier of" in capsys.readouterr().out


def test_a_file_named_through_a_link_checks_as_its_target_in_any_order(tmp_path, monkeypatch, capsys) -> None:
    """A symbolic link with another name is resolved before the decoder and the identifier are chosen."""
    from data_generators import validate_jsonld_roundtrip as gate

    row = {
        "it_number": 1,
        "continuous_normalizer": {"dimension": 0, "coordinate_system": "fractional", "basis_vectors": []},
    }
    path = tmp_path / "data" / "continuous_euclidean_normalizer_std.json.gz"
    path.parent.mkdir()
    write_jsonld_collections(path, {"continuous_euclidean_normalizer_std": [row]}, pretty=False)
    latest = tmp_path / "latest.json.gz"
    latest.symlink_to(path)
    # Without a .gz suffix the name of the link alone would select the plain-text decoder.
    plain = tmp_path / "current"
    plain.symlink_to(path)

    for names in ([latest, path], [path, latest], [plain, path], [latest], [plain]):
        arguments = [str(name) for name in names]
        monkeypatch.setattr("sys.argv", ["validate_jsonld_roundtrip", *arguments, "--workers", "1"])
        assert gate.main() == 0, arguments
        output = capsys.readouterr().out
        assert "1 of 1 files pass" in output, output
        assert "urn:data-generators:latest" not in output and "urn:data-generators:current" not in output


def test_sample_positions_are_deterministic_and_cover_field_combinations() -> None:
    rows = [{"a": 1} for _ in range(100)]
    rows[37] = {"a": 1, "rare": 2}
    positions = sample_positions(rows, 5)
    assert positions == sample_positions(rows, 5)
    assert positions[0] == 0 and positions[-1] == 99 and 37 in positions
    assert len(positions) == 6
    assert sample_positions(rows, 0) == list(range(100))
    assert sample_positions(rows[:3], 5) == [0, 1, 2]


_GENERATED_FILES = sorted(
    path
    for directory in (ROOT / "data", ROOT / "build-data")
    for path in directory.glob("*.json.gz")
    if path.name.removesuffix(".json.gz") not in dataset_shapes.LEGACY_UNVALIDATED_STEMS
)


@pytest.mark.parametrize("path", _GENERATED_FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_generated_files_round_trip(path) -> None:
    """Generated files that are present must round-trip (two records per collection here;
    ``make validate-json`` checks a larger sample and ``validate_jsonld_roundtrip --full`` everything)."""
    document = _read(path)
    if json_io.generating_software(document).get("schema:identifier") != "sha256:" + json_io._source_fingerprint():
        pytest.skip("file was written by other generator sources; rebuild it to test its context")
    assert check_document(document, records=2) == []


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


def _iris(value: Any, out: set[str]) -> set[str]:
    if isinstance(value, str):
        if value.startswith((HTTK, PROVISIONAL_TERM_BASE)):
            out.add(value)
    elif isinstance(value, dict):
        for item in value.values():
            _iris(item, out)
    elif isinstance(value, list):
        for item in value:
            _iris(item, out)
    return out


def _unmapped_fields(shape: dict, context: Any, prefix: str, out: set[str]) -> set[str]:
    """Collect declared record fields that ``context`` gives no term."""
    for name, subshape in shape["properties"].items():
        path = f"{prefix}.{name}" if prefix else name
        term = context.get(name) if isinstance(context, dict) else None
        if term is None:
            out.add(path)
            continue
        while subshape.get("type") == "array" and "anyOf" not in subshape:
            subshape = subshape["items"]
        if isinstance(subshape.get("properties"), dict) and json_io._value_form(subshape) == "node":
            nested = term.get("@context") if isinstance(term, dict) else None
            _unmapped_fields(subshape, nested or {}, path, out)
    return out


@pytest.mark.parametrize("collection", sorted(dataset_shapes.COLLECTION_SHAPES))
def test_every_declared_field_has_a_context_term(collection) -> None:
    shape, _ = dataset_shapes.COLLECTION_SHAPES[collection]
    term = _collection_term(collection)
    assert _unmapped_fields(shape, term["@context"], "", set()) == set()


def test_provisional_terms_are_the_listed_ones() -> None:
    """Terms outside the httk-schemas vocabulary are exactly those in the list file."""
    iris = _iris(json_io._context_with_metadata_prefixes(None), set())
    for collection in dataset_shapes.COLLECTION_SHAPES:
        _iris(_collection_term(collection), iris)
    provisional = {iri.removeprefix(PROVISIONAL_TERM_BASE) for iri in iris if iri.startswith(PROVISIONAL_TERM_BASE)}
    listed = _terms_without_httk_definition()
    name = TERMS_WITHOUT_HTTK_DEFINITION_FILE.name
    unlisted = sorted(provisional - listed)
    stale = sorted(listed - provisional)
    assert not unlisted, f"no httk-schemas definition yet; add these lines to tests/{name}:\n" + "\n".join(unlisted)
    assert not stale, f"defined in httk-schemas now, or no longer emitted; remove from tests/{name}:\n" + "\n".join(
        stale
    )


@pytest.mark.parametrize("collection", sorted(dataset_shapes.COLLECTION_SHAPES))
def test_every_emitted_httk_iri_resolves_in_httk_schemas(collection) -> None:
    """Type and property IRIs in the httk namespace must name definitions that exist in the bundled httk-schemas."""
    term = _collection_term(collection)
    iris = {iri for iri in _iris(term, set()) if iri.startswith(HTTK)}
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
