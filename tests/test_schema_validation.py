"""The dataset schema gate must reject structurally damaged data.

The published payloads are re-wrapped with the current JSON-LD writer, so the
tests exercise the current header, context and schema code against real data
whether or not ``data/`` was rebuilt after the last source change.
"""

from __future__ import annotations

import copy
import gzip
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from conftest import ROOT, SCHEMA_DEFS_DIR, generated_file
from data_generators import dataset_shapes, json_io
from data_generators import validate_dataset_schemas as gate
from data_generators.jsonld_to_schema import (
    UnregisteredDatasetError,
    build_schema_with_data_wrapper,
)

SCHEMA_BASE = gate.DEFAULT_SCHEMA_BASE

# Datasets small enough to validate in full many times.
SMALL_DATASETS = (
    "maximal_subgroup_relations",
    "spacegroup_symbols",
    "spacegroup_setting_transforms",
    "continuous_euclidean_normalizer_std",
    "affine_normalizer_cosets",
)


def _load_json_gz(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def registry():
    return gate.build_registry(gate.build_ref_store(SCHEMA_DEFS_DIR, SCHEMA_BASE))


@pytest.fixture(scope="module")
def rewrapped(tmp_path_factory):
    """Return ``load(stem) -> (path, document, schema)`` for freshly re-wrapped datasets."""
    directory = tmp_path_factory.mktemp("rewrapped")
    cache: dict[str, tuple[Path, dict, dict]] = {}

    def load(stem: str) -> tuple[Path, dict, dict]:
        if stem not in cache:
            source = generated_file(f"data/{stem}.json.gz")
            original = _load_json_gz(source)
            json_io.reset_input_provenance()
            json_io.load_json(source)  # records the source as the derivation input
            path = directory / f"{stem}.json.gz"
            json_io.write_jsonld_collections(path, {**original["data"], **original.get("indicies", {})}, pretty=False)
            document = _load_json_gz(path)
            schema = build_schema_with_data_wrapper(document, "urn:test:schema", SCHEMA_BASE, False, False, stem=stem)
            cache[stem] = (path, document, schema)
        return cache[stem]

    return load


@pytest.mark.parametrize("stem", SMALL_DATASETS)
def test_published_dataset_passes_the_gate(stem, rewrapped, registry):
    _, document, schema = rewrapped(stem)
    assert gate.validate_document(stem, document, schema, registry, stem) == []


def _set(path: list, value) -> Callable[[dict], None]:
    def mutate(document: dict) -> None:
        target = document
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = value

    return mutate


def _drop(path: list) -> Callable[[dict], None]:
    def mutate(document: dict) -> None:
        target = document
        for part in path[:-1]:
            target = target[part]
        del target[path[-1]]

    return mutate


def _rename(path: list, new_name: str) -> Callable[[dict], None]:
    def mutate(document: dict) -> None:
        target = document
        for part in path[:-1]:
            target = target[part]
        target[new_name] = target.pop(path[-1])

    return mutate


def _swap_index_targets(index_name: str) -> Callable[[dict], None]:
    def mutate(document: dict) -> None:
        index = document["indicies"][index_name]
        first, second = list(index)[:2]
        index[first], index[second] = index[second], index[first]

    return mutate


_M = "maximal_subgroup_relations"
_M_INDEX = "index_supergroup_it_number_to_maximal_subgroup_relations"
_Y = "spacegroup_symbols"
_A = "affine_normalizer_cosets"
_A_COSET = ["data", "affine_normalizer_coset_data", 1, "affine_normalizer_cosets", 0, "affine_transformation"]
_C = "continuous_euclidean_normalizer_std"
_T = "spacegroup_setting_transforms"

# (dataset, description, mutation, text expected in the reported failure)
MUTATIONS: list[tuple[str, str, Callable[[dict], None], str]] = [
    (_M, "relation index as string", _set(["data", _M, 1, "relations", 0, "index"], "2"), "relations[0].index"),
    (
        _M,
        "relation field renamed",
        _rename(["data", _M, 1, "relations", 0, "subgroup_it_number"], "it_number"),
        "relations[0]",
    ),
    (_M, "unknown record field", _set(["data", _M, 1, "foo"], 1), "'foo' was unexpected"),
    (_M, "relations deleted", _drop(["data", _M, 1, "relations"]), "'relations' is a required property"),
    (_M, "IT number out of range", _set(["data", _M, 1, "supergroup_it_number"], 999), "supergroup_it_number"),
    (_M, "unknown subgroup type", _set(["data", _M, 1, "relations", 0, "subgroup_type"], "x"), "subgroup_type"),
    (_M, "unknown k subtype", _set(["data", _M, 1, "relations", 0, "k_subtype"], "other"), "k_subtype"),
    (_M, "collection emptied", _set(["data", _M], []), f"$.data.{_M}"),
    (_M, "index position out of range", _set(["indicies", _M_INDEX, "1"], 9999), f"indicies.{_M_INDEX}"),
    (_M, "index reduced to one key", _set(["indicies", _M_INDEX], {"1": 0}), f"indicies.{_M_INDEX}"),
    (_M, "index points at wrong rows", _swap_index_targets(_M_INDEX), f"indicies.{_M_INDEX}"),
    (_M, "index removed", _drop(["indicies", _M_INDEX]), _M_INDEX),
    (_M, "unknown top-level key", _set(["zzz"], 1), "zzz"),
    (_M, "creation time is not a date-time", _set(["dcterms:created"], "yesterday"), "dcterms:created"),
    (_M, "issue date is not a date", _set(["dcterms:issued"], "2026-13-45"), "dcterms:issued"),
    (_M, "license is not a URI", _set(["dcterms:license"], "not a uri"), "dcterms:license"),
    (_M, "derivation dropped", _drop(["prov:wasDerivedFrom"]), "prov:wasDerivedFrom"),
    (_M, "software agent dropped", _drop(["prov:wasAttributedTo"]), "prov:wasAttributedTo"),
    (
        _M,
        "source fingerprint dropped",
        _drop(["prov:wasAttributedTo", "schema:identifier"]),
        "schema:identifier",
    ),
    (_Y, "symbol as integer", _set(["data", _Y, 3, "hm_short"], 5), "hm_short"),
    (_Y, "unknown record field", _set(["data", _Y, 3, "foo"], 5), "'foo' was unexpected"),
    (_Y, "key field dropped", _drop(["data", _Y, 3, "hall_entry"]), "hall_entry"),
    (_Y, "IT number zero", _set(["data", _Y, 3, "it_number"], 0), "it_number"),
    (_A, "matrix entry as float", _set([*_A_COSET, "matrix", 0, 0], 0.5), "matrix[0][0]"),
    (_A, "matrix with two rows", _drop([*_A_COSET, "matrix", 2]), "affine_transformation.matrix"),
    (_A, "matrix entry not a rational", _set([*_A_COSET, "matrix", 0, 0], "abc"), "matrix[0][0]"),
    (_A, "vector with two entries", _drop([*_A_COSET, "vector", 2]), "affine_transformation.vector"),
    (
        _A,
        "unknown record field",
        _set(["data", "affine_normalizer_coset_data", 1, "foo"], 1),
        "'foo' was unexpected",
    ),
    (_A, "key field dropped", _drop(["data", "affine_normalizer_coset_data", 1, "hall_entry"]), "hall_entry"),
    (
        _A,
        "unknown crystal system",
        _set(["data", "affine_normalizer_coset_data", 1, "crystal_system"], "rhombic"),
        "crystal_system",
    ),
    (_C, "dimension dropped", _drop(["data", _C, 1, "continuous_normalizer", "dimension"]), "dimension"),
    (_C, "IT number as string", _set(["data", _C, 1, "it_number"], "2"), "it_number"),
    (_A, "rational not in lowest terms", _set([*_A_COSET, "vector", 0], "2/4"), "rational '2/4' must be written '1/2'"),
    (_A, "integer written as a fraction", _set([*_A_COSET, "matrix", 0, 0], "3/1"), "must be written '3'"),
    (_A, "negative zero", _set([*_A_COSET, "matrix", 0, 0], "-0"), "must be written '0'"),
    (
        _A,
        "count of listed cosets inconsistent",
        _set(["data", "affine_normalizer_coset_data", 1, "n_cosets"], 9999),
        "n_cosets: states 9999, but affine_normalizer_cosets has",
    ),
    (
        _A,
        "count of distinct cosets inconsistent",
        _set(["data", "affine_normalizer_coset_data", 1, "n_distinct_orthogonal_cosets"], 9999),
        "n_distinct_orthogonal_cosets: states 9999, but orthogonal_affine_normalizer_cosets has",
    ),
    (
        _A,
        "coset entry removed without updating the count",
        _drop(["data", "affine_normalizer_coset_data", 1, "affine_normalizer_cosets", 0]),
        "n_cosets: states",
    ),
    (
        _C,
        "dimension inconsistent with the basis vectors",
        _set(["data", _C, 1, "continuous_normalizer", "dimension"], 3),
        "dimension: states 3, but basis_vectors has 0 entries",
    ),
    (_T, "vector dropped", _drop(["data", _T, 1, "affine_transformation", "vector"]), "vector"),
    (_T, "unknown record field", _set(["data", _T, 1, "foo"], 1), "'foo' was unexpected"),
]


@pytest.mark.parametrize(
    ("stem", "mutate", "expected"),
    [pytest.param(stem, mutate, expected, id=f"{stem}: {label}") for stem, label, mutate, expected in MUTATIONS],
)
def test_gate_rejects_mutation(stem, mutate, expected, rewrapped, registry):
    _, document, schema = rewrapped(stem)
    damaged = copy.deepcopy(document)
    mutate(damaged)
    failures = gate.validate_document(stem, damaged, schema, registry, stem, max_errors=3)
    assert failures, "mutation was accepted"
    assert any(expected in failure for failure in failures), failures


def test_gate_requires_the_identifier_of_the_file(tmp_path):
    # The schema accepts any identifier; a document that carries the @id of
    # another dataset would be merged with it by an RDF consumer.
    row = {"it_number": 1, "continuous_normalizer": {"dimension": 0, "coordinate_system": "fractional"}}
    row["continuous_normalizer"]["basis_vectors"] = []
    public = tmp_path / "data" / "continuous_euclidean_normalizer_std.json"
    build = tmp_path / "build-data" / "continuous_euclidean_normalizer_std.json"
    for path in (public, build):
        path.parent.mkdir()
        json_io.write_jsonld_collections(path, {"continuous_euclidean_normalizer_std": [row]}, pretty=False)
    document = json.loads(public.read_text(encoding="utf-8"))
    assert gate.identifier_problems(document, public) == []
    assert gate.identifier_problems(json.loads(build.read_text(encoding="utf-8")), build) == []
    assert json_io.dataset_identifier(public) != json_io.dataset_identifier(build)

    other = json_io.dataset_identifier(tmp_path / "data" / "isomorphic_subgroups_std.json")
    document["@id"] = other
    problems = gate.identifier_problems(document, public)
    assert len(problems) == 1
    assert other in problems[0] and json_io.dataset_identifier(public) in problems[0]
    del document["@id"]
    assert len(gate.identifier_problems(document, public)) == 1
    # A build product stored under the name of the public file is not that file.
    assert len(gate.identifier_problems(json.loads(build.read_text(encoding="utf-8")), public)) == 1


def test_the_identifier_follows_the_declared_version_and_provenance_the_project_version(tmp_path, monkeypatch):
    # A file written at the current version stays valid after a version bump:
    # its @id agrees with the version it declares.  Only the current-build
    # provenance check (--check-provenance) asks for the project version.
    from data_generators import validate_jsonld_roundtrip as roundtrip_gate

    row = {"it_number": 1, "continuous_normalizer": {"dimension": 0, "coordinate_system": "fractional"}}
    row["continuous_normalizer"]["basis_vectors"] = []
    path = tmp_path / "data" / "continuous_euclidean_normalizer_std.json"
    path.parent.mkdir()
    json_io.write_jsonld_collections(path, {"continuous_euclidean_normalizer_std": [row]}, pretty=False)
    document = json.loads(path.read_text(encoding="utf-8"))
    written = document["version"]
    assert document["@id"] == json_io.dataset_identifier(path, version=written)
    assert gate.identifier_problems(document, path, current_version=True) == []

    metadata = json_io._load_project_metadata()
    monkeypatch.setattr(json_io, "_load_project_metadata", lambda: {**metadata, "version": written + ".post1"})
    assert gate.identifier_problems(document, path) == []
    assert roundtrip_gate.identifier_problems(document, path) == []
    (problem,) = gate.identifier_problems(document, path, current_version=True)
    assert (
        problem
        == f"$.version: the document declares version {written!r}, the checked-out project is {written + '.post1'!r}"
    )

    # The declared version and the identifier must agree with each other.
    relabelled = dict(document, version=written + ".post1")
    (problem,) = gate.identifier_problems(relabelled, path)
    assert problem.startswith("$.@id:") and f"at version {written + '.post1'!r}" in problem
    assert len(roundtrip_gate.identifier_problems(relabelled, path)) == 1
    assert gate.identifier_problems(relabelled, path, current_version=True)[0].startswith("$.@id:")
    without = {key: value for key, value in document.items() if key != "version"}
    (problem,) = gate.identifier_problems(without, path)
    assert problem.startswith("$.version: declared version is None")


def test_unknown_field_message_points_at_the_shape_registry(rewrapped, registry):
    _, document, schema = rewrapped(_M)
    damaged = copy.deepcopy(document)
    damaged["data"][_M][0]["new_field"] = 1
    (failure,) = gate.validate_document(_M, damaged, schema, registry, _M)
    assert "$.data.maximal_subgroup_relations[0]" in failure
    assert "'new_field' was unexpected" in failure
    assert "dataset_shapes.py" in failure


def test_schema_does_not_depend_on_the_instance(rewrapped):
    """Required fields and shapes come from dataset_shapes, not from the validated file."""
    _, document, schema = rewrapped(_M)
    emptied = copy.deepcopy(document)
    emptied["data"][_M] = []
    emptied["indicies"] = {}
    from_emptied = build_schema_with_data_wrapper(emptied, "urn:test:schema", SCHEMA_BASE, False, False, stem=_M)
    assert from_emptied == schema


def test_unregistered_dataset_has_no_schema(rewrapped):
    _, document, _ = rewrapped(_M)
    with pytest.raises(UnregisteredDatasetError, match="dataset_shapes.py"):
        build_schema_with_data_wrapper(document, "urn:test:schema", SCHEMA_BASE, False, False, stem="unheard_of")


def test_every_collection_and_index_is_registered():
    for stem, (collections, indices) in dataset_shapes.DATASET_SHAPES.items():
        assert set(collections) <= set(dataset_shapes.COLLECTION_SHAPES), stem
        assert set(indices) <= set(dataset_shapes.INDEX_SPECS), stem
        assert set(indices) <= json_io._INDEX_COLLECTION_FIELDS, stem
        for index in indices:
            assert dataset_shapes.INDEX_SPECS[index].collection in collections, (stem, index)
    registered = {index for _, indices in dataset_shapes.DATASET_SHAPES.values() for index in indices}
    assert registered == json_io._INDEX_COLLECTION_FIELDS


def test_index_integrity_reports_each_kind_of_damage():
    rows = [{"hm_entry": "A", "hm_entry_aliases": ["A1"]}, {"hm_entry": "B"}]

    def problems(index):
        document = {"data": {"spacegroup_symbols": rows}, "indicies": {"index_hm_entry_to_spacegroup_symbols": index}}
        found = dataset_shapes.check_index_integrity(document, "spacegroup_symbols")
        return [line for line in found if "index_hm_entry_to_spacegroup_symbols" in line]

    assert problems({"A": 0, "A1": 0, "B": 1}) == []
    assert "outside" in problems({"A": 0, "A1": 0, "B": 7})[0]
    assert "whose hm_entry is 'A'" in problems({"A": 0, "A1": 0, "B": 0})[0]
    assert "missing" in problems({"A": 0, "B": 1})[0]
    assert "match no row" in " ".join(problems({"A": 0, "A1": 0, "B": 1, "C": 1}))


def test_value_integrity_reports_unreduced_rationals_and_wrong_counts():
    identity = [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]

    def operation(vector):
        return {"affine_transformation": {"matrix": identity, "vector": vector, "xyz": "x,y,z"}}

    def problems(**changes):
        row = {
            "n_symops": 2,
            "n_centering_translations": 2,
            "n_pointgroup_symops": 1,
            "symops": [operation(["0", "0", "0"]), operation(["1/2", "1/2", "1/2"])],
            "symops_mod_centering": [operation(["0", "0", "0"])],
            "centering_translations": [["0", "0", "0"], ["1/2", "1/2", "1/2"]],
            "wyckoff": [{"multiplicity": 2, "orbit": [{"matrix": identity, "vector": ["0", "0", "0"]}] * 2}],
            **changes,
        }
        return dataset_shapes.check_value_integrity(
            {"data": {"spacegroups": [row], "pointgroups": []}}, "symmetry_basics"
        )

    assert problems() == []
    assert problems(n_symops=9999) == [
        "data.spacegroups[0].n_symops: states 9999, but symops has 2 entries",
        "data.spacegroups[0].n_symops: states 9999, but n_centering_translations x n_pointgroup_symops = 2",
    ]
    assert problems(n_pointgroup_symops=2) == [
        "data.spacegroups[0].n_pointgroup_symops: states 2, but symops_mod_centering has 1 entries",
        "data.spacegroups[0].n_symops: states 2, but n_centering_translations x n_pointgroup_symops = 4",
    ]
    assert problems(centering_translations=[["0", "0", "0"], ["2/4", "1/2", "6/3"]]) == [
        "data.spacegroups[0].centering_translations[1][0]: rational '2/4' must be written '1/2'",
        "data.spacegroups[0].centering_translations[1][2]: rational '6/3' must be written '2'",
    ]
    assert problems(wyckoff=[{"multiplicity": 4, "orbit": []}]) == [
        "data.spacegroups[0].wyckoff[0].multiplicity: states 4, but orbit has 0 entries"
    ]
    # Missing or mistyped fields are the schema's business, not reported twice here.
    assert problems(n_symops="2", symops=None) == []
    # JSON Schema accepts 9999.0 as an integer; it must not slip past the count comparison.
    assert problems(n_symops=9999.0) == ["data.spacegroups[0].n_symops: integer written as the real number 9999.0"]
    assert problems(n_symops=2.0) == ["data.spacegroups[0].n_symops: integer written as the real number 2.0"]

    # At most five places per field of a collection.
    many = [["2/4", "0", "0"]] * 40
    assert (
        len(problems(centering_translations=many, n_centering_translations=40, n_pointgroup_symops=1, n_symops=2)) == 6
    )
    reported = problems(centering_translations=many, n_centering_translations=40)
    assert sum("rational" in line for line in reported) == 5


def test_value_integrity_compares_class_sizes_with_their_members():
    def problems(size, members):
        group = {
            "order": 2,
            "symops": [{}, {}],
            "n_conjugacy_classes": 1,
            "conjugacy_classes": [{"size": size, "members": members, "representative": 0}],
        }
        return dataset_shapes.check_value_integrity(
            {"data": {"spacegroups": [], "pointgroups": [group]}}, "symmetry_basics"
        )

    assert problems(2, [0, 1]) == []
    assert problems(2, [0]) == ["data.pointgroups[0].conjugacy_classes[0].size: states 2, but members has 1 entries"]
    assert problems(1.0, [0]) == [
        "data.pointgroups[0].conjugacy_classes[0].size: integer written as the real number 1.0"
    ]


def test_integer_enumerations_are_integers_for_the_value_check():
    # Every enumeration of integers carries the integer type, so that a value
    # such as 0.0, which JSON Schema accepts for enum [0, 1, 2, 3], is reported.
    def integer_enums(shape, path="", seen=None):
        seen = set() if seen is None else seen
        if not isinstance(shape, dict) or id(shape) in seen:
            return
        seen.add(id(shape))
        values = shape.get("enum")
        if values and all(isinstance(value, int) and not isinstance(value, bool) for value in values):
            yield path, shape
        for key, sub in shape.items():
            if isinstance(sub, dict):
                yield from integer_enums(sub, f"{path}.{key}", seen)
            elif isinstance(sub, list):
                for position, item in enumerate(sub):
                    yield from integer_enums(item, f"{path}.{key}[{position}]", seen)

    found = []
    for collection, (shape, _) in dataset_shapes.COLLECTION_SHAPES.items():
        for path, enumeration in integer_enums(shape, collection):
            found.append(path)
            assert enumeration.get("type") == "integer", path
    assert any(path.endswith("continuous_normalizer.properties.dimension") for path in found)
    assert dataset_shapes.enum("a", "b") == {"enum": ["a", "b"]}
    assert dataset_shapes.enum(None, "a") == {"enum": [None, "a"]}

    def problems(dimension, vectors):
        row = {
            "it_number": 1,
            "continuous_normalizer": {
                "dimension": dimension,
                "coordinate_system": "fractional",
                "basis_vectors": vectors,
            },
        }
        return dataset_shapes.check_value_integrity(
            {"data": {"continuous_euclidean_normalizer_std": [row]}}, "continuous_euclidean_normalizer_std"
        )

    three = [["0", "0", "1"], ["0", "1", "0"], ["1", "0", "0"]]
    where = "data.continuous_euclidean_normalizer_std[0].continuous_normalizer.dimension"
    assert problems(3, three) == []
    assert problems(0.0, three) == [f"{where}: integer written as the real number 0.0"]
    assert problems(3.0, three) == [f"{where}: integer written as the real number 3.0"]
    assert problems(0, three) == [f"{where}: states 0, but basis_vectors has 3 entries"]


def test_count_declarations_are_checked_when_made():
    record = dataset_shapes.obj({"n_items": dataset_shapes.COUNT, "items": dataset_shapes.arr(dataset_shapes.STRING)})
    dataset_shapes.declare_counts(record, n_items="items")
    assert record[dataset_shapes.COUNTS_KEY] == [["n_items", "length", "items"]]
    with pytest.raises(KeyError, match="names a field the record does not have"):
        dataset_shapes.declare_counts(record, n_items="no_such_array")
    with pytest.raises(KeyError, match="names a field the record does not have"):
        dataset_shapes.declare_counts(record, n_missing="items")
    with pytest.raises(ValueError, match="malformed count relation"):
        dataset_shapes.declare_counts(record, n_items=("distinct", "items"))
    with pytest.raises(ValueError, match="malformed count relation"):
        dataset_shapes.declare_counts(record, n_items=("sum", "items"))
    assert dataset_shapes.canonical_rational("-3/6") == "-1/2"


def test_format_checks_do_not_need_optional_packages():
    checker = gate.build_format_checker()
    checker.check("2026-01-02T03:04:05Z", "date-time")
    checker.check("https://creativecommons.org/licenses/by/4.0/", "uri")
    checker.check("urn:sha256:00", "uri")
    for value, name in (
        ("yesterday", "date-time"),
        ("2026-01-02", "date-time"),
        ("2026-02-30", "date"),
        ("not a uri", "uri"),
        ("no-scheme/path", "uri"),
    ):
        with pytest.raises(Exception, match="not a|is not"):
            checker.check(value, name)


def _run(module: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=False, capture_output=True, text=True)


def test_command_line_gate_end_to_end(tmp_path, rewrapped):
    source, document, _ = rewrapped(_Y)
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    data_file = data_dir / source.name
    data_file.write_bytes(source.read_bytes())

    generated = _run(
        "data_generators.jsonld_to_schema",
        str(data_file),
        "--output",
        str(schema_dir / f"{_Y}.schema.json"),
    )
    assert generated.returncode == 0, generated.stderr or generated.stdout

    arguments = ("--data-dir", str(data_dir), "--schema-dir", str(schema_dir), "--file", data_file.name)
    accepted = _run("data_generators.validate_dataset_schemas", *arguments)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr
    assert "All checks passed" in accepted.stdout

    damaged = copy.deepcopy(document)
    damaged["indicies"]["index_hall_entry_to_spacegroup_symbols"]["p_1"] = "0"
    with gzip.open(data_file, "wt", encoding="utf-8") as handle:
        json.dump(damaged, handle)
    rejected = _run("data_generators.validate_dataset_schemas", *arguments)
    assert rejected.returncode != 0
    assert data_file.name in rejected.stdout
    assert "Total failures:" in rejected.stdout


def test_schema_generator_rejects_files_it_cannot_describe(tmp_path):
    plain = tmp_path / "spgpinfo_sitesym_orbits_affine.json"
    plain.write_text('{"1": {}}', encoding="utf-8")
    result = _run("data_generators.jsonld_to_schema", str(plain), "--dry-run")
    assert result.returncode == 1
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr


def test_gate_skips_the_legacy_file_and_reports_missing_schemas(tmp_path, rewrapped):
    source, _, _ = rewrapped(_Y)
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    (data_dir / source.name).write_bytes(source.read_bytes())
    with gzip.open(data_dir / "spgpinfo_sitesym_orbits_affine.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"1": {}}, handle)
    result = _run(
        "data_generators.validate_dataset_schemas", "--data-dir", str(data_dir), "--schema-dir", str(schema_dir)
    )
    assert result.returncode == 1
    assert "Skipping legacy file without a schema: spgpinfo_sitesym_orbits_affine.json.gz" in result.stdout
    assert f"{source.name}: missing generated schema" in result.stdout
    assert "spgpinfo_sitesym_orbits_affine.json.gz: missing" not in result.stdout
    # Every other published dataset is reported as absent rather than silently ignored.
    assert "symmetry_basics: published dataset is missing" in result.stdout
