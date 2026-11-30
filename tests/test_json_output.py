"""Failed writes preserve datasets; reproducibility includes code and inputs."""

import gzip
import hashlib
import json
import sys

import pytest

from conftest import BUILD_DATA_DIR, generated_file
from data_generators import generate_std_concern_datasets, json_io


def _read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def test_atomic_output_and_deterministic_gzip(tmp_path):
    path = tmp_path / 'data.json.gz'
    json_io.write_json(path, {'value': '1/3'}, pretty=False)
    original = path.read_bytes()
    json_io.write_json(path, {'value': '1/3'}, pretty=False)
    assert path.read_bytes() == original
    with pytest.raises(TypeError):
        json_io.write_json(path, {'value': object()}, pretty=False)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def _write_pointgroup(output):
    json_io.write_jsonld_entries(
        output, {'1': {'hm_symbol': '1', 'order': 1}}, pretty=False, dataset_type='pointgroups'
    )


def test_provenance_and_reproducible_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv('SOURCE_DATE_EPOCH', '1000000000')
    json_io.reset_input_provenance()
    source = tmp_path / 'input.json'
    source.write_text('{"value": 1}')
    output = tmp_path / 'result.json.gz'

    json_io.load_json(source)
    _write_pointgroup(output)
    first = output.read_bytes()
    json_io.load_json(source)
    _write_pointgroup(output)
    assert output.read_bytes() == first

    document = _read(output)
    assert document['dcterms:created'] == '2001-09-09T01:46:40Z'
    # The input lies outside the repository, which is recorded as such.
    assert document['prov:wasDerivedFrom'][0]['schema:name'] == 'external:input.json'
    agent = document['prov:wasAttributedTo']
    assert agent['@type'] == 'prov:SoftwareAgent'
    assert agent['@id'] == 'https://github.com/httk/data-generators'
    assert 'cctbx-base==' in agent['schema:softwareRequirements']
    assert agent['schema:identifier'].startswith('sha256:')
    assert document['prov:wasGeneratedBy'] == {
        '@type': 'prov:Activity',
        'prov:endedAtTime': '2001-09-09T01:46:40Z',
        'prov:wasAssociatedWith': {'@id': agent['@id']},
    }
    assert json_io.generating_software(document) is agent

    source.write_text('{"value": 3}')
    json_io.load_json(source)
    _write_pointgroup(output)
    assert output.read_bytes() != first


def test_inputs_of_one_output_are_not_attributed_to_the_next(tmp_path):
    json_io.reset_input_provenance()
    first_input = tmp_path / 'a.json'
    second_input = tmp_path / 'b.json'
    first_input.write_text('{}')
    second_input.write_text('{}')

    json_io.load_json(first_input)
    _write_pointgroup(tmp_path / 'first.json.gz')
    json_io.load_json(second_input)
    _write_pointgroup(tmp_path / 'second.json.gz')
    _write_pointgroup(tmp_path / 'third.json.gz')

    def names(path):
        return [item['schema:name'] for item in _read(path).get('prov:wasDerivedFrom', [])]

    assert names(tmp_path / 'first.json.gz') == ['external:a.json']
    assert names(tmp_path / 'second.json.gz') == ['external:b.json']
    assert names(tmp_path / 'third.json.gz') == []


def test_std_concern_datasets_record_only_their_own_input(tmp_path, monkeypatch):
    """Emitting all concern datasets in one process (the documented default) keeps provenance apart."""
    for filename in ('baernighausen_std', 'backward_lift_criteria_std', 'isomorphic_subgroups_std'):
        generated_file(f'build-data/{filename}.json.gz')
    generated_file('build-data/continuous_euclidean_normalizer_std.json.gz')
    monkeypatch.setattr(
        sys,
        'argv',
        ['generate_std_concern_datasets', '--output-dir', str(tmp_path), '--build-data-dir', str(BUILD_DATA_DIR)],
    )
    json_io.reset_input_provenance()
    generate_std_concern_datasets.main()
    for stem in generate_std_concern_datasets._DATASETS:
        document = _read(tmp_path / f'{stem}.json.gz')
        assert [item['schema:name'] for item in document['prov:wasDerivedFrom']] == [f'build-data/{stem}.json.gz']
        (collection,) = document['data']
        assert document['@context']['data']['@context'][collection]['@id'].endswith('/datasets/transformations')


def test_empty_source_date_epoch_means_unset(tmp_path, monkeypatch):
    monkeypatch.setenv('SOURCE_DATE_EPOCH', '')
    document = json_io._build_jsonld_header(
        tmp_path / 'example.json.gz', context=None, title=None, description=None, dataset_id=None
    )
    assert document['dcterms:created'].endswith('Z')


def test_dataset_identifiers(tmp_path):
    def identifier(path, dataset_id=None):
        return json_io._build_jsonld_header(path, context=None, title=None, description=None, dataset_id=dataset_id)[
            '@id'
        ]

    version = json_io._load_project_metadata()['version']
    assert (
        identifier(tmp_path / 'data' / 'baernighausen_std.json.gz')
        == f'urn:data-generators:baernighausen_std/{version}'
    )
    # The intermediate build product of the same name is a different dataset.
    assert (
        identifier(tmp_path / 'build-data' / 'baernighausen_std.json.gz')
        == f'urn:data-generators:build:baernighausen_std/{version}'
    )
    # An explicit identifier also carries the version, exactly once.
    explicit = 'urn:data-generators:spacegroup_symbols'
    assert identifier(tmp_path / 'spacegroup_symbols.json.gz', explicit) == f'{explicit}/{version}'
    assert identifier(tmp_path / 'spacegroup_symbols.json.gz', f'{explicit}/{version}') == f'{explicit}/{version}'


def test_comment_credits_libraries_in_plain_text(tmp_path):
    document = json_io._build_jsonld_header(
        tmp_path / 'symmetry_basics.json.gz', context=None, title=None, description=None, dataset_id=None
    )
    comment = document['rdfs:comment']
    for library in ('cctbx', 'spglib', 'spgrep'):
        assert library in comment
    assert '](' not in comment and '[' not in comment


def test_release_provenance_rejects_stale_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(json_io, '_repo_root', lambda: tmp_path)
    monkeypatch.setattr(json_io, '_source_fingerprint', lambda: 'current')
    source = tmp_path / 'input.json'
    source.write_text('{}')

    document = {
        'prov:wasAttributedTo': {
            '@type': 'prov:SoftwareAgent',
            'schema:identifier': 'sha256:current',
            'schema:softwareRequirements': json_io._software_requirements(),
        },
        'prov:wasDerivedFrom': [
            {'schema:name': 'input.json', '@id': 'urn:sha256:' + hashlib.sha256(b'{}').hexdigest()}
        ],
    }
    json_io.validate_generation_provenance(document)
    # Files written before the PROV keys were corrected carry the agent under wasGeneratedBy.
    legacy = {'prov:wasGeneratedBy': document['prov:wasAttributedTo'], 'prov:wasDerivedFrom': []}
    json_io.validate_generation_provenance(legacy)

    source.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='input has changed'):
        json_io.validate_generation_provenance(document)
    external = dict(
        document, **{'prov:wasDerivedFrom': [{'schema:name': 'external:elsewhere.json', '@id': 'urn:sha256:0'}]}
    )
    with pytest.raises(ValueError, match='outside the repository'):
        json_io.validate_generation_provenance(external)
    document['prov:wasAttributedTo']['schema:identifier'] = 'sha256:old'
    with pytest.raises(ValueError, match='fingerprint'):
        json_io.validate_generation_provenance(document)


def test_source_fingerprint_covers_sources_and_schema_definitions(tmp_path, monkeypatch):
    """The fingerprint that is actually written changes with generator code and httk-schemas."""
    (tmp_path / 'src' / 'data_generators').mkdir(parents=True)
    defs = tmp_path / 'dependencies' / 'schemas' / 'httk-schemas' / 'defs' / 'v0.1'
    (defs / 'properties' / 'spacegroups').mkdir(parents=True)
    module = tmp_path / 'src' / 'data_generators' / 'module.py'
    definition = defs / 'properties' / 'spacegroups' / 'symops.json'
    ignored = defs / 'properties' / 'spacegroups' / 'symops.md'
    for path, text in (
        (tmp_path / 'Makefile', ''),
        (tmp_path / 'pyproject.toml', ''),
        (module, 'a'),
        (definition, '{}'),
    ):
        path.write_text(text)
    monkeypatch.setattr(json_io, '_repo_root', lambda: tmp_path)

    base = json_io._source_fingerprint()
    ignored.write_text('documentation only')
    assert json_io._source_fingerprint() == base
    module.write_text('b')
    changed_source = json_io._source_fingerprint()
    assert changed_source != base
    definition.write_text('{"type": "array"}')
    assert json_io._source_fingerprint() not in {base, changed_source}


def test_new_generation_metadata_has_a_closed_valid_schema(tmp_path):
    from jsonschema import Draft202012Validator

    from data_generators.jsonld_to_schema import build_schema_with_data_wrapper

    document = json_io._build_jsonld_header(
        tmp_path / 'example.json.gz', context=None, title=None, description=None, dataset_id=None
    )
    document['data'] = {}
    schema = build_schema_with_data_wrapper(
        document, 'urn:test:schema', 'https://schemas.httk.org/defs/v0.1', False, False
    )
    Draft202012Validator(schema).validate(document)


def test_list_to_map_conversion_refuses_to_lose_records():
    convert = json_io._denormalize_dynamic_lists
    assert convert({'transformations_per_hm_entry': [{'hm_entry': 'A', 'v': 1}]}) == {
        'transformations_per_hm_entry': {'A': {'v': 1}}
    }
    with pytest.raises(ValueError, match="duplicate hm_entry 'A'"):
        convert({'transformations_per_hm_entry': [{'hm_entry': 'A', 'v': 1}, {'hm_entry': 'A', 'v': 2}]})
    with pytest.raises(ValueError, match="without key field 'hm_entry'"):
        convert({'transformations_per_hm_entry': [{'v': 3}]})
    with pytest.raises(ValueError, match="duplicate Wyckoff letter 'a'"):
        convert({'wyckoff': [{'letter': 'a'}, {'letter': 'a'}]})
    with pytest.raises(ValueError, match="without a 'letter'"):
        convert({'wyckoff': [{'multiplicity': 1}]})
    with pytest.raises(ValueError, match='duplicate target group'):
        convert(
            {'baernighausen': [{'target_it_number': 2, 'transforms': []}, {'target_it_number': 2, 'transforms': []}]}
        )
    with pytest.raises(ValueError, match='without any of the key fields'):
        convert({'baernighausen': [{'transforms': []}]})
    with pytest.raises(ValueError, match="duplicate splits parent 'a'"):
        convert({'wyckoff_splitting': [{'parent': 'a', 'splits': []}, {'parent': 'a', 'splits': []}]})
    with pytest.raises(ValueError, match='duplicate supergroup IT number'):
        convert(
            {
                'maximal_subgroup_relations': [
                    {'supergroup_it_number': 1, 'relations': []},
                    {'supergroup_it_number': 1, 'relations': []},
                ]
            }
        )


def test_several_transforms_with_the_same_index_stay_a_list():
    """One target may have several transforms of equal index (conjugacy classes)."""
    transforms = [{'index': 2, 'conjugacy_class': 1}, {'index': 2, 'conjugacy_class': 2}]
    converted = json_io._denormalize_dynamic_lists(
        {'baernighausen': [{'target_it_number': 14, 'transforms': transforms}]}
    )
    assert converted == {'baernighausen': {'14': transforms}}
