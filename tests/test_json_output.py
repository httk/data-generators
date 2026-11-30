"""Failed writes preserve datasets; reproducibility includes code and inputs."""

import gzip
import json

import pytest

from data_generators import json_io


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


def test_provenance_and_reproducible_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv('SOURCE_DATE_EPOCH', '1000000000')
    monkeypatch.setattr(json_io, '_INPUT_PROVENANCE', {})
    source = tmp_path / 'input.json'
    source.write_text('{"value": 1}')
    json_io.load_json(source)
    output = tmp_path / 'result.json.gz'
    json_io.write_jsonld_entries(
        output, {'1': {'hm_symbol': '1', 'order': 1}}, pretty=False, dataset_type='pointgroups'
    )
    first = output.read_bytes()
    json_io.write_jsonld_entries(
        output, {'1': {'hm_symbol': '1', 'order': 1}}, pretty=False, dataset_type='pointgroups'
    )
    assert output.read_bytes() == first
    document = json.loads(gzip.decompress(first))
    assert document['dcterms:created'] == '2001-09-09T01:46:40Z'
    assert document['prov:wasDerivedFrom'][0]['schema:name'] == 'input.json'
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
    json_io.write_jsonld_entries(
        output, {'1': {'hm_symbol': '1', 'order': 1}}, pretty=False, dataset_type='pointgroups'
    )
    assert output.read_bytes() != first


def test_release_provenance_rejects_stale_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(json_io, '_repo_root', lambda: tmp_path)
    monkeypatch.setattr(json_io, '_source_fingerprint', lambda: 'current')
    source = tmp_path / 'input.json'
    source.write_text('{}')
    import hashlib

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
    document['prov:wasAttributedTo']['schema:identifier'] = 'sha256:old'
    with pytest.raises(ValueError, match='fingerprint'):
        json_io.validate_generation_provenance(document)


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
