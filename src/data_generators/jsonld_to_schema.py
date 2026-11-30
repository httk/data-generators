"""
Generate the JSON Schema for a published JSON-LD dataset file.

The schema has two layers, combined with ``allOf``:

  - the strict, hand-written structural description of the dataset from
    ``data_generators.dataset_shapes`` (closed records, required fields, exact
    matrix shapes, closed vocabularies, collection sizes). This layer does not
    depend on the file's content: the file only selects *which* registered
    dataset is described, through its name.
  - ``$ref``s to the httk-schemas definitions that the file's JSON-LD
    ``@context`` maps its collections and fields to, so that the data also
    agrees with the published property definitions.

A file whose name is not registered in ``dataset_shapes.DATASET_SHAPES`` is
rejected, because no strict description exists for it.

Example:

    python -m data_generators.jsonld_to_schema data/symmetry_basics.json.gz \
        --output schemas/symmetry_basics.schema.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from data_generators import dataset_shapes

SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
DEFAULT_SCHEMA_BASE = "https://schemas.httk.org/defs/v0.1"
DEFAULT_DEFS_DIR = Path(__file__).resolve().parents[2] / "dependencies" / "schemas" / "httk-schemas" / "defs" / "v0.1"

REQUIRED_METADATA_FIELDS = [
    "@context",
    "@id",
    "@type",
    "dcterms:title",
    "dcterms:created",
    "dcterms:issued",
    "version",
    "creator",
    "dcterms:license",
    "prov:wasAttributedTo",
    "prov:wasGeneratedBy",
    "data",
]


class UnregisteredDatasetError(ValueError):
    """The dataset has no strict description in ``dataset_shapes``."""


def dataset_stem(path: Path | str) -> str:
    name = Path(path).name
    for suffix in (".json.gz", ".json"):
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return Path(name).stem


def is_iri(value: Any, schema_base: str) -> bool:
    return isinstance(value, str) and value.startswith(schema_base.rstrip("/") + "/")


def iri_to_schema_ref(iri: str) -> str:
    return iri if iri.endswith(".json") else f"{iri}.json"


def field_refs_from_context(context_obj: Mapping[str, Any], schema_base: str) -> dict[str, Any]:
    """
    Convert JSON-LD context entries into JSON Schema property refs.

    Example input:

        {
          "crystal_system": "https://schemas.example.com/v0.1/properties/pointgroups/crystal_system",
          "order": "https://schemas.example.com/v0.1/properties/pointgroups/order"
        }

    Example output:

        {
          "crystal_system": {
            "$ref": "https://schemas.example.com/v0.1/properties/pointgroups/crystal_system.json"
          },
          "order": {
            "$ref": "https://schemas.example.com/v0.1/properties/pointgroups/order.json"
          }
        }
    """
    result: dict[str, Any] = {}

    for key, value in context_obj.items():
        if key.startswith("@"):
            continue

        if is_iri(value, schema_base):
            result[key] = {"$ref": iri_to_schema_ref(value)}
            continue

        if isinstance(value, Mapping):
            iri = value.get("@id")
            if isinstance(iri, str) and is_iri(iri, schema_base):
                result[key] = {"$ref": iri_to_schema_ref(iri)}

    return result


def schema_from_example(value: Any) -> dict[str, Any]:
    """Infer a small JSON Schema fragment from a generated example value."""
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    if value is None:
        return {"type": "null"}
    if isinstance(value, list):
        item_schema = merged_example_schema(value)
        return {"type": "array", "items": item_schema}
    if isinstance(value, Mapping):
        return {"type": "object"}
    return {}


def merged_example_schema(values) -> dict[str, Any]:
    """Infer a schema that is useful when every example has the same shape."""
    values = list(values)
    if not values:
        return {}
    schemas = [schema_from_example(value) for value in values]
    first = schemas[0]
    if all(schema == first for schema in schemas):
        return first
    types = sorted(schema_type for schema in schemas if isinstance((schema_type := schema.get("type")), str))
    if len(types) == 1:
        return {"type": types[0]}
    return {}


def context_entry(root_context: Mapping[str, Any], field_name: str, schema_base: str) -> dict[str, Any] | None:
    value = root_context.get(field_name)

    if isinstance(value, Mapping):
        return dict(value)

    if is_iri(value, schema_base):
        return {"@id": value}

    return None


def payload_context(root_context: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the context scoped to fields directly below top-level ``data``.

    Current datasets represent ``data`` as an RDF type map. Older generated
    files placed payload collection terms directly in the root context, which
    remains supported so their schemas can still be inspected.
    """
    data_term = root_context.get("data")
    if isinstance(data_term, Mapping):
        scoped_context = data_term.get("@context")
        if isinstance(scoped_context, Mapping):
            return scoped_context
    return root_context


def schema_for_payload_field(
    root_context: Mapping[str, Any],
    field_name: str,
    value: Any,
    schema_base: str,
    allow_unknown_payload_properties: bool,
) -> dict[str, Any]:
    """
    Build a schema for one field under top-level "data".
    """
    entry = context_entry(root_context, field_name, schema_base)

    nested_context = None
    container = None

    if isinstance(entry, Mapping):
        nested_context = entry.get("@context")
        container = entry.get("@container")
        iri = entry.get("@id")
        known_dataset = isinstance(iri, str) and iri.rstrip("/").rsplit("/", 1)[-1] in {
            "spacegroups",
            "pointgroups",
            "transformations",
        }
        if (
            isinstance(iri, str)
            and is_iri(iri, schema_base)
            and (not iri.startswith(f"{schema_base}/datasets/") or known_dataset)
        ):
            return {"$ref": iri_to_schema_ref(iri)}

    if isinstance(value, list):
        if isinstance(nested_context, Mapping):
            record_fields = [set(item) for item in value if isinstance(item, Mapping)]
            item_schema: dict[str, Any] = {
                "type": "object",
                "properties": field_refs_from_context(nested_context, schema_base),
            }
            if record_fields and len(record_fields) == len(value):
                item_schema["required"] = sorted(set.intersection(*record_fields))

            if not allow_unknown_payload_properties:
                item_schema["unevaluatedProperties"] = False

            return {
                "type": "array",
                "items": item_schema,
            }

        return {
            "type": "array",
            "items": {},
        }

    if isinstance(value, dict):
        if container == "@id":
            if isinstance(nested_context, Mapping):
                mapped_item_schema: dict[str, Any] = {
                    "type": "object",
                    "properties": field_refs_from_context(nested_context, schema_base),
                }
                if not allow_unknown_payload_properties:
                    mapped_item_schema["unevaluatedProperties"] = False
                return {
                    "type": "object",
                    "additionalProperties": mapped_item_schema,
                }
            return {
                "type": "object",
                "additionalProperties": merged_example_schema(value.values()),
            }

        if isinstance(nested_context, Mapping):
            schema: dict[str, Any] = {
                "type": "object",
                "properties": field_refs_from_context(nested_context, schema_base),
            }

            if not allow_unknown_payload_properties:
                schema["unevaluatedProperties"] = False

            return schema

        return {
            "type": "object",
        }

    if isinstance(entry, Mapping):
        iri = entry.get("@id")
        if isinstance(iri, str) and is_iri(iri, schema_base):
            return {"$ref": iri_to_schema_ref(iri)}

    return {}


def build_data_schema(
    root_context: Mapping[str, Any],
    payload: Mapping[str, Any],
    schema_base: str,
    allow_unknown_payload_properties: bool,
) -> dict[str, Any]:
    properties = {
        field_name: schema_for_payload_field(
            root_context=root_context,
            field_name=field_name,
            value=value,
            schema_base=schema_base,
            allow_unknown_payload_properties=allow_unknown_payload_properties,
        )
        for field_name, value in payload.items()
    }

    schema: dict[str, Any] = {
        "type": "object",
        "required": list(payload.keys()),
        "properties": properties,
    }

    if not allow_unknown_payload_properties:
        schema["unevaluatedProperties"] = False

    return schema


def build_indicies_schema(
    root_context: Mapping[str, Any],
    indicies: Mapping[str, Any],
    schema_base: str,
    allow_unknown_payload_properties: bool,
) -> dict[str, Any]:
    properties = {}
    for field_name, value in indicies.items():
        if isinstance(value, Mapping):
            properties[field_name] = {
                "type": "object",
                "additionalProperties": merged_example_schema(value.values()),
            }
        else:
            properties[field_name] = schema_from_example(value)

    schema: dict[str, Any] = {
        "type": "object",
        "required": list(indicies.keys()),
        "properties": properties,
    }

    if not allow_unknown_payload_properties:
        schema["unevaluatedProperties"] = False

    return schema


def metadata_properties() -> dict[str, Any]:
    return {
        "@context": {"type": "object"},
        "@id": {
            "type": "string",
        },
        "@type": {
            "const": "dcat:Dataset",
        },
        "dcterms:title": {
            "type": "string",
        },
        "dcterms:created": {
            "type": "string",
            "format": "date-time",
        },
        "dcterms:issued": {
            "type": "string",
            "format": "date",
        },
        "rdfs:comment": {
            "type": "string",
        },
        "version": {
            "type": "string",
        },
        "versionNotes": {
            "type": "string",
        },
        "creator": {
            "$ref": "#/$defs/creator",
        },
        "dcterms:license": {
            "type": "string",
            "format": "uri",
        },
        "prov:wasAttributedTo": {
            "$ref": "#/$defs/softwareAgent",
        },
        "prov:wasGeneratedBy": {
            "$ref": "#/$defs/generationActivity",
        },
        "prov:wasDerivedFrom": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["@id", "schema:name"],
                "properties": {
                    "@id": {"type": "string", "pattern": "^urn:sha256:[0-9a-f]{64}$"},
                    "schema:name": {"type": "string"},
                },
                "unevaluatedProperties": False,
            },
        },
    }


def collection_definition_refs(
    data_context: Mapping[str, Any],
    collections: tuple[str, ...],
    schema_base: str,
    defs_dir: Path | None,
) -> dict[str, Any]:
    """``$ref``s from each collection to the httk-schemas definitions that describe it.

    Two definitions can apply to a collection: the dataset (entry-type)
    definition its JSON-LD term points at, and a property definition named
    after the collection itself (for example
    ``properties/transformations/maximal_subgroup_relations``).
    """
    base = schema_base.rstrip("/")
    properties: dict[str, Any] = {}
    for name in collections:
        refs: list[dict[str, Any]] = []
        entry = context_entry(data_context, name, schema_base)
        iri = entry.get("@id") if isinstance(entry, Mapping) else None
        if isinstance(iri, str) and is_iri(iri, schema_base):
            refs.append({"$ref": iri_to_schema_ref(iri)})
            entrytype = iri.rstrip("/").rsplit("/", 1)[-1]
            if defs_dir is not None and (defs_dir / "properties" / entrytype / f"{name}.json").is_file():
                refs.append({"$ref": f"{base}/properties/{entrytype}/{name}.json"})
        if refs:
            properties[name] = {"allOf": refs} if len(refs) > 1 else refs[0]
    return {"type": "object", "properties": properties}


def build_schema_with_data_wrapper(
    dataset: Mapping[str, Any],
    schema_id: str,
    schema_base: str,
    allow_unknown_top_level_properties: bool,
    allow_unknown_payload_properties: bool,
    stem: str | None = None,
    defs_dir: Path | None = DEFAULT_DEFS_DIR,
) -> dict[str, Any]:
    """Build the dataset schema.

    With ``stem`` naming a dataset registered in ``dataset_shapes``, ``data`` and
    ``indicies`` are described by the strict hand-written shapes and the header
    must carry full provenance. Without ``stem`` only the header and whatever
    the JSON-LD context implies are described; that mode exists for header
    checks of ad-hoc documents and is not a release gate.
    """
    root_context = dataset.get("@context")
    payload = dataset.get("data")
    indicies = dataset.get("indicies")

    if not isinstance(root_context, Mapping):
        raise TypeError("Input file must contain a top-level '@context' object.")

    if not isinstance(payload, Mapping):
        raise TypeError("Input file must contain a top-level 'data' object.")

    properties = metadata_properties()
    data_context = payload_context(root_context)
    required_fields = list(REQUIRED_METADATA_FIELDS)
    if stem is not None:
        if stem not in dataset_shapes.DATASET_SHAPES:
            raise UnregisteredDatasetError(
                f"dataset {stem!r} has no strict description; register it in "
                "data_generators/dataset_shapes.py (DATASET_SHAPES and COLLECTION_SHAPES)"
            )
        collections, _ = dataset_shapes.DATASET_SHAPES[stem]
        properties["data"] = {
            "allOf": [
                dataset_shapes.data_schema(stem),
                collection_definition_refs(data_context, collections, schema_base, defs_dir),
            ]
        }
        properties["indicies"] = dataset_shapes.indicies_schema(stem)
        required_fields += ["indicies", "prov:wasDerivedFrom"]
    else:
        properties["data"] = build_data_schema(
            root_context=data_context,
            payload=payload,
            schema_base=schema_base,
            allow_unknown_payload_properties=allow_unknown_payload_properties,
        )
        if indicies is not None:
            if not isinstance(indicies, Mapping):
                raise ValueError("Top-level 'indicies' must be an object when present.")
            properties["indicies"] = build_indicies_schema(
                root_context=root_context,
                indicies=indicies,
                schema_base=schema_base,
                allow_unknown_payload_properties=allow_unknown_payload_properties,
            )
            required_fields.append("indicies")

    schema: dict[str, Any] = {
        "$schema": SCHEMA_DIALECT,
        "$id": schema_id,
        "title": dataset.get("dcterms:title"),
        "type": "object",
        "required": required_fields,
        "properties": properties,
        "$defs": {
            "creator": {
                "type": "object",
                "required": ["@type", "name"],
                "properties": {
                    "@type": {"const": "schema:Person"},
                    "name": {"type": "string"},
                },
                "unevaluatedProperties": False,
            },
            "softwareAgent": {
                "type": "object",
                # ``softwareVersion`` (git describe) is absent when the data is
                # generated outside a git checkout; the source fingerprint in
                # ``schema:identifier`` is always present.
                "required": [
                    "@type",
                    "@id",
                    "name",
                    "version",
                    "schema:identifier",
                    "schema:softwareRequirements",
                ],
                "properties": {
                    "@type": {"const": "prov:SoftwareAgent"},
                    "@id": {"type": "string", "format": "uri"},
                    "name": {"type": "string", "minLength": 1},
                    "version": {"type": "string", "minLength": 1},
                    "softwareVersion": {"type": "string", "minLength": 1},
                    "schema:identifier": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
                    "schema:softwareRequirements": {"type": "string", "minLength": 1},
                },
                "unevaluatedProperties": False,
            },
            "generationActivity": {
                "type": "object",
                "required": ["@type", "prov:endedAtTime", "prov:wasAssociatedWith"],
                "properties": {
                    "@type": {"const": "prov:Activity"},
                    "prov:endedAtTime": {"type": "string", "format": "date-time"},
                    "prov:wasAssociatedWith": {
                        "type": "object",
                        "required": ["@id"],
                        "properties": {"@id": {"type": "string", "format": "uri"}},
                        "unevaluatedProperties": False,
                    },
                },
                "unevaluatedProperties": False,
            },
        },
    }

    if not allow_unknown_top_level_properties:
        schema["unevaluatedProperties"] = False

    return schema


def default_output_path(input_path: Path) -> Path:
    if input_path.name.endswith(".json.gz"):
        return input_path.with_name(input_path.name.removesuffix(".json.gz") + ".schema.json")

    if input_path.name.endswith(".json"):
        return input_path.with_name(input_path.name.removesuffix(".json") + ".schema.json")

    return input_path.with_suffix(input_path.suffix + ".schema.json")


def infer_default_schema_id(input_path: Path, schema_base: str) -> str:
    stem = input_path.name

    if stem.endswith(".json.gz"):
        stem = stem.removesuffix(".json.gz")

    if stem.endswith(".json"):
        stem = stem.removesuffix(".json")

    return f"{schema_base.rstrip('/')}/datasets/{stem}.schema.json"


def load_json(path: Path) -> Any:
    try:
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"Input file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Input file is not valid JSON: {path}: {exc}") from exc


def write_json(path: Path, value: Any, *, indent: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=indent, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m data_generators.jsonld_to_schema",
        description=(
            "Generate a JSON Schema for a JSON-LD dataset file " "with top-level metadata and a top-level data object."
        ),
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Path to the JSON dataset file, for example symmetry_basics.json.",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help=(
            "Output schema path. Defaults to INPUT with '.schema.json' suffix, "
            "for example symmetry_basics.schema.json."
        ),
    )

    parser.add_argument(
        "--schema-id",
        help=(
            "Value for the generated schema's $id. Defaults to " "'{schema-base}/datasets/{input-stem}.schema.json'."
        ),
    )

    parser.add_argument(
        "--schema-base",
        default=DEFAULT_SCHEMA_BASE,
        help=f"Base IRI used to recognize property schema IRIs. Default: {DEFAULT_SCHEMA_BASE}",
    )

    parser.add_argument(
        "--allow-unknown-top-level-properties",
        action="store_true",
        help="Do not add unevaluatedProperties: false at the top level.",
    )

    parser.add_argument(
        "--allow-unknown-payload-properties",
        action="store_true",
        help="Do not add unevaluatedProperties: false for generated payload object schemas.",
    )

    parser.add_argument(
        "--defs-dir",
        type=Path,
        default=DEFAULT_DEFS_DIR,
        help="Checked-out httk-schemas definitions (defs/v0.1), used to find per-collection property definitions.",
    )

    parser.add_argument(
        "--allow-unregistered-dataset",
        action="store_true",
        help=(
            "Describe a dataset that is not registered in dataset_shapes from its JSON-LD context only. "
            "Such a schema is not a release gate."
        ),
    )

    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation level for the generated schema. Default: 2.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the generated schema to stdout instead of a file.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    input_path: Path = args.input
    output_path: Path = args.output or default_output_path(input_path)

    schema_base = args.schema_base.rstrip("/")
    schema_id = args.schema_id or infer_default_schema_id(input_path, schema_base)

    try:
        dataset = load_json(input_path)

        if not isinstance(dataset, Mapping):
            raise TypeError("Input JSON root must be an object.")

        stem: str | None = dataset_stem(input_path)
        if stem not in dataset_shapes.DATASET_SHAPES and args.allow_unregistered_dataset:
            stem = None
        schema = build_schema_with_data_wrapper(
            dataset=dataset,
            schema_id=schema_id,
            schema_base=schema_base,
            allow_unknown_top_level_properties=args.allow_unknown_top_level_properties,
            allow_unknown_payload_properties=args.allow_unknown_payload_properties,
            stem=stem,
            defs_dir=args.defs_dir,
        )

        if args.dry_run:
            print(json.dumps(schema, indent=args.indent, ensure_ascii=False))
        else:
            write_json(output_path, schema, indent=args.indent)
            print(f"Wrote schema: {output_path}")

        return 0

    except (TypeError, ValueError) as exc:
        print(f"error: {input_path}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
