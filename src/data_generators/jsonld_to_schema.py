"""
Generate a JSON Schema for a JSON-LD tagged dataset file.

The input file is expected to have:

  - top-level JSON-LD/DCAT metadata fields
  - a top-level "data" object containing domain payload fields
  - JSON-LD @context entries that map payload fields to schema IRIs

Example:

    python generate_dataset_schema.py symmetry_basics.json

    python generate_dataset_schema.py symmetry_basics.json \
        --output schemas/symmetry_basics.schema.json

    python generate_dataset_schema.py symmetry_basics.json \
        --schema-id https://schemas.example.com/v0.1/datasets/symmetry_basics.schema.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
DEFAULT_SCHEMA_BASE = "https://schemas.httk.org/defs/v0.1"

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


def build_schema_with_data_wrapper(
    dataset: Mapping[str, Any],
    schema_id: str,
    schema_base: str,
    allow_unknown_top_level_properties: bool,
    allow_unknown_payload_properties: bool,
) -> dict[str, Any]:
    root_context = dataset.get("@context")
    payload = dataset.get("data")
    indicies = dataset.get("indicies")

    if not isinstance(root_context, Mapping):
        raise TypeError("Input file must contain a top-level '@context' object.")

    if not isinstance(payload, Mapping):
        raise TypeError("Input file must contain a top-level 'data' object.")

    properties = metadata_properties()
    data_context = payload_context(root_context)
    properties["data"] = build_data_schema(
        root_context=data_context,
        payload=payload,
        schema_base=schema_base,
        allow_unknown_payload_properties=allow_unknown_payload_properties,
    )
    required_fields = list(REQUIRED_METADATA_FIELDS)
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
                "required": [
                    "@type",
                    "@id",
                    "name",
                    "version",
                    "softwareVersion",
                ],
                "properties": {
                    "@type": {"const": "prov:SoftwareAgent"},
                    "@id": {"type": "string", "format": "uri"},
                    "name": {"type": "string"},
                    "version": {"type": "string"},
                    "softwareVersion": {"type": "string"},
                    "schema:identifier": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
                    "schema:softwareRequirements": {"type": "string"},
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
        prog="generate-dataset-schema",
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

        schema = build_schema_with_data_wrapper(
            dataset=dataset,
            schema_id=schema_id,
            schema_base=schema_base,
            allow_unknown_top_level_properties=args.allow_unknown_top_level_properties,
            allow_unknown_payload_properties=args.allow_unknown_payload_properties,
        )

        if args.dry_run:
            print(json.dumps(schema, indent=args.indent, ensure_ascii=False))
        else:
            write_json(output_path, schema, indent=args.indent)
            print(f"Wrote schema: {output_path}")

        return 0

    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
