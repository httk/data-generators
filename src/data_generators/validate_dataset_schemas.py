#!/usr/bin/env python3
"""Validate generated data files against generated dataset JSON Schemas."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

from data_generators.json_io import validate_generation_provenance

try:
    from jsonschema import Draft202012Validator, RefResolver
    from jsonschema.exceptions import SchemaError
except ImportError as exc:  # pragma: no cover
    raise SystemExit("jsonschema is required for validate_dataset_schemas.py") from exc

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_SCHEMA_DIR = ROOT / "schemas"
DEFAULT_DEFS_DIR = ROOT / "dependencies" / "schemas" / "httk-schemas" / "defs" / "v0.1"
DEFAULT_SCHEMA_BASE = "https://schemas.httk.org/defs/v0.1"


def load_json(path: Path) -> Any:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def data_stem(path: Path) -> str:
    name = path.name
    if name.endswith(".json.gz"):
        return name.removesuffix(".json.gz")
    if name.endswith(".json"):
        return name.removesuffix(".json")
    return path.stem


def json_path(path: tuple[Any, ...]) -> str:
    rendered = "$"
    for part in path:
        if isinstance(part, int):
            rendered += f"[{part}]"
        elif isinstance(part, str) and part.isidentifier():
            rendered += f".{part}"
        else:
            rendered += f"[{part!r}]"
    return rendered


def build_ref_store(defs_dir: Path, schema_base: str) -> dict[str, Any]:
    if not defs_dir.is_dir():
        raise FileNotFoundError(f"Schema definitions directory does not exist: {defs_dir}")

    store: dict[str, Any] = {}
    base = schema_base.rstrip("/")
    for path in sorted(defs_dir.rglob("*.json")):
        schema = load_json(path)
        if isinstance(schema, dict) and isinstance(schema.get("$id"), str):
            store[schema["$id"]] = schema
        rel = path.relative_to(defs_dir).with_suffix("").as_posix()
        iri = f"{base}/{rel}"
        store[iri] = schema
        store[f"{iri}.json"] = schema
    return store


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--schema-dir", type=Path, default=DEFAULT_SCHEMA_DIR)
    parser.add_argument("--defs-dir", type=Path, default=DEFAULT_DEFS_DIR)
    parser.add_argument("--schema-base", default=DEFAULT_SCHEMA_BASE)
    parser.add_argument("--file", action="append", dest="files")
    parser.add_argument(
        "--check-provenance",
        action="store_true",
        help="Require current generator sources, dependency versions and input checksums.",
    )
    parser.add_argument("--max-errors", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_errors < 1:
        raise SystemExit("--max-errors must be at least 1")

    store = build_ref_store(args.defs_dir, args.schema_base)

    if args.files:
        data_files = [args.data_dir / name for name in args.files]
    else:
        data_files = sorted(args.data_dir.glob("*.json.gz")) + sorted(args.data_dir.glob("*.json"))

    failures: list[str] = []
    checked = 0
    for data_file in data_files:
        if len(failures) >= args.max_errors:
            break
        if not data_file.exists():
            failures.append(f"{data_file}: data file does not exist")
            continue
        schema_file = args.schema_dir / f"{data_stem(data_file)}.schema.json"
        if not schema_file.exists():
            failures.append(f"{data_file.name}: missing generated schema {schema_file}")
            continue

        schema = load_json(schema_file)
        data = load_json(data_file)
        if args.check_provenance:
            try:
                validate_generation_provenance(data)
            except ValueError as exc:
                failures.append(f"{data_file.name}: {exc}")
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            failures.append(f"{schema_file}: invalid schema: {exc.message}")
            continue
        resolver = RefResolver.from_schema(schema, store=store)
        validator = Draft202012Validator(schema, resolver=resolver)
        errors = sorted(validator.iter_errors(data), key=lambda err: list(err.path))
        checked += 1
        for error in errors:
            failures.append(f"{data_file.name} {json_path(tuple(error.path))}: {error.message}")
            if len(failures) >= args.max_errors:
                break

    print(f"Validated {checked} generated data files against generated dataset schemas.")
    if failures:
        for failure in failures[: args.max_errors]:
            print(f"- {failure}")
        print()
        print(f"Total failures: {len(failures)}")
        return 1
    print()
    print("All checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
