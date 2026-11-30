"""Validate SQLar twins against their published JSON-LD datasets."""

from __future__ import annotations

import argparse
import gc
import gzip
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from data_generators.dataset_shapes import LEGACY_UNVALIDATED_STEMS


def _json_header(document: dict):
    return {key: value for key, value in document.items() if key not in {"data", "indicies"}}


def _loader_header(loader):
    meta = loader.meta
    if meta is None:
        return None
    header = dict(meta.header)
    header["@context"] = meta.context
    if meta.id is not None:
        header["@id"] = meta.id
    if meta.type_ is not None:
        header["@type"] = meta.type_
    return header


def _scalar_equal(actual, expected):
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    return type(actual) is type(expected) and actual == expected


def _compare(label: str, actual, expected, path: Path):
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise TypeError(f"{path}: {label} is not a mapping")
        if set(actual) != set(expected):
            raise ValueError(f"{path}: {label} keys differ from JSON sibling")
        for key, expected_value in expected.items():
            _compare(f"{label}.{key}", actual[key], expected_value, path)
        return
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes, bytearray)):
        if not isinstance(actual, Sequence) or isinstance(actual, (str, bytes, bytearray)):
            raise TypeError(f"{path}: {label} is not a sequence")
        if len(actual) != len(expected):
            raise ValueError(f"{path}: {label} length differs from JSON sibling")
        for index, expected_value in enumerate(expected):
            _compare(f"{label}[{index}]", actual[index], expected_value, path)
        return
    if not _scalar_equal(actual, expected):
        raise ValueError(f"{path}: {label} differs from JSON sibling")


def _clear_sqlar_cache(DatasetLoader, identifier: str):
    loaded = DatasetLoader._loaded.get(identifier)
    if loaded is None:
        return
    data = getattr(loaded, "data", None)
    store = getattr(getattr(data, "_data", None), "_store", None)
    if store is None:
        return
    store.cache.clear()
    for sequence in store.sequences.values():
        sequence._cache[:] = [None] * len(sequence._cache)
        sequence._loaded[:] = [False] * len(sequence._loaded)


def _compare_data(DatasetLoader, identifier: str, loader, expected, path: Path):
    actual = loader.data
    if not isinstance(actual, Mapping) or set(actual) != set(expected):
        raise ValueError(f"{path}: data keys differ from JSON sibling")
    for name, expected_collection in expected.items():
        actual_collection = actual[name]
        if isinstance(expected_collection, list):
            if not isinstance(actual_collection, Sequence) or isinstance(actual_collection, (str, bytes, bytearray)):
                raise TypeError(f"{path}: data.{name} is not a sequence")
            if len(actual_collection) != len(expected_collection):
                raise ValueError(f"{path}: data.{name} length differs from JSON sibling")
            for index, expected_record in enumerate(expected_collection):
                _compare(f"data.{name}[{index}]", actual_collection[index], expected_record, path)
                _clear_sqlar_cache(DatasetLoader, identifier)
        else:
            _compare(f"data.{name}", actual_collection, expected_collection, path)
            _clear_sqlar_cache(DatasetLoader, identifier)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    return parser.parse_args()


def _expected_pairs(data_dir: Path):
    json_paths = {
        path.name.removesuffix(".json.gz"): path
        for path in data_dir.glob("*.json.gz")
        if path.name.removesuffix(".json.gz") not in LEGACY_UNVALIDATED_STEMS
    }
    sqlar_paths = {path.name.removesuffix(".sqlar"): path for path in data_dir.glob("*.sqlar")}
    if not json_paths:
        raise ValueError(f"No .json.gz datasets found in {data_dir}")
    if not sqlar_paths:
        raise ValueError(
            f"no SQLar twins found in {data_dir}; build them with 'make data' (needs the 'sqlar' extra), "
            "or validate only the JSON-LD files with 'make validate-json'"
        )
    missing = sorted(set(json_paths) - set(sqlar_paths))
    orphaned = sorted(set(sqlar_paths) - set(json_paths))
    if missing or orphaned:
        problems = []
        if missing:
            problems.append("missing SQLar twins: " + ", ".join(f"{name}.sqlar" for name in missing))
        if orphaned:
            problems.append("orphaned SQLar files: " + ", ".join(f"{name}.sqlar" for name in orphaned))
        raise ValueError("; ".join(problems))
    return [(json_paths[name], sqlar_paths[name]) for name in sorted(json_paths)]


def _validate_pair(DatasetLoader, json_path: Path, sqlar_path: Path):
    identifier = f"validate_sqlar_{sqlar_path.stem}"
    loader = None
    document = None
    try:
        with gzip.open(json_path, "rt", encoding="utf-8") as handle:
            document = json.load(handle)
        loader = DatasetLoader(identifier, sqlar_path)
        _compare("header", _loader_header(loader), _json_header(document), sqlar_path)
        _compare("indicies", loader.index, document.get("indicies"), sqlar_path)
        _clear_sqlar_cache(DatasetLoader, identifier)
        _compare_data(DatasetLoader, identifier, loader, document["data"], sqlar_path)
    finally:
        DatasetLoader._loaded.pop(identifier, None)
        loader = None
        document = None
        gc.collect()


def main() -> int:
    try:
        from httk.core.dataset_loader import DatasetLoader
    except (ImportError, AttributeError):
        print(
            "FAIL: SQLar twin validation requires an httk-core release that provides "
            "httk.core.dataset_loader.DatasetLoader (pip install -e '.[sqlar]'). "
            "Use 'make validate-json' to validate only the JSON-LD files."
        )
        return 1

    args = _parse_args()
    try:
        pairs = _expected_pairs(args.data_dir)
        for json_path, sqlar_path in pairs:
            _validate_pair(DatasetLoader, json_path, sqlar_path)
            print(f"PASS: {sqlar_path.name}")
    except (TypeError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1

    print(f"Validated {len(pairs)} SQLar twins.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
