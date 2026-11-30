#!/usr/bin/env python3
"""Convert structured JSON-LD datasets to SQLite Archive twins."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

try:
    from httk.core.dataset_loader import write_dataset_sqlar
except (ImportError, AttributeError) as exc:  # pragma: no cover - optional dependency
    raise ImportError(
        "SQLar conversion requires an httk-core release that provides "
        "httk.core.dataset_loader.write_dataset_sqlar; install the optional dependency with "
        "pip install -e '.[sqlar]', or build only the JSON-LD files with 'make data-json'"
    ) from exc


def _sqlar_path(path: Path) -> Path:
    if path.name.endswith(".json.gz"):
        return path.with_name(path.name.removesuffix(".json.gz") + ".sqlar")
    if path.name.endswith(".json"):
        return path.with_suffix(".sqlar")
    raise ValueError(f"Expected a .json.gz or .json dataset: {path}")


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="JSON-LD dataset paths")
    parser.add_argument("--directory", type=Path, help="Scan this directory for *.json.gz datasets")
    return parser.parse_args()


def main():
    args = _parse_args()
    paths = list(args.paths)
    if args.directory is not None:
        paths.extend(sorted(args.directory.glob("*.json.gz")))
    if not paths:
        paths = sorted(Path("data").glob("*.json.gz"))

    for path in paths:
        with (
            gzip.open(path, "rt", encoding="utf-8") if path.name.endswith(".gz") else path.open("rt", encoding="utf-8")
        ) as handle:
            document = json.load(handle)
        destination = _sqlar_path(path)
        print(f"Writing {destination} ...", flush=True)
        write_dataset_sqlar(document, destination)


if __name__ == "__main__":
    main()
