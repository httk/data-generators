#!/usr/bin/env python3
"""Check that generated JSON-LD files survive expansion and compaction.

A file passes when expanding it and compacting the result with the file's own
context gives the file back::

    pyld.jsonld.compact(pyld.jsonld.expand(document), document["@context"]) == document

"Equal" is meant strictly: the same keys with the same values at every level,
arrays of the same length in the same order, ``null`` and empty arrays kept,
and no change of type (``1`` is not ``true`` and not ``"1"``). The one thing
not compared is the order of the keys of an object, which carries no meaning
in JSON and which a JSON-LD processor is free to change.

A file that passes loses nothing when it is read as JSON-LD: every value has a
term in the context, and every array, record and ``null`` has a form that a
processor keeps. Row order inside a collection is kept by the processor too,
but note that RDF itself has no order for the members of a collection; the
positions stored under ``indicies`` refer to the order in the file.

A round trip cannot see a term that points at the wrong IRI: compaction with
the same context restores the key, while an RDF consumer reads another
predicate. The ``@context`` of a dataset document is therefore also compared,
in full, with the context that the writer derives from the declared record
shapes and the checked-out vocabulary (``json_io.expected_context``).

A round trip also keeps whatever ``@id`` a document has. Every dataset
document must therefore carry the identifier of the file it is stored in at
the version the document declares (``json_io.dataset_identifier_problems``),
and no two checked files may share one; otherwise an RDF consumer loading both
would attach their members to a single dataset. The declared version is not
compared with the version of the checked-out project: a file written by an
earlier release keeps its identifier and passes. Whether a file is the output
of the current sources is checked by ``validate_dataset_schemas
--check-provenance``. A file named more than once (through a symbolic link, another
relative path or twice in the arguments) is one file: inputs are told apart
by filesystem identity (device and inode), and every file is checked once.

By default a deterministic sample is checked, because a complete pass over the
large files takes many minutes (pyld needs about a millisecond per value). The
header, the context and ``indicies`` are always checked in full. Of every
collection a number of records is taken (``--records``), and inside a record
every array longer than that is cut down in the same way; the keyed maps of
the intermediate ``build-data`` files are cut down to a selection of their
keys. A selection holds evenly spaced entries, the first and the last one, and
the first entry of every distinct combination of fields, so each shape that
occurs is exercised, including empty and single-entry arrays. The contexts are
derived from the declared shapes and not from the values, which is why a
sample is a meaningful check. ``--full`` checks every value.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from pyld import jsonld

from data_generators import dataset_shapes, json_io

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIRECTORIES = (ROOT / "data", ROOT / "build-data")
DEFAULT_RECORDS = 12
# No record has this many fields; a larger object is a map keyed by identifiers.
MAX_KEYS = 100


def differences(original: Any, other: Any, path: str = "$", limit: int = 10) -> list[str]:
    """Describe where ``other`` differs from ``original`` (at most ``limit`` places)."""
    found: list[str] = []
    _differences(original, other, path, found, limit)
    return found


def _brief(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 70 else text[:67] + "..."


def _differences(original: Any, other: Any, path: str, found: list[str], limit: int) -> None:
    if len(found) >= limit:
        return
    if isinstance(original, dict) and isinstance(other, dict):
        for key, value in original.items():
            if key not in other:
                found.append(f"{path}.{key}: lost (was {_brief(value)})")
            else:
                _differences(value, other[key], f"{path}.{key}", found, limit)
            if len(found) >= limit:
                return
        for key, value in other.items():
            if key not in original:
                found.append(f"{path}.{key}: appeared ({_brief(value)})")
                if len(found) >= limit:
                    return
    elif isinstance(original, list) and isinstance(other, list):
        if len(original) != len(other):
            found.append(f"{path}: array of {len(original)} became array of {len(other)}")
            return
        for position, (left, right) in enumerate(zip(original, other, strict=True)):
            _differences(left, right, f"{path}[{position}]", found, limit)
            if len(found) >= limit:
                return
    elif type(original) is not type(other) or original != other:
        found.append(f"{path}: {_brief(original)} became {_brief(other)}")


def roundtrip(document: dict) -> Any:
    """Expand ``document`` and compact it again with its own context."""
    return jsonld.compact(jsonld.expand(document), document["@context"])


def sample_positions(rows: list, count: int) -> list[int]:
    """Deterministic sample of row positions: spread evenly, plus one row per field combination."""
    if count <= 0 or len(rows) <= count:
        return list(range(len(rows)))
    chosen = {round(step * (len(rows) - 1) / (count - 1)) for step in range(count)} if count > 1 else {0}
    seen: set[frozenset[str]] = set()
    for position, row in enumerate(rows):
        fields = frozenset(row) if isinstance(row, dict) else frozenset()
        if fields not in seen:
            seen.add(fields)
            chosen.add(position)
    return sorted(chosen)


def thinned(value: Any, count: int) -> Any:
    """Copy of ``value`` in which every array or keyed map longer than allowed is cut to a sample."""
    if isinstance(value, list):
        if len(value) > count:
            value = [value[position] for position in sample_positions(value, count)]
        return [thinned(item, count) for item in value]
    if isinstance(value, dict):
        keys = list(value)
        if len(keys) > MAX_KEYS:
            # More keys than any record has fields: a map keyed by identifiers.
            keys = [keys[position] for position in sample_positions(keys, count)]
        return {key: thinned(value[key], count) for key in keys}
    return value


def sampled(document: dict, count: int) -> dict:
    """Copy of ``document`` whose ``data`` is cut down to a sample (``count`` <= 0: unchanged)."""
    data = document.get("data")
    if count <= 0 or not isinstance(data, dict):
        return document
    return {**document, "data": {name: thinned(rows, count) for name, rows in data.items()}}


def context_problems(document: dict) -> list[str]:
    """Where the ``@context`` of a dataset document differs from the derived one.

    Applies to documents with a ``data`` object. The comparison is exact: the
    metadata terms, the class IRI of every collection and the IRI and form of
    every record field must be those derived from the declared shapes and the
    pinned vocabulary; nothing may be missing or added.
    """
    data = document.get("data")
    if not isinstance(data, dict):
        return []
    try:
        expected = json_io.expected_context(data)
    except (KeyError, ValueError) as exc:
        return [f"$.@context: no context can be derived for this payload: {exc}"]
    found = differences(expected, document["@context"], path="$.@context")
    return [f"{line} (first value: derived from the declared shapes and vocabulary)" for line in found]


def check_document(document: Any, records: int = 0) -> list[str]:
    """Return the problems of ``document``: its context, then the round-trip differences.

    ``records`` > 0 checks the round trip on a sample of ``data``; the context
    is always compared in full.
    """
    if not isinstance(document, dict) or "@context" not in document:
        return ["not a JSON-LD document (no '@context')"]
    problems = context_problems(document)
    subject = sampled(document, records)
    try:
        return problems + differences(subject, roundtrip(subject))
    except jsonld.JsonLdError as exc:
        return problems + [f"JSON-LD processing failed: {exc}"]


def _load(path: Path) -> Any:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _stem(path: Path) -> str:
    return path.name.removesuffix(".gz").removesuffix(".json")


def identifier_problems(document: Any, path: Path) -> list[str]:
    """Check that a dataset document carries the ``@id`` of the file it is stored in.

    Expansion and compaction keep whatever identifier a document has, so a
    round trip cannot see two files that claim to be the same dataset. The
    identifier is derived from the file and the version the document
    declares (``json_io.dataset_identifier_problems``, identity only).
    """
    if not isinstance(document, dict) or not isinstance(document.get("data"), dict):
        return []
    return json_io.dataset_identifier_problems(document, path)


def duplicate_identifier_problems(identifiers: dict[str, Any]) -> dict[str, list[str]]:
    """Per path, the other checked files that carry the same ``@id``."""
    by_identifier: dict[str, list[str]] = {}
    for path_text, identifier in identifiers.items():
        if isinstance(identifier, str):
            by_identifier.setdefault(identifier, []).append(path_text)
    problems: dict[str, list[str]] = {}
    for identifier, paths in by_identifier.items():
        for path_text in paths:
            others = [other for other in paths if other != path_text]
            if others:
                problems[path_text] = [f"$.@id: {identifier!r} is also the identifier of {', '.join(sorted(others))}"]
    return problems


def distinct_files(paths: list[Path]) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """The paths that name distinct files, and each other path with the earlier one naming its file.

    Files are compared by filesystem identity (``os.stat`` device and inode),
    so a file reached through a symbolic link or another relative path is
    checked once and is not taken for a second file with the same ``@id``.
    A path that cannot be stat'ed is kept, and its check reports the error.
    """
    first_of: dict[tuple[int, int], Path] = {}
    distinct: list[Path] = []
    repeated: list[tuple[Path, Path]] = []
    for path in paths:
        try:
            status = os.stat(path)
        except OSError:
            distinct.append(path)
            continue
        identity = (status.st_dev, status.st_ino)
        if identity in first_of:
            repeated.append((path, first_of[identity]))
        else:
            first_of[identity] = path
            distinct.append(path)
    return distinct, repeated


def _check_path(job: tuple[str, int]) -> tuple[str, list[str], Any]:
    """Check the file a path names, as ``(path, problems, @id)``.

    A symbolic link is resolved first: the file it points to decides the
    decoder (``.gz``) and the dataset identifier the document must carry, so
    that a link with another name checks as its target does.
    """
    path_text, records = job
    target = Path(path_text).resolve()
    document = _load(target)
    identifier = document.get("@id") if isinstance(document, dict) else None
    problems = identifier_problems(document, target) + check_document(document, records)
    return path_text, problems, identifier


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, help="JSON-LD files (default: data/ and build-data/)")
    parser.add_argument("--directory", action="append", type=Path, help="Check every *.json(.gz) file in here")
    parser.add_argument(
        "--records",
        type=int,
        default=DEFAULT_RECORDS,
        help=f"Records checked per collection and entries per long array (default {DEFAULT_RECORDS})",
    )
    parser.add_argument("--full", action="store_true", help="Check every value of every file")
    parser.add_argument("--workers", type=int, default=4, help="Files checked in parallel (default 4)")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    paths = list(args.paths)
    directories = args.directory if args.directory is not None else ([] if paths else list(DEFAULT_DIRECTORIES))
    for directory in directories:
        paths.extend(sorted(p for p in directory.glob("*.json*") if p.name.endswith((".json", ".json.gz"))))
    paths = [path for path in paths if _stem(path.resolve()) not in dataset_shapes.LEGACY_UNVALIDATED_STEMS]
    paths, repeated = distinct_files(paths)
    for path, first in repeated:
        print(f"SAME {path} is the file {first}, checked once")
    if not paths:
        print("No JSON-LD files to check.", file=sys.stderr)
        return 1
    records = 0 if args.full else args.records
    jobs = [(str(path), records) for path in paths]
    failed = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        results = list(pool.map(_check_path, jobs))
    duplicates = duplicate_identifier_problems({path_text: identifier for path_text, _, identifier in results})
    for path_text, problems, _ in results:
        problems = problems + duplicates.get(path_text, [])
        if problems:
            failed += 1
            print(f"FAIL {path_text}")
            for line in problems:
                print(f"  {line}")
        else:
            print(f"OK   {path_text}")
    scope = "every value" if args.full else f"a sample of {args.records} records per collection and entries per array"
    print(f"JSON-LD round trip ({scope}): {len(jobs) - failed} of {len(jobs)} files pass.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
