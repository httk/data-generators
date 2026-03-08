"""Shared JSON I/O helpers for generator scripts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path


def resolve_input_path(path: Path | str) -> Path:
    """Resolve a JSON input path, accepting either `.json` or `.json.gz`."""
    path = Path(path)
    candidates = [path]
    path_str = str(path)

    if path_str.endswith(".json.gz"):
        candidates.append(Path(path_str[:-3]))
    elif path_str.endswith(".json"):
        candidates.append(Path(path_str + ".gz"))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not locate JSON input {path!s} or compressed/uncompressed variant."
    )


def load_json(path: Path | str):
    resolved = resolve_input_path(path)
    opener = gzip.open if resolved.suffix == ".gz" else open
    with opener(resolved, "rt", encoding="utf-8") as f:
        return json.load(f)


def resolve_output_path(
    output: Path | str | None,
    default_stem: str,
    pretty: bool,
    parent: Path | None = None,
) -> Path:
    """Resolve an output path with consistent `.json`/`.json.gz` naming."""
    if output is None:
        path = Path(default_stem + (".json" if pretty else ".json.gz"))
    else:
        path = Path(output)
        path_str = str(path)
        if pretty:
            if path_str.endswith(".json.gz"):
                path = Path(path_str[:-3])
            elif path.suffix == ".gz":
                path = Path(path_str[:-3])
            elif path.suffix == "":
                path = Path(path_str + ".json")
        else:
            if path_str.endswith(".json.gz") or path.suffix == ".gz":
                pass
            elif path_str.endswith(".json"):
                path = Path(path_str + ".gz")
            elif path.suffix == "":
                path = Path(path_str + ".json.gz")

    if parent is not None and not path.is_absolute():
        path = parent / path
    return path


def write_json(path: Path | str, payload, pretty: bool, ensure_ascii: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as f:
        dump_kwargs = {"indent": 2} if pretty else {"separators": (",", ":")}
        json.dump(payload, f, ensure_ascii=ensure_ascii, **dump_kwargs)
        f.write("\n")
