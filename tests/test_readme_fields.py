"""The README must describe the files as they are.

The field lists come from ``dataset_shapes``, the hand-written description
that the schema gate enforces on the generated files, so a field that is
emitted and validated but not documented (or documented but not emitted) fails
here.
"""

from __future__ import annotations

import re

from conftest import ROOT
from data_generators import dataset_shapes

README = (ROOT / "README.md").read_text(encoding="utf-8")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TICKED = re.findall(r"`([^`\n]+)`", README)
DOCUMENTED = {name for ticked in _TICKED for name in _NAME.findall(ticked)}


def _unwrap(shape: dict) -> dict:
    while "anyOf" in shape or shape.get("type") == "array":
        if "anyOf" in shape:
            shape = next(option for option in shape["anyOf"] if option.get("type") != "null")
        else:
            shape = shape["items"]
    return shape


def _fields(shape: dict, max_depth: int | None, depth: int = 1) -> set[str]:
    names: set[str] = set()
    for name, subshape in _unwrap(shape).get("properties", {}).items():
        names.add(name)
        if max_depth is None or depth < max_depth:
            names |= _fields(subshape, max_depth, depth + 1)
    return names


def _is_documented(name: str) -> bool:
    if name in DOCUMENTED:
        return True
    # "<field>_markup" is covered by the general markup convention once <field> is documented.
    return name.endswith("_markup") and name.removesuffix("_markup") in DOCUMENTED and "_markup" in README


def test_readme_documents_every_collection_index_and_field():
    missing = []
    for stem, (collections, indices) in dataset_shapes.DATASET_SHAPES.items():
        assert f"data/{stem}.json.gz" in README, f"README has no section for {stem}"
        for name in (*collections, *indices):
            if not _is_documented(name):
                missing.append(f"{stem}: {name}")
        for collection in collections:
            shape, _ = dataset_shapes.COLLECTION_SHAPES[collection]
            # Record fields and the fields of directly nested records.
            for field in sorted(_fields(shape, max_depth=2)):
                if not _is_documented(field):
                    missing.append(f"{collection}: {field}")
    assert not missing, "fields registered in dataset_shapes but not documented in README.md: " + ", ".join(missing)


def test_readme_field_bullets_name_existing_fields():
    """Every name that opens a field bullet in the data-file sections is an emitted field or index."""
    known = set(dataset_shapes.INDEX_SPECS) | set(dataset_shapes.COLLECTION_SHAPES)
    for shape, _ in dataset_shapes.COLLECTION_SHAPES.values():
        known |= _fields(shape, max_depth=None)

    start = README.index("### `data/symmetry_basics.json.gz`")
    end = README.index("### Canonical and composed datasets")
    unknown = []
    for line in README[start:end].splitlines():
        match = re.match(r"\s*- ((?:`[^`]+`(?:, | and |, and )?)+)", line)
        if not match:
            continue
        for name in re.findall(r"`([^`]+)`", match.group(1)):
            if _NAME.fullmatch(name) and name not in known and name not in dataset_shapes.DATASET_SHAPES:
                unknown.append(name)
    assert not unknown, "README field bullets name fields that the files do not have: " + ", ".join(unknown)


def test_readme_does_not_describe_retired_shapes():
    for stale in ("symops_xyz", "centering_translations_xyz", "symops_generators_xyz", "keyed by supergroup IT number"):
        assert stale not in README
    assert "github.com/httk/data-generator)" not in README
    assert "--recurse-submodules" in README
