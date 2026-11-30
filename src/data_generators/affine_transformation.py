"""Helpers for the public affine-transformation field convention."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

_MATRIX_KEYS = ("matrix", "pmat", "rmat", "P")
_VECTOR_KEYS = ("vector", "pvec", "tvec", "p")
_AFFINE_CORE_KEYS = {
    "affine_transformation",
    "matrix",
    "vector",
    "pmat",
    "pvec",
    "rmat",
    "tvec",
    "P",
    "p",
    "xyz",
    "det",
    "rmat_det",
    "is_orthogonal",
    "rmat_is_orthogonal",
    "pmat_is_orthogonal",
}


def _sort_key(value):
    text = str(value)
    try:
        return (0, int(text), text)
    except ValueError:
        return (1, text)


def wyckoff_splitting_to_list(value):
    """Return Wyckoff splitting as list records with explicit parent letters."""
    if value is None or isinstance(value, list):
        return normalize_affine_tree(value)
    if not isinstance(value, dict):
        return value
    return [
        {
            "parent": str(parent),
            "splits": [_split_to_public_record(row) for row in normalize_affine_tree(splits)],
        }
        for parent, splits in sorted(value.items(), key=lambda item: _sort_key(item[0]))
    ]


def _split_to_public_record(row):
    if isinstance(row, list) and len(row) == 3:
        return {
            "letter": row[0],
            "xyz": row[1],
            "affine": row[2],
        }
    return row


def criteria_to_list(value):
    """Return backward-lift criteria grouped by explicit parent letters."""
    if value is None or isinstance(value, list):
        return normalize_affine_tree(value)
    if not isinstance(value, dict):
        return value
    return [
        {
            "parent": str(parent),
            "constraints": [_criterion_to_public_record(row) for row in normalize_affine_tree(criteria)],
        }
        for parent, criteria in sorted(value.items(), key=lambda item: _sort_key(item[0]))
    ]


def _criterion_to_public_record(row):
    if not isinstance(row, dict):
        return row
    out = dict(row)
    roles = out.get("roles")
    if isinstance(roles, list):
        out["roles"] = [
            {"letter": role[0], "index": role[1]} if isinstance(role, list) and len(role) == 2 else role
            for role in roles
        ]
    return out


def target_transform_groups(mapping, key_name: str) -> list[dict]:
    """Convert a target-keyed transform map to list records.

    ``key_name`` is typically ``target_hall_entry`` or ``target_it_number``.
    """
    if mapping is None:
        return []
    if isinstance(mapping, list):
        return normalize_affine_tree(mapping)
    if not isinstance(mapping, dict):
        raise TypeError(f"Expected transform target map, got {type(mapping).__name__}")
    out = []
    for key, transforms in sorted(mapping.items(), key=lambda item: _sort_key(item[0])):
        target = int(key) if key_name.endswith("it_number") else str(key)
        out.append(
            {
                key_name: target,
                "transforms": normalize_affine_tree(transforms),
            }
        )
    return out


def affine_matrix(record: dict):
    """Return the matrix part from either new or legacy field names."""
    if "affine_transformation" in record:
        return affine_matrix(record["affine_transformation"])
    for key in _MATRIX_KEYS:
        if key in record:
            return record[key]
    raise KeyError("Affine transformation has no affine_transformation/matrix/pmat/rmat field")


def affine_vector(record: dict):
    """Return the vector part from either new or legacy field names."""
    if "affine_transformation" in record:
        return affine_vector(record["affine_transformation"])
    for key in _VECTOR_KEYS:
        if key in record:
            return record[key]
    raise KeyError("Affine transformation has no affine_transformation/vector/pvec/tvec field")


def is_affine_record(record: dict) -> bool:
    """Return True when a dictionary carries an affine matrix/vector pair."""
    return "affine_transformation" in record or (
        any(key in record for key in _MATRIX_KEYS) and any(key in record for key in _VECTOR_KEYS)
    )


def affine_payload(record: dict) -> dict:
    """Return the embedded affine-transformation payload for ``record``."""
    if "affine_transformation" in record:
        return deepcopy(record["affine_transformation"])
    out = {
        "matrix": deepcopy(affine_matrix(record)),
        "vector": deepcopy(affine_vector(record)),
    }
    if "xyz" in record:
        out["xyz"] = record["xyz"]
    if "det" in record:
        out["det"] = record["det"]
    elif "rmat_det" in record:
        out["det"] = record["rmat_det"]
    if "is_orthogonal" in record:
        out["is_orthogonal"] = record["is_orthogonal"]
    elif "rmat_is_orthogonal" in record:
        out["is_orthogonal"] = record["rmat_is_orthogonal"]
    elif "pmat_is_orthogonal" in record:
        out["is_orthogonal"] = record["pmat_is_orthogonal"]
    return out


def make_affine_transformation(
    matrix,
    vector,
    *,
    xyz=None,
    det=None,
    is_orthogonal=None,
) -> dict:
    """Build the pure embedded affine-transformation payload."""
    out = {
        "matrix": deepcopy(matrix),
        "vector": deepcopy(vector),
    }
    if xyz is not None:
        out["xyz"] = xyz
    if det is not None:
        out["det"] = det
    if is_orthogonal is not None:
        out["is_orthogonal"] = is_orthogonal
    return out


def wrap_affine_record(record: dict) -> dict:
    """Return ``record`` with the affine core embedded under one field."""
    out = {}
    for key, value in record.items():
        if key in _AFFINE_CORE_KEYS:
            continue
        out[key] = _normalize_field(key, value)
    out["affine_transformation"] = affine_payload(record)
    return out


def _normalize_field(key, value):
    """Normalize one record field, converting parent-keyed maps to public list form."""
    if key == "wyckoff_splitting":
        return wyckoff_splitting_to_list(value)
    if key == "criteria":
        return criteria_to_list(value)
    return normalize_affine_tree(value)


def wrap_basis_transform(record: dict) -> dict:
    """Return one basis-transform-like record with embedded affine core."""
    return wrap_affine_record(record)


def wrap_op(record: dict) -> dict:
    """Return one crystallographic operation record with embedded affine core."""
    return wrap_affine_record(record)


def normalize_affine_tree(value: Any) -> Any:
    """Embed affine-transform records recursively inside ``value``."""
    if isinstance(value, list):
        return [normalize_affine_tree(item) for item in value]
    if isinstance(value, dict):
        if is_affine_record(value):
            return wrap_affine_record(value)
        # Parent-keyed ``criteria``/``wyckoff_splitting`` maps take the public
        # list form whether or not the enclosing record is an affine record.
        return {key: _normalize_field(key, item) for key, item in value.items()}
    return value
