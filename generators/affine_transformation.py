"""Helpers for the public affine-transformation field convention."""

from __future__ import annotations

from copy import deepcopy


_MATRIX_KEYS = ("matrix", "pmat", "rmat")
_VECTOR_KEYS = ("vector", "pvec", "tvec")


def affine_matrix(record: dict):
    """Return the matrix part from either new or legacy field names."""
    for key in _MATRIX_KEYS:
        if key in record:
            return record[key]
    raise KeyError("Affine transformation has no matrix/pmat/rmat field")


def affine_vector(record: dict):
    """Return the vector part from either new or legacy field names."""
    for key in _VECTOR_KEYS:
        if key in record:
            return record[key]
    raise KeyError("Affine transformation has no vector/pvec/tvec field")


def is_affine_record(record: dict) -> bool:
    """Return True when a dictionary carries an affine matrix/vector pair."""
    return (
        any(key in record for key in _MATRIX_KEYS)
        and any(key in record for key in _VECTOR_KEYS)
    )


def normalize_affine_record(record: dict) -> dict:
    """Return one affine-transform record using the public field names.

    The transformation core is serialized as ``matrix`` and ``vector``.  Legacy
    basis-transform fields (``pmat``, ``pvec``) and same-setting-operation
    fields (``rmat``, ``tvec``) are intentionally not copied.
    """
    out = {}
    for key, value in record.items():
        if key in {
            "matrix",
            "vector",
            "pmat",
            "pvec",
            "rmat",
            "tvec",
            "rmat_det",
            "rmat_is_orthogonal",
            "pmat_is_orthogonal",
        }:
            continue
        out[key] = normalize_affine_tree(value)

    out["matrix"] = deepcopy(affine_matrix(record))
    out["vector"] = deepcopy(affine_vector(record))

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


def normalize_affine_tree(value):
    """Normalize affine-transform records recursively inside ``value``."""
    if isinstance(value, list):
        return [normalize_affine_tree(item) for item in value]
    if isinstance(value, dict):
        if is_affine_record(value):
            return normalize_affine_record(value)
        return {
            key: normalize_affine_tree(item)
            for key, item in value.items()
        }
    return value
