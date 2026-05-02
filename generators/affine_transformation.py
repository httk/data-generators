"""Helpers for the public affine-transformation field convention."""

from __future__ import annotations

from copy import deepcopy


_MATRIX_KEYS = ("matrix", "pmat", "rmat")
_VECTOR_KEYS = ("vector", "pvec", "tvec")
_AFFINE_CORE_KEYS = {
    "affine_transformation",
    "matrix",
    "vector",
    "pmat",
    "pvec",
    "rmat",
    "tvec",
    "xyz",
    "det",
    "rmat_det",
    "is_orthogonal",
    "rmat_is_orthogonal",
    "pmat_is_orthogonal",
}


def affine_matrix(record: dict):
    """Return the matrix part from either new or legacy field names."""
    if "affine_transformation" in record:
        return affine_matrix(record["affine_transformation"])
    for key in _MATRIX_KEYS:
        if key in record:
            return record[key]
    raise KeyError(
        "Affine transformation has no affine_transformation/matrix/pmat/rmat field"
    )


def affine_vector(record: dict):
    """Return the vector part from either new or legacy field names."""
    if "affine_transformation" in record:
        return affine_vector(record["affine_transformation"])
    for key in _VECTOR_KEYS:
        if key in record:
            return record[key]
    raise KeyError(
        "Affine transformation has no affine_transformation/vector/pvec/tvec field"
    )


def is_affine_record(record: dict) -> bool:
    """Return True when a dictionary carries an affine matrix/vector pair."""
    return "affine_transformation" in record or (
        any(key in record for key in _MATRIX_KEYS)
        and any(key in record for key in _VECTOR_KEYS)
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
        out[key] = normalize_affine_tree(value)
    out["affine_transformation"] = affine_payload(record)
    return out


def wrap_basis_transform(record: dict) -> dict:
    """Return one basis-transform-like record with embedded affine core."""
    return wrap_affine_record(record)


def wrap_op(record: dict) -> dict:
    """Return one crystallographic operation record with embedded affine core."""
    return wrap_affine_record(record)


def normalize_affine_tree(value):
    """Embed affine-transform records recursively inside ``value``."""
    if isinstance(value, list):
        return [normalize_affine_tree(item) for item in value]
    if isinstance(value, dict):
        if is_affine_record(value):
            return wrap_affine_record(value)
        return {
            key: normalize_affine_tree(item)
            for key, item in value.items()
        }
    return value
