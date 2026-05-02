"""Shared JSON I/O helpers for generator scripts."""

from __future__ import annotations

import functools
import gzip
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    import tomli as tomllib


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
        payload = json.load(f)
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        data = payload["data"]
        indicies = payload.get("indicies") if isinstance(payload.get("indicies"), dict) else {}
        if len(data) == 1 and isinstance(data.get("entries"), dict):
            return _denormalize_dynamic_lists(data["entries"])
        if len(data) == 1 and isinstance(data.get("hall_to_it_std_transform"), dict):
            return data["hall_to_it_std_transform"]
        if len(data) == 1 and "maximal_subgroup_relations" in data:
            return _maximal_subgroup_records_to_map(data["maximal_subgroup_relations"])
        if len(data) == 1 and "transformations_per_hall" in data:
            return {
                "transformations_per_hall": _records_to_keyed_map(
                    data["transformations_per_hall"], "hall_entry"
                )
            }
        if len(data) == 1 and "transformations_per_it_number" in data:
            return {
                "transformations_per_it_number": _records_to_keyed_map(
                    data["transformations_per_it_number"], "it_number"
                )
            }
        coset_data = data.get("affine_normalizer_coset_data")
        if isinstance(coset_data, list):
            index = indicies.get("hall_symbol_to_affine_normalizer_coset_data")
            if isinstance(index, dict):
                return {
                    str(hall_key): coset_data[int(position)]
                    for hall_key, position in index.items()
                }
            return {
                str(entry["hall_entry"]): entry
                for entry in coset_data
                if isinstance(entry, dict) and "hall_entry" in entry
            }
        return _denormalize_dynamic_lists(data)
    if isinstance(payload, dict) and isinstance(payload.get("entries"), dict):
        return _denormalize_dynamic_lists(payload["entries"])
    return payload


def _target_groups_to_map(value, key_names=("target_hall_entry", "target_it_number")):
    if isinstance(value, dict):
        return _denormalize_dynamic_lists(value)
    if not isinstance(value, list):
        return value
    out = {}
    for group in value:
        if not isinstance(group, dict):
            continue
        key = None
        for key_name in key_names:
            if key_name in group:
                key = str(group[key_name])
                break
        if key is None:
            continue
        out[key] = _denormalize_dynamic_lists(group.get("transforms", []))
    return out


def _parent_groups_to_map(value, value_field):
    if isinstance(value, dict):
        return _denormalize_dynamic_lists(value)
    if not isinstance(value, list):
        return value
    out = {}
    for group in value:
        if isinstance(group, dict) and "parent" in group:
            raw = group.get(value_field, group.get("criteria", []))
            if value_field == "constraints":
                out[str(group["parent"])] = _denormalize_criteria_constraints(raw)
            elif value_field == "splits":
                out[str(group["parent"])] = _denormalize_wyckoff_splits(raw)
            else:
                out[str(group["parent"])] = _denormalize_dynamic_lists(raw)
    return out


def _denormalize_wyckoff_splits(value):
    if not isinstance(value, list):
        return _denormalize_dynamic_lists(value)
    rows = []
    for row in value:
        if isinstance(row, dict) and {"letter", "xyz", "affine"}.issubset(row):
            rows.append([
                row["letter"],
                row["xyz"],
                _denormalize_dynamic_lists(row["affine"]),
            ])
        else:
            rows.append(_denormalize_dynamic_lists(row))
    return rows


def _denormalize_criteria_constraints(value):
    if not isinstance(value, list):
        return _denormalize_dynamic_lists(value)
    rows = []
    for row in value:
        if not isinstance(row, dict):
            rows.append(_denormalize_dynamic_lists(row))
            continue
        out = {k: _denormalize_dynamic_lists(v) for k, v in row.items()}
        roles = out.get("roles")
        if isinstance(roles, list):
            out["roles"] = [
                [role["letter"], role["index"]]
                if isinstance(role, dict) and "letter" in role and "index" in role
                else role
                for role in roles
            ]
        rows.append(out)
    return rows


def _wyckoff_list_to_map(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, list):
        return value
    out = {}
    for item in value:
        if isinstance(item, dict) and "letter" in item:
            entry = dict(item)
            letter = str(entry.pop("letter"))
            out[letter] = _denormalize_dynamic_lists(entry)
    return out


def _maximal_subgroup_records_to_map(value):
    if isinstance(value, dict):
        return _denormalize_dynamic_lists(value)
    if not isinstance(value, list):
        return value
    out = {}
    for group in value:
        if not isinstance(group, dict) or "supergroup_it_number" not in group:
            continue
        relations = []
        for relation in group.get("relations", []):
            if isinstance(relation, dict):
                item = dict(relation)
                if "subgroup_it_number" in item and "it_number" not in item:
                    item["it_number"] = item.pop("subgroup_it_number")
                relations.append(_denormalize_dynamic_lists(item))
            else:
                relations.append(relation)
        out[str(group["supergroup_it_number"])] = relations
    return out


def _records_to_keyed_map(value, key_field):
    if isinstance(value, dict):
        return _denormalize_dynamic_lists(value)
    if not isinstance(value, list):
        return value
    out = {}
    for row in value:
        if isinstance(row, dict) and key_field in row:
            record = dict(row)
            key = str(record.pop(key_field))
            out[key] = _denormalize_dynamic_lists(record)
    return out


def _denormalize_dynamic_lists(value):
    """Convert public list-based data shapes back to internal lookup maps."""
    if isinstance(value, list):
        return [_denormalize_dynamic_lists(item) for item in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if key == "wyckoff":
            out[key] = _wyckoff_list_to_map(item)
        elif key == "wyckoff_splitting":
            out[key] = _parent_groups_to_map(item, "splits")
        elif key == "criteria":
            out[key] = _parent_groups_to_map(item, "constraints")
        elif key in {"baernighausen", "backward_lift_criteria"}:
            out[key] = _target_groups_to_map(item)
        elif key == "maximal_subgroup_relations":
            out[key] = _maximal_subgroup_records_to_map(item)
        elif key == "transformations_per_hall":
            out[key] = _records_to_keyed_map(item, "hall_entry")
        elif key == "transformations_per_it_number":
            out[key] = _records_to_keyed_map(item, "it_number")
        else:
            out[key] = _denormalize_dynamic_lists(item)
    return out


def symmetry_basics_entries(payload):
    """Return Hall-keyed entries from symmetry_basics payload.

    Supports both legacy shape:
      { "<hall_entry>": {...}, ... }
    and JSON-LD wrapped shape:
      { "@context": ..., "data": { "spacegroups": [{...}, ...] },
        "indicies": { "index_hall_entry_to_spacegroups": { "<hall_entry>": 0, ... } } }
      { "@context": ..., "spacegroups": { "<hall_entry>": {...}, ... } }
      { "@context": ..., "spacegroups": [{...}, ...],
        "index_hall_entry_to_spacegroups": { "<hall_entry>": 0, ... } }
      { "@context": ..., "entries": { "<hall_entry>": {...}, ... } }
    """
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        data = payload["data"]
        indicies = payload.get("indicies") if isinstance(payload.get("indicies"), dict) else {}
        if isinstance(data.get("spacegroups"), list):
            spacegroups = data["spacegroups"]
            index = indicies.get("index_hall_entry_to_spacegroups")
            if isinstance(index, dict):
                return {
                    str(hall_key): _denormalize_dynamic_lists(
                        spacegroups[int(position)]
                    )
                    for hall_key, position in index.items()
                }
            return {
                str(entry["hall_entry"]): _denormalize_dynamic_lists(entry)
                for entry in spacegroups
                if isinstance(entry, dict) and "hall_entry" in entry
            }
        if isinstance(data.get("spacegroups"), dict):
            return _denormalize_dynamic_lists(data["spacegroups"])
        if isinstance(data.get("entries"), dict):
            return data["entries"]
    if isinstance(payload, dict) and isinstance(payload.get("spacegroups"), dict):
        return payload["spacegroups"]
    if isinstance(payload, dict) and isinstance(payload.get("spacegroups"), list):
        spacegroups = payload["spacegroups"]
        index = payload.get("index_hall_entry_to_spacegroups")
        if isinstance(index, dict):
            return {
                str(hall_key): _denormalize_dynamic_lists(
                    spacegroups[int(position)]
                )
                for hall_key, position in index.items()
            }
        return {
            str(entry["hall_entry"]): _denormalize_dynamic_lists(entry)
            for entry in spacegroups
            if isinstance(entry, dict) and "hall_entry" in entry
        }
    if isinstance(payload, dict) and isinstance(payload.get("entries"), dict):
        return payload["entries"]
    return payload


def load_symmetry_basics(path: Path | str):
    """Load symmetry_basics and return Hall-keyed entries map."""
    return symmetry_basics_entries(load_json(path))


def std_to_hall_from_symmetry_basics(symmetry_basics: dict) -> dict[str, str]:
    """Return IT-number -> reference Hall-entry mapping from symmetry_basics."""
    mapping: dict[str, str] = {}
    for hall_key, payload in symmetry_basics.items():
        if not isinstance(payload, dict) or not payload.get("is_reference_setting"):
            continue
        ita = str(int(payload["it_number"]))
        previous = mapping.get(ita)
        if previous is not None and previous != hall_key:
            raise RuntimeError(
                f"Multiple reference settings for IT {ita}: {previous!r}, {hall_key!r}"
            )
        mapping[ita] = str(hall_key)

    missing = [str(i) for i in range(1, 231) if str(i) not in mapping]
    if missing:
        raise RuntimeError(
            "Missing reference Hall entries for IT numbers: "
            + ", ".join(missing[:20])
            + (" ..." if len(missing) > 20 else "")
        )
    return {str(i): mapping[str(i)] for i in range(1, 231)}


_DATASET_METADATA = {
    "symmetry_basics": (
        "Basic symmetry information generated by httk data-generators",
        "Space-group setting data including symbols, symmetry operations, "
        "Wyckoff positions, setting metadata, IT-number lookup indices, and "
        "data for crystallographic point-groups.",
        ("cctbx", "spglib"),
    ),
    "maximal_subgroup_relations": (
        "Maximal Subgroup Relations",
        "IT-number keyed maximal subgroup adjacency list used to bound subgroup searches.",
        ("cctbx",),
    ),
    "baernighausen_std": (
        "Bärnighausen Std Transforms",
        "Chosen std-setting subgroup transforms and Wyckoff splittings keyed by IT number pairs.",
        ("cctbx",),
    ),
    "backward_lift_criteria_std": (
        "Backward Lift Criteria (Std)",
        "Constraint systems derived from std Bärnighausen transforms for fast backward-lift solving.",
        (),
    ),
    "isomorphic_subgroups_std": (
        "Isomorphic Subgroups (Std)",
        "Std-setting same-setting isomorphic subgroup transforms grouped by IT number.",
        ("cctbx",),
    ),
    "isomorphic_subgroups_hall": (
        "Isomorphic Subgroups (Hall)",
        "Hall-keyed same-setting isomorphic subgroup transforms.",
        ("cctbx",),
    ),
    "euclidean_normalizer": (
        "Euclidean Normalizer (Hall)",
        "Full Euclidean normalizer operations per Hall setting.",
        ("cctbx",),
    ),
    "transformations_hall": (
        "Transformations (Hall)",
        (
            "Hall-keyed transformation records under transformations_per_hall. "
            "Each Hall-entry record contains euclidean_normalizer, "
            "hall_to_it_std_transform, orthogonal_affine_normalizer, "
            "affine_normalizer, continuous_normalizer, isomorphic_subgroups, "
            "and baernighausen sections."
        ),
        ("cctbx",),
    ),
    "transformations_std": (
        "Transformations (Std)",
        (
            "IT-number keyed standard-setting transformation records under "
            "transformations_per_it_number. Each IT-number record contains "
            "baernighausen, backward_lift_criteria, isomorphic_subgroups, "
            "same_space_group_affine_images_std, continuous_normalizer, "
            "orthogonal_affine_normalizer, and affine_normalizer sections."
        ),
        ("cctbx",),
    ),
    "hall_to_it_std_transform": (
        "Hall to IT Std Transform",
        "Hall-entry keyed exact change-of-basis transforms from each Hall setting "
        "to its IT-standard Hall reference setting.",
        ("cctbx",),
    ),
    "continuous_euclidean_normalizer_hall": (
        "Continuous Euclidean Normalizer (Hall)",
        "Continuous allowed origin-shift subspace basis vectors per Hall setting.",
        ("cctbx",),
    ),
    "continuous_euclidean_normalizer_std": (
        "Continuous Euclidean Normalizer (Std)",
        "Continuous allowed origin-shift subspace basis vectors per IT std setting.",
        ("cctbx",),
    ),
    "point_group_basics": (
        "Point Group Basics",
        "Point-group symbol, operation, and classification metadata derived from cctbx.",
        ("cctbx", "spgrep"),
    ),
    "spacegroup_symbols": (
        "Hall/ITA Space-Group Symbols",
        (
            "Space-group symbols and setting metadata based on International "
            "Tables for Crystallography Volume A table 1.5.4.4 and Volume B "
            "table A1.4.2.7."
        ),
        ("cctbx",),
    ),
    "affine_normalizer_cosets": (
        "Affine Normalizer Cosets",
        (
            "Affine normalizer coset representatives modulo the space group for "
            "each Hall setting, including orthogonal signed-permutation "
            "representatives and bounded unimodular-integer representatives."
        ),
        ("cctbx",),
    ),
    "baernighausen_hall": (
        "Bärnighausen Hall Transforms",
        "Hall-keyed subgroup transforms and Wyckoff splittings for maximal subgroup IT relations.",
        ("cctbx",),
    ),
}


def _dataset_stem(path: Path | str) -> str:
    path = Path(path)
    name = path.name
    if name.endswith(".json.gz"):
        return name[:-8]
    if name.endswith(".json"):
        return name[:-5]
    return path.stem


def _context_with_metadata_prefixes(context: dict | list | None):
    meta_ctx = {
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "dcterms": "http://purl.org/dc/terms/",
        "dcat": "http://www.w3.org/ns/dcat#",
        "adms": "http://www.w3.org/ns/adms#",
        "prov": "http://www.w3.org/ns/prov#",
        "schema": "https://schema.org/",
        "creator": "dcterms:creator",
        "name": "schema:name",
        "version": "dcat:version",
        "versionNotes": "adms:versionNotes",
        "softwareVersion": "schema:softwareVersion",
    }
    if context is None:
        return meta_ctx
    if isinstance(context, list):
        return [*context, meta_ctx]
    if isinstance(context, dict):
        return {**context, **meta_ctx}
    return context


_SCOPED_COLLECTION_ENTRYTYPES = {
    "spacegroups": "spacegroups",
    "pointgroups": "pointgroups",
    "transformations_per_hall": "spacegroups",
    "transformations_per_it_number": "spacegroups",
}

_SCOPED_COLLECTION_FIELDS = {
    "transformations_per_hall": {
        "hall_entry",
        "euclidean_normalizer",
        "hall_to_it_std_transform",
        "orthogonal_affine_normalizer",
        "affine_normalizer",
        "continuous_normalizer",
        "isomorphic_subgroups",
        "baernighausen",
    },
    "transformations_per_it_number": {
        "it_number",
        "baernighausen",
        "backward_lift_criteria",
        "isomorphic_subgroups",
        "same_space_group_affine_images_std",
        "continuous_normalizer",
        "orthogonal_affine_normalizer",
        "affine_normalizer",
    },
}


def _inject_collection_terms(context: dict | list, collections: dict[str, object]):
    known_fields = _provider_symmetry_fields()
    collection_terms = {}
    for k, value in collections.items():
        term = {
            "@id": _provider_field_iri(k) if k in known_fields else k,
        }
        if isinstance(value, dict):
            term["@container"] = "@id"
        if k in _SCOPED_COLLECTION_ENTRYTYPES:
            entrytype = _SCOPED_COLLECTION_ENTRYTYPES[k]
            scoped_fields = _SCOPED_COLLECTION_FIELDS.get(k)
            if scoped_fields is None:
                term["@context"] = _entrytype_context(entrytype)
            else:
                term["@context"] = {
                    field: _provider_field_iri(field, entrytype)
                    for field in sorted(scoped_fields)
                }
        collection_terms[k] = term
    if isinstance(context, list):
        return [*context, collection_terms]
    if isinstance(context, dict):
        return {**context, **collection_terms}
    return context


def _inject_id_map_terms(context: dict | list, collection_keys: tuple[str, ...]):
    return _inject_collection_terms(context, {key: {} for key in collection_keys})


ANYTERIAL_PROPERTY_BASES = {
    "spacegroups": "https://schemas.anyterial.se/v0.1/properties/spacegroups/",
    "pointgroups": "https://schemas.anyterial.se/v0.1/properties/pointgroups/",
}
ANYTERIAL_SYMMETRY_PROPERTY_BASE = ANYTERIAL_PROPERTY_BASES["spacegroups"]

@functools.lru_cache(maxsize=None)
def _provider_fields(entrytype: str) -> frozenset[str]:
    """Return fields with source definitions for one Anyterial entry type.

    JSON-LD contexts should only declare fields for which the checked-out
    Anyterial schema submodule has compiled property definitions.
    """
    provider_dir = (
        _repo_root()
        / "dependencies"
        / "schemas"
        / "anyterial-schemas"
        / "defs"
        / "v0.1"
        / "properties"
        / entrytype
    )
    if not provider_dir.is_dir():
        raise FileNotFoundError(
            "Could not locate Anyterial property definitions at "
            f"{provider_dir}"
        )
    return frozenset(path.stem for path in provider_dir.glob("*.json"))


@functools.lru_cache(maxsize=1)
def _provider_symmetry_fields() -> frozenset[str]:
    """Return all field names defined by the Anyterial symmetry entry types."""
    return _provider_fields("spacegroups") | _provider_fields("pointgroups")


def _provider_field_iri(field: str, entrytype: str | None = None) -> str:
    """Return the provider IRI for a field.

    When an entry type is provided, the term is resolved in that entry-type
    namespace. Without an entry type, space-group definitions are preferred for
    backwards-compatible top-level contexts; point-group-only terms use the
    point-group namespace. Shared names are disambiguated in combined documents
    through JSON-LD 1.1 scoped contexts on the ``spacegroups`` and
    ``pointgroups`` collection terms.
    """
    if entrytype is not None:
        if field in _provider_fields(entrytype):
            return f"{ANYTERIAL_PROPERTY_BASES[entrytype]}{field}"
        raise KeyError(
            f"No Anyterial {entrytype} property definition for field: {field}"
        )
    for candidate in ("spacegroups", "pointgroups"):
        if field in _provider_fields(candidate):
            return f"{ANYTERIAL_PROPERTY_BASES[candidate]}{field}"
    raise KeyError(f"No Anyterial property definition for field: {field}")


def _entrytype_context(entrytype: str) -> dict[str, str]:
    """Return a scoped context for all fields defined for one entry type."""
    fields = set(_provider_fields(entrytype))
    # ``asu_cut`` is a reusable inherited schema component, not an emitted
    # space-group field.
    fields.discard("asu_cut")
    return {
        field: _provider_field_iri(field, entrytype)
        for field in sorted(fields)
    }


def anyterial_symmetry_context(*fields: str) -> dict[str, str]:
    """Build a JSON-LD term map for provider-defined symmetry fields."""
    known = _provider_symmetry_fields()
    missing = sorted(set(fields) - known)
    if missing:
        raise KeyError(
            "No Anyterial symmetry property definitions for fields: "
            + ", ".join(missing)
        )
    return {field: _provider_field_iri(field) for field in fields}

_FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HALL_KEY_RE = re.compile(r"^-?[pabcifr](?:_|$).*[0-9-]", re.IGNORECASE)

_KEYED_MAP_FIELDS = {
    "entries",
    "items",
    "spacegroup_symbols",
    "spacegroups",
    "pointgroups",
    "affine_normalizer_coset_data",
    "transformations_per_hall",
    "transformations_per_it_number",
    "wyckoff",
    "wyckoff_sets",
    "wyckoff_splitting",
    "baernighausen",
    "maximal_subgroup_relations",
    "backward_lift_criteria",
    "isomorphic_subgroups",
    "continuous_normalizer",
    "euclidean_normalizer",
    "orthogonal_affine_normalizer",
    "affine_normalizer",
    "orthogonal_affine_normalizer_cosets",
    "affine_normalizer_cosets",
}

_INDEX_COLLECTION_FIELDS = {
    "index_hall_entry_to_spacegroups",
    "index_hall_entry_to_spacegroup_symbols",
    "index_hall_entry_to_transformations_per_hall",
    "index_it_number_to_std_spacegroups",
    "index_it_number_to_spglib_default_spacegroups",
    "index_it_number_to_transformations_per_it_number",
    "index_setting_it_nc_to_spacegroups",
    "index_setting_it_nc_to_spacegroup_symbols",
    "index_supergroup_it_number_to_maximal_subgroup_relations",
    "hall_symbol_to_affine_normalizer_coset_data",
}


def _context_terms(context) -> set[str]:
    terms: set[str] = set()
    if isinstance(context, list):
        for item in context:
            terms.update(_context_terms(item))
    elif isinstance(context, dict):
        for key in context:
            if isinstance(key, str) and _FIELD_NAME_RE.match(key):
                terms.add(key)
    return terms


def _looks_like_field_name(key) -> bool:
    if not isinstance(key, str) or not _FIELD_NAME_RE.match(key):
        return False
    if key.isdigit() or key.startswith("-"):
        return False
    if _HALL_KEY_RE.match(key):
        return False
    # Single-letter dictionary keys are usually Wyckoff letters or symbolic variables.
    if len(key) == 1:
        return False
    return True


def _collect_payload_fields(obj, *, include_current_keys: bool = True) -> set[str]:
    fields: set[str] = set()
    if isinstance(obj, list):
        for item in obj:
            fields.update(_collect_payload_fields(item, include_current_keys=True))
        return fields
    if not isinstance(obj, dict):
        return fields

    for key, value in obj.items():
        if not isinstance(key, str) or key.startswith("@"):
            continue
        if include_current_keys and _looks_like_field_name(key):
            fields.add(key)

        if key in _KEYED_MAP_FIELDS and isinstance(value, dict):
            for child in value.values():
                fields.update(
                    _collect_payload_fields(child, include_current_keys=True)
                )
        elif key == "items" and isinstance(value, list):
            fields.update(_collect_payload_fields(value, include_current_keys=True))
        else:
            fields.update(_collect_payload_fields(value, include_current_keys=True))
    return fields


def _add_fallback_context_terms(context, payload):
    """Add JSON-LD terms only for provider-defined symmetry fields."""
    fields = _collect_payload_fields(payload)
    for collection_key in _SCOPED_COLLECTION_ENTRYTYPES:
        if collection_key in payload:
            fields -= _collect_payload_fields(payload[collection_key])
    known_fields = _provider_symmetry_fields()
    missing = {
        field: _provider_field_iri(field)
        for field in sorted((fields & known_fields) - _context_terms(context))
    }
    if not missing:
        return context
    if isinstance(context, list):
        return [*context, missing]
    if isinstance(context, dict):
        return {**missing, **context}
    return missing


def _build_jsonld_header(
    path: Path | str,
    *,
    context: dict | list | None,
    title: str | None,
    description: str | None,
    dataset_id: str | None,
):
    stem = _dataset_stem(path)
    default_title, default_description, default_libraries = _DATASET_METADATA.get(
        stem, (None, None, ())
    )
    libraries = tuple(default_libraries)
    library_links = {
        "cctbx": "[cctbx](https://cctbx.github.io/)",
        "spgrep": "[spgrep](https://spglib.github.io/spgrep/)",
        "spglib": "[spglib](https://spglib.readthedocs.io/)",
    }
    if libraries:
        libs_text = ", ".join(library_links.get(name, name) for name in libraries)
        library_sentence = f" The data in this file was generated using {libs_text}."
    else:
        library_sentence = ""
    now = datetime.now(timezone.utc)
    created = now.isoformat().replace("+00:00", "Z")
    issued = now.date().isoformat()
    project_metadata = _load_project_metadata()
    git_describe = _git_describe()
    dataset_version = project_metadata["version"]
    base_id = dataset_id or f"urn:data-generators:{stem}"
    if dataset_id is None and dataset_version:
        base_id = f"{base_id}/{dataset_version}"
    payload = {
        "@context": _context_with_metadata_prefixes(context),
        "@id": base_id,
        "@type": "dcat:Dataset",
        "dcterms:title": title or default_title or stem,
        "dcterms:created": created,
        "dcterms:issued": issued,
        "rdfs:comment": (
            (description or default_description or f"{stem} generated dataset.")
            + library_sentence
        ),
    }
    if dataset_version:
        payload["version"] = dataset_version
    if project_metadata["version_notes"]:
        payload["versionNotes"] = project_metadata["version_notes"]
    if project_metadata["creator"]:
        payload["creator"] = {
            "@type": "schema:Person",
            "name": project_metadata["creator"],
        }
    if project_metadata["license"]:
        payload["dcterms:license"] = project_metadata["license"]
    generated_by: dict[str, str] = {"@type": "prov:SoftwareAgent"}
    if project_metadata["generated_by"]:
        generated_by["@id"] = project_metadata["generated_by"]
    if project_metadata["name"]:
        generated_by["name"] = project_metadata["name"]
    if dataset_version:
        generated_by["version"] = dataset_version
    if git_describe:
        generated_by["softwareVersion"] = git_describe
    if len(generated_by) > 1:
        payload["prov:wasGeneratedBy"] = generated_by
    return payload


@functools.lru_cache(maxsize=1)
def _git_describe() -> str | None:
    repo_root = _repo_root()
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--abbrev=40"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    out = result.stdout.strip()
    return out or None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=1)
def _load_project_metadata() -> dict[str, str | None]:
    pyproject_path = _repo_root() / "pyproject.toml"
    with pyproject_path.open("rb") as handle:
        payload = tomllib.load(handle)

    project = payload.get("project", {})
    urls = project.get("urls", {})
    tool_metadata = (
        payload.get("tool", {})
        .get("data_generators", {})
        .get("generated_data", {})
    )

    authors = project.get("authors") or []
    creator = tool_metadata.get("creator")
    if creator is None and authors:
        first_author = authors[0]
        if isinstance(first_author, dict):
            creator = first_author.get("name")

    license_value = tool_metadata.get("license")
    if license_value is None:
        raw_license = project.get("license")
        if isinstance(raw_license, str):
            license_value = raw_license
        elif isinstance(raw_license, dict):
            license_value = raw_license.get("text")

    generated_by = tool_metadata.get("generated_by")
    if generated_by is None and isinstance(urls, dict):
        generated_by = urls.get("Repository") or urls.get("repository")

    name = project.get("name")
    version = project.get("version")
    version_notes = tool_metadata.get("version_notes")
    return {
        "creator": creator,
        "license": license_value,
        "generated_by": generated_by,
        "name": name if isinstance(name, str) else None,
        "version": version if isinstance(version, str) else None,
        "version_notes": version_notes if isinstance(version_notes, str) else None,
    }


def write_jsonld_entries(
    path: Path | str,
    entries,
    pretty: bool,
    ensure_ascii: bool = False,
    context: dict | list | None = None,
    title: str | None = None,
    description: str | None = None,
    dataset_id: str | None = None,
    payload_field: str = "entries",
):
    """Write a JSON-LD wrapper with payload fields under top-level ``data``."""
    payload = _build_jsonld_header(
        path,
        context=context,
        title=title,
        description=description,
        dataset_id=dataset_id,
    )
    payload["@context"] = _inject_id_map_terms(payload["@context"], (payload_field,))
    payload["data"] = {payload_field: entries}
    payload["@context"] = _add_fallback_context_terms(payload["@context"], payload)
    write_json(path, payload, pretty=pretty, ensure_ascii=ensure_ascii)


def write_jsonld_collections(
    path: Path | str,
    collections: dict[str, object],
    pretty: bool,
    ensure_ascii: bool = False,
    context: dict | list | None = None,
    title: str | None = None,
    description: str | None = None,
    dataset_id: str | None = None,
):
    """Write a JSON-LD wrapper with payload fields under top-level ``data``.

    Collections whose names are known index fields are metadata indexes over
    the payload and are written under the top-level ``indicies`` object.
    """
    payload = _build_jsonld_header(
        path,
        context=context,
        title=title,
        description=description,
        dataset_id=dataset_id,
    )
    data_collections = {
        key: value
        for key, value in collections.items()
        if key not in _INDEX_COLLECTION_FIELDS
    }
    index_collections = {
        key: value
        for key, value in collections.items()
        if key in _INDEX_COLLECTION_FIELDS
    }
    payload["@context"] = _inject_collection_terms(
        payload["@context"],
        data_collections,
    )
    payload["data"] = data_collections
    if index_collections:
        payload["indicies"] = index_collections
    payload["@context"] = _add_fallback_context_terms(
        payload["@context"],
        {**payload, "indicies": {}},
    )
    write_json(path, payload, pretty=pretty, ensure_ascii=ensure_ascii)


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
