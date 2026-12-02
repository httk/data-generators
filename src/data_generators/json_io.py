"""Shared JSON I/O helpers for generator scripts."""

from __future__ import annotations

import functools
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile
import tomllib
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from data_generators import dataset_shapes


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

    raise FileNotFoundError(f"Could not locate JSON input {path!s} or compressed/uncompressed variant.")


# Inputs read since the last dataset was written: repo-relative name -> sha256.
# ``write_jsonld_entries``/``write_jsonld_collections`` record these as
# ``prov:wasDerivedFrom`` and then clear the mapping, so that a process writing
# several datasets does not attribute the inputs of one to the next.
_INPUT_PROVENANCE: dict[str, str] = {}

# Prefix for inputs that lie outside the repository. Such inputs cannot be
# re-checked by ``validate_generation_provenance`` and are rejected there.
EXTERNAL_INPUT_PREFIX = "external:"


def reset_input_provenance() -> None:
    """Forget the inputs recorded so far (start of a new output's derivation)."""
    _INPUT_PROVENANCE.clear()


def load_json_document(path: Path | str) -> Any:
    """Read a JSON(-LD) file as stored, recording it as an input of the next dataset written."""
    resolved = resolve_input_path(path)
    with resolved.open("rb") as raw:
        checksum = hashlib.file_digest(raw, "sha256").hexdigest()
    try:
        source_name = resolved.resolve().relative_to(_repo_root()).as_posix()
    except ValueError:
        source_name = EXTERNAL_INPUT_PREFIX + resolved.name
    _INPUT_PROVENANCE[source_name] = checksum
    opener = gzip.open if resolved.suffix == ".gz" else open
    with opener(resolved, "rt", encoding="utf-8") as f:
        return json.load(f)


def load_json(path: Path | str) -> Any:
    payload = load_json_document(path)
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        data = payload["data"]
        indicies_value = payload.get("indicies")
        indicies = indicies_value if isinstance(indicies_value, dict) else {}
        if len(data) == 1 and isinstance(data.get("entries"), dict):
            return _denormalize_dynamic_lists(data["entries"])
        if len(data) == 1 and isinstance(data.get("hall_to_it_std_transform"), dict):
            return data["hall_to_it_std_transform"]
        if len(data) == 1 and "maximal_subgroup_relations" in data:
            return _maximal_subgroup_records_to_map(data["maximal_subgroup_relations"])
        if len(data) == 1 and "transformations_per_hm_entry" in data:
            return {
                "transformations_per_hm_entry": _records_to_keyed_map(data["transformations_per_hm_entry"], "hm_entry")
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
                return {str(hall_key): coset_data[int(position)] for hall_key, position in index.items()}
            out: dict[str, Any] = {}
            for entry in coset_data:
                if not isinstance(entry, dict) or "hall_entry" not in entry:
                    raise ValueError(f"record without key field 'hall_entry': {_brief(entry)}")
                _insert_unique(out, str(entry["hall_entry"]), entry, "hall_entry")
            return out
        return _denormalize_dynamic_lists(data)
    if isinstance(payload, dict) and isinstance(payload.get("entries"), dict):
        return _denormalize_dynamic_lists(payload["entries"])
    return payload


# The list -> lookup-map conversions below are deliberately loud. A record that
# lacks its key field, or two records with the same key, would otherwise vanish
# without trace when the public list form is turned into a keyed map.
# The same logic is mirrored in the validation repository
# (validators/json_io.py and symmetry_finder/data_access.py).


def _brief(value) -> str:
    text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."


def _insert_unique(out: dict, key: str, value, what: str) -> None:
    """Fill a lookup map, refusing to overwrite an earlier record."""
    if key in out:
        raise ValueError(f"duplicate {what} {key!r} in list-form data; a keyed lookup would drop a record")
    out[key] = value


def _target_groups_to_map(value, key_names=("target_hall_entry", "target_it_number")):
    """Map target key -> list of transforms.

    The ``transforms`` value stays a list: several transforms for one target,
    including several with the same index, are legitimate.
    """
    if isinstance(value, dict):
        return _denormalize_dynamic_lists(value)
    if not isinstance(value, list):
        return value
    out: dict[str, Any] = {}
    for group in value:
        key = None
        if isinstance(group, dict):
            for key_name in key_names:
                if key_name in group:
                    key = str(group[key_name])
                    break
        if key is None:
            raise ValueError(f"target group without any of the key fields {key_names}: {_brief(group)}")
        _insert_unique(out, key, _denormalize_dynamic_lists(group.get("transforms", [])), "target group")
    return out


def _parent_groups_to_map(value, value_field):
    if isinstance(value, dict):
        return _denormalize_dynamic_lists(value)
    if not isinstance(value, list):
        return value
    out: dict[str, Any] = {}
    for group in value:
        if not isinstance(group, dict) or "parent" not in group:
            raise ValueError(f"{value_field} group without a 'parent' field: {_brief(group)}")
        raw = group.get(value_field, group.get("criteria", []))
        if value_field == "constraints":
            converted = _denormalize_criteria_constraints(raw)
        elif value_field == "splits":
            converted = _denormalize_wyckoff_splits(raw)
        else:
            converted = _denormalize_dynamic_lists(raw)
        _insert_unique(out, str(group["parent"]), converted, f"{value_field} parent")
    return out


def _denormalize_wyckoff_splits(value):
    if not isinstance(value, list):
        return _denormalize_dynamic_lists(value)
    rows = []
    for row in value:
        if isinstance(row, dict) and {"letter", "xyz", "affine"}.issubset(row):
            rows.append(
                [
                    row["letter"],
                    row["xyz"],
                    _denormalize_dynamic_lists(row["affine"]),
                ]
            )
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
                (
                    [role["letter"], role["index"]]
                    if isinstance(role, dict) and "letter" in role and "index" in role
                    else role
                )
                for role in roles
            ]
        rows.append(out)
    return rows


def _wyckoff_list_to_map(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, list):
        return value
    out: dict[str, Any] = {}
    for item in value:
        if not isinstance(item, dict) or "letter" not in item:
            raise ValueError(f"Wyckoff position without a 'letter' field: {_brief(item)}")
        entry = dict(item)
        letter = str(entry.pop("letter"))
        _insert_unique(out, letter, _denormalize_dynamic_lists(entry), "Wyckoff letter")
    return out


def _maximal_subgroup_records_to_map(value):
    if isinstance(value, dict):
        return _denormalize_dynamic_lists(value)
    if not isinstance(value, list):
        return value
    out: dict[str, Any] = {}
    for group in value:
        if not isinstance(group, dict) or "supergroup_it_number" not in group:
            raise ValueError(f"maximal-subgroup record without 'supergroup_it_number': {_brief(group)}")
        relations = []
        for relation in group.get("relations", []):
            if isinstance(relation, dict):
                item = dict(relation)
                if "subgroup_it_number" in item and "it_number" not in item:
                    item["it_number"] = item.pop("subgroup_it_number")
                relations.append(_denormalize_dynamic_lists(item))
            else:
                relations.append(relation)
        _insert_unique(out, str(group["supergroup_it_number"]), relations, "supergroup IT number")
    return out


def _records_to_keyed_map(value, key_field):
    if isinstance(value, dict):
        return _denormalize_dynamic_lists(value)
    if not isinstance(value, list):
        return value
    out: dict[str, Any] = {}
    for row in value:
        if not isinstance(row, dict) or key_field not in row:
            raise ValueError(f"record without key field {key_field!r}: {_brief(row)}")
        record = dict(row)
        key = str(record.pop(key_field))
        _insert_unique(out, key, _denormalize_dynamic_lists(record), key_field)
    return out


def _denormalize_dynamic_lists(value: Any) -> Any:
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
        elif key == "transformations_per_hm_entry":
            out[key] = _records_to_keyed_map(item, "hm_entry")
        elif key == "transformations_per_it_number":
            out[key] = _records_to_keyed_map(item, "it_number")
        else:
            out[key] = _denormalize_dynamic_lists(item)
    return out


def symmetry_basics_entries(payload: Any) -> dict[str, Any]:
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
        raw_indices = payload.get("indicies")
        indicies = raw_indices if isinstance(raw_indices, dict) else {}
        if isinstance(data.get("spacegroups"), list):
            spacegroups = data["spacegroups"]
            index = indicies.get("index_hall_entry_to_spacegroups")
            if isinstance(index, dict):
                return {
                    str(hall_key): _denormalize_dynamic_lists(spacegroups[int(position)])
                    for hall_key, position in index.items()
                }
            return _records_by_hall_entry(spacegroups)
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
                str(hall_key): _denormalize_dynamic_lists(spacegroups[int(position)])
                for hall_key, position in index.items()
            }
        return _records_by_hall_entry(spacegroups)
    if isinstance(payload, dict) and isinstance(payload.get("entries"), dict):
        return payload["entries"]
    return payload


def _records_by_hall_entry(spacegroups: list) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for entry in spacegroups:
        if not isinstance(entry, dict) or "hall_entry" not in entry:
            raise ValueError(f"record without key field 'hall_entry': {_brief(entry)}")
        _insert_unique(out, str(entry["hall_entry"]), _denormalize_dynamic_lists(entry), "hall_entry")
    return out


def load_symmetry_basics(path: Path | str) -> dict[str, Any]:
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
            raise RuntimeError(f"Multiple reference settings for IT {ita}: {previous!r}, {hall_key!r}")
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
        (
            "Space-group setting data including symbols, symmetry operations, "
            "Wyckoff positions, setting metadata, IT-number lookup indices, and "
            "data for crystallographic point-groups."
        ),
        ("cctbx", "spglib", "spgrep"),
    ),
    "symmetry_basics_hm_entry": (
        "Basic symmetry information per H-M entry generated by httk data-generators",
        (
            "The space-group records of symmetry_basics with one record per Hermann-Mauguin entry label (530) "
            "instead of one per Hall setting (527), and the point-group records. The three space group 68 "
            "Hall settings with two labels have one record per label, with that label's setting fields and "
            "Wyckoff letters."
        ),
        ("cctbx", "spglib", "spgrep"),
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
    "same_space_group_affine_images_std": (
        "Same-Space-Group Affine Images (Std)",
        (
            "Affine transformations X with X^-1 G X <= G for the IT standard settings of space groups 3-230: "
            "Euclidean-normalizer operations, inverse isomorphic-subgroup embeddings and their pairwise products."
        ),
        ("cctbx",),
    ),
    "same_space_group_affine_images_triclinic_std": (
        "Same-Space-Group Affine Images (Std, Triclinic)",
        (
            "Affine transformations X with X^-1 G X <= G for the IT standard settings of space groups 1 and 2: "
            "Euclidean-normalizer operations, inverse isomorphic-subgroup embeddings and their pairwise products."
        ),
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
    "transformations_hm_entry": (
        "Transformations (H-M Entry)",
        (
            "H-M-entry-keyed transformation records under transformations_per_hm_entry. "
            "Each H-M-entry record contains hall_entry, euclidean_normalizer, "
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
            "continuous_normalizer, orthogonal_affine_normalizer, and "
            "affine_normalizer sections."
        ),
        ("cctbx",),
    ),
    "hall_to_it_std_transform": (
        "Hall to IT Std Transform",
        (
            "Hall-entry keyed exact change-of-basis transforms from each Hall setting "
            "to its IT-standard Hall reference setting."
        ),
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
    "spacegroup_setting_transforms": (
        "Space-Group Setting Transforms",
        "Exact transforms from each tabulated Hall setting to its IT-standard Hall setting.",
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
        "@version": 1.1,
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "dcterms": "http://purl.org/dc/terms/",
        "dcat": "http://www.w3.org/ns/dcat#",
        "adms": "http://www.w3.org/ns/adms#",
        "prov": "http://www.w3.org/ns/prov#",
        "schema": "https://schema.org/",
        "xsd": "http://www.w3.org/2001/XMLSchema#",
        "creator": "dcterms:creator",
        "name": "schema:name",
        "version": "dcat:version",
        "versionNotes": "adms:versionNotes",
        "softwareVersion": "schema:softwareVersion",
        # Typed header values: dates are xsd literals, the license is an IRI.
        "dcterms:created": {"@id": "dcterms:created", "@type": "xsd:dateTime"},
        "dcterms:issued": {"@id": "dcterms:issued", "@type": "xsd:date"},
        "dcterms:license": {"@id": "dcterms:license", "@type": "@id"},
        "prov:endedAtTime": {"@id": "prov:endedAtTime", "@type": "xsd:dateTime"},
        # Always an array, also with a single input. Inside it the alias
        # ``name`` is switched off, so the entries keep their ``schema:name`` key
        # when a JSON-LD processor compacts the document.
        "prov:wasDerivedFrom": {"@id": "prov:wasDerivedFrom", "@container": "@set", "@context": {"name": None}},
        # Lookup tables from arbitrary key strings to row positions: one JSON literal.
        "indicies": {"@id": f"{HTTK_DEFS_BASE}datasets/indicies", "@type": "@json"},
    }
    if context is None:
        return meta_ctx
    if isinstance(context, list):
        return [*context, meta_ctx]
    if isinstance(context, dict):
        return {**context, **meta_ctx}
    return context


HTTK_DEFS_BASE = "https://schemas.httk.org/defs/v0.1/"
HTTK_DATASET_BASE = f"{HTTK_DEFS_BASE}datasets/"
# Collection name -> httk entry type (one of the dataset definitions that exist
# in httk-schemas: spacegroups, pointgroups, transformations).
HTTK_COLLECTION_ENTRYTYPES = {
    "affine_normalizer_coset_data": "transformations",
    "maximal_subgroup_relations": "transformations",
    "pointgroups": "pointgroups",
    "spacegroup_symbols": "spacegroups",
    "spacegroups": "spacegroups",
    "spacegroups_per_hm_entry": "spacegroups",
    "transformations_per_hm_entry": "transformations",
    "transformations_per_it_number": "transformations",
    "spacegroup_setting_transforms": "transformations",
    "baernighausen_std": "transformations",
    "backward_lift_criteria_std": "transformations",
    "isomorphic_subgroups_std": "transformations",
    "continuous_euclidean_normalizer_std": "transformations",
    "same_space_group_affine_images_per_it_number": "transformations",
    "same_space_group_affine_images_triclinic_per_it_number": "transformations",
}
HTTK_DATASET_COLLECTIONS = {
    name: f"{HTTK_DATASET_BASE}{entrytype}" for name, entrytype in HTTK_COLLECTION_ENTRYTYPES.items()
}


def _httk_defs_dir() -> Path:
    return _repo_root() / "dependencies" / "schemas" / "httk-schemas" / "defs" / "v0.1"


@functools.cache
def _httk_dataset_types() -> frozenset[str]:
    """Dataset (entry) types that have a definition in the httk-schemas checkout."""
    datasets_dir = _httk_defs_dir() / "datasets"
    if not datasets_dir.is_dir():
        raise FileNotFoundError(
            f"Could not locate httk dataset definitions at {datasets_dir}; "
            "initialise the schema submodule with 'git submodule update --init --recursive'"
        )
    return frozenset(path.stem for path in datasets_dir.glob("*.json"))


def _provider_entrytype_for_field(field: str) -> str | None:
    """Return the httk entry type that defines ``field``.

    Shared names intentionally resolve to ``spacegroups`` by default for
    unscoped compatibility, while collection-scoped contexts pass an explicit
    entry type when they need point-group meanings.
    """
    for candidate in ("spacegroups", "pointgroups", "transformations", "symmetry"):
        if field in _provider_fields(candidate):
            return candidate
    return None


@functools.cache
def _property_definition(entrytype: str, field: str) -> dict:
    path = _httk_defs_dir() / "properties" / entrytype / f"{field}.json"
    with path.open("rt", encoding="utf-8") as handle:
        return json.load(handle)


def _schema_types(schema) -> set[str]:
    declared = schema.get("type") if isinstance(schema, dict) else None
    if isinstance(declared, str):
        return {declared}
    if isinstance(declared, list):
        return {item for item in declared if isinstance(item, str)}
    return set()


# ---------------------------------------------------------------------------
# JSON-LD term definitions
#
# The *form* of every term (plain value, node, ordered list, JSON literal) is
# derived from the declared record shapes in ``dataset_shapes``, so a field
# that is added there needs no JSON-LD-specific work. The *IRI* of a term is
# the httk-schemas property definition of the field where one exists.
#
# Rules (``_value_form``), chosen so that expanding a document and compacting
# the result with the document's own context returns the document:
#
# * a string, integer or boolean is a plain value;
# * a record is a node with its own scoped context, so its fields stay
#   individually addressable (operations, Wyckoff positions, transforms, ...);
# * an array is an RDF list (``@list``), also when nested (vectors, matrices,
#   lists of vectors, rule tables) and when its entries are records: order,
#   repeated entries, a single entry and an empty array all survive;
# * a value that may be ``null`` is a JSON literal (``@json``), because
#   JSON-LD drops null-valued properties; so is a value without a fixed record
#   shape.
#
# Scoped contexts are complete (every declared field of a record is defined in
# the context of that record), which is what keeps a field name from picking
# up the meaning it has in an enclosing record.
# ---------------------------------------------------------------------------

# Namespace for fields that httk-schemas does not define yet. The IRI mirrors
# the place the definition would have under ``HTTK_DEFS_BASE``; once the
# definition exists there, the httk IRI is used automatically.
PROVISIONAL_TERM_BASE = "urn:data-generators:provisional-term:"


def _array_leaf(shape: dict) -> tuple[dict, int]:
    """Return the innermost item shape of a (nested) array shape and the nesting depth."""
    depth = 0
    while shape.get("type") == "array" and "anyOf" not in shape and "enum" not in shape:
        items = shape.get("items")
        shape = items if isinstance(items, dict) else {}
        depth += 1
    return shape, depth


def _value_form(shape: dict) -> str:
    """Return how a declared value is carried: plain, node, list, node-list, json or json-set."""
    if "anyOf" in shape:
        return "json"
    if "enum" in shape:
        return "json" if any(value is None for value in shape["enum"]) else "plain"
    kind = shape.get("type")
    if kind == "object":
        closed_record = isinstance(shape.get("properties"), dict) and shape.get("additionalProperties") is False
        return "node" if closed_record else "json"
    if kind == "array":
        leaf, depth = _array_leaf(shape)
        leaf_form = _value_form(leaf)
        if leaf_form == "plain":
            return "list"
        if leaf_form == "node":
            return "node-list"
        if depth == 1:
            return "json-set"
        # A JSON literal holding nested arrays does not survive compaction in
        # pyld (the arrays are flattened), so there is no lossless form.
        raise ValueError("nested arrays whose entries may be null or shapeless have no lossless JSON-LD form")
    if kind in ("string", "integer", "boolean"):
        return "plain"
    return "json"


def _nested_property_iri(name: str, subschema: dict, parent_iri: str) -> str:
    """IRI of a property nested inside the definition identified by ``parent_iri``.

    A nested definition that carries its own httk property ``$id`` named after
    the field (``affine_transformation``, ``wyckoff_splitting``) is that
    property. Everything else is addressed by a JSON pointer into the enclosing
    definition; ``$id`` values that name a value *type* (``core/fraction``,
    ``symmetry/op_xyz``) are not property identifiers.
    """
    own_id = subschema.get("$id")
    if (
        isinstance(own_id, str)
        and own_id.startswith(f"{HTTK_DEFS_BASE}properties/")
        and own_id.rsplit("/", 1)[-1] == name
    ):
        return own_id
    separator = "/" if "#" in parent_iri else "#/"
    return f"{parent_iri}{separator}properties/{name}"


def _provisional_property_iri(name: str, parent_iri: str) -> str:
    """IRI for a field without httk-schemas definition, mirroring ``_nested_property_iri``."""
    if not parent_iri.startswith(PROVISIONAL_TERM_BASE):
        parent_iri = PROVISIONAL_TERM_BASE + parent_iri.removeprefix(HTTK_DEFS_BASE)
    separator = "/" if "#" in parent_iri else "#/"
    return f"{parent_iri}{separator}properties/{name}"


def _item_iri_and_definition(iri: str, definition: dict | None) -> tuple[str, dict | None]:
    """IRI and httk definition of the items of the array property ``iri``."""
    items = definition.get("items") if isinstance(definition, dict) else None
    if not isinstance(items, dict):
        items = None
    items_id = items.get("$id") if items is not None else None
    if isinstance(items_id, str) and items_id.startswith(f"{HTTK_DEFS_BASE}properties/"):
        return items_id, items
    return (f"{iri}/items" if "#" in iri else f"{iri}#/items"), items


def _record_context(shape: dict, parent_iri: str, definition: dict | None) -> dict[str, Any]:
    """Scoped context for the fields of a declared record.

    A field takes its IRI from the httk definition of the enclosing record. In
    a record that httk-schemas does not describe at all, a field named like an
    httk property (``affine_transformation``, ``hm_entry``) is that property.
    """
    defined = definition.get("properties") if isinstance(definition, dict) else None
    context: dict[str, Any] = {}
    for name, subshape in sorted(shape["properties"].items()):
        subdefinition = defined.get(name) if isinstance(defined, dict) else None
        provider = _provider_entrytype_for_field(name) if definition is None else None
        if isinstance(subdefinition, dict):
            iri = _nested_property_iri(name, subdefinition, parent_iri)
        elif provider is not None:
            iri = _provider_field_iri(name, provider)
            subdefinition = _property_definition(provider, name)
        else:
            subdefinition = None
            iri = _provisional_property_iri(name, parent_iri)
        context[name] = _term_for_shape(iri, subshape, subdefinition)
    return context


def _term_for_shape(iri: str, shape: dict, definition: dict | None):
    """JSON-LD term definition for a declared field with IRI ``iri``."""
    form = _value_form(shape)
    if form == "plain":
        return iri
    if form == "json":
        return {"@id": iri, "@type": "@json"}
    if form == "json-set":
        # One literal holding the whole array; ``@set`` keeps a single entry an array.
        return {"@id": iri, "@type": "@json", "@container": "@set"}
    if form == "node":
        return {"@id": iri, "@context": _record_context(shape, iri, definition)}
    term: dict[str, Any] = {"@id": iri, "@container": "@list"}
    if form == "node-list":
        record_shape, depth = _array_leaf(shape)
        item_iri = iri
        item_definition = definition
        for _ in range(depth):
            item_iri, item_definition = _item_iri_and_definition(item_iri, item_definition)
        term["@context"] = _record_context(record_shape, item_iri, item_definition)
    return term


def _collection_record_context(collection: str, entrytype: str) -> dict[str, Any]:
    """Scoped context for the records of one declared collection.

    A record field is resolved through its own httk property definition when
    one exists. Fields that are only described inside the definition of the
    collection itself (``properties/<entrytype>/<collection>.json``, e.g. the
    ``relations`` of ``maximal_subgroup_relations``) are taken from there.
    The remaining fields get an IRI under ``PROVISIONAL_TERM_BASE``; the test
    suite keeps the list of those.
    """
    shape, _ = dataset_shapes.COLLECTION_SHAPES[collection]
    own_iri: str | None = None
    own_definition: dict | None = None
    if collection in _provider_fields(entrytype):
        own_iri = _provider_field_iri(collection, entrytype)
        own_definition = _property_definition(entrytype, collection)
        if "array" in _schema_types(own_definition):
            own_iri, own_definition = _item_iri_and_definition(own_iri, own_definition)
    own_fields = own_definition.get("properties") if isinstance(own_definition, dict) else None
    context: dict[str, Any] = {}
    for name, subshape in sorted(shape["properties"].items()):
        provider = entrytype if name in _provider_fields(entrytype) else _provider_entrytype_for_field(name)
        definition: dict | None
        if provider is not None:
            iri = _provider_field_iri(name, provider)
            definition = _property_definition(provider, name)
        elif own_iri is not None and isinstance(own_fields, dict) and isinstance(own_fields.get(name), dict):
            definition = own_fields[name]
            iri = _nested_property_iri(name, definition, own_iri)
        else:
            definition = None
            iri = f"{PROVISIONAL_TERM_BASE}properties/{entrytype}/{name}"
        context[name] = _term_for_shape(iri, subshape, definition)
    return context


@functools.cache
def _collection_record_context_cached(collection: str, entrytype: str) -> str:
    """JSON text of the scoped context; cached as text so callers get fresh objects."""
    return json.dumps(_collection_record_context(collection, entrytype))


def _inject_collection_terms(
    context: dict | list,
    collections: dict[str, object],
    *,
    dataset_types: dict[str, str] | None = None,
):
    """Add the term for the payload below ``data``.

    Declared collections (lists of records, ``dataset_shapes.COLLECTION_SHAPES``)
    make ``data`` an RDF type map: an ``rdfs:member`` property with an
    ``["@type", "@set"]`` container. Each key directly below ``data`` then
    identifies the RDF class of the corresponding records, and the key's scoped
    context defines the record fields.

    A payload that is not a declared list of records (the id-keyed maps of the
    intermediate ``build-data`` files) has no declared record shape. It is
    carried whole as one JSON literal, which is lossless but opaque to RDF.
    """
    dataset_types = dataset_types or {}
    collection_terms = {}
    literal_payload = []
    for k, value in collections.items():
        # An explicit type equal to the collection's own name only restates the
        # collection; the type then comes from HTTK_COLLECTION_ENTRYTYPES.
        explicit_type = dataset_types.get(k)
        if explicit_type == k and k not in _httk_dataset_types():
            explicit_type = None
        entrytype = explicit_type or HTTK_COLLECTION_ENTRYTYPES.get(k)
        if entrytype is None:
            raise KeyError(
                f"No httk dataset type configured for data collection {k!r}; "
                "pass dataset_type or add the collection to HTTK_COLLECTION_ENTRYTYPES"
            )
        if entrytype not in _httk_dataset_types():
            raise KeyError(
                f"httk-schemas has no dataset definition {entrytype!r} (collection {k!r}); "
                f"known dataset types: {sorted(_httk_dataset_types())}"
            )
        if not isinstance(value, list) or k not in dataset_shapes.COLLECTION_SHAPES:
            literal_payload.append(k)
            continue
        collection_terms[k] = {
            "@id": f"{HTTK_DATASET_BASE}{entrytype}",
            # A context selected by the type of a node does not reach the nodes
            # nested in it unless it says so. The nested records bring their own
            # complete contexts either way; propagation is switched on because
            # pyld (3.0.0) mis-compacts sibling fields that share a scoped
            # context below a non-propagated one (it caches the scoped context
            # while the enclosing one is still being built).
            "@context": {"@propagate": True, **json.loads(_collection_record_context_cached(k, entrytype))},
        }

    data_term: dict[str, Any]
    if literal_payload:
        if collection_terms:
            raise ValueError(
                "a document cannot mix declared record collections "
                f"({sorted(collection_terms)}) with undeclared payloads ({sorted(literal_payload)})"
            )
        data_term = {"@id": "rdfs:member", "@type": "@json"}
    else:
        classes = [term["@id"] for term in collection_terms.values()]
        if len(set(classes)) != len(classes):
            # Two collections of one class could not be told apart after expansion.
            raise ValueError(f"collections of one document must have distinct dataset types: {classes}")
        data_term = {
            "@id": "rdfs:member",
            "@container": ["@type", "@set"],
            "@context": collection_terms,
        }
    if isinstance(context, list):
        return [*context, {"data": data_term}]
    if isinstance(context, dict):
        return {**context, "data": data_term}
    return context


def expected_context(data: Mapping[str, object]) -> dict:
    """The ``@context`` the writer gives a document whose payload below ``data`` is ``data``.

    It depends only on the names of the collections, the declared record
    shapes and the checked-out vocabulary, so a file's own context can be
    compared with it: a term that points at another IRI than the one derived
    here survives an expand-compact round trip unnoticed, but means something
    else to an RDF consumer.
    """
    declared: dict[str, object] = {
        name: rows for name, rows in data.items() if isinstance(rows, list) and name in dataset_shapes.COLLECTION_SHAPES
    }
    base = _context_with_metadata_prefixes(None)
    if len(declared) != len(data):
        # An undeclared payload (the id-keyed maps of build-data) is one JSON literal.
        return {**base, "data": {"@id": "rdfs:member", "@type": "@json"}}
    return _inject_collection_terms(base, declared)


HTTK_PROPERTY_BASES = {
    "spacegroups": "https://schemas.httk.org/defs/v0.1/properties/spacegroups/",
    "pointgroups": "https://schemas.httk.org/defs/v0.1/properties/pointgroups/",
    "transformations": "https://schemas.httk.org/defs/v0.1/properties/transformations/",
    "symmetry": "https://schemas.httk.org/defs/v0.1/properties/symmetry/",
}
HTTK_SYMMETRY_PROPERTY_BASE = HTTK_PROPERTY_BASES["symmetry"]


@functools.cache
def _provider_fields(entrytype: str) -> frozenset[str]:
    """Return fields with source definitions for one httk entry type.

    JSON-LD contexts should only declare fields for which the checked-out
    httk schema submodule has compiled property definitions.
    """
    provider_dir = (
        _repo_root() / "dependencies" / "schemas" / "httk-schemas" / "defs" / "v0.1" / "properties" / entrytype
    )
    if not provider_dir.is_dir():
        raise FileNotFoundError(
            f"Could not locate httk property definitions at {provider_dir}; "
            "initialise the schema submodule with 'git submodule update --init --recursive'"
        )
    return frozenset(path.stem for path in provider_dir.glob("*.json"))


@functools.lru_cache(maxsize=1)
def _provider_symmetry_fields() -> frozenset[str]:
    """Return all field names defined by the httk symmetry property groups."""
    return (
        _provider_fields("spacegroups")
        | _provider_fields("pointgroups")
        | _provider_fields("transformations")
        | _provider_fields("symmetry")
    )


def _provider_field_iri(field: str, entrytype: str | None = None) -> str:
    """Return the provider IRI for a field.

    When an entry type is provided, the term is resolved in that entry-type
    namespace. Without an entry type, space-group definitions are preferred for
    backwards-compatible top-level contexts; point-group-only and
    transformation-only terms use their own namespaces. Shared names are
    disambiguated in combined documents through JSON-LD 1.1 scoped contexts on
    the collection terms.
    """
    if entrytype is not None:
        if field in _provider_fields(entrytype):
            return f"{HTTK_PROPERTY_BASES[entrytype]}{field}"
        raise KeyError(f"No httk {entrytype} property definition for field: {field}")
    for candidate in ("spacegroups", "pointgroups", "transformations", "symmetry"):
        if field in _provider_fields(candidate):
            return f"{HTTK_PROPERTY_BASES[candidate]}{field}"
    raise KeyError(f"No httk property definition for field: {field}")


def httk_symmetry_context(*fields: str) -> dict[str, str]:
    """Build a JSON-LD term map for httk-defined symmetry fields."""
    known = _provider_symmetry_fields()
    missing = sorted(set(fields) - known)
    if missing:
        raise KeyError("No httk symmetry property definitions for fields: " + ", ".join(missing))
    return {field: _provider_field_iri(field) for field in fields}


_INDEX_COLLECTION_FIELDS = {
    "index_hall_entry_to_spacegroups",
    "index_hm_entry_to_spacegroups_per_hm_entry",
    "index_setting_it_nc_to_spacegroups_per_hm_entry",
    "index_hall_entry_to_spacegroups_per_hm_entry",
    "index_it_number_to_std_spacegroups_per_hm_entry",
    "index_it_number_to_spglib_default_spacegroups_per_hm_entry",
    "index_hall_entry_to_spacegroup_symbols",
    "index_hm_entry_to_spacegroups",
    "index_hm_entry_to_spacegroup_symbols",
    "index_hm_entry_to_transformations_per_hm_entry",
    "index_it_number_to_std_spacegroups",
    "index_it_number_to_spglib_default_spacegroups",
    "index_symop_key_to_spacegroups",
    "index_it_number_to_transformations_per_it_number",
    "index_setting_it_nc_to_spacegroups",
    "index_setting_it_nc_to_spacegroup_symbols",
    "index_supergroup_it_number_to_maximal_subgroup_relations",
    "hall_symbol_to_affine_normalizer_coset_data",
    "index_hall_entry_to_spacegroup_setting_transforms",
    "index_hm_entry_to_spacegroup_setting_transforms",
    "index_it_number_to_baernighausen_std",
    "index_it_number_to_backward_lift_criteria_std",
    "index_it_number_to_isomorphic_subgroups_std",
    "index_it_number_to_continuous_euclidean_normalizer_std",
    "index_it_number_to_same_space_group_affine_images_per_it_number",
    "index_it_number_to_same_space_group_affine_images_triclinic_per_it_number",
}


def dataset_identifier(path: Path | str, dataset_id: str | None = None, *, version: str | None = None) -> str:
    """The ``@id`` of the dataset document written to ``path``.

    ``urn:data-generators:<stem>/<version>``, with ``build:`` before the stem
    for a file in ``build-data``: intermediate build products share stems with
    the public files derived from them, and their identifiers are kept apart.
    The identifier depends only on the file name, the directory name and the
    version, so every file of a build has its own. ``version`` defaults to the
    version of the checked-out project, the one the writer declares.
    """
    is_build_product = Path(path).resolve().parent.name == "build-data"
    base_id = dataset_id or f"urn:data-generators:{'build:' if is_build_product else ''}{_dataset_stem(path)}"
    dataset_version = _load_project_metadata()["version"] if version is None else version
    if dataset_version and not base_id.endswith(f"/{dataset_version}"):
        base_id = f"{base_id}/{dataset_version}"
    return base_id


def dataset_identifier_problems(document: dict, path: Path | str, *, current_version: bool = False) -> list[str]:
    """Check the ``@id`` of the dataset document stored at ``path``.

    Identity (always): the document must declare a ``version``, and its
    ``@id`` must be ``dataset_identifier(path, version=<that version>)``, the
    identifier of its own file name and directory at the version it declares.
    No two files of one build can then share an identifier, and a file
    written by an earlier release stays valid after the project version
    changes; whether its version is current is not part of its identity.

    Current build (``current_version``, for the provenance checks of a
    release): the declared version must also be the version of the
    checked-out project, so the ``@id`` is the one the writer gives the file
    now.
    """
    declared = document.get("version")
    if not isinstance(declared, str) or not declared:
        return [f"$.version: declared version is {declared!r}; the dataset identifier cannot be checked against it"]
    problems = []
    expected = dataset_identifier(path, version=declared)
    found = document.get("@id")
    if found != expected:
        problems.append(
            f"$.@id: dataset identifier is {found!r}, but this file at version {declared!r} is {expected!r}"
        )
    if current_version:
        project_version = _load_project_metadata()["version"]
        if declared != project_version:
            problems.append(
                f"$.version: the document declares version {declared!r}, the checked-out project is {project_version!r}"
            )
    return problems


def _build_jsonld_header(
    path: Path | str,
    *,
    context: dict | list | None,
    title: str | None,
    description: str | None,
    dataset_id: str | None,
):
    stem = _dataset_stem(path)
    default_title, default_description, default_libraries = _DATASET_METADATA.get(stem, (None, None, ()))
    libraries = tuple(default_libraries)
    # Plain text: ``rdfs:comment`` is a literal, not Markdown.
    library_links: dict[str, str] = {
        "cctbx": "cctbx (https://cctbx.github.io/)",
        "spgrep": "spgrep (https://spglib.github.io/spgrep/)",
        "spglib": "spglib (https://spglib.readthedocs.io/)",
    }
    if libraries:
        libs_text = ", ".join(library_links.get(name, name) for name in libraries if name is not None)
        library_sentence = f" The data in this file was generated using {libs_text}."
    else:
        library_sentence = ""
    # An empty SOURCE_DATE_EPOCH (``SOURCE_DATE_EPOCH= make ...``) means "unset".
    epoch = (os.environ.get("SOURCE_DATE_EPOCH") or "").strip()
    now = datetime.fromtimestamp(int(epoch), UTC) if epoch else datetime.now(UTC)
    created = now.isoformat().replace("+00:00", "Z")
    issued = now.date().isoformat()
    project_metadata = _load_project_metadata()
    git_describe = _git_describe()
    dataset_version = project_metadata["version"]
    base_id = dataset_identifier(path, dataset_id)
    payload = {
        "@context": _context_with_metadata_prefixes(context),
        "@id": base_id,
        "@type": "dcat:Dataset",
        "dcterms:title": title or default_title or stem,
        "dcterms:created": created,
        "dcterms:issued": issued,
        "rdfs:comment": ((description or default_description or f"{stem} generated dataset.") + library_sentence),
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
    # PROV: the dataset is attributed to the generator software (an agent) and
    # was generated by one run of it (an activity associated with that agent).
    software: dict[str, str] = {
        "@type": "prov:SoftwareAgent",
        "schema:identifier": "sha256:" + _source_fingerprint(),
        "schema:softwareRequirements": _software_requirements(),
    }
    if project_metadata["generated_by"]:
        software["@id"] = project_metadata["generated_by"]
    if project_metadata["name"]:
        software["name"] = project_metadata["name"]
    if dataset_version:
        software["version"] = dataset_version
    if git_describe:
        software["softwareVersion"] = git_describe
    payload[PROV_AGENT_KEY] = software
    activity: dict[str, Any] = {"@type": "prov:Activity", "prov:endedAtTime": created}
    if "@id" in software:
        activity["prov:wasAssociatedWith"] = {"@id": software["@id"]}
    payload["prov:wasGeneratedBy"] = activity
    if _INPUT_PROVENANCE:
        payload["prov:wasDerivedFrom"] = [
            {"@id": "urn:sha256:" + checksum, "schema:name": name}
            for name, checksum in sorted(_INPUT_PROVENANCE.items())
        ]
    return payload


# httk-schemas definition groups that determine the emitted ``@context`` and the
# schema checks. They are part of the generator's inputs although they live in a
# submodule, so they belong in the source fingerprint.
_FINGERPRINTED_SCHEMA_DIRS = (
    "datasets",
    "properties/spacegroups",
    "properties/pointgroups",
    "properties/transformations",
    "properties/symmetry",
)


def _source_fingerprint() -> str:
    """Hash generator sources, bundled inputs, schema definitions and build configuration."""
    root = _repo_root()
    paths = [root / "Makefile", root / "pyproject.toml"]
    paths.extend(path for path in (root / "src").rglob("*") if path.suffix in {".py", ".json"})
    defs_dir = _httk_defs_dir()
    for group in _FINGERPRINTED_SCHEMA_DIRS:
        paths.extend((defs_dir / group).glob("*.json"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def _software_requirements() -> str:
    """Record installed scientific dependency versions without importing them."""
    versions = ["Python==" + platform.python_version()]
    for name in ("cctbx-base", "spglib", "spgrep", "numpy", "scipy", "pyld"):
        try:
            versions.append(name + "==" + metadata.version(name))
        except metadata.PackageNotFoundError:
            continue
    return "; ".join(versions)


PROV_AGENT_KEY = "prov:wasAttributedTo"


def generating_software(document: dict) -> dict:
    """Return the ``prov:SoftwareAgent`` record of a dataset header.

    Files written before the PROV modelling was corrected carried the agent
    directly under ``prov:wasGeneratedBy``; that form is still read.
    """
    agent = document.get(PROV_AGENT_KEY)
    if isinstance(agent, dict):
        return agent
    legacy = document.get("prov:wasGeneratedBy")
    if isinstance(legacy, dict) and legacy.get("@type") == "prov:SoftwareAgent":
        return legacy
    return {}


def validate_generation_provenance(document: dict):
    """Reject release artifacts from different sources, dependencies or inputs."""
    agent = generating_software(document)
    if agent.get("schema:identifier") != "sha256:" + _source_fingerprint():
        raise ValueError("generator source fingerprint is absent or stale; regenerate the dataset")
    if agent.get("schema:softwareRequirements") != _software_requirements():
        raise ValueError("scientific dependency versions differ from the generating environment")
    for source in document.get("prov:wasDerivedFrom", []):
        if str(source["schema:name"]).startswith(EXTERNAL_INPUT_PREFIX):
            raise ValueError(
                "generation input lies outside the repository and cannot be verified: "
                + source["schema:name"][len(EXTERNAL_INPUT_PREFIX) :]
            )
        path = _repo_root() / source["schema:name"]
        if not path.is_file():
            raise ValueError(f"generation input is unavailable: {source['schema:name']}")
        with path.open("rb") as raw:
            actual = "urn:sha256:" + hashlib.file_digest(raw, "sha256").hexdigest()
        if actual != source["@id"]:
            raise ValueError(f"generation input has changed: {source['schema:name']}")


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
    except (OSError, subprocess.SubprocessError):
        return None
    # Generated output changes do not change the generating source revision.
    # ``dependencies`` covers a schema submodule checked out at another commit.
    tracked = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "src", "pyproject.toml", "Makefile", "dependencies"],
        cwd=repo_root,
        capture_output=True,
    )
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "src"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    out = result.stdout.strip()
    return (out + ("-dirty" if tracked.returncode or untracked.stdout.strip() else "")) if out else None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@functools.lru_cache(maxsize=1)
def _load_project_metadata() -> dict[str, str | None]:
    pyproject_path = _repo_root() / "pyproject.toml"
    with pyproject_path.open("rb") as handle:
        payload = tomllib.load(handle)

    project = payload.get("project", {})
    urls = project.get("urls", {})
    tool_metadata = payload.get("tool", {}).get("data_generators", {}).get("generated_data", {})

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
    dataset_type: str | None = None,
):
    """Write a JSON-LD wrapper with one typed payload under top-level ``data``."""
    payload = _build_jsonld_header(
        path,
        context=context,
        title=title,
        description=description,
        dataset_id=dataset_id,
    )
    payload["@context"] = _inject_collection_terms(
        payload["@context"],
        {payload_field: entries},
        dataset_types=({payload_field: dataset_type} if dataset_type is not None else None),
    )
    payload["data"] = {payload_field: entries}
    write_json(path, payload, pretty=pretty, ensure_ascii=ensure_ascii)
    reset_input_provenance()


def write_jsonld_collections(
    path: Path | str,
    collections: dict[str, object],
    pretty: bool,
    ensure_ascii: bool = False,
    context: dict | list | None = None,
    title: str | None = None,
    description: str | None = None,
    dataset_id: str | None = None,
    dataset_types: dict[str, str] | None = None,
):
    """Write a JSON-LD wrapper with typed payload fields below ``data``.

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
    data_collections = {key: value for key, value in collections.items() if key not in _INDEX_COLLECTION_FIELDS}
    index_collections = {key: value for key, value in collections.items() if key in _INDEX_COLLECTION_FIELDS}
    payload["@context"] = _inject_collection_terms(
        payload["@context"],
        data_collections,
        dataset_types=dataset_types,
    )
    payload["data"] = data_collections
    if index_collections:
        payload["indicies"] = index_collections
    write_json(path, payload, pretty=pretty, ensure_ascii=ensure_ascii)
    reset_input_provenance()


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
            if path_str.endswith(".json.gz") or path.suffix == ".gz":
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
    """Atomically replace JSON output; gzip bytes have no filename or clock stamp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as raw:
            temporary = Path(raw.name)
            stream = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) if path.suffix == ".gz" else raw
            with io.TextIOWrapper(stream, encoding="utf-8", newline="\n") as text:
                json.dump(
                    payload,
                    text,
                    ensure_ascii=ensure_ascii,
                    allow_nan=False,
                    indent=2 if pretty else None,
                    separators=None if pretty else (",", ":"),
                )
                text.write("\n")
        temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
