"""Strict structural descriptions of the published datasets.

This module is the single place that states what each public ``data/*.json.gz``
file must look like: which collections and indices a file contains, which fields
every record has, which are optional, and the type and shape of every value.
It is deliberately written by hand and *not* derived from the files being
checked: a schema inferred from an instance accepts whatever that instance
happens to contain.

``jsonld_to_schema`` turns these descriptions into the JSON Schemas under
``schemas/``, ``validate_dataset_schemas`` runs :func:`check_index_integrity`
on top of them, and ``json_io`` derives the JSON-LD context of every file from
them (a field declared here gets its term, and the form that keeps its value
through JSON-LD expansion and compaction, without further work).
``tests/test_jsonld_context.py`` uses the same descriptions to check the round
trip and to list the fields that have no httk property definition yet.

Adding a field to a generator
-----------------------------
Every record is closed (``additionalProperties: false``).  A new field therefore
fails validation with a message that names the field and its location, until it
is added here: put it in the ``required`` or ``optional`` mapping of the record
description it belongs to (search for a sibling field name), or add a new
collection to ``COLLECTION_SHAPES`` and ``DATASET_SHAPES``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from fractions import Fraction
from math import prod
from typing import Any

Schema = dict[str, Any]

# Kept only for a legacy downstream consumer: not a JSON-LD dataset, not part of
# the published interface, and therefore without schema or SQLar twin.
LEGACY_UNVALIDATED_STEMS = frozenset({"spgpinfo_sitesym_orbits_affine"})

# ---------------------------------------------------------------------------
# Small schema-building vocabulary
# ---------------------------------------------------------------------------


def obj(required: Mapping[str, Schema], optional: Mapping[str, Schema] | None = None) -> Schema:
    """A closed record: all ``required`` fields present, nothing beyond ``optional``."""
    properties = {**required, **(optional or {})}
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def arr(items: Schema, *, n: int | None = None, min_items: int | None = None, max_items: int | None = None) -> Schema:
    """An array of ``items``; ``n`` fixes the length."""
    schema: Schema = {"type": "array", "items": items}
    if n is not None:
        min_items = max_items = n
    if min_items is not None:
        schema["minItems"] = min_items
    if max_items is not None:
        schema["maxItems"] = max_items
    return schema


def enum(*values: Any) -> Schema:
    """One of ``values``.

    An enumeration of integers also declares ``"type": "integer"``. JSON
    Schema compares numbers by value, so ``0.0`` would otherwise match
    ``enum: [0, ...]``; with the type the integer check of
    :func:`check_value_integrity` visits the field like any other integer.
    """
    schema: Schema = {"enum": list(values)}
    if values and all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        schema["type"] = "integer"
    return schema


def nullable(schema: Schema) -> Schema:
    return {"anyOf": [schema, {"type": "null"}]}


# Schema annotation (ignored by JSON Schema validators) that states what an
# integer field of a record counts; see ``declare_counts``.
COUNTS_KEY = "x-counts"


def declare_counts(record: Schema, **relations: str | tuple[str, ...]) -> None:
    """Declare what count fields of ``record`` count; :func:`check_value_integrity` verifies it.

    Each keyword names an integer field of the record. Its value is one of

    * ``"symops"``: the number of entries of the sibling array ``symops``;
    * ``("distinct", "cosets", "coset_id")``: the number of distinct values of
      ``coset_id`` among the entries of the sibling array ``cosets``;
    * ``("product", "n_a", "n_b")``: the product of the sibling integer fields.

    JSON Schema cannot express these relations. The declaration is stored in the
    record description itself, so it follows the description wherever it is
    reused. A field can be given several relations by repeated calls.
    """
    properties = record["properties"]
    declared = record.setdefault(COUNTS_KEY, [])
    for field, relation in relations.items():
        kind, names = ("length", [relation]) if isinstance(relation, str) else (relation[0], list(relation[1:]))
        well_formed = {"length": len(names) == 1, "distinct": len(names) == 2, "product": len(names) >= 2}
        if not well_formed.get(kind, False):
            raise ValueError(f"malformed count relation {relation!r} for {field!r}")
        siblings = names if kind == "product" else names[:1]
        if field not in properties or any(name not in properties for name in siblings):
            raise KeyError(f"count relation {field!r} = {relation!r} names a field the record does not have")
        declared.append([field, kind, *names])


STRING: Schema = {"type": "string"}
NONEMPTY: Schema = {"type": "string", "minLength": 1}
BOOLEAN: Schema = {"type": "boolean"}
INTEGER: Schema = {"type": "integer"}
COUNT: Schema = {"type": "integer", "minimum": 0}
POSITIVE: Schema = {"type": "integer", "minimum": 1}
IT_NUMBER: Schema = {"type": "integer", "minimum": 1, "maximum": 230}

# Exact rational numbers are published as strings: "0", "-1", "1/2", "-3/4".
RATIONAL: Schema = {"type": "string", "pattern": r"^-?[0-9]+(/[1-9][0-9]*)?$"}
VEC3: Schema = arr(RATIONAL, n=3)
MAT3: Schema = arr(VEC3, n=3)
INT_VEC3: Schema = arr(INTEGER, n=3)
# Row-wise 3x4 augmented matrix used by Wyckoff splitting images.
MAT3X4: Schema = arr(arr(RATIONAL, n=4), n=3)

CRYSTAL_SYSTEM: Schema = enum("triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic")
LAUE_CLASS: Schema = enum("-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m")
CENTRING_TYPE: Schema = enum("P", "A", "B", "C", "I", "F", "R")
BRAVAIS_TYPE: Schema = enum("aP", "mP", "mS", "oP", "oS", "oI", "oF", "tP", "tI", "hP", "hR", "cP", "cI", "cF")
ROT_TYPE: Schema = enum("1", "2", "3", "4", "6", "-1", "m", "-3", "-4", "-6")
SENSE: Schema = enum(-1, 0, 1)
DETERMINANT: Schema = enum(-1, 1)
SUBGROUP_TYPE: Schema = enum("t", "k")
K_SUBTYPE: Schema = enum(None, "loss_of_centering_translation", "enlarged_unit_cell")
WYCKOFF_LETTER: Schema = {"type": "string", "pattern": "^([a-z]|α)$"}

MARKUP: Schema = obj({"html": STRING, "latex": STRING, "unicode": STRING})
MARKUP_NO_HTML: Schema = obj({"latex": STRING, "unicode": STRING})

# The three published forms of an affine map.
AFFINE_PLAIN: Schema = obj({"matrix": MAT3, "vector": VEC3})
AFFINE_XYZ: Schema = obj({"matrix": MAT3, "vector": VEC3, "xyz": NONEMPTY})
AFFINE_OP: Schema = obj({"matrix": MAT3, "vector": VEC3, "xyz": NONEMPTY, "det": DETERMINANT, "is_orthogonal": BOOLEAN})


def _symop(**extra: Schema) -> Schema:
    return obj(
        {
            "rot_type": ROT_TYPE,
            "sense": SENSE,
            "axis": INT_VEC3,
            "screw_glide": VEC3,
            "origin_shift": VEC3,
            **extra,
            "affine_transformation": AFFINE_OP,
        }
    )


SYMOP: Schema = _symop()

WYCKOFF_SPLITTING: Schema = arr(
    obj(
        {
            "parent": WYCKOFF_LETTER,
            "splits": arr(obj({"letter": WYCKOFF_LETTER, "xyz": NONEMPTY, "affine": MAT3X4}), min_items=1),
        }
    ),
    min_items=1,
)

CRITERIA: Schema = arr(
    obj(
        {
            "parent": WYCKOFF_LETTER,
            "constraints": arr(
                obj(
                    {
                        "roles": arr(obj({"letter": WYCKOFF_LETTER, "index": COUNT}), min_items=1),
                        "coeffs": arr(arr(VEC3, n=1), min_items=1),
                        "target": arr(RATIONAL, n=1),
                    }
                )
            ),
        }
    ),
    min_items=1,
)

BAERNIGHAUSEN_TRANSFORM: Schema = obj(
    {
        "index": POSITIVE,
        "subgroup_type": SUBGROUP_TYPE,
        "k_subtype": K_SUBTYPE,
        # Ordinal of the conjugacy class (under G) within (G, H, index); 1 is the ITA representative.
        "conjugacy_class": POSITIVE,
        # Number of subgroups in that conjugacy class.
        "n_conjugate_subgroups": POSITIVE,
        "wyckoff_splitting": WYCKOFF_SPLITTING,
        "affine_transformation": AFFINE_PLAIN,
    }
)

CRITERIA_TRANSFORM: Schema = obj(
    {
        "index": POSITIVE,
        # Joins the record to the Bärnighausen record of the same (G, H, index).
        "conjugacy_class": POSITIVE,
        "criteria": CRITERIA,
        "affine_transformation": AFFINE_PLAIN,
    }
)


def _target_groups(key: str, key_schema: Schema, transform: Schema, *, min_items: int) -> Schema:
    return arr(obj({key: key_schema, "transforms": arr(transform, min_items=1)}), min_items=min_items)


BAERNIGHAUSEN_STD: Schema = _target_groups("target_it_number", IT_NUMBER, BAERNIGHAUSEN_TRANSFORM, min_items=1)
# A Hall setting can lack different-setting targets (P 1), hence min_items=0.
BAERNIGHAUSEN_HALL: Schema = _target_groups("target_hall_entry", NONEMPTY, BAERNIGHAUSEN_TRANSFORM, min_items=0)
BACKWARD_LIFT_CRITERIA: Schema = _target_groups("target_it_number", IT_NUMBER, CRITERIA_TRANSFORM, min_items=1)

ISOMORPHIC_SUBGROUPS: Schema = obj(
    {
        "items": arr(
            obj(
                {
                    "index": POSITIVE,
                    "is_maximal": BOOLEAN,
                    "wyckoff_splitting": WYCKOFF_SPLITTING,
                    "affine_transformation": AFFINE_PLAIN,
                }
            ),
            min_items=1,
        )
    }
)

CONTINUOUS_NORMALIZER: Schema = obj(
    {
        "dimension": enum(0, 1, 2, 3),
        "coordinate_system": enum("fractional"),
        "basis_vectors": arr(VEC3, max_items=3),
    }
)

COSET: Schema = obj(
    {
        "coset_id": COUNT,
        "compatible_systems": arr(CRYSTAL_SYSTEM, min_items=1, max_items=7),
        "affine_transformation": AFFINE_OP,
    }
)

NORMALIZER_BOUNDS: Schema = obj(
    {"det_abs": POSITIVE, "max_abs_linear_entry": POSITIVE},
    {"basis": enum("reference_setting")},
)


def _composed_coset_normalizer(kind: str) -> Schema:
    coset = copy.deepcopy(COSET)
    coset["properties"]["operation_kind"] = enum(kind)
    coset["required"].append("operation_kind")
    return obj(
        {
            "normalizer_kind": enum(kind),
            "representation": NONEMPTY,
            "candidate_set": NONEMPTY,
            "n_symops": COUNT,
            "n_distinct_cosets": COUNT,
            "n_linear_parts": COUNT,
            "n_raw_candidates": COUNT,
            "n_coset_representatives": COUNT,
            "n_coset_representatives_before_metric_filter": COUNT,
            "search_hall_entry": NONEMPTY,
            "metric_filter": NONEMPTY,
            "bounds": NORMALIZER_BOUNDS,
            "symops": arr(coset),
        }
    )


ORTHOGONAL_AFFINE_NORMALIZER: Schema = _composed_coset_normalizer("orthogonal_affine")
AFFINE_NORMALIZER: Schema = _composed_coset_normalizer("affine")

EUCLIDEAN_SYMOP: Schema = _symop(operation_kind=enum("euclidean"))
EUCLIDEAN_NORMALIZER: Schema = obj(
    {
        "normalizer_kind": enum("euclidean"),
        "n_centering_translations": POSITIVE,
        "n_space_group_centering_translations": enum(1, 2, 3, 4),
        "normalizer_translations": arr(VEC3, min_items=1),
        "index_in_normalizer": POSITIVE,
        "n_pointgroup_symops": POSITIVE,
        "n_symops": POSITIVE,
        "n_linear_parts": POSITIVE,
        "symops": arr(EUCLIDEAN_SYMOP, min_items=1),
        "symops_mod_centering": arr(EUCLIDEAN_SYMOP, min_items=1),
    }
)

# Rule that fixed the published setting transform among the valid ones
# (data_generators.setting_conventions).
TRANSFORM_CONVENTION: Schema = enum(
    "identity",
    "ita_axis_permutation",
    "ita_origin_shift",
    "ita_origin_shift_and_axis_permutation",
    "cctbx",
)

SETTING_TRANSFORM_FIELDS: dict[str, Schema] = {
    "hall_entry": NONEMPTY,
    "it_number": IT_NUMBER,
    "to_hall_entry": NONEMPTY,
    "index": enum(1),
    "transform_convention": TRANSFORM_CONVENTION,
    "affine_transformation": AFFINE_PLAIN,
}

_CANDIDATE_SET_FIELDS: dict[str, Schema] = {
    "candidate_set": NONEMPTY,
    "n_linear_candidates": COUNT,
    "n_raw_candidates": COUNT,
    "n_coset_representatives_before_metric_filter": COUNT,
    "search_hall_entry": NONEMPTY,
    "metric_filter": NONEMPTY,
}

# ---------------------------------------------------------------------------
# ASU rule tables
# ---------------------------------------------------------------------------

_ASU_ZERO_ACTION = obj(
    {"action": enum("include", "exclude", "evaluate_face_rule", "evaluate_edge_rule", "evaluate_vertex_rule")},
    {"rule_id": NONEMPTY},
)
_ASU_DNF = arr(arr(obj({"plane_id": NONEMPTY, "on_zero": _ASU_ZERO_ACTION}), min_items=1), min_items=1)
_ASU_RULES = arr(obj({"id": NONEMPTY, "dnf": _ASU_DNF}))
ASU: Schema = obj(
    {
        "planes": arr(obj({"id": NONEMPTY, "normal": VEC3, "const": RATIONAL}), min_items=1),
        "volume_cuts": arr(
            obj(
                {
                    "id": NONEMPTY,
                    "plane_id": NONEMPTY,
                    "when_positive": enum("include", "exclude"),
                    "when_negative": enum("include", "exclude"),
                    "when_zero": _ASU_ZERO_ACTION,
                }
            ),
            min_items=1,
        ),
        "face_rules": _ASU_RULES,
        "edge_rules": _ASU_RULES,
        "vertex_rules": _ASU_RULES,
    }
)

# ---------------------------------------------------------------------------
# Record shapes, one per collection under ``data``
# ---------------------------------------------------------------------------

SPACEGROUP: Schema = obj(
    {
        "setting_it_nc": NONEMPTY,
        "it_coordinate_system_code": STRING,
        "setting_plaintext": STRING,
        "it_number": IT_NUMBER,
        "it_number_enantiomorphic": nullable(IT_NUMBER),
        "bravais_type": BRAVAIS_TYPE,
        "centring_type": CENTRING_TYPE,
        "hall_entry": NONEMPTY,
        "hall": NONEMPTY,
        "hm_entry": NONEMPTY,
        "hm_entry_markup": MARKUP,
        "spglib_hall_numbers": arr({"type": "integer", "minimum": 1, "maximum": 530}, min_items=1),
        "spglib_hall": NONEMPTY,
        "hm_extended": NONEMPTY,
        "hm_extended_markup": MARKUP,
        "hm_full": NONEMPTY,
        "hm_full_markup": MARKUP,
        "hm_full_std": NONEMPTY,
        "hm_full_std_markup": MARKUP,
        "hm_short": NONEMPTY,
        "hm_short_markup": MARKUP,
        "hm_short_std": NONEMPTY,
        "hm_short_std_markup": MARKUP,
        "hall_markup": MARKUP,
        "schoenflies": NONEMPTY,
        "schoenflies_markup": MARKUP,
        "setting": STRING,
        "hm_cctbx_universal": NONEMPTY,
        "point_group": NONEMPTY,
        "laue_class": LAUE_CLASS,
        "crystal_system": CRYSTAL_SYSTEM,
        "n_centering_translations": enum(1, 2, 3, 4),
        "n_pointgroup_symops": POSITIVE,
        "n_symops": POSITIVE,
        "is_centric": BOOLEAN,
        "is_chiral": BOOLEAN,
        "is_enantiomorphic": BOOLEAN,
        "is_reference_setting": BOOLEAN,
        "asu": ASU,
        "asu_str": NONEMPTY,
        "asu_markup": MARKUP_NO_HTML,
        "asu_shape_only_str": NONEMPTY,
        "asu_shape_only_markup": MARKUP_NO_HTML,
        "symops": arr(SYMOP, min_items=1),
        "centering_translations": arr(VEC3, min_items=1, max_items=4),
        "symops_mod_centering": arr(SYMOP, min_items=1),
        "symops_representative": arr(SYMOP, min_items=1),
        "symops_generators": arr(SYMOP),
        "harker_planes": arr(obj({"algebraic": NONEMPTY, "normal": INT_VEC3, "point": VEC3})),
        "structure_seminvariants": arr(obj({"vector": INT_VEC3, "modulus": COUNT}), max_items=3),
        "cctbx_fft_grid_factors": obj(
            {
                "space_group": arr(POSITIVE, n=3),
                "seminvariant": arr(POSITIVE, n=3),
                "euclidean": arr(POSITIVE, n=3),
            }
        ),
        "wyckoff": arr(
            obj(
                {
                    "letter": WYCKOFF_LETTER,
                    "multiplicity": POSITIVE,
                    "sitesym": NONEMPTY,
                    "hasfreedom": arr(BOOLEAN, n=3),
                    "first_orbit_ita": NONEMPTY,
                    "first_orbit": NONEMPTY,
                    "orbit": arr(AFFINE_XYZ, min_items=1),
                    "orbit_mod_centering": arr(AFFINE_XYZ, min_items=1),
                }
            ),
            min_items=1,
        ),
        "wyckoff_sets": arr(arr(WYCKOFF_LETTER, min_items=1), min_items=1),
    },
    {
        "hall_aliases": arr(NONEMPTY, min_items=1),
        "hall_aliases_markup": arr(MARKUP, min_items=1),
        "setting_it_nc_aliases": arr(NONEMPTY, min_items=1),
        "setting_alias_wyckoff_letters": arr(
            obj(
                {
                    "setting_it_nc": NONEMPTY,
                    "hm_entry": NONEMPTY,
                    "transform_convention": TRANSFORM_CONVENTION,
                    "letters": arr(obj({"letter": WYCKOFF_LETTER, "alias_letter": WYCKOFF_LETTER}), min_items=1),
                }
            ),
            min_items=1,
        ),
        "hm_entry_aliases": arr(NONEMPTY, min_items=1),
        "hm_short_old": NONEMPTY,
        "hm_short_old_markup": MARKUP,
        "hm_short_old_aliases": arr(NONEMPTY, min_items=1),
        "hm_short_old_aliases_markup": arr(MARKUP, min_items=1),
        "hm_full_old": NONEMPTY,
        "hm_full_old_markup": MARKUP,
        "hm_full_old_aliases": arr(NONEMPTY, min_items=1),
        "hm_full_old_aliases_markup": arr(MARKUP, min_items=1),
        "hm_extended_old": NONEMPTY,
        "hm_extended_old_markup": MARKUP,
        "hm_extended_old_aliases": arr(NONEMPTY, min_items=1),
        "hm_extended_old_aliases_markup": arr(MARKUP, min_items=1),
    },
)

_CHARACTER_LABEL_MARKUP = MARKUP_NO_HTML
POINTGROUP: Schema = obj(
    {
        "hm_symbol": NONEMPTY,
        "schoenflies": NONEMPTY,
        "schoenflies_markup": MARKUP,
        "crystal_system": CRYSTAL_SYSTEM,
        "laue_class": LAUE_CLASS,
        "order": POSITIVE,
        "is_centrosymmetric": BOOLEAN,
        "n_conjugacy_classes": POSITIVE,
        "symops": arr(
            obj({"rot_type": ROT_TYPE, "axis": INT_VEC3, "sense": SENSE, "affine_transformation": AFFINE_OP}),
            min_items=1,
        ),
        "conjugacy_classes": arr(
            obj(
                {
                    "label": obj({"ascii": NONEMPTY, "unicode": NONEMPTY, "latex": NONEMPTY}),
                    "size": POSITIVE,
                    "members": arr(COUNT, min_items=1),
                    "representative": COUNT,
                    "op_type": enum(1, 2, 3, 4, 6, -1, -2, -3, -4, -6),
                    "op_axis": INT_VEC3,
                }
            ),
            min_items=1,
        ),
        "character_table_complex": arr(
            obj(
                {
                    "label": NONEMPTY,
                    "dimension": enum(1, 2, 3),
                    # Exact values such as "-1/2" and "sqrt(3)/2".
                    "characters": arr(obj({"re": NONEMPTY, "im": NONEMPTY}), min_items=1),
                    "frobenius_schur_indicator": enum(-1, 0, 1),
                    "label_markup": _CHARACTER_LABEL_MARKUP,
                }
            ),
            min_items=1,
        ),
        "character_table_real": arr(
            obj(
                {
                    "label": NONEMPTY,
                    "dimension": enum(1, 2, 3),
                    "characters": arr(INTEGER, min_items=1),
                    "label_markup": _CHARACTER_LABEL_MARKUP,
                },
                {
                    "basis_linear": arr(NONEMPTY, min_items=1),
                    "basis_rotation": arr(NONEMPTY, min_items=1),
                    "basis_quadratic": arr(NONEMPTY, min_items=1),
                },
            ),
            min_items=1,
        ),
    }
)

SPACEGROUP_SYMBOLS: Schema = obj(
    {
        "setting_it_nc": NONEMPTY,
        "hall_entry": NONEMPTY,
        "hall": NONEMPTY,
        "it_number": IT_NUMBER,
        "hm_entry": NONEMPTY,
        "hm_short": NONEMPTY,
        "hm_full": NONEMPTY,
        "hm_extended": NONEMPTY,
        "inferred": BOOLEAN,
    },
    {
        "hm_extended_old": NONEMPTY,
        "hm_short_old": NONEMPTY,
        "hm_full_old": NONEMPTY,
        "hm_entry_aliases": arr(NONEMPTY, min_items=1),
        "setting_it_nc_aliases": arr(NONEMPTY, min_items=1),
        "hm_short_old_aliases": arr(NONEMPTY, min_items=1),
        "hm_full_old_aliases": arr(NONEMPTY, min_items=1),
        "hm_extended_old_aliases": arr(NONEMPTY, min_items=1),
    },
)

MAXIMAL_SUBGROUP_RELATIONS: Schema = obj(
    {
        "supergroup_it_number": IT_NUMBER,
        "relations": arr(
            obj(
                {
                    "index": {"type": "integer", "minimum": 2},
                    "subgroup_type": SUBGROUP_TYPE,
                    "k_subtype": K_SUBTYPE,
                    "subgroup_it_number": IT_NUMBER,
                    # Conjugacy classes (under the supergroup) of maximal subgroups of this type and index.
                    "n_subgroup_conjugacy_classes": POSITIVE,
                }
            ),
            min_items=1,
        ),
    }
)

SPACEGROUP_SETTING_TRANSFORM: Schema = obj(
    {"hm_entry": NONEMPTY, **SETTING_TRANSFORM_FIELDS},
    {
        # Alias labels that share the Hall symbol (three SG 68 settings), each with its own transform.
        "aliases": arr(
            obj(
                {
                    "setting_it_nc": NONEMPTY,
                    "hm_entry": NONEMPTY,
                    "transform_convention": TRANSFORM_CONVENTION,
                    "affine_transformation": AFFINE_PLAIN,
                }
            ),
            min_items=1,
        ),
    },
)

AFFINE_NORMALIZER_COSET_DATA: Schema = obj(
    {
        "hall_entry": NONEMPTY,
        "it_number": IT_NUMBER,
        "crystal_system": CRYSTAL_SYSTEM,
        "orthogonal_affine_normalizer_cosets": arr(COSET),
        "affine_normalizer_cosets": arr(COSET),
        "n_orthogonal_cosets": COUNT,
        "n_cosets": COUNT,
        "n_distinct_orthogonal_cosets": COUNT,
        "n_distinct_cosets": COUNT,
        "candidate_sets": obj(
            {
                "orthogonal_affine_normalizer_cosets": obj(_CANDIDATE_SET_FIELDS),
                "affine_normalizer_cosets": obj({**_CANDIDATE_SET_FIELDS, "bounds": NORMALIZER_BOUNDS}),
            }
        ),
    }
)

TRANSFORMATIONS_PER_HM_ENTRY: Schema = obj(
    {
        "hm_entry": NONEMPTY,
        "hall_entry": NONEMPTY,
        "centering_translations": arr(VEC3, min_items=1, max_items=4),
        "euclidean_normalizer": EUCLIDEAN_NORMALIZER,
        "hall_to_it_std_transform": obj(SETTING_TRANSFORM_FIELDS),
        "orthogonal_affine_normalizer": ORTHOGONAL_AFFINE_NORMALIZER,
        "affine_normalizer": AFFINE_NORMALIZER,
        "continuous_normalizer": CONTINUOUS_NORMALIZER,
        "isomorphic_subgroups": ISOMORPHIC_SUBGROUPS,
        "baernighausen": BAERNIGHAUSEN_HALL,
    }
)

SAME_SPACE_GROUP_AFFINE_IMAGES: Schema = obj(
    {
        "it_number": IT_NUMBER,
        "hall": NONEMPTY,
        "affine_images": arr(obj({"affine_transformation": AFFINE_PLAIN}), min_items=1),
    }
)

TRANSFORMATIONS_PER_IT_NUMBER: Schema = obj(
    {
        "it_number": IT_NUMBER,
        "baernighausen": BAERNIGHAUSEN_STD,
        "backward_lift_criteria": BACKWARD_LIFT_CRITERIA,
        "isomorphic_subgroups": ISOMORPHIC_SUBGROUPS,
        "continuous_normalizer": CONTINUOUS_NORMALIZER,
        "orthogonal_affine_normalizer": ORTHOGONAL_AFFINE_NORMALIZER,
        "affine_normalizer": AFFINE_NORMALIZER,
    }
)


def _per_it(field: str, section: Schema) -> Schema:
    return obj({"it_number": IT_NUMBER, field: section})


# ---------------------------------------------------------------------------
# Count fields: what each one counts (verified by ``check_value_integrity``)
# ---------------------------------------------------------------------------

declare_counts(
    SPACEGROUP,
    n_symops="symops",
    n_pointgroup_symops="symops_mod_centering",
    n_centering_translations="centering_translations",
)
declare_counts(SPACEGROUP, n_symops=("product", "n_centering_translations", "n_pointgroup_symops"))
declare_counts(SPACEGROUP["properties"]["wyckoff"]["items"], multiplicity="orbit")
declare_counts(POINTGROUP, order="symops", n_conjugacy_classes="conjugacy_classes")
declare_counts(POINTGROUP["properties"]["conjugacy_classes"]["items"], size="members")
declare_counts(CONTINUOUS_NORMALIZER, dimension="basis_vectors")
for _normalizer in (ORTHOGONAL_AFFINE_NORMALIZER, AFFINE_NORMALIZER):
    declare_counts(_normalizer, n_symops="symops", n_distinct_cosets=("distinct", "symops", "coset_id"))
# ``symops_mod_centering`` of the Euclidean normalizer is reduced modulo the
# centring of the space group, not of the normalizer, so it is not counted here.
declare_counts(EUCLIDEAN_NORMALIZER, n_symops="symops", n_centering_translations="normalizer_translations")
declare_counts(EUCLIDEAN_NORMALIZER, n_symops=("product", "n_centering_translations", "n_pointgroup_symops"))
declare_counts(
    AFFINE_NORMALIZER_COSET_DATA,
    n_cosets="affine_normalizer_cosets",
    n_orthogonal_cosets="orthogonal_affine_normalizer_cosets",
    n_distinct_cosets=("distinct", "affine_normalizer_cosets", "coset_id"),
    n_distinct_orthogonal_cosets=("distinct", "orthogonal_affine_normalizer_cosets", "coset_id"),
)

# One record per H-M entry label: the setting-label alias lists of the Hall
# record do not apply, every label has its own record.
SPACEGROUP_PER_HM_ENTRY: Schema = copy.deepcopy(SPACEGROUP)
for _field in (
    "hm_entry_aliases",
    "setting_it_nc_aliases",
    *(f"hm_{_kind}_old_aliases{_suffix}" for _kind in ("short", "full", "extended") for _suffix in ("", "_markup")),
):
    del SPACEGROUP_PER_HM_ENTRY["properties"][_field]

# collection name -> (record shape, exact number of records)
COLLECTION_SHAPES: dict[str, tuple[Schema, int]] = {
    "spacegroups": (SPACEGROUP, 527),
    "spacegroups_per_hm_entry": (SPACEGROUP_PER_HM_ENTRY, 530),
    "pointgroups": (POINTGROUP, 32),
    "spacegroup_symbols": (SPACEGROUP_SYMBOLS, 527),
    "maximal_subgroup_relations": (MAXIMAL_SUBGROUP_RELATIONS, 230),
    "spacegroup_setting_transforms": (SPACEGROUP_SETTING_TRANSFORM, 527),
    "affine_normalizer_coset_data": (AFFINE_NORMALIZER_COSET_DATA, 527),
    "transformations_per_hm_entry": (TRANSFORMATIONS_PER_HM_ENTRY, 530),
    "transformations_per_it_number": (TRANSFORMATIONS_PER_IT_NUMBER, 230),
    "baernighausen_std": (_per_it("baernighausen", BAERNIGHAUSEN_STD), 230),
    "backward_lift_criteria_std": (_per_it("backward_lift_criteria", BACKWARD_LIFT_CRITERIA), 230),
    "isomorphic_subgroups_std": (_per_it("isomorphic_subgroups", ISOMORPHIC_SUBGROUPS), 230),
    "continuous_euclidean_normalizer_std": (_per_it("continuous_normalizer", CONTINUOUS_NORMALIZER), 230),
    # The affine images of the two triclinic types (IT 1-2) are in a file of their own.
    "same_space_group_affine_images_per_it_number": (
        _per_it("same_space_group_affine_images_std", SAME_SPACE_GROUP_AFFINE_IMAGES),
        228,
    ),
    "same_space_group_affine_images_triclinic_per_it_number": (
        _per_it("same_space_group_affine_images_std", SAME_SPACE_GROUP_AFFINE_IMAGES),
        2,
    ),
}

# ---------------------------------------------------------------------------
# Indices
# ---------------------------------------------------------------------------


class IndexSpec:
    """How one ``indicies`` entry relates to the collection it points into.

    ``key_field`` is the record field whose value is the index key and
    ``alias_field`` an optional list-valued field with further keys for the same
    record.  ``key_field=None`` marks a derived key (a hash) that can only be
    checked for shape and uniqueness.  ``row_filter`` restricts which records
    the index is expected to cover; ``key_pattern`` constrains the key text.
    """

    def __init__(
        self,
        collection: str,
        key_field: str | None,
        *,
        alias_field: str | None = None,
        row_filter: Callable[[Mapping[str, Any]], bool] | None = None,
        one_row_per_key_value: bool = False,
        key_pattern: str | None = None,
        bijective: bool = False,
    ):
        self.collection = collection
        self.key_field = key_field
        self.alias_field = alias_field
        self.row_filter = row_filter
        # Several records share the key value (IT number); the index selects one.
        self.one_row_per_key_value = one_row_per_key_value
        self.key_pattern = key_pattern
        self.bijective = bijective


_IT_KEY = r"^([1-9]|[1-9][0-9]|1[0-9][0-9]|2[0-2][0-9]|230)$"
_IT_KEY_TRICLINIC = r"^[12]$"
_IT_KEY_NOT_TRICLINIC = r"^([3-9]|[1-9][0-9]|1[0-9][0-9]|2[0-2][0-9]|230)$"

INDEX_SPECS: dict[str, IndexSpec] = {
    "index_hall_entry_to_spacegroups": IndexSpec("spacegroups", "hall_entry", bijective=True),
    "index_symop_key_to_spacegroups": IndexSpec("spacegroups", None, key_pattern="^[0-9a-f]{64}$", bijective=True),
    "index_hm_entry_to_spacegroups": IndexSpec("spacegroups", "hm_entry", alias_field="hm_entry_aliases"),
    "index_setting_it_nc_to_spacegroups": IndexSpec(
        "spacegroups", "setting_it_nc", alias_field="setting_it_nc_aliases"
    ),
    "index_it_number_to_std_spacegroups": IndexSpec(
        "spacegroups",
        "it_number",
        row_filter=lambda row: bool(row.get("is_reference_setting")),
        key_pattern=_IT_KEY,
    ),
    "index_it_number_to_spglib_default_spacegroups": IndexSpec(
        "spacegroups", "it_number", one_row_per_key_value=True, key_pattern=_IT_KEY
    ),
    "index_hm_entry_to_spacegroups_per_hm_entry": IndexSpec("spacegroups_per_hm_entry", "hm_entry", bijective=True),
    "index_setting_it_nc_to_spacegroups_per_hm_entry": IndexSpec(
        "spacegroups_per_hm_entry", "setting_it_nc", bijective=True
    ),
    # A Hall entry with two labels points to the record of its primary label.
    "index_hall_entry_to_spacegroups_per_hm_entry": IndexSpec(
        "spacegroups_per_hm_entry", "hall_entry", one_row_per_key_value=True
    ),
    "index_it_number_to_std_spacegroups_per_hm_entry": IndexSpec(
        "spacegroups_per_hm_entry",
        "it_number",
        row_filter=lambda row: bool(row.get("is_reference_setting")),
        key_pattern=_IT_KEY,
    ),
    "index_it_number_to_spglib_default_spacegroups_per_hm_entry": IndexSpec(
        "spacegroups_per_hm_entry", "it_number", one_row_per_key_value=True, key_pattern=_IT_KEY
    ),
    "index_hall_entry_to_spacegroup_symbols": IndexSpec("spacegroup_symbols", "hall_entry", bijective=True),
    "index_hm_entry_to_spacegroup_symbols": IndexSpec("spacegroup_symbols", "hm_entry", alias_field="hm_entry_aliases"),
    "index_setting_it_nc_to_spacegroup_symbols": IndexSpec(
        "spacegroup_symbols", "setting_it_nc", alias_field="setting_it_nc_aliases"
    ),
    "index_supergroup_it_number_to_maximal_subgroup_relations": IndexSpec(
        "maximal_subgroup_relations", "supergroup_it_number", key_pattern=_IT_KEY, bijective=True
    ),
    "hall_symbol_to_affine_normalizer_coset_data": IndexSpec(
        "affine_normalizer_coset_data", "hall_entry", bijective=True
    ),
    "index_hall_entry_to_spacegroup_setting_transforms": IndexSpec(
        "spacegroup_setting_transforms", "hall_entry", bijective=True
    ),
    "index_hm_entry_to_spacegroup_setting_transforms": IndexSpec(
        "spacegroup_setting_transforms", "hm_entry", alias_field="aliases"
    ),
    "index_hm_entry_to_transformations_per_hm_entry": IndexSpec(
        "transformations_per_hm_entry", "hm_entry", bijective=True
    ),
    "index_it_number_to_transformations_per_it_number": IndexSpec(
        "transformations_per_it_number", "it_number", key_pattern=_IT_KEY, bijective=True
    ),
    "index_it_number_to_baernighausen_std": IndexSpec(
        "baernighausen_std", "it_number", key_pattern=_IT_KEY, bijective=True
    ),
    "index_it_number_to_backward_lift_criteria_std": IndexSpec(
        "backward_lift_criteria_std", "it_number", key_pattern=_IT_KEY, bijective=True
    ),
    "index_it_number_to_isomorphic_subgroups_std": IndexSpec(
        "isomorphic_subgroups_std", "it_number", key_pattern=_IT_KEY, bijective=True
    ),
    "index_it_number_to_continuous_euclidean_normalizer_std": IndexSpec(
        "continuous_euclidean_normalizer_std", "it_number", key_pattern=_IT_KEY, bijective=True
    ),
    "index_it_number_to_same_space_group_affine_images_per_it_number": IndexSpec(
        "same_space_group_affine_images_per_it_number",
        "it_number",
        key_pattern=_IT_KEY_NOT_TRICLINIC,
        bijective=True,
    ),
    "index_it_number_to_same_space_group_affine_images_triclinic_per_it_number": IndexSpec(
        "same_space_group_affine_images_triclinic_per_it_number",
        "it_number",
        key_pattern=_IT_KEY_TRICLINIC,
        bijective=True,
    ),
}

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

# dataset stem -> (collections under ``data``, indices under ``indicies``)
DATASET_SHAPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "symmetry_basics": (
        ("spacegroups", "pointgroups"),
        (
            "index_hall_entry_to_spacegroups",
            "index_symop_key_to_spacegroups",
            "index_hm_entry_to_spacegroups",
            "index_setting_it_nc_to_spacegroups",
            "index_it_number_to_std_spacegroups",
            "index_it_number_to_spglib_default_spacegroups",
        ),
    ),
    "symmetry_basics_hm_entry": (
        ("spacegroups_per_hm_entry", "pointgroups"),
        (
            "index_hm_entry_to_spacegroups_per_hm_entry",
            "index_setting_it_nc_to_spacegroups_per_hm_entry",
            "index_hall_entry_to_spacegroups_per_hm_entry",
            "index_it_number_to_std_spacegroups_per_hm_entry",
            "index_it_number_to_spglib_default_spacegroups_per_hm_entry",
        ),
    ),
    "spacegroup_symbols": (
        ("spacegroup_symbols",),
        (
            "index_hall_entry_to_spacegroup_symbols",
            "index_hm_entry_to_spacegroup_symbols",
            "index_setting_it_nc_to_spacegroup_symbols",
        ),
    ),
    "maximal_subgroup_relations": (
        ("maximal_subgroup_relations",),
        ("index_supergroup_it_number_to_maximal_subgroup_relations",),
    ),
    "spacegroup_setting_transforms": (
        ("spacegroup_setting_transforms",),
        (
            "index_hall_entry_to_spacegroup_setting_transforms",
            "index_hm_entry_to_spacegroup_setting_transforms",
        ),
    ),
    "affine_normalizer_cosets": (
        ("affine_normalizer_coset_data",),
        ("hall_symbol_to_affine_normalizer_coset_data",),
    ),
    "transformations_hm_entry": (
        ("transformations_per_hm_entry",),
        ("index_hm_entry_to_transformations_per_hm_entry",),
    ),
    "transformations_std": (
        ("transformations_per_it_number",),
        ("index_it_number_to_transformations_per_it_number",),
    ),
    "baernighausen_std": (("baernighausen_std",), ("index_it_number_to_baernighausen_std",)),
    "backward_lift_criteria_std": (
        ("backward_lift_criteria_std",),
        ("index_it_number_to_backward_lift_criteria_std",),
    ),
    "isomorphic_subgroups_std": (
        ("isomorphic_subgroups_std",),
        ("index_it_number_to_isomorphic_subgroups_std",),
    ),
    "continuous_euclidean_normalizer_std": (
        ("continuous_euclidean_normalizer_std",),
        ("index_it_number_to_continuous_euclidean_normalizer_std",),
    ),
    "same_space_group_affine_images_std": (
        ("same_space_group_affine_images_per_it_number",),
        ("index_it_number_to_same_space_group_affine_images_per_it_number",),
    ),
    "same_space_group_affine_images_triclinic_std": (
        ("same_space_group_affine_images_triclinic_per_it_number",),
        ("index_it_number_to_same_space_group_affine_images_triclinic_per_it_number",),
    ),
}


def data_schema(stem: str) -> Schema:
    """Closed schema for the ``data`` object of dataset ``stem``."""
    collections, _ = DATASET_SHAPES[stem]
    properties = {}
    for name in collections:
        shape, count = COLLECTION_SHAPES[name]
        properties[name] = arr(copy.deepcopy(shape), n=count)
    return obj(properties)


def indicies_schema(stem: str) -> Schema:
    """Closed schema for the ``indicies`` object of dataset ``stem``."""
    _, indices = DATASET_SHAPES[stem]
    properties = {}
    for name in indices:
        spec = INDEX_SPECS[name]
        index_schema: Schema = {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": COUNT,
        }
        if spec.key_pattern is not None:
            index_schema["propertyNames"] = {"pattern": spec.key_pattern}
        properties[name] = index_schema
    return obj(properties)


def _alias_keys(row: Mapping[str, Any], spec: IndexSpec) -> set[str]:
    """Alias keys of ``row``: plain strings, or alias records carrying the key field."""
    if spec.alias_field is None or spec.key_field is None:
        return set()
    keys: set[str] = set()
    for alias in row.get(spec.alias_field) or []:
        keys.add(str(alias[spec.key_field]) if isinstance(alias, Mapping) else str(alias))
    return keys


def check_index_integrity(document: Mapping[str, Any], stem: str) -> list[str]:
    """Check that every index of ``document`` agrees with the rows it points at.

    JSON Schema cannot express these relations.  For each index: every position
    is an existing row, the row carries the key (as its key field or one of its
    aliases), and every key the rows define is present in the index.
    """
    problems: list[str] = []
    data = document.get("data")
    indicies = document.get("indicies")
    if not isinstance(data, Mapping) or not isinstance(indicies, Mapping):
        return ["document lacks a 'data' or 'indicies' object"]
    _, index_names = DATASET_SHAPES[stem]

    def report(name: str, message: str) -> None:
        if sum(1 for line in problems if line.startswith(f"indicies.{name}:")) < 5:
            problems.append(f"indicies.{name}: {message}")

    for name in index_names:
        spec = INDEX_SPECS[name]
        index = indicies.get(name)
        rows = data.get(spec.collection)
        if not isinstance(index, Mapping) or not isinstance(rows, list):
            problems.append(f"indicies.{name}: index or its collection data.{spec.collection} is missing")
            continue

        valid_positions: dict[str, int] = {}
        for key, position in index.items():
            if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(rows):
                report(name, f"key {key!r} points at {position!r}, outside data.{spec.collection}")
                continue
            valid_positions[key] = position

        if spec.key_field is not None:
            for key, position in valid_positions.items():
                row = rows[position]
                if not isinstance(row, Mapping):
                    report(name, f"key {key!r} points at a non-record row {position}")
                    continue
                own_keys = {str(row.get(spec.key_field)), *_alias_keys(row, spec)}
                if key not in own_keys:
                    report(
                        name,
                        f"key {key!r} points at row {position} whose {spec.key_field} is {row.get(spec.key_field)!r}",
                    )
                elif spec.row_filter is not None and not spec.row_filter(row):
                    report(name, f"key {key!r} points at row {position}, which the index must not cover")

            expected: set[str] = set()
            for row in rows:
                if not isinstance(row, Mapping) or spec.key_field not in row:
                    continue
                if spec.row_filter is not None and not spec.row_filter(row):
                    continue
                expected.add(str(row[spec.key_field]))
                expected.update(_alias_keys(row, spec))
            missing = sorted(expected - set(index))
            if missing:
                report(name, f"{len(missing)} key(s) defined by the rows are missing, e.g. {missing[:3]}")
            unexpected = sorted(set(valid_positions) - expected)
            if unexpected and not spec.one_row_per_key_value:
                report(name, f"{len(unexpected)} key(s) match no row, e.g. {unexpected[:3]}")

        if spec.bijective:
            positions = sorted(valid_positions.values())
            if positions != list(range(len(rows))):
                report(name, f"does not address each of the {len(rows)} rows exactly once")
    return problems


def canonical_rational(text: str) -> str:
    """The published spelling of the rational number ``text``: lowest terms, ``"2"`` not ``"2/1"``, ``"0"`` not ``"-0"``."""
    return str(Fraction(text))


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _count_problem(record: Mapping[str, Any], field: str, kind: str, names: list[str]) -> str | None:
    """Why ``record[field]`` contradicts the declared relation, or ``None``."""
    stated = record.get(field)
    if not _is_count(stated):
        return None  # absent or mistyped: reported by the schema
    if kind == "product":
        factors = [record.get(name) for name in names]
        if not all(_is_count(factor) for factor in factors):
            return None
        actual = prod(int(factor) for factor in factors if factor is not None)
        what = " x ".join(names) + f" = {actual}"
    else:
        entries = record.get(names[0])
        if not isinstance(entries, list):
            return None
        if kind == "length":
            actual = len(entries)
            what = f"{names[0]} has {actual} entries"
        else:
            if not all(isinstance(entry, Mapping) and names[1] in entry for entry in entries):
                return None
            actual = len({json_key(entry[names[1]]) for entry in entries})
            what = f"{names[0]} has {actual} distinct {names[1]} values"
    return None if stated == actual else f"states {stated}, but {what}"


def json_key(value: Any) -> str:
    """Hashable identity of a JSON value (``1`` and ``true`` and ``"1"`` are different)."""
    return repr(value)


def check_value_integrity(document: Mapping[str, Any], stem: str) -> list[str]:
    """Check the declared value relations that JSON Schema cannot express.

    * every exact rational (:data:`RATIONAL`) is written in its one published
      spelling, see :func:`canonical_rational` (``"2/4"`` and ``"3/1"`` match
      the pattern but are not what the generators write);
    * every count field with a declared relation (:func:`declare_counts`)
      agrees with what it counts;
    * every integer is written as an integer: JSON Schema accepts ``3.0`` for
      ``"type": "integer"``, the generators never write it, and a count
      written that way would escape the comparison above.

    At most five places are reported per field of a collection.
    """
    problems: list[str] = []
    reported: dict[tuple[str, str], int] = {}
    data = document.get("data")
    if not isinstance(data, Mapping):
        return ["document lacks a 'data' object"]

    def report(collection: str, kind: str, path: str, message: str) -> None:
        reported[collection, kind] = reported.get((collection, kind), 0) + 1
        if reported[collection, kind] <= 5:
            problems.append(f"{path}: {message}")

    def visit(value: Any, shape: Schema, path: str, collection: str, field: str) -> None:
        if "anyOf" in shape:
            for option in shape["anyOf"]:
                if value is not None and option.get("type") != "null":
                    visit(value, option, path, collection, field)
            return
        kind = shape.get("type")
        if kind == "integer":
            if isinstance(value, float):
                report(collection, f"integer {field}", path, f"integer written as the real number {value!r}")
        elif kind == "string":
            if shape.get("pattern") == RATIONAL["pattern"] and isinstance(value, str):
                try:
                    canonical = canonical_rational(value)
                except (ValueError, ZeroDivisionError):
                    return  # not a rational at all: reported by the schema
                if canonical != value:
                    report(collection, f"rational {field}", path, f"rational {value!r} must be written {canonical!r}")
        elif kind == "array":
            items = shape.get("items")
            if isinstance(value, list) and isinstance(items, dict):
                for position, item in enumerate(value):
                    visit(item, items, f"{path}[{position}]", collection, field)
        elif kind == "object" and isinstance(value, Mapping):
            for name, relation_kind, *names in shape.get(COUNTS_KEY, []):
                problem = _count_problem(value, name, relation_kind, names)
                if problem is not None:
                    report(collection, f"count {field}.{name}", f"{path}.{name}", problem)
            for name, subshape in shape.get("properties", {}).items():
                if name in value:
                    visit(value[name], subshape, f"{path}.{name}", collection, f"{field}.{name}")

    for collection in DATASET_SHAPES[stem][0]:
        rows = data.get(collection)
        if not isinstance(rows, list):
            continue  # reported by the schema
        shape, _ = COLLECTION_SHAPES[collection]
        for position, row in enumerate(rows):
            visit(row, shape, f"data.{collection}[{position}]", collection, "")
    return problems
