"""The same-space-group affine images: split over two files, and their content."""

from __future__ import annotations

import gzip
import json
import re
import sys
from fractions import Fraction

from cctbx import sgtbx

import pytest

from conftest import load_generated
from data_generators import dataset_shapes
from data_generators import generate_same_space_group_affine_images_std as generator
from data_generators import json_io
from data_generators import same_space_group_affine_images_std as images_module
from data_generators.euclidean_normalizer import euclidean_normalizer_group

MAIN = "same_space_group_affine_images_std"
TRICLINIC = "same_space_group_affine_images_triclinic_std"


def _reference_hall(ita: int) -> str:
    symbol = sgtbx.space_group_info(number=ita).type().hall_symbol()
    return symbol.strip().replace(" ", "_")


def _isomorphic_items(ita: int) -> dict:
    """A small, exact isomorphic-subgroup section.

    Cell multiplications along c (index 2 and 3) for the low-symmetry groups
    used here, the isotropic tripling of the cell (index 27) for cubic groups.
    """
    if ita >= 195:
        matrices = [[["3", "0", "0"], ["0", "3", "0"], ["0", "0", "3"]]]
    else:
        matrices = [[["1", "0", "0"], ["0", "1", "0"], ["0", "0", str(index)]] for index in (2, 3)]
    return {"items": [{"affine_transformation": {"matrix": matrix, "vector": ["0", "0", "0"]}} for matrix in matrices]}


def _key(image: dict) -> tuple:
    transformation = image["affine_transformation"]
    return (tuple(tuple(row) for row in transformation["matrix"]), tuple(transformation["vector"]))


def test_every_it_number_is_in_exactly_one_file():
    assert set(generator.DATASETS) == {MAIN, TRICLINIC}
    assert generator.DATASETS[TRICLINIC] == (1, 2)
    assert generator.DATASETS[MAIN] == tuple(range(3, 231))
    covered = [ita for it_numbers in generator.DATASETS.values() for ita in it_numbers]
    assert sorted(covered) == list(range(1, 231))
    for ita in (1, 2):
        assert generator.dataset_for_it_number(ita) == TRICLINIC
    for ita in (3, 62, 221, 225, 230):
        assert generator.dataset_for_it_number(ita) == MAIN
    with pytest.raises(KeyError):
        generator.dataset_for_it_number(231)


def test_the_two_files_are_registered_with_the_schema_gate_and_the_writer():
    for stem, count in ((MAIN, 228), (TRICLINIC, 2)):
        collection = generator.COLLECTIONS[stem]
        collections, indices = dataset_shapes.DATASET_SHAPES[stem]
        assert collections == (collection,)
        assert indices == (generator.index_name(stem),) == (f"index_it_number_to_{collection}",)
        # A property definition named after a collection would be applied to the whole list.
        assert collection not in json_io._provider_fields("transformations")
        shape, n_records = dataset_shapes.COLLECTION_SHAPES[collection]
        assert n_records == count == len(generator.DATASETS[stem])
        assert set(shape["properties"]) == {"it_number", generator.FIELD}
        assert indices[0] in json_io._INDEX_COLLECTION_FIELDS
        assert json_io.HTTK_COLLECTION_ENTRYTYPES[collection] == "transformations"
        pattern = re.compile(dataset_shapes.INDEX_SPECS[indices[0]].key_pattern)
        accepted = {ita for ita in range(0, 232) if pattern.match(str(ita))}
        assert accepted == set(generator.DATASETS[stem])


def _group_operations(sgi) -> set[tuple]:
    out = set()
    for op in sgi.group():
        rotation = tuple(int(v) for v in op.r().num())
        translation = tuple(Fraction(int(v), int(op.t().den())) % 1 for v in op.t().num())
        out.add((rotation, translation))
    return out


def _conjugate(image: dict, rotation: tuple, translation: tuple) -> tuple:
    """X^-1 g X for the image X and the operation g = (rotation, translation)."""
    matrix = [[Fraction(v) for v in row] for row in image["affine_transformation"]["matrix"]]
    vector = [Fraction(v) for v in image["affine_transformation"]["vector"]]
    inverse = images_module._inv3(matrix)
    g_rotation = [[Fraction(rotation[3 * i + j]) for j in range(3)] for i in range(3)]
    linear = images_module._matmul(inverse, images_module._matmul(g_rotation, matrix))
    shifted = [a + b - c for a, b, c in zip(images_module._matvec(g_rotation, vector), translation, vector)]
    return linear, images_module._matvec(inverse, shifted)


@pytest.mark.parametrize("ita", [1, 2, 3, 221, 225])
def test_every_image_maps_the_group_into_itself_and_the_normalizer_is_covered(ita):
    sgi = sgtbx.space_group_info(number=ita)
    hall = _reference_hall(ita)
    section = generator.affine_images_section(ita, hall, _isomorphic_items(ita))
    assert section["it_number"] == ita and section["hall"] == hall
    images = section["affine_images"]
    keys = [_key(image) for image in images]
    assert len(set(keys)) == len(keys)

    # X^-1 G X <= G, checked on every operation of G with exact arithmetic.
    group = _group_operations(sgi)
    for image in images:
        for rotation, translation in group:
            linear, shift = _conjugate(image, rotation, translation)
            assert all(value.denominator == 1 for row in linear for value in row)
            conjugate = (tuple(int(value) for row in linear for value in row), tuple(value % 1 for value in shift))
            assert conjugate in group

    # The pool contains the Euclidean normalizer: every operation of the independently built
    # normalizer group occurs, modulo the translation lattice of G.
    lattice = images_module._translation_lattice_basis(
        [[Fraction(int(v), int(tr.den())) for v in tr.num()] for tr in sgi.group().ltr()]
    )
    present = {
        (key[0], tuple(images_module.reduce_mod_lattice([Fraction(v) for v in key[1]], lattice))) for key in keys
    }
    for op in euclidean_normalizer_group(sgi):
        rotation = tuple(tuple(str(int(op.r().num()[3 * i + j])) for j in range(3)) for i in range(3))
        translation = [Fraction(int(v), int(op.t().den())) for v in op.t().num()]
        assert (rotation, tuple(images_module.reduce_mod_lattice(translation, lattice))) in present


def _exact(image: dict) -> tuple:
    transformation = image["affine_transformation"]
    return (
        tuple(tuple(Fraction(v) for v in row) for row in transformation["matrix"]),
        tuple(Fraction(v) for v in transformation["vector"]),
    )


def _normalizer_ops(sgi) -> list[tuple]:
    identity = [[Fraction(int(i == j)) for j in range(3)] for i in range(3)]
    ops = [(identity, [Fraction(0)] * 3)]
    for op in generator._euclidean_normalizer_payload(sgi)["symops"]:
        matrix, vector = _exact(op)
        ops.append(([list(row) for row in matrix], list(vector)))
    return ops


def test_an_integer_shift_before_an_inverse_embedding_reaches_another_subgroup():
    """P 2/m (No. 10) with c quadrupled: the integer shift u = (0, 0, 1) before Y_0 is needed.

    Y_0 = (diag(1, 1, 1/4), 0) maps G onto the subgroup H_0 whose inversion
    centres lie at z = 0 and 2 (in units of the old c, modulo 4).  Preceded by
    u, X = Y_0 ∘ (I, u) = (diag(1, 1, 1/4), (0, 0, 1/4)) maps G onto the
    G-conjugate of H_0 with its centres at z = 1 and 3, which no product
    n_2 ∘ Y_0 ∘ n_1 of Euclidean-normalizer operations reaches: their
    translations are taken modulo Z^3 and so shift the centres by multiples
    of 2 only.
    """
    sgi = sgtbx.space_group_info(number=10)
    items = {
        "items": [
            {
                "affine_transformation": {
                    "matrix": [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "4"]],
                    "vector": ["0", "0", "0"],
                }
            }
        ]
    }
    section = generator.affine_images_section(10, _reference_hall(10), items)
    quarter = [
        [Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1, 4)],
    ]
    shifted = (tuple(tuple(row) for row in quarter), (Fraction(0), Fraction(0), Fraction(1, 4)))
    lattice = images_module._translation_lattice_basis([])

    def reduced(matrix, vector):
        return (tuple(tuple(row) for row in matrix), tuple(images_module.reduce_mod_lattice(list(vector), lattice)))

    listed = {reduced(*_exact(image)) for image in section["affine_images"]}
    assert reduced(*shifted) in listed
    without_u = {
        reduced(*images_module._compose(n2, images_module._compose((quarter, [Fraction(0)] * 3), n1)))
        for n1 in _normalizer_ops(sgi)
        for n2 in _normalizer_ops(sgi)
    }
    assert reduced(*shifted) not in without_u


@pytest.mark.parametrize(
    ("ita", "matrices"),
    [
        (5, [[[1, 0, 0], [0, 3, 0], [0, 0, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 2]]]),
        (10, [[[1, 0, 0], [0, 1, 0], [0, 0, 4]]]),
        (76, [[[2, 0, 0], [0, 2, 0], [0, 0, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 5]]]),
    ],
)
def test_the_exact_fraction_fallback_gives_the_same_images(ita, matrices, monkeypatch):
    items = {
        "items": [
            {"affine_transformation": {"matrix": [[str(v) for v in row] for row in matrix], "vector": ["0", "0", "0"]}}
            for matrix in matrices
        ]
    }
    int64 = generator.affine_images_section(ita, _reference_hall(ita), items)["affine_images"]
    monkeypatch.setattr(images_module, "SCALED_INT_LIMIT", 0)
    exact = generator.affine_images_section(ita, _reference_hall(ita), items)["affine_images"]
    assert len(exact) == len(int64)
    assert {_key(image) for image in exact} == {_key(image) for image in int64}


def test_products_use_exact_pool_elements_and_only_results_are_reduced():
    """The listed set equals the exact Euclidean-normalizer double-coset enumeration."""
    for ita, items in (
        (
            5,
            [
                ([[1, 0, 0], [0, 3, 0], [0, 0, 1]], ["0", "0", "0"]),
                ([[1, 0, 0], [0, 1, 0], [0, 0, 2]], ["0", "0", "1/2"]),
            ],
        ),
        (9, [([[1, 0, 0], [0, 3, 0], [0, 0, 1]], ["0", "1/2", "0"])]),
    ):
        sgi = sgtbx.space_group_info(number=ita)
        hall = _reference_hall(ita)
        section_items = {
            "items": [
                {"affine_transformation": {"matrix": [[str(v) for v in row] for row in matrix], "vector": vector}}
                for matrix, vector in items
            ]
        }
        section = generator.affine_images_section(ita, hall, section_items)
        centring = [[Fraction(int(v), int(tr.den())) for v in tr.num()] for tr in sgi.group().ltr()]
        lattice = images_module._translation_lattice_basis(centring)

        identity = [[Fraction(int(i == j)) for j in range(3)] for i in range(3)]
        norm_ops = [(identity, [Fraction(0)] * 3)]
        for op in generator._euclidean_normalizer_payload(sgi)["symops"]:
            mat, vec = _exact(op)
            norm_ops.append(([list(r) for r in mat], list(vec)))

        inv_ops = [(identity, [Fraction(0)] * 3)]
        for matrix, vector in items:
            m = [[Fraction(v) for v in row] for row in matrix]
            inverse = images_module._inv3(m)
            shift = [-value for value in images_module._matvec(inverse, [Fraction(v) for v in vector])]
            inv_ops.append((inverse, shift))

        def reduced(matrix, vector):
            return (tuple(tuple(row) for row in matrix), tuple(images_module.reduce_mod_lattice(list(vector), lattice)))

        expected = set()
        for a_inv, y0 in inv_ops:
            for u0 in range(-3, 4):
                for u1 in range(-3, 4):
                    for u2 in range(-3, 4):
                        u_shift = images_module._matvec(a_inv, [Fraction(u0), Fraction(u1), Fraction(u2)])
                        shifted_y = (a_inv, [y0[k] + u_shift[k] for k in range(3)])
                        for n1 in norm_ops:
                            mid = images_module._compose(shifted_y, n1)
                            for n2 in norm_ops:
                                prod = images_module._compose(n2, mid)
                                expected.add(reduced(*prod))

        listed = [reduced(*_exact(image)) for image in section["affine_images"]]
        assert len(listed) == len(set(listed))
        assert set(listed) == expected
        # Products of two proper inverse embeddings (e.g. index 9 from squaring index 3) are not fabricated.
        assert all(abs(images_module._det3([list(r) for r in mat])) >= Fraction(1, 3) for mat, _ in listed)


def test_rows_follow_the_requested_order_whatever_the_worker_count():
    std_to_hall = {str(ita): _reference_hall(ita) for ita in (3, 16, 75)}
    isomorphic = {str(ita): _isomorphic_items(ita) for ita in (3, 16, 75)}
    serial = generator.build_rows((75, 3, 16), std_to_hall, isomorphic, workers=1)
    parallel = generator.build_rows((75, 3, 16), std_to_hall, isomorphic, workers=3)
    assert [row["it_number"] for row in serial] == [75, 3, 16]
    assert serial == parallel
    assert all(set(row) == {"it_number", generator.FIELD} for row in serial)


def test_generator_writes_one_file_with_its_own_provenance_per_dataset(tmp_path, monkeypatch):
    """A reduced run of the entry point: file names, collection, index and recorded inputs."""
    basics_path = tmp_path / "symmetry_basics.json"
    spacegroups = [
        {"hall_entry": _reference_hall(ita), "it_number": ita, "is_reference_setting": True} for ita in range(1, 231)
    ]
    basics_path.write_text(json.dumps({"data": {"spacegroups": spacegroups}}), encoding="utf-8")
    isomorphic_path = tmp_path / "isomorphic_subgroups_std.json"
    isomorphic_path.write_text(json.dumps({str(ita): {"items": []} for ita in range(1, 231)}), encoding="utf-8")
    monkeypatch.setattr(generator, "DATASETS", {MAIN: (3, 4), TRICLINIC: (1, 2)})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_same_space_group_affine_images_std",
            "--isomorphic-subgroups-std",
            str(isomorphic_path),
            "--symmetry-basics",
            str(basics_path),
            "--output-dir",
            str(tmp_path / "data"),
            "--workers",
            "1",
        ],
    )
    (tmp_path / "data").mkdir()
    json_io.reset_input_provenance()
    generator.main()
    version = json_io._load_project_metadata()["version"]
    for stem, it_numbers in ((MAIN, [3, 4]), (TRICLINIC, [1, 2])):
        with gzip.open(tmp_path / "data" / f"{stem}.json.gz", "rt", encoding="utf-8") as handle:
            document = json.load(handle)
        assert document["@id"] == f"urn:data-generators:{stem}/{version}"
        collection = generator.COLLECTIONS[stem]
        assert list(document["data"]) == [collection]
        rows = document["data"][collection]
        assert [row["it_number"] for row in rows] == it_numbers
        assert document["indicies"] == {
            generator.index_name(stem): {str(ita): position for position, ita in enumerate(it_numbers)}
        }
        derived = sorted(item["schema:name"] for item in document["prov:wasDerivedFrom"])
        assert derived == ["external:isomorphic_subgroups_std.json", "external:symmetry_basics.json"]
        context = document["@context"]["data"]["@context"][collection]
        assert context["@id"].endswith("/datasets/transformations")
        assert generator.FIELD in context["@context"]


def test_generated_files_hold_disjoint_complete_it_ranges():
    main = load_generated(f"data/{MAIN}.json.gz")
    triclinic = load_generated(f"data/{TRICLINIC}.json.gz")
    for document, stem in ((main, MAIN), (triclinic, TRICLINIC)):
        rows = document["data"][generator.COLLECTIONS[stem]]
        assert [row["it_number"] for row in rows] == list(generator.DATASETS[stem])
        index = document["indicies"][generator.index_name(stem)]
        assert index == {str(row["it_number"]): position for position, row in enumerate(rows)}
        for row in rows:
            section = row[generator.FIELD]
            assert section["it_number"] == row["it_number"]
            keys = [_key(image) for image in section["affine_images"]]
            assert len(set(keys)) == len(keys) > 0


def test_the_composed_std_file_no_longer_carries_the_images():
    shape, _ = dataset_shapes.COLLECTION_SHAPES["transformations_per_it_number"]
    assert generator.FIELD not in shape["properties"]
    context = json_io._inject_collection_terms({}, {"transformations_per_it_number": []})
    assert generator.FIELD not in context["data"]["@context"]["transformations_per_it_number"]["@context"]
    composed = load_generated("data/transformations_std.json.gz")
    for row in composed["data"]["transformations_per_it_number"]:
        assert generator.FIELD not in row
