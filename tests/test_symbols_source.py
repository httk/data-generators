"""Checks on the bundled symbol table ``symbols_source.json``."""

from __future__ import annotations

import json
from pathlib import Path

import data_generators

SYMBOLS_SOURCE = Path(data_generators.__file__).resolve().parent / "symbols_source.json"


def _rows_by_setting() -> dict[str, dict]:
    rows = json.loads(SYMBOLS_SOURCE.read_text(encoding="utf-8"))
    by_setting = {row["n:c"]: row for row in rows}
    assert len(by_setting) == len(rows) == 527
    return by_setting


def test_extended_symbols_of_the_6_mmm_groups_name_the_additional_glide_planes() -> None:
    """Additional planes of the secondary and tertiary directions of No. 191-194.

    A mirror in the secondary direction [100] is accompanied by a b glide, a c
    glide by an n glide; in the tertiary direction [1-10] a mirror comes with an
    a glide and a c glide with an n glide.  The printed table lists ``b`` for
    P 6_3/m c m (No. 193), where the c glide gives ``n``.
    """
    expected = {
        "191": ("P 6/m 2/m 2/m", ["21/b", "21/a"]),
        "192": ("P 6/m 2/c 2/c", ["21/n", "21/n"]),
        "193": ("P 63/m 2/c 2/m", ["21/n", "21/a"]),
        "194": ("P 63/m 2/m 2/c", ["21/b", "21/n"]),
    }
    rows = _rows_by_setting()
    for setting, (first_line, second_line) in expected.items():
        lines = rows[setting]["hm_symbol_extended"].splitlines()
        assert lines[0] == first_line
        assert lines[1].split() == second_line


def test_extended_symbols_of_the_body_centred_4_1_groups_name_the_4_3_axes() -> None:
    """Additional fourfold axes of the I-centred tetragonal groups.

    The centring translation (1/2,1/2,1/2) turns a 4 axis into a parallel 4_2
    axis and a 4_1 axis into a parallel 4_3 axis.  The printed table repeats
    ``4_1`` on the second line for I 4_1 m d (No. 109), where it is ``4_3``.
    """
    expected = {
        "79": ("4", "42"),
        "80": ("41", "43"),
        "97": ("4", "42"),
        "98": ("41", "43"),
        "107": ("4", "42"),
        "108": ("4", "42"),
        "109": ("41", "43"),
        "110": ("41", "43"),
        "141:2": ("41/a", "43/b"),
        "142:2": ("41/a", "43/b"),
    }
    rows = _rows_by_setting()
    for setting, (first, second) in expected.items():
        lines = rows[setting]["hm_symbol_extended"].splitlines()
        assert (lines[0].split()[1], lines[1].split()[0]) == (first, second), setting
    assert rows["109"]["hm_symbol_extended"] == "I 41 m d\n 43 n d"


def test_inferred_flag_is_published_for_the_synthesized_settings() -> None:
    """``spacegroup_symbols`` rows say whether their symbols were synthesized."""
    from data_generators import dataset_shapes
    from data_generators.generate_symbols import _build_items

    rows = json.loads(SYMBOLS_SOURCE.read_text(encoding="utf-8"))
    items = _build_items(rows)
    assert all(isinstance(item["inferred"], bool) for item in items)
    inferred = sorted(str(item["setting_it_nc"]) for item in items if item["inferred"])
    assert len(items) == 527
    assert len(inferred) == 40
    origin_choice_1 = [label for label in inferred if label.split(":")[1].startswith("1")]
    rhombohedral_axes = [label for label in inferred if label.endswith(":R")]
    collapsed = [label for label in inferred if label in {"68:2-cba", "68:2a-cb", "68:2ba-c"}]
    assert (len(origin_choice_1), len(rhombohedral_axes), len(collapsed)) == (30, 7, 3)
    # Standard settings are never synthesized.
    by_label = {str(item["setting_it_nc"]): item for item in items}
    for label in ("14:b1", "62", "68:2", "141:2", "146:H", "227:2"):
        assert by_label[label]["inferred"] is False
    shape, _count = dataset_shapes.COLLECTION_SHAPES["spacegroup_symbols"]
    assert "inferred" in shape["required"]


def test_inferred_flag_must_be_a_boolean() -> None:
    import pytest

    from data_generators.generate_symbols import _build_items

    rows = json.loads(SYMBOLS_SOURCE.read_text(encoding="utf-8"))
    del rows[0]["inferred"]
    with pytest.raises(TypeError):
        _build_items(rows)


def test_alias_labels_carry_their_own_pre_e_glide_symbols() -> None:
    """The three space group 68 alias labels publish their old symbols parallel to ``hm_entry_aliases``."""
    import pytest

    from data_generators.generate_symbols import _build_items

    rows = json.loads(SYMBOLS_SOURCE.read_text(encoding="utf-8"))
    by_label = {str(item["setting_it_nc"]): item for item in _build_items(rows)}
    expected = {
        "68:1": ("C c c b", "C 2/c 2/c 2/b", "C c c b\n n n a"),
        "68:1bca": ("B b a b", "B 2/b 2/a 2/b", None),
        "68:1cab": ("A c a a", "A 2/c 2/a 2/a", None),
    }
    with_aliases = sorted(label for label, item in by_label.items() if "hm_short_old_aliases" in item)
    assert with_aliases == sorted(expected)
    for label, (short, full, extended) in expected.items():
        item = by_label[label]
        assert len(item["hm_entry_aliases"]) == 1
        assert item["hm_entry_aliases"][0].split(":")[0] == short
        assert item["hm_short_old_aliases"] == [short]
        assert item["hm_full_old_aliases"] == [full]
        (old_extended,) = item["hm_extended_old_aliases"]
        assert old_extended.splitlines()[0].strip() == short
        if extended is not None:
            assert old_extended == extended

    broken = [dict(row) for row in rows]
    (row,) = [row for row in broken if row["n:c"] == "68:1"]
    del row["hm_symbol_full_old_aliases"]
    with pytest.raises(ValueError):
        _build_items(broken)


def test_extended_symbols_align_to_direction_columns_without_overflow() -> None:
    """Every multiline extended HM symbol stays within row 1's columns and aligns <110> entries under col 4."""
    from data_generators.generate_basics_hall import _layout_hm_rows

    rows = _rows_by_setting()
    for nc, row in rows.items():
        for field in ("hm_symbol_extended", "hm_symbol_extended_old"):
            text = row.get(field)
            if not text:
                continue
            lines = [line for line in text.splitlines() if line.strip()]
            if len(lines) <= 1:
                continue
            placed, max_col = _layout_hm_rows(lines)
            assert max_col <= max(placed[0]), (nc, field, placed)

    assert rows["94"]["hm_symbol_extended"] == "P 42 21 2\n   21"
    for nc in ("115", "116", "117", "118"):
        placed, _ = _layout_hm_rows(rows[nc]["hm_symbol_extended"].splitlines())
        assert placed[1] == {4: "21"}, (nc, placed)
    for nc, token in (
        ("135", "21/n"),
        ("136", "21/g"),
        ("137:1", "21/n"),
        ("137:2", "21/n"),
        ("138:1", "21/g"),
        ("138:2", "21/g"),
    ):
        placed, _ = _layout_hm_rows(rows[nc]["hm_symbol_extended"].splitlines())
        assert placed[1] == {4: token}, (nc, placed)
    placed_209, _ = _layout_hm_rows(rows["209"]["hm_symbol_extended"].splitlines())
    assert placed_209[1:] == [{2: "4", 4: "2"}, {2: "42", 4: "21"}, {2: "42", 4: "21"}]
    placed_212, _ = _layout_hm_rows(rows["212"]["hm_symbol_extended"].splitlines())
    assert placed_212[1] == {4: "21"}
