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
