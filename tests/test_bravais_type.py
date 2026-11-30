"""Bravais type and centring type of every tabulated setting."""

from cctbx import sgtbx

from data_generators.generate_basics_hall import (
    _bravais_type,
    _centring_type,
    _hall_symbol_to_key,
)

BRAVAIS_TYPES = {"aP", "mP", "mS", "oP", "oS", "oI", "oF", "tP", "tI", "hP", "hR", "cP", "cI", "cF"}


def _settings():
    for symbol in sgtbx.space_group_symbol_iterator():
        group = sgtbx.space_group(symbol)
        yield symbol.number(), _hall_symbol_to_key(symbol.hall()), group.crystal_system().lower()


def test_centred_monoclinic_settings_are_mS_whatever_the_cell_choice():
    for hall_key in ("c_2y", "a_2y", "i_2y", "b_2", "i_2", "a_2x", "i_2x"):
        assert _bravais_type("monoclinic", hall_key, 5) == "mS", hall_key
    assert _centring_type("i_2y") == "I"
    assert _bravais_type("monoclinic", "p_2y", 3) == "mP"


def test_orthorhombic_and_rhombohedral_examples():
    assert _bravais_type("orthorhombic", "c_2c_2", 20) == "oS"
    assert _bravais_type("orthorhombic", "a_2_-2", 38) == "oS"
    assert _bravais_type("orthorhombic", "i_2_2", 23) == "oI"
    assert _bravais_type("orthorhombic", "f_2_2", 22) == "oF"
    assert _bravais_type("trigonal", "r_3", 146) == "hR"
    assert _bravais_type("trigonal", "p_3*", 146) == "hR"
    assert (_centring_type("r_3"), _centring_type("p_3*")) == ("R", "P")
    assert _bravais_type("trigonal", "p_3", 143) == "hP"


def test_every_setting_has_one_of_the_14_bravais_types_and_types_do_not_depend_on_the_setting():
    by_number: dict[int, set[str]] = {}
    count = 0
    for number, hall_key, crystal_system in _settings():
        bravais = _bravais_type(crystal_system, hall_key, number)
        assert bravais in BRAVAIS_TYPES, (number, hall_key, bravais)
        by_number.setdefault(number, set()).add(bravais)
        count += 1
    assert count == 530
    assert all(len(types) == 1 for types in by_number.values()), {
        number: types for number, types in by_number.items() if len(types) != 1
    }
    assert {next(iter(types)) for types in by_number.values()} == BRAVAIS_TYPES
