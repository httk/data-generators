"""Conventional setting transforms and setting-consistent Wyckoff letters."""

from fractions import Fraction

from cctbx import sgtbx

import pytest

from data_generators.generate_basics_hall import (
    IT_COORDINATE_SYSTEM_CODES,
    _it_coordinate_system_code,
    _rename_universal_hm,
    build_hall_entries,
    wyckoff_for_hall,
)
from data_generators.hall_to_it_std_transform import (
    build_alias_setting_transforms,
    build_hall_to_it_std_transform,
    build_hm_entry_to_it_std_transform,
)
from data_generators.setting_conventions import (
    conventional_cb_op_matrices,
    conventional_setting_transform,
    setting_codes,
    wyckoff_letter_map,
)


def _hall_key(symbol):
    return symbol.hall().strip().replace(' ', '_').lower()


def _orbit_xyz(wyckoff, letter):
    return {item['xyz'] for item in wyckoff[letter]['orbit']}


def _reference_hall_keys():
    keys = {}
    for symbol in sgtbx.space_group_symbol_iterator():
        if sgtbx.space_group_info(symbol='Hall: ' + symbol.hall()).is_reference_setting():
            keys[str(symbol.number())] = _hall_key(symbol)
    assert len(keys) == 230
    return keys


def _wyckoff(hall_key, setting_code=None):
    sgi = sgtbx.space_group_info(symbol='Hall: ' + hall_key.replace('_', ' '))
    return wyckoff_for_hall(hall_key, sgi, setting_code)


def test_every_tabulated_label_has_a_valid_transform_and_bijective_letter_map():
    conventions = {}
    for symbol in sgtbx.space_group_symbol_iterator():
        hall = symbol.hall()
        for code in setting_codes(hall):
            # Both calls verify their result and raise otherwise: the transform must conjugate the reference group
            # onto this setting, and the letter map must be a multiplicity-preserving bijection.
            transform = conventional_setting_transform(hall, code)
            letters = wyckoff_letter_map(hall, code)
            assert sorted(letters) == sorted(letters.values())
            conventions[transform.convention] = conventions.get(transform.convention, 0) + 1
            if transform.convention == 'identity':
                # cctbx's own table has i and j exchanged for No. 224 relative to ITA.
                expected_changes = {'i': 'j', 'j': 'i'} if transform.it_number == 224 else {}
                assert {a: b for a, b in letters.items() if a != b} == expected_changes
                assert transform.vector == (0, 0, 0)
    assert set(conventions) == {
        'identity',
        'ita_axis_permutation',
        'ita_origin_shift',
        'ita_origin_shift_and_axis_permutation',
        'cctbx',
    }


def test_orthorhombic_axis_settings_are_pure_permutations():
    transform = conventional_setting_transform('-I 2a 2a')  # 74:ba-c, Immb
    assert transform.convention == 'ita_axis_permutation'
    assert [list(map(int, row)) for row in transform.matrix] == [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    assert transform.vector == (0, 0, 0)
    # cctbx relates this setting to Imma by an origin shift instead, which exchanges letters.
    letters = wyckoff_letter_map('-I 2a 2a')
    assert letters['a'] == 'd' and letters['d'] == 'a'


def test_letters_follow_ita_in_origin_choice_1_and_axis_settings():
    # I4_1/amd origin choice 1 (anatase, zircon): 4a at the origin, 4b at 0,0,1/2.
    wyckoff = _wyckoff('i_4bw_2bw_-1bw')
    assert '0,0,0' in _orbit_xyz(wyckoff, 'a')
    assert '0,0,1/2' in _orbit_xyz(wyckoff, 'b')
    # P4_2/nmc origin choice 1 (tetragonal ZrO2): 2a at the origin.
    assert '0,0,0' in _orbit_xyz(_wyckoff('p_4n_2n_-1n'), 'a')
    # Pn-3m origin choice 1 (Cu2O): 2a at the origin, 4b at 1/4,1/4,1/4.
    wyckoff = _wyckoff('p_4n_2_3_-1n')
    assert '0,0,0' in _orbit_xyz(wyckoff, 'a')
    assert '1/4,1/4,1/4' in _orbit_xyz(wyckoff, 'b')
    # Pn-3 origin choice 1: 4b at 1/4,1/4,1/4, 4c at 3/4,3/4,3/4.
    wyckoff = _wyckoff('p_2_2_3_-1n')
    assert '1/4,1/4,1/4' in _orbit_xyz(wyckoff, 'b')
    assert '3/4,3/4,3/4' in _orbit_xyz(wyckoff, 'c')
    # Fd-3m origin choice 1 (diamond): 8a at the origin.
    assert '0,0,0' in _orbit_xyz(_wyckoff('f_4d_2_3_-1d'), 'a')
    # Immb (74:ba-c): 4a is the image of Imma 4a (0,0,0), not a quarter-shifted site.
    assert '0,0,0' in _orbit_xyz(_wyckoff('-i_2a_2a'), 'a')


def _exact_orbit_points(wyckoff_entry, parameters):
    points = set()
    for item in wyckoff_entry['orbit']:
        matrix = [[Fraction(v) for v in row] for row in item['matrix']]
        vector = [Fraction(v) for v in item['vector']]
        points.add(tuple((sum(matrix[i][j] * parameters[j] for j in range(3)) + vector[i]) % 1 for i in range(3)))
    return points


@pytest.mark.parametrize(
    'hall_key',
    ['p_4n_2_3_-1n', 'i_4bw_2bw_-1bw', '-i_2a_2a', '-c_2a_2a', '-a_2ab_2b', 'c_2_2_-1ac', 'p_2_2_-1n', '-i_2ya'],
)
def test_letters_are_invariant_under_the_published_setting_transform(hall_key):
    """Mapping a position to the reference setting with the published transform keeps its letter."""
    transform = conventional_setting_transform(hall_key)
    to_reference, shift_to_reference, _to_hall, _shift = conventional_cb_op_matrices(hall_key)
    reference = _wyckoff(_reference_hall_keys()[str(transform.it_number)])
    setting = _wyckoff(hall_key)
    parameters = [Fraction(1234567, 10**7), Fraction(2345678, 10**7), Fraction(3456789, 10**7)]
    for letter, entry in setting.items():
        images = {
            tuple((sum(to_reference[i][j] * point[j] for j in range(3)) + shift_to_reference[i]) % 1 for i in range(3))
            for point in _exact_orbit_points(entry, parameters)
        }
        # The image of the orbit is a subset of one reference orbit (the cells can differ in volume); orbits of
        # different positions with generic parameters are disjoint, so one common point identifies the position.
        matches = []
        for reference_letter, reference_entry in reference.items():
            if sum(reference_entry['hasfreedom']) != sum(entry['hasfreedom']):
                continue
            if _shares_a_point(images, reference_entry):
                matches.append(reference_letter)
        assert matches == [letter], (hall_key, letter, matches)


def _shares_a_point(images, reference_entry):
    """True if some image point lies on some member of the reference orbit (exact, modulo the lattice)."""
    for item in reference_entry['orbit']:
        matrix = [[Fraction(v) for v in row] for row in item['matrix']]
        vector = [Fraction(v) for v in item['vector']]
        free = [j for j in range(3) if any(matrix[i][j] != 0 for i in range(3))]
        for point in images:
            residual = [point[i] - vector[i] for i in range(3)]
            if _solvable_modulo_lattice(matrix, residual, free):
                return True
    return False


def _solvable_modulo_lattice(matrix, residual, free):
    """Is ``matrix @ t == residual (mod 1)`` solvable?  Sufficient for the simple forms used by Wyckoff orbits."""
    if not free:
        return all(v.denominator == 1 for v in residual)
    # Solve with the rows that carry a single free parameter with coefficient +-1, then verify the rest.
    solution = {}
    for i in range(3):
        nonzero = [j for j in free if matrix[i][j] != 0]
        if len(nonzero) == 1 and abs(matrix[i][nonzero[0]]) == 1 and nonzero[0] not in solution:
            solution[nonzero[0]] = residual[i] / matrix[i][nonzero[0]]
    if set(solution) != set(free):
        return False
    return all((sum(matrix[i][j] * solution[j] for j in free) - residual[i]).denominator == 1 for i in range(3))


def test_sg68_alias_labels_have_their_own_letters_and_transform():
    # 68:1 (C c c a :1) and 68:1ba-c (C c c b :1) share a Hall symbol but not all Wyckoff letters.
    assert setting_codes('C 2 2 -1ac') == ('1', '1ba-c')
    primary = wyckoff_letter_map('C 2 2 -1ac')
    alias = wyckoff_letter_map('C 2 2 -1ac', '1ba-c')
    relabel = {primary[key]: alias[key] for key in primary}
    assert {a: b for a, b in relabel.items() if a != b} == {'c': 'd', 'd': 'c', 'e': 'f', 'f': 'e'}
    assert conventional_setting_transform('C 2 2 -1ac').convention == 'ita_origin_shift'
    assert conventional_setting_transform('C 2 2 -1ac', '1ba-c').convention == 'ita_origin_shift_and_axis_permutation'
    with pytest.raises(ValueError):
        conventional_setting_transform('C 2 2 -1ac', '2')


def test_published_setting_transform_tables():
    basics = {}
    for n_c, hm, hall_key, aliases, labels in build_hall_entries():
        number = int(n_c.split(':')[0])
        basics[hall_key] = {'it_number': number, 'setting_it_nc': n_c, 'hm_entry': hm}
        if aliases:
            basics[hall_key]['setting_it_nc_aliases'] = aliases
            basics[hall_key]['hm_entry_aliases'] = labels[1:]
    std_to_hall = _reference_hall_keys()
    table = build_hall_to_it_std_transform(basics, std_to_hall)
    assert len(table) == 527
    assert table['-i_2a_2a']['transform_convention'] == 'ita_axis_permutation'
    assert table['-i_2a_2a']['affine_transformation']['vector'] == ['0', '0', '0']
    assert table['i_4bw_2bw_-1bw']['affine_transformation']['vector'] == ['0', '3/4', '1/8']
    for number, hall_key in std_to_hall.items():
        assert table[hall_key]['transform_convention'] == 'identity', number
    aliases = build_alias_setting_transforms(basics, std_to_hall)
    assert sorted(aliases) == ['a_2_2_-1ab', 'b_2_2_-1ab', 'c_2_2_-1ac']
    assert aliases['c_2_2_-1ac'][0]['setting_it_nc'] == '68:1ba-c'
    assert aliases['c_2_2_-1ac'][0]['affine_transformation'] != table['c_2_2_-1ac']['affine_transformation']
    by_label = build_hm_entry_to_it_std_transform(basics, std_to_hall)
    assert len(by_label) == 530
    for hall, primary in table.items():
        assert by_label[basics[hall]['hm_entry']] == primary
        for alias in aliases.get(hall, []):
            transform = by_label[alias['hm_entry']]
            assert transform['hall_entry'] == hall
            assert transform['transform_convention'] == alias['transform_convention']
            assert transform['affine_transformation'] == alias['affine_transformation']
            assert transform['affine_transformation'] != primary['affine_transformation']


def test_it_coordinate_system_codes():
    assert _it_coordinate_system_code('3:b', 'monoclinic') == 'b1'
    assert _it_coordinate_system_code('15:-c2', 'monoclinic') == '-c2'
    assert _it_coordinate_system_code('62', 'orthorhombic') == 'abc'
    assert _it_coordinate_system_code('62:cab', 'orthorhombic') == 'cab'
    assert _it_coordinate_system_code('68:1', 'orthorhombic') == '1abc'
    assert _it_coordinate_system_code('68:2ba-c', 'orthorhombic') == '2ba-c'
    assert _it_coordinate_system_code('141:1', 'tetragonal') == '1'
    assert _it_coordinate_system_code('166:R', 'trigonal') == 'r'
    assert _it_coordinate_system_code('221', 'cubic') == ''
    assert _it_coordinate_system_code('2', 'triclinic') == ''
    assert len(IT_COORDINATE_SYSTEM_CODES) == 40


def test_universal_symbols_use_e_glide_spelling_and_parse():
    assert _rename_universal_hm('A b a 2 (b,-a,c)') == 'A e a 2 (b,-a,c)'
    assert _rename_universal_hm('C c c a :2 (c,b,-a)') == 'C c c e :2 (c,b,-a)'
    assert _rename_universal_hm('C m c a') == 'C m c e'
    assert _rename_universal_hm('P n m a (c,a,b)') == 'P n m a (c,a,b)'
    assert _rename_universal_hm('R -3 m :H') == 'R -3 m :H'
    for symbol in sgtbx.space_group_symbol_iterator():
        info = sgtbx.space_group_info(symbol='Hall: ' + symbol.hall())
        renamed = _rename_universal_hm(info.type().universal_hermann_mauguin_symbol())
        assert sgtbx.space_group_info(symbol=renamed).group() == info.group(), renamed
        if symbol.number() in (39, 41, 64, 67, 68):
            assert 'e' in renamed.split('(')[0].split(':')[0].split()
