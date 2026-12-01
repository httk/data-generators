"""Entry points initialize worker state and preserve supported file layouts."""

import multiprocessing as mp

from data_generators import generate_baernighausen_hall as hall
from data_generators.cctbx_to_orbits_affine import wyckoff_for_space_group


def test_spawn_hall_worker_uses_supplied_data():
    data = {'-p_1': {'it_number': 2}, 'p_1': {'it_number': 1}}
    args = (data, {'-p_1': 2, 'p_1': 1}, {2: ['-p_1']}, {1: ['p_1']}, {2: [1]}, {(2, 1): {2: 1}})
    with mp.get_context('spawn').Pool(1, initializer=hall._worker_init, initargs=args) as pool:
        result = pool.apply(hall._process_from_ita, (2,))
    assert result[0] == 2
    rows = result[1][0][1]['p_1']
    assert len(rows) == 1 and rows[0]['index'] == 2 and rows[0]['conjugacy_class'] == 1
    assert rows[0]['subgroup_type'] == 't'


def test_legacy_orbits_still_generate():
    for number in (1, 98, 224):
        data = wyckoff_for_space_group(number)
        for letter, wp in data.items():
            if isinstance(wp, dict):
                assert len(wp['affine']) == wp['multiplicity'], (number, letter)
    assert wyckoff_for_space_group(98)['e']['first_orbit'] == '-x,x,0'
