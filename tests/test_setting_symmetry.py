"""Site symmetry and Bravais class must survive H/R changes of basis."""

from cctbx import sgtbx

from data_generators.generate_basics_hall import (
    R_TRIGONAL,
    _bravais_type,
    _get_site_symmetry,
    oriented_sitesym,
)


def test_rhombohedral_settings():
    for number in sorted(R_TRIGONAL):
        symbols = []
        for axes in ('H', 'R'):
            info = sgtbx.space_group_info(f'{number}:{axes}')
            assert _bravais_type('trigonal', info.type().hall_symbol(), number) == 'hR'
            wt = info.wyckoff_table()
            symbols.append(
                {
                    wt.position(i).letter(): oriented_sitesym(number, wt.position(i), info.group())
                    for i in range(wt.size())
                }
            )
        assert symbols[0] == symbols[1]
        assert symbols[1]['a'] != '1'


def test_site_stabilizers_in_all_tabulated_settings():
    for symbol in sgtbx.space_group_symbol_iterator():
        info = sgtbx.space_group_info(symbol='Hall: ' + symbol.hall())
        wt = info.wyckoff_table()
        for i in range(wt.size()):
            wp = wt.position(i)
            symmetry = _get_site_symmetry(info.type().number(), wp, info.group())
            assert symmetry.n_matrices() * wp.multiplicity() == info.group().order_z()
