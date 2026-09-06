"""Regenerate point-group tables in a process isolated from cctbx imports."""

import subprocess
import sys
from fractions import Fraction

from data_generators.json_io import load_json


def test_sixfold_harmonic_labels(tmp_path):
    output = tmp_path / 'pointgroups.json.gz'
    subprocess.run(
        [sys.executable, '-m', 'data_generators.generate_point_group_basics', '--output', str(output)],
        check=True,
        capture_output=True,
    )
    data = load_json(output)
    for hm in ('6', '6/m', '622', '6mm', '6/mmm'):
        group = data[hm]
        ci = next(i for i, cl in enumerate(group['conjugacy_classes']) if cl['op_type'] == 6)
        for table in ('character_table_real', 'character_table_complex'):
            for irrep in group[table]:
                if irrep['label'].startswith(('E1', 'E2')):
                    character = irrep['characters'][ci]
                    if isinstance(character, dict):
                        character = character['re']
                    expected = Fraction(irrep['dimension'], 2) * (1 if irrep['label'].startswith('E1') else -1)
                    assert Fraction(character) == expected, (hm, table, irrep['label'])
