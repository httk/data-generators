"""Regenerate point-group tables in a process isolated from cctbx imports."""

import subprocess
import sys
from fractions import Fraction

import pytest

from data_generators.json_io import load_json


@pytest.fixture(scope="module")
def pointgroups(tmp_path_factory):
    output = tmp_path_factory.mktemp("pointgroups") / 'pointgroups.json.gz'
    subprocess.run(
        [sys.executable, '-m', 'data_generators.generate_point_group_basics', '--output', str(output)],
        check=True,
        capture_output=True,
    )
    return load_json(output)


def test_sixfold_harmonic_labels(pointgroups):
    data = pointgroups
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


def test_improper_class_labels_reproduce_the_matrix(pointgroups):
    import math
    import re

    import numpy as np

    for hm in ('-4', '-3', '-6'):
        group = pointgroups[hm]
        basis = np.eye(3) if hm == '-4' else np.array([[1, -0.5, 0], [0, math.sqrt(3) / 2, 0], [0, 0, 1]])
        for cls in group['conjugacy_classes']:
            label = cls['label']['ascii']
            match = re.fullmatch(r'S(\d+)(?:\^(\d+))?', label)
            if match is None:
                continue
            n = int(match[1])
            power = int(match[2] or 1)
            angle = 2 * math.pi / n
            generator = np.array(
                [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, -1]]
            )
            raw = group['symops'][cls['representative']]['affine_transformation']['matrix']
            actual = basis @ np.array([[float(Fraction(v)) for v in row] for row in raw]) @ np.linalg.inv(basis)
            assert np.allclose(actual, np.linalg.matrix_power(generator, power)), (hm, label)
