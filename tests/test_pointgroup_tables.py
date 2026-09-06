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


def test_projected_polynomials_span_the_declared_representations(pointgroups):
    import math

    import numpy as np

    def coefficients(polynomial, names):
        result = np.zeros(len(names))
        for term in polynomial.replace('-', '+-').split('+'):
            if not term:
                continue
            if '*' in term:
                scalar, name = term.split('*')
            else:
                scalar, name = ('-1', term[1:]) if term.startswith('-') else ('1', term)
            result[names.index(name)] += float(Fraction(scalar))
        return result

    def monomials(points):
        x, y, z = points.T
        return np.array([x * x, y * y, z * z, x * y, x * z, y * z]).T

    samples = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    evaluation = monomials(samples)
    for hm, group in pointgroups.items():
        axes = np.eye(3)
        if group['crystal_system'] in ('trigonal', 'hexagonal'):
            axes = np.array([[1, -0.5, 0], [0, math.sqrt(3) / 2, 0], [0, 0, 1]])
        rotations = [
            axes
            @ np.array([[float(Fraction(v)) for v in row] for row in op['affine_transformation']['matrix']])
            @ np.linalg.inv(axes)
            for op in group['symops']
        ]
        for kind, names in [
            ('linear', ['x', 'y', 'z']),
            ('rotation', ['Rx', 'Ry', 'Rz']),
            ('quadratic', ['x^2', 'y^2', 'z^2', 'xy', 'xz', 'yz']),
        ]:
            all_vectors = []
            for irrep in group['character_table_real']:
                polynomials = irrep.get('basis_' + kind, [])
                if not polynomials:
                    continue
                vectors = np.array([coefficients(poly, names) for poly in polynomials]).T
                count = vectors.shape[1]
                assert np.linalg.matrix_rank(vectors) == count
                all_vectors.extend(vectors.T)
                for ci, cls in enumerate(group['conjugacy_classes']):
                    R = rotations[cls['representative']]
                    if kind == 'quadratic':
                        transformed = np.linalg.solve(evaluation, monomials(samples @ R) @ vectors)
                    else:
                        transformed = R @ vectors
                        if kind == 'rotation':
                            transformed *= round(np.linalg.det(R))
                    restricted = np.linalg.lstsq(vectors, transformed, rcond=None)[0]
                    assert np.allclose(vectors @ restricted, transformed), (hm, irrep['label'], kind)
                    expected = count / irrep['dimension'] * float(Fraction(irrep['characters'][ci]))
                    assert abs(np.trace(restricted) - expected) < 1e-8, (hm, irrep['label'], kind)
            assert len(all_vectors) == np.linalg.matrix_rank(all_vectors) == len(names)
    table = {irrep['label']: irrep for irrep in pointgroups['4mm']['character_table_real']}
    assert table['A1']['basis_quadratic'] == ['x^2+y^2', 'z^2']
    assert table['B1']['basis_quadratic'] == ['x^2-y^2']


def test_complex_pair_order_is_stable_near_half_characters():
    # Isolate spgrep from the cctbx imports in the pytest process.
    code = """
from data_generators.generate_point_group_basics import _irrep_sort_key
import numpy as np
classes = [{'class_kind': 'C6', 'op_type': 6, 'op_axis': [0, 0, 1]}]
positive = _irrep_sort_key([complex(.5 - 1e-15, .866)], 1, 0, classes, [], np.eye(3))
negative = _irrep_sort_key([complex(.5 + 1e-15, -.866)], 1, 0, classes, [], np.eye(3))
assert positive < negative
"""
    subprocess.run([sys.executable, '-c', code], check=True, capture_output=True)
