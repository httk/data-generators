"""Regenerate point-group tables in a process isolated from cctbx imports.

The Mulliken and class labels are compared with tables written out by hand from
the textbook conventions (Cotton, Chemical Applications of Group Theory;
Altmann and Herzig, Point-Group Theory Tables), not with anything computed by
the generator.
"""

import cmath
import collections
import json
import math
import os
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

# cctbx must be loaded before numpy in any process that uses both (other test
# modules of this suite import cctbx), otherwise the interpreter segfaults.
from cctbx import sgtbx  # noqa: F401

import numpy as np
import pytest

from data_generators.json_io import load_json

_SRC = Path(__file__).resolve().parents[1] / 'src'
_HEX = np.array([[1, -0.5, 0], [0, math.sqrt(3) / 2, 0], [0, 0, 1]])


def _env():
    """Environment for generator subprocesses: pytest's ``pythonpath`` does not reach them."""
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(_SRC)] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    return env


def _run(args):
    return subprocess.run([sys.executable, *args], check=True, capture_output=True, text=True, env=_env())


@pytest.fixture(scope="module")
def pointgroups(tmp_path_factory):
    output = tmp_path_factory.mktemp("pointgroups") / 'pointgroups.json.gz'
    _run(['-m', 'data_generators.generate_point_group_basics', '--output', str(output)])
    return load_json(output)


def _cartesian_ops(group):
    axes = _HEX if group['crystal_system'] in ('trigonal', 'hexagonal') else np.eye(3)
    return [
        axes
        @ np.array([[float(Fraction(v)) for v in row] for row in op['affine_transformation']['matrix']])
        @ np.linalg.inv(axes)
        for op in group['symops']
    ]


def _rotation(axis, degrees):
    u = np.array(axis, dtype=float)
    u /= np.linalg.norm(u)
    k = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    theta = math.radians(degrees)
    return np.eye(3) + math.sin(theta) * k + (1 - math.cos(theta)) * (k @ k)


def _mirror(normal):
    u = np.array(normal, dtype=float)
    u /= np.linalg.norm(u)
    return np.eye(3) - 2 * np.outer(u, u)


def _class_labels(group):
    return [cls['label']['ascii'] for cls in group['conjugacy_classes']]


def _class_of_matrix(group, matrix):
    """ASCII label of the class containing the given Cartesian matrix."""
    ops = _cartesian_ops(group)
    for cls in group['conjugacy_classes']:
        if any(np.allclose(ops[m], matrix, atol=1e-9) for m in cls['members']):
            return cls['label']['ascii']
    return None


def _character(value):
    if isinstance(value, dict):

        def part(text):
            text = text.replace('sqrt(3)/2', repr(math.sqrt(3) / 2)).replace('sqrt(2)/2', repr(math.sqrt(2) / 2))
            return float(Fraction(text)) if 'e' not in text and '.' not in text else float(text)

        return complex(part(value['re']), part(value['im']))
    return complex(float(Fraction(str(value))))


# ---------------------------------------------------------------------------
# Hand-written reference data
# ---------------------------------------------------------------------------

# Class labels in table order, all 32 groups.
_CLASS_LABELS = {
    '1': ['E'],
    '-1': ['E', 'i'],
    '2': ['E', 'C2'],
    'm': ['E', 'sigma_h'],
    '2/m': ['E', 'C2', 'i', 'sigma_h'],
    '222': ['E', 'C2(z)', 'C2(y)', 'C2(x)'],
    'mm2': ['E', 'C2', 'sigma_v(xz)', "sigma_v'(yz)"],
    'mmm': ['E', 'C2(z)', 'C2(y)', 'C2(x)', 'i', 'sigma(xy)', 'sigma(xz)', 'sigma(yz)'],
    '4': ['E', 'C4', 'C2', 'C4^3'],
    '-4': ['E', 'C2', 'S4', 'S4^3'],
    '4/m': ['E', 'C4', 'C2', 'C4^3', 'i', 'S4', 'S4^3', 'sigma_h'],
    '422': ['E', '2C4', 'C2', "2C2'", "2C2''"],
    '4mm': ['E', '2C4', 'C2', '2sigma_v', '2sigma_d'],
    '-42m': ['E', 'C2', "2C2'", '2S4', '2sigma_d'],
    '4/mmm': ['E', '2C4', 'C2', "2C2'", "2C2''", 'i', '2S4', 'sigma_h', '2sigma_v', '2sigma_d'],
    '3': ['E', 'C3', 'C3^2'],
    '-3': ['E', 'C3', 'C3^2', 'i', 'S6', 'S6^5'],
    '32': ['E', '2C3', "3C2'"],
    '3m': ['E', '2C3', '3sigma_v'],
    '-3m': ['E', '2C3', "3C2'", 'i', '2S6', '3sigma_d'],
    '6': ['E', 'C6', 'C3', 'C2', 'C3^2', 'C6^5'],
    '-6': ['E', 'C3', 'C3^2', 'S3', 'S3^5', 'sigma_h'],
    '6/m': ['E', 'C6', 'C3', 'C2', 'C3^2', 'C6^5', 'i', 'S6', 'S3', 'S3^5', 'S6^5', 'sigma_h'],
    '622': ['E', '2C6', '2C3', 'C2', "3C2'", "3C2''"],
    '6mm': ['E', '2C6', '2C3', 'C2', '3sigma_v', '3sigma_d'],
    '-62m': ['E', '2C3', "3C2'", '2S3', 'sigma_h', '3sigma_v'],
    '6/mmm': ['E', '2C6', '2C3', 'C2', "3C2'", "3C2''", 'i', '2S6', '2S3', 'sigma_h', '3sigma_v', '3sigma_d'],
    '23': ['E', '4C3', '4C3^2', '3C2'],
    'm-3': ['E', '4C3', '4C3^2', '3C2', 'i', '4S6', '4S6^5', '3sigma_h'],
    '432': ['E', '6C4', '8C3', '3C2', "6C2'"],
    '-43m': ['E', '8C3', '3C2', '6S4', '6sigma_d'],
    'm-3m': ['E', '6C4', '8C3', '3C2', "6C2'", 'i', '8S6', '6S4', '3sigma_h', '6sigma_d'],
}

# Real character tables as (class labels, {Mulliken label: characters}).
_D4 = {
    'A1': [1, 1, 1, 1, 1],
    'A2': [1, 1, 1, -1, -1],
    'B1': [1, -1, 1, 1, -1],
    'B2': [1, -1, 1, -1, 1],
    'E': [2, 0, -2, 0, 0],
}
_D3 = {'A1': [1, 1, 1], 'A2': [1, 1, -1], 'E': [2, -1, 0]}
_D6 = {
    'A1': [1, 1, 1, 1, 1, 1],
    'A2': [1, 1, 1, 1, -1, -1],
    'B1': [1, -1, 1, -1, 1, -1],
    'B2': [1, -1, 1, -1, -1, 1],
    'E1': [2, 1, -1, -2, 0, 0],
    'E2': [2, -1, -1, 2, 0, 0],
}
_O = {
    'A1': [1, 1, 1, 1, 1],
    'A2': [1, 1, 1, -1, -1],
    'E': [2, -1, 2, 0, 0],
    'T1': [3, 0, -1, 1, -1],
    'T2': [3, 0, -1, -1, 1],
}
_TEXTBOOK = {
    '2': (['E', 'C2'], {'A': [1, 1], 'B': [1, -1]}),
    'm': (['E', 'sigma_h'], {"A'": [1, 1], "A''": [1, -1]}),
    '2/m': (
        ['E', 'C2', 'i', 'sigma_h'],
        {'Ag': [1, 1, 1, 1], 'Bg': [1, -1, 1, -1], 'Au': [1, 1, -1, -1], 'Bu': [1, -1, -1, 1]},
    ),
    '222': (
        ['E', 'C2(z)', 'C2(y)', 'C2(x)'],
        {'A': [1, 1, 1, 1], 'B1': [1, 1, -1, -1], 'B2': [1, -1, 1, -1], 'B3': [1, -1, -1, 1]},
    ),
    'mm2': (
        ['E', 'C2', 'sigma_v(xz)', "sigma_v'(yz)"],
        {'A1': [1, 1, 1, 1], 'A2': [1, 1, -1, -1], 'B1': [1, -1, 1, -1], 'B2': [1, -1, -1, 1]},
    ),
    '422': (['E', '2C4', 'C2', "2C2'", "2C2''"], _D4),
    '4mm': (['E', '2C4', 'C2', '2sigma_v', '2sigma_d'], _D4),
    '-42m': (['E', '2S4', 'C2', "2C2'", '2sigma_d'], _D4),
    '32': (['E', '2C3', "3C2'"], _D3),
    '3m': (['E', '2C3', '3sigma_v'], _D3),
    '622': (['E', '2C6', '2C3', 'C2', "3C2'", "3C2''"], _D6),
    '6mm': (['E', '2C6', '2C3', 'C2', '3sigma_v', '3sigma_d'], _D6),
    '-62m': (
        ['E', '2C3', "3C2'", 'sigma_h', '2S3', '3sigma_v'],
        {
            "A1'": [1, 1, 1, 1, 1, 1],
            "A2'": [1, 1, -1, 1, 1, -1],
            "E'": [2, -1, 0, 2, -1, 0],
            "A1''": [1, 1, 1, -1, -1, -1],
            "A2''": [1, 1, -1, -1, -1, 1],
            "E''": [2, -1, 0, -2, 1, 0],
        },
    ),
    '23': (['E', '4C3', '4C3^2', '3C2'], {'A': [1, 1, 1, 1], 'E': [2, -1, -1, 2], 'T': [3, 0, 0, -1]}),
    '432': (['E', '8C3', '3C2', '6C4', "6C2'"], _O),
    '-43m': (['E', '8C3', '3C2', '6S4', '6sigma_d'], _O),
}
# Direct products with the inversion: (rotation group, class C -> class of i*C).
_INVERSION_PRODUCTS = {
    'mmm': ('222', {'E': 'i', 'C2(z)': 'sigma(xy)', 'C2(y)': 'sigma(xz)', 'C2(x)': 'sigma(yz)'}),
    '4/mmm': ('422', {'E': 'i', '2C4': '2S4', 'C2': 'sigma_h', "2C2'": '2sigma_v', "2C2''": '2sigma_d'}),
    '-3m': ('32', {'E': 'i', '2C3': '2S6', "3C2'": '3sigma_d'}),
    '6/mmm': (
        '622',
        {'E': 'i', '2C6': '2S3', '2C3': '2S6', 'C2': 'sigma_h', "3C2'": '3sigma_d', "3C2''": '3sigma_v'},
    ),
    'm-3': ('23', {'E': 'i', '4C3': '4S6^5', '4C3^2': '4S6', '3C2': '3sigma_h'}),
    'm-3m': ('432', {'E': 'i', '8C3': '8S6', '3C2': '3sigma_h', '6C4': '6S4', "6C2'": '6sigma_d'}),
}
for _hm, (_base, _class_map) in _INVERSION_PRODUCTS.items():
    _base_classes, _base_rows = _TEXTBOOK[_base]
    _rows = {}
    for _parity, _sign in (('g', 1), ('u', -1)):
        for _label, _chars in _base_rows.items():
            _rows[_label + _parity] = list(_chars) + [_sign * c for c in _chars]
    _TEXTBOOK[_hm] = (_base_classes + [_class_map[c] for c in _base_classes], _rows)

# Cartesian operations (x along a, z along c) that must belong to the named class.
_CLASS_MEMBERS = {
    '422': {"2C2'": _rotation([1, 0, 0], 180), "2C2''": _rotation([1, 1, 0], 180)},
    '4mm': {'2sigma_v': _mirror([0, 1, 0]), '2sigma_d': _mirror([1, 1, 0])},
    '-42m': {"2C2'": _rotation([1, 0, 0], 180), '2sigma_d': _mirror([1, 1, 0])},
    '4/mmm': {"2C2'": _rotation([1, 0, 0], 180), '2sigma_v': _mirror([0, 1, 0]), '2sigma_d': _mirror([1, 1, 0])},
    '32': {"3C2'": _rotation([1, 0, 0], 180)},
    '3m': {'3sigma_v': _mirror([1, 0, 0])},
    '-3m': {"3C2'": _rotation([1, 0, 0], 180), '3sigma_d': _mirror([1, 0, 0])},
    '622': {"3C2'": _rotation([1, 0, 0], 180), "3C2''": _rotation([0, 1, 0], 180)},
    '6mm': {'3sigma_v': _mirror([0, 1, 0]), '3sigma_d': _mirror([1, 0, 0])},
    '-62m': {"3C2'": _rotation([1, 0, 0], 180), '3sigma_v': _mirror([0, 1, 0])},
    '6/mmm': {
        "3C2'": _rotation([1, 0, 0], 180),
        "3C2''": _rotation([0, 1, 0], 180),
        '3sigma_v': _mirror([0, 1, 0]),
        '3sigma_d': _mirror([1, 0, 0]),
    },
    '23': {'4C3': _rotation([1, 1, 1], 120), '4C3^2': _rotation([1, 1, 1], 240), '3C2': _rotation([0, 0, 1], 180)},
    'm-3': {
        '4C3': _rotation([1, 1, 1], 120),
        '4S6': _mirror([1, 1, 1]) @ _rotation([1, 1, 1], 60),
        '4S6^5': _mirror([1, 1, 1]) @ _rotation([1, 1, 1], 300),
        '3sigma_h': _mirror([0, 0, 1]),
    },
    '432': {'3C2': _rotation([0, 0, 1], 180), "6C2'": _rotation([1, 1, 0], 180)},
    '-43m': {'3C2': _rotation([0, 0, 1], 180), '6sigma_d': _mirror([1, 1, 0])},
    'm-3m': {
        '3C2': _rotation([0, 0, 1], 180),
        "6C2'": _rotation([1, 1, 0], 180),
        '3sigma_h': _mirror([0, 0, 1]),
        '6sigma_d': _mirror([1, 1, 0]),
    },
    'mm2': {'sigma_v(xz)': _mirror([0, 1, 0]), "sigma_v'(yz)": _mirror([1, 0, 0])},
    'mmm': {'C2(x)': _rotation([1, 0, 0], 180), 'sigma(xy)': _mirror([0, 0, 1]), 'sigma(yz)': _mirror([1, 0, 0])},
    '222': {'C2(z)': _rotation([0, 0, 1], 180), 'C2(y)': _rotation([0, 1, 0], 180)},
    'm': {'sigma_h': _mirror([0, 1, 0])},
    '2/m': {'C2': _rotation([0, 1, 0], 180), 'sigma_h': _mirror([0, 1, 0])},
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_class_labels_are_unique_and_textbook(pointgroups):
    assert set(pointgroups) == set(_CLASS_LABELS)
    for hm, group in pointgroups.items():
        labels = _class_labels(group)
        assert len(set(labels)) == len(labels), hm
        assert labels == _CLASS_LABELS[hm], hm
        for field in ('unicode', 'latex'):
            rendered = [cls['label'][field] for cls in group['conjugacy_classes']]
            assert len(set(rendered)) == len(rendered), (hm, field)
        for cls in group['conjugacy_classes']:
            assert cls['representative'] in cls['members']
            assert cls['size'] == len(cls['members'])
            size = re.match(r'\d*', cls['label']['ascii'])[0]
            assert int(size or 1) == cls['size'], (hm, cls['label']['ascii'])


def test_class_labels_name_the_right_operations(pointgroups):
    for hm, members in _CLASS_MEMBERS.items():
        for label, matrix in members.items():
            assert _class_of_matrix(pointgroups[hm], matrix) == label, (hm, label)


def test_mulliken_labels_match_textbook_tables(pointgroups):
    for hm, (classes, rows) in _TEXTBOOK.items():
        group = pointgroups[hm]
        labels = _class_labels(group)
        assert sorted(labels) == sorted(classes), hm
        column = [classes.index(label) for label in labels]
        real = {irrep['label']: irrep for irrep in group['character_table_real']}
        assert set(real) == set(rows), hm
        for label, characters in rows.items():
            expected = [characters[c] for c in column]
            assert [int(c) for c in real[label]['characters']] == expected, (hm, label)
            assert real[label]['dimension'] == characters[0]
        for irrep in group['character_table_complex']:
            if '_' in irrep['label']:
                continue
            got = [_character(c) for c in irrep['characters']]
            expected = [rows[irrep['label']][c] for c in column]
            assert np.allclose(got, expected), (hm, irrep['label'])


def test_textbook_basis_functions(pointgroups):
    def basis(hm, label):
        irrep = next(i for i in pointgroups[hm]['character_table_real'] if i['label'] == label)
        return {k[6:]: v for k, v in irrep.items() if k.startswith('basis_')}

    # D2d: A2 carries Rz, B1 carries x^2-y^2, B2 carries z and xy.
    assert basis('-42m', 'A2') == {'rotation': ['Rz']}
    assert basis('-42m', 'B1') == {'quadratic': ['x^2-y^2']}
    assert basis('-42m', 'B2') == {'linear': ['z'], 'quadratic': ['xy']}
    # D3h: z belongs to A2'', Rz to A2'.
    assert basis('-62m', "A2''") == {'linear': ['z']}
    assert basis('-62m', "A2'") == {'rotation': ['Rz']}
    assert basis('-62m', "A1''") == {}
    # C2v: B1 carries x, B2 carries y.
    assert basis('mm2', 'B1')['linear'] == ['x']
    assert basis('mm2', 'B2')['linear'] == ['y']
    # D2 and D2h: B1, B2, B3 carry z, y, x.
    for hm, suffix in (('222', ''), ('mmm', 'u')):
        for label, variable in (('B1', 'z'), ('B2', 'y'), ('B3', 'x')):
            assert basis(hm, label + suffix)['linear'] == [variable]
    # D3, C3v, D3d, D6, C6v, D4, C4v: z and Rz.
    for hm, z_label, rz_label in (
        ('32', 'A2', 'A2'),
        ('3m', 'A1', 'A2'),
        ('-3m', 'A2u', 'A2g'),
        ('622', 'A2', 'A2'),
        ('6mm', 'A1', 'A2'),
        ('6/mmm', 'A2u', 'A2g'),
        ('422', 'A2', 'A2'),
        ('4mm', 'A1', 'A2'),
        ('4/mmm', 'A2u', 'A2g'),
    ):
        assert basis(hm, z_label)['linear'] == ['z'], hm
        assert basis(hm, rz_label)['rotation'] == ['Rz'], hm
    # O, Td, Oh: the vector is T1 (T2 in Td), the axial vector T1.
    assert basis('432', 'T1')['linear'] == ['x', 'y', 'z']
    assert basis('-43m', 'T2')['linear'] == ['x', 'y', 'z']
    assert basis('-43m', 'T1')['rotation'] == ['Rx', 'Ry', 'Rz']
    assert basis('m-3m', 'T1u')['linear'] == ['x', 'y', 'z']
    assert basis('m-3m', 'T2g')['quadratic'] == ['xy', 'xz', 'yz']


def test_cyclic_tables_and_complex_pair_convention(pointgroups):
    """chi(C_n^k) = exp(-2 pi i m k / n) for the ``_a`` row; ``_b`` is its conjugate."""
    z = [0, 0, 1]
    # (group, generator, order of the generator, {label: (m, character of the second factor)})
    cases = {
        '3': (_rotation(z, 120), 3, {'A': 0, 'E_a': 1, 'E_b': -1}),
        '4': (_rotation(z, 90), 4, {'A': 0, 'B': 2, 'E_a': 1, 'E_b': -1}),
        '6': (_rotation(z, 60), 6, {'A': 0, 'B': 3, 'E1_a': 1, 'E1_b': -1, 'E2_a': 2, 'E2_b': -2}),
        # S4 = sigma_h C4: (x + i y) is multiplied by exp(-i pi/2), z by -1.
        '-4': (_mirror(z) @ _rotation(z, 90), 4, {'A': 0, 'B': 2, 'E_a': 1, 'E_b': -1}),
    }
    for hm, (generator, n, rows) in cases.items():
        group = pointgroups[hm]
        ops = _cartesian_ops(group)
        class_of = {m: ci for ci, cls in enumerate(group['conjugacy_classes']) for m in cls['members']}
        table = {irrep['label']: irrep for irrep in group['character_table_complex']}
        assert set(table) == set(rows), hm
        for label, m in rows.items():
            for k in range(n):
                power = np.linalg.matrix_power(generator, k)
                index = next(i for i, op in enumerate(ops) if np.allclose(op, power, atol=1e-9))
                got = _character(table[label]['characters'][class_of[index]])
                assert abs(got - cmath.exp(-2j * math.pi * m * k / n)) < 1e-9, (hm, label, k)
    # Direct products with i or sigma_h: g/u and '/'' multiply the cyclic rows.
    products = {
        '-3': ('3', -np.eye(3), {'g': 1, 'u': -1}, False),
        '4/m': ('4', -np.eye(3), {'g': 1, 'u': -1}, False),
        '6/m': ('6', -np.eye(3), {'g': 1, 'u': -1}, False),
        '-6': ('3', _mirror(z), {"'": 1, "''": -1}, True),
    }
    for hm, (base, extra, parities, before_marker) in products.items():
        generator, n, rows = cases[base]
        group = pointgroups[hm]
        ops = _cartesian_ops(group)
        class_of = {m: ci for ci, cls in enumerate(group['conjugacy_classes']) for m in cls['members']}
        table = {irrep['label']: irrep for irrep in group['character_table_complex']}
        expected_labels = set()
        for label, m in rows.items():
            for suffix, sign in parities.items():
                if before_marker and '_' in label:
                    full = label.replace('_', suffix + '_')
                else:
                    full = label + suffix
                expected_labels.add(full)
                for k in range(n):
                    for factor, matrix in ((1, np.eye(3)), (sign, extra)):
                        target = np.linalg.matrix_power(generator, k) @ matrix
                        index = next(i for i, op in enumerate(ops) if np.allclose(op, target, atol=1e-9))
                        got = _character(table[full]['characters'][class_of[index]])
                        assert abs(got - factor * cmath.exp(-2j * math.pi * m * k / n)) < 1e-9, (hm, full, k)
        assert set(table) == expected_labels, hm
    # T and Th: E_a has exp(-2 pi i/3) on the counter-clockwise threefold rotation about [111].
    for hm in ('23', 'm-3'):
        group = pointgroups[hm]
        ci = _class_labels(group).index('4C3')
        assert _class_of_matrix(group, _rotation([1, 1, 1], 120)) == '4C3'
        for irrep in group['character_table_complex']:
            if '_a' in irrep['label'] or '_b' in irrep['label']:
                sign = -1 if '_a' in irrep['label'] else 1
                expected = cmath.exp(sign * 2j * math.pi / 3)
                assert abs(_character(irrep['characters'][ci]) - expected) < 1e-9, (hm, irrep['label'])


def test_pair_members_have_distinct_markup(pointgroups):
    """``_a`` is rendered as a left superscript 1 and ``_b`` as 2; rows never share markup."""
    pair_members = 0
    for hm, group in pointgroups.items():
        for table in ('character_table_complex', 'character_table_real'):
            for field in ('latex', 'unicode'):
                rendered = [irrep['label_markup'][field] for irrep in group[table]]
                assert len(set(rendered)) == len(rendered), (hm, table, field)
        real = {irrep['label']: irrep['label_markup'] for irrep in group['character_table_real']}
        for irrep in group['character_table_complex']:
            label, markup = irrep['label'], irrep['label_markup']
            marker = re.search(r'_([ab])', label)
            if marker is None:
                assert markup['unicode'][0] not in '¹²' and not markup['latex'].startswith('{}^'), (hm, label)
                assert markup == real[label], (hm, label)
                continue
            pair_members += 1
            index = {'a': '1', 'b': '2'}[marker.group(1)]
            latex_prefix = f'{{}}^{{{index}}}'
            unicode_prefix = {'1': '¹', '2': '²'}[index]
            assert markup['latex'].startswith(latex_prefix + 'E'), (hm, label)
            assert markup['unicode'].startswith(unicode_prefix + 'E'), (hm, label)
            # Without the superscript the markup is that of the merged real row.
            merged = real[label.replace(marker.group(0), '')]
            assert markup['latex'][len(latex_prefix) :] == merged['latex'], (hm, label)
            assert markup['unicode'][len(unicode_prefix) :] == merged['unicode'], (hm, label)
    assert pair_members == 36
    table = {irrep['label']: irrep['label_markup'] for irrep in pointgroups['6/m']['character_table_complex']}
    assert table['E1_ag'] == {'latex': '{}^{1}E_{1g}', 'unicode': '¹E₁g'}
    assert table['E2_bu'] == {'latex': '{}^{2}E_{2u}', 'unicode': '²E₂u'}
    table = {irrep['label']: irrep['label_markup'] for irrep in pointgroups['-6']['character_table_complex']}
    assert table["E''_a"] == {'latex': '{}^{1}E^{\\prime\\prime}', 'unicode': "¹E''"}


def test_class_label_unicode_uses_the_subscript_glyphs(pointgroups):
    """sigma_h/v/d are subscripted with the shared glyph table; d uses its fallback glyph."""
    glyph = {'h': '\u2095', 'v': '\u1d65', 'd': '\u2094'}
    seen: collections.Counter = collections.Counter()
    for hm, group in pointgroups.items():
        for cls in group['conjugacy_classes']:
            ascii_label, unicode_label = cls['label']['ascii'], cls['label']['unicode']
            mirror = re.fullmatch(r"(\d*)sigma_([hvd])('?)(\([a-z]+\))?", ascii_label)
            if mirror is None:
                assert not set(unicode_label) & set(glyph.values()), (hm, ascii_label)
                continue
            size, letter, prime, plane = mirror.groups()
            assert unicode_label == f"{size}\u03c3{glyph[letter]}{prime}{plane or ''}", (hm, ascii_label)
            assert cls['label']['latex'] == f"{size}\\sigma_{{{letter}}}{prime}{plane or ''}", (hm, ascii_label)
            seen[letter] += 1
    assert seen == {'h': 10, 'v': 8, 'd': 8}
    labels = {cls['label']['ascii']: cls['label']['unicode'] for cls in pointgroups['mm2']['conjugacy_classes']}
    assert labels["sigma_v'(yz)"] == "\u03c3\u1d65'(yz)"


def test_parity_letters_and_schoenflies_rendering_are_stable(pointgroups):
    """g/u stay plain letters (there is no subscript g); the Schoenflies rendering is unchanged."""
    for hm, group in pointgroups.items():
        for table in ('character_table_complex', 'character_table_real'):
            for irrep in group[table]:
                parity = re.search(r'[gu]$', irrep['label'])
                rendered = irrep['label_markup']['unicode']
                assert '\u1d64' not in rendered, (hm, irrep['label'])  # subscript u
                if parity:
                    assert rendered.endswith(parity.group(0)), (hm, irrep['label'])
    table = {irrep['label']: irrep['label_markup']['unicode'] for irrep in pointgroups['6/mmm']['character_table_real']}
    assert table['A1g'] == 'A\u2081g' and table['E2u'] == 'E\u2082u'
    schoenflies = {hm: group['schoenflies_markup']['unicode'] for hm, group in pointgroups.items()}
    assert schoenflies['-42m'] == 'D\u2082\u2094'
    assert schoenflies['-3m'] == 'D\u2083\u2094'
    assert schoenflies['-43m'] == 'T\u2094'
    assert schoenflies['mm2'] == 'C\u2082\u1d65'
    assert schoenflies['6/mmm'] == 'D\u2086\u2095'
    assert schoenflies['-1'] == 'C\u1d62'
    assert schoenflies['m'] == 'C\u209b'


def test_axis_class_labels_reproduce_the_matrices(pointgroups):
    """C_n^k and S_n^k labels, with or without a class-size prefix, name powers of the counter-clockwise generator.

    A one-member class is the power itself; a two-member class (``2C3``, ``2S4``, ...) is the power and its inverse.
    """
    checked = collections.Counter()
    for hm, group in pointgroups.items():
        if group['crystal_system'] not in ('tetragonal', 'trigonal', 'hexagonal'):
            continue
        ops = _cartesian_ops(group)
        for cls in group['conjugacy_classes']:
            match = re.fullmatch(r'(\d*)([CS])(\d+)(?:\^(\d+))?', cls['label']['ascii'])
            if match is None:
                continue
            count = int(match[1] or 1)
            n = int(match[3])
            power = int(match[4] or 1)
            generator = _rotation([0, 0, 1], 360 / n)
            if match[2] == 'S':
                generator = _mirror([0, 0, 1]) @ generator
            expected = [np.linalg.matrix_power(generator, power)]
            if count == 2:
                expected.append(np.linalg.inv(expected[0]))
            assert count in (1, 2) and len(cls['members']) == count, (hm, cls['label'])
            if count == 1:
                assert np.allclose(ops[cls['representative']], expected[0]), (hm, cls['label'])
            for matrix in expected:
                assert sum(np.allclose(ops[member], matrix) for member in cls['members']) == 1, (hm, cls['label'])
            checked[count] += 1
    assert checked[1] >= 40 and checked[2] >= 15, checked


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


def test_stored_orientations_nest(pointgroups):
    """The matrices follow the orientation named by the symbol and are mutually consistent."""

    def matrices(hm):
        return {
            tuple(int(v) for row in op['affine_transformation']['matrix'] for v in row)
            for op in pointgroups[hm]['symops']
        }

    chains = [
        ('3', '32'),
        ('3', '3m'),
        ('3', '-3'),
        ('-3', '-3m'),
        ('32', '-3m'),
        ('3m', '-3m'),
        ('-3m', '6/mmm'),
        ('32', '622'),
        ('32', '-62m'),
        ('3m', '6mm'),
        ('-6', '-62m'),
        ('-62m', '6/mmm'),
        ('6', '622'),
        ('6', '6mm'),
        ('622', '6/mmm'),
        ('6mm', '6/mmm'),
        ('6/m', '6/mmm'),
        ('4', '422'),
        ('4', '4mm'),
        ('-4', '-42m'),
        ('422', '4/mmm'),
        ('4mm', '4/mmm'),
        ('-42m', '4/mmm'),
        ('4/m', '4/mmm'),
        ('222', 'mmm'),
        ('mm2', 'mmm'),
        ('222', '-42m'),
        ('222', '23'),
        ('23', 'm-3'),
        ('23', '432'),
        ('23', '-43m'),
        ('-42m', '-43m'),
        ('m-3', 'm-3m'),
        ('432', 'm-3m'),
        ('-43m', 'm-3m'),
        ('4/mmm', 'm-3m'),
    ]
    chains += [
        ('2', '222'),
        ('2', '2/m'),
        ('m', '2/m'),
        ('m', 'mm2'),
        ('2/m', 'mmm'),
        ('mm2', '4mm'),
        ('222', '422'),
        ('mmm', '4/mmm'),
        ('mmm', 'm-3'),
        ('4', '4/m'),
        ('-4', '4/m'),
        ('-4', '-43m'),
        ('422', '432'),
        ('3', '6'),
        ('3', '-6'),
        ('-3', '6/m'),
        ('-6', '6/m'),
    ]
    for small, large in chains:
        assert matrices(small) < matrices(large), (small, large)
    # Subgroup types whose stored orientation is, by the conventions above, not the one
    # contained in the stored supergroup.
    not_nested = [
        # 3m is stored as 3m1 (mirror normals along a) so that 3m < -3m and 3m < 6mm hold;
        # -62m has its mirrors through a and contains 31m instead.
        ('3m', '-62m'),
        # The mm2 subgroups of -42m and -43m have diagonal mirrors; mm2 is stored with axial ones.
        ('mm2', '-42m'),
        ('mm2', '-43m'),
        # Monoclinic groups have unique axis b; the twofold axis of mm2 and of 4 is along c.
        ('2', 'mm2'),
        ('2', '4'),
    ]
    for small, large in not_nested:
        assert not matrices(small) <= matrices(large), (small, large)
    # The symbol's secondary direction is the a axis: 321, 3m1, -3m1, -62m, -42m.
    for hm in ('32', '-3m', '-62m', '-42m'):
        assert _class_of_matrix(pointgroups[hm], _rotation([1, 0, 0], 180)) is not None, hm
    assert _class_of_matrix(pointgroups['3m'], _mirror([1, 0, 0])) is not None


def test_sigma_v_contains_the_a_axis_in_the_sixfold_groups(pointgroups):
    """``6mm`` and ``6/mmm``: sigma_v planes contain the a axis, sigma_d planes bisect them.

    This pins B1/B2 of ``6mm``: B1 is the row that is symmetric under sigma_v,
    i.e. the row of x(x^2 - 3y^2) with x along a.
    """
    for hm in ('6mm', '6/mmm'):
        group = pointgroups[hm]
        ops = [
            np.array([[int(v) for v in row] for row in op['affine_transformation']['matrix']]) for op in group['symops']
        ]
        families = {}
        for cls in group['conjugacy_classes']:
            label = cls['label']['ascii']
            if label not in ('3sigma_v', '3sigma_d'):
                continue
            members = [ops[m] for m in cls['members']]
            # Vertical mirrors: improper, of order two, leaving the lattice vector c fixed.
            for matrix in members:
                assert round(np.linalg.det(matrix)) == -1 and (matrix @ matrix == np.eye(3)).all()
                assert (matrix @ [0, 0, 1] == [0, 0, 1]).all()
            # In crystallographic coordinates a plane contains the a axis iff it fixes (1, 0, 0).
            families[label] = any((matrix @ [1, 0, 0] == [1, 0, 0]).all() for matrix in members)
        assert families == {'3sigma_v': True, '3sigma_d': False}, hm

    def character_of(group, label, matrix):
        row = next(irrep for irrep in group['character_table_real'] if irrep['label'] == label)
        cartesian = _cartesian_ops(group)
        index = next(i for i, op in enumerate(cartesian) if np.allclose(op, matrix, atol=1e-9))
        ci = next(i for i, cls in enumerate(group['conjugacy_classes']) if index in cls['members'])
        return int(row['characters'][ci])

    def cubic_x(point):  # x(x^2 - 3y^2) = r^3 cos(3 phi), x along a
        return point[0] * (point[0] ** 2 - 3 * point[1] ** 2)

    def cubic_y(point):  # y(3x^2 - y^2) = r^3 sin(3 phi)
        return point[1] * (3 * point[0] ** 2 - point[1] ** 2)

    probe = np.array([0.37, 0.61, 0.83])
    for hm, rows in (('6mm', {'B1': cubic_x, 'B2': cubic_y}), ('6/mmm', {'B1u': cubic_x, 'B2u': cubic_y})):
        group = pointgroups[hm]
        for label, function in rows.items():
            for matrix in _cartesian_ops(group):
                # (O_R f)(r) = f(R^-1 r)
                ratio = function(np.linalg.inv(matrix) @ probe) / function(probe)
                assert abs(ratio - character_of(group, label, matrix)) < 1e-9, (hm, label)
    mirror_through_a = _mirror([0, 1, 0])
    assert character_of(pointgroups['6mm'], 'B1', mirror_through_a) == 1
    assert character_of(pointgroups['6mm'], 'B2', mirror_through_a) == -1


def test_projected_polynomials_span_the_declared_representations(pointgroups):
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
        rotations = _cartesian_ops(group)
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


_INVARIANCE_SCRIPT = r'''
import json, random
import numpy as np
import data_generators.generate_point_group_basics as g

cctbx = g._extract_cctbx_data({hm: sg for hm, sg, _, _ in g._PG_TABLE})
original = g.spgrep.get_crystallographic_pointgroup_irreps_from_symmetry
TABLES = ("character_table_complex", "character_table_real")

def signature(entry, perm):
    """Entry content with operation indices mapped back to the original numbering."""
    classes = [
        (c["label"], c["size"], sorted(perm[m] for m in c["members"]), perm[c["representative"]], c["op_type"], c["op_axis"])
        for c in entry["conjugacy_classes"]
    ]
    symops = sorted((perm[i], json.dumps(op, sort_keys=True)) for i, op in enumerate(entry["symops"]))
    return json.dumps([classes, symops, {t: entry[t] for t in TABLES}], sort_keys=True)

failures = []
for hm, _, schoenflies, system in g._PG_TABLE:
    data = cctbx[hm]
    n = data["order"]
    reference = signature(g._build_entry(hm, schoenflies, system, data), list(range(n)))
    for trial in range(4):
        rng = random.Random(1000 * trial + n)
        perm = list(range(n))
        if trial % 2 == 0:
            rng.shuffle(perm)
        def shuffled(rotations, real=False, _rng=rng):
            irreps = list(original(rotations, real=real))
            if trial > 0:
                _rng.shuffle(irreps)
            return irreps
        g.spgrep.get_crystallographic_pointgroup_irreps_from_symmetry = shuffled
        permuted = dict(data)
        permuted["rotations"] = [data["rotations"][i] for i in perm]
        permuted["op_infos"] = [data["op_infos"][i] for i in perm]
        try:
            entry = g._build_entry(hm, schoenflies, system, permuted)
        except Exception as exc:
            failures.append([hm, trial, repr(exc)])
            continue
        if signature(entry, perm) != reference:
            failures.append([hm, trial, "output differs"])
print(json.dumps(failures))
'''


def test_labels_do_not_depend_on_irrep_or_operation_order():
    """Shuffling spgrep's irrep list and the cctbx operation list must not change anything."""
    result = _run(['-c', _INVARIANCE_SCRIPT])
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


def test_mulliken_rules_are_stable_under_character_roundoff():
    # Isolate spgrep from the cctbx imports in the pytest process.
    code = r'''
import cmath, math
from data_generators.generate_point_group_basics import _mulliken_label
ctx = {"cubic": False, "inversion": None, "ab_ref": 0, "sub_ref": None, "e_ref": 0, "t_ref": None,
       "prime_ref": None, "pair_ref": 0, "d2_axes": None}
for m, sub in ((1, "1"), (2, "2")):
    for sign, marker in ((-1, "_a"), (1, "_b")):
        for noise in (-1e-12, 0.0, 1e-12):
            chi = cmath.exp(sign * 2j * math.pi * m / 6) + complex(noise, -noise)
            assert _mulliken_label([chi], 1, True, ctx) == "E" + sub + marker
'''
    _run(['-c', code])


def test_character_formatting_rejects_values_that_are_not_exact():
    """An unrecognised character value is an error, never a rounded float in the table."""
    code = r'''
import math
from data_generators.generate_point_group_basics import _format_irrational, _format_real
assert _format_real(-0.5) == "-1/2" and _format_real(2.0) == 2 and _format_real(1 / 3) == "1/3"
assert _format_irrational(-math.sqrt(3) / 2) == "-sqrt(3)/2"
assert _format_irrational(math.sqrt(2) / 2) == "sqrt(2)/2"
assert _format_irrational(0.5) == "1/2" and _format_irrational(-1.0) == "-1"
for function, value in (
    (_format_real, math.sqrt(3) / 2),
    (_format_real, 0.123),
    (_format_irrational, math.sqrt(5)),
    (_format_irrational, (1 + math.sqrt(5)) / 4),
):
    try:
        function(value)
    except ValueError:
        pass
    else:
        raise AssertionError((function.__name__, value))
'''
    _run(['-c', code])
